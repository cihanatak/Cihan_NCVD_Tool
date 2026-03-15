from __future__ import annotations

import sys
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
import threading
import time
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    BaseTk = TkinterDnD.Tk
    DND_AVAILABLE = True
except ImportError:
    DND_FILES = None
    BaseTk = tk.Tk
    DND_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not getattr(sys, "frozen", False):
    SRC = PROJECT_ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else PROJECT_ROOT


def detect_default_output_dir() -> Path:
    candidates = [
        Path.home() / "OneDrive" / "Masaüstü",
        Path.home() / "OneDrive" / "Desktop",
        Path.home() / "Masaüstü",
        Path.home() / "Desktop",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path.home() / "Desktop"


DEFAULT_OUTPUT_DIR = detect_default_output_dir()

APP_BG = "#f3efe7"
CARD_BG = "#fffaf2"
ACCENT = "#0f766e"
ACCENT_ACTIVE = "#115e59"
SECONDARY = "#c96a3d"
SECONDARY_ACTIVE = "#af5931"
TEXT = "#203034"
MUTED = "#5b6a6d"
BORDER = "#d9cfbf"
INPUT_BG = "#fffdf9"
SHEET3_CV_FACTOR = 5.4

from pnba import compute_ncvd_from_two_caps, load_cap_pair, load_cap_pair_from_ab_windows


def prepare_cap_plot_data(time_ms, result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Preview should reflect the loaded pair directly. Using processed signals
    # here can distort the baseline and tail shape, which is confusing when the
    # user is visually validating CAP morphology.
    cap1 = result.cap_near_raw
    cap2 = result.cap_far_raw
    peak = max(float(abs(cap1).max()), float(abs(cap2).max()), 1e-12)
    active = (abs(cap1) >= 0.01 * peak) | (abs(cap2) >= 0.01 * peak)
    if active.any():
        indices = active.nonzero()[0]
        left_time = float(time_ms[int(indices[0])])
        right_time = float(time_ms[int(indices[-1])])
        span_ms = max(0.5, right_time - left_time)
        pad_ms = min(1.2, max(0.4, 0.35 * span_ms))
        window_start = max(float(time_ms[0]), left_time - pad_ms)
        window_end = min(float(time_ms[-1]), right_time + pad_ms)
        window_mask = (time_ms >= window_start) & (time_ms <= window_end)
    else:
        peak_near_idx = int(abs(cap1).argmax())
        peak_far_idx = int(abs(cap2).argmax())
        center_time = float(time_ms[min(peak_near_idx, peak_far_idx)])
        window_start = max(float(time_ms[0]), center_time - 1.0)
        window_end = min(float(time_ms[-1]), center_time + 2.0)
        window_mask = (time_ms >= window_start) & (time_ms <= window_end)

    x = np.asarray(time_ms[window_mask], dtype=float)
    y1 = np.asarray(cap1[window_mask], dtype=float)
    y2 = np.asarray(cap2[window_mask], dtype=float)
    return x, y1, y2


def crop_analysis_window(
    time_ms: np.ndarray,
    cap1: np.ndarray,
    cap2: np.ndarray,
    start_ms: float | None,
    end_ms: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.ones_like(time_ms, dtype=bool)
    if start_ms is not None:
        mask &= time_ms >= start_ms
    if end_ms is not None:
        mask &= time_ms <= end_ms
    if mask.sum() < 8:
        raise ValueError("Analysis window is too short. Adjust start/end times.")
    return time_ms[mask], cap1[mask], cap2[mask]


def create_cap_figure(
    time_ms,
    result,
    figsize: tuple[float, float] = (7.6, 3.6),
    view_mode: str = "standard",
) -> Figure:
    x, y1, y2 = prepare_cap_plot_data(time_ms, result)
    y1_plot = y1.copy()
    y2_plot = y2.copy()
    y_label = "Amplitude"

    if view_mode == "normalized":
        scale1 = max(float(np.abs(y1_plot).max()), 1e-12)
        scale2 = max(float(np.abs(y2_plot).max()), 1e-12)
        y1_plot = y1_plot / scale1
        y2_plot = y2_plot / scale2
        y_label = "Normalized amplitude"
    elif view_mode == "stacked":
        scale1 = max(float(np.abs(y1_plot).max()), 1e-12)
        scale2 = max(float(np.abs(y2_plot).max()), 1e-12)
        y1_plot = y1_plot / scale1 + 1.2
        y2_plot = y2_plot / scale2 - 1.2
        y_label = "Normalized stacked view"

    fig = Figure(figsize=figsize, dpi=110, facecolor=INPUT_BG)
    ax = fig.add_subplot(111)
    ax.plot(x, y1_plot, label="CAP1", linewidth=2)
    ax.plot(x, y2_plot, label="CAP2", linewidth=2)
    ax.axhline(0.0, color="#666", linewidth=1, alpha=0.5)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(y_label)
    title_suffix = {
        "standard": "CAP1 and CAP2",
        "normalized": "CAP1 and CAP2 (normalized)",
        "stacked": "CAP1 and CAP2 (stacked)",
    }.get(view_mode, "CAP1 and CAP2")
    ax.set_title(title_suffix, pad=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.20, top=0.87)
    return fig


def save_cap_figure(time_ms, result, output_path: Path, view_mode: str = "standard") -> None:
    fig = create_cap_figure(time_ms, result, figsize=(10, 5), view_mode=view_mode)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")


def create_ncvd_figure(result, figsize: tuple[float, float] = (7.6, 3.6)) -> Figure:
    fig = Figure(figsize=figsize, dpi=110, facecolor=INPUT_BG)
    ax = fig.add_subplot(111)
    ax.plot(result.velocity_m_s, result.density, linewidth=2.3)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Normalized density")
    ax.set_title("NCVD Estimate", pad=10)
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.20, top=0.87)
    return fig


def save_ncvd_figure(result, output_path: Path) -> None:
    fig = create_ncvd_figure(result, figsize=(10, 5))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")


def build_diameter_distribution_from_ncvd(
    result,
    cv_factor: float = SHEET3_CV_FACTOR,
    diameter_bin_um: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    velocity = np.asarray(result.velocity_m_s, dtype=float)
    density = np.asarray(result.density, dtype=float)
    if len(velocity) < 2:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    dv = float(np.median(np.diff(velocity)))
    weights = np.clip(density * dv, a_min=0.0, a_max=None)
    diameter = velocity / cv_factor
    d_min = 0.0
    d_max = max(d_min + diameter_bin_um, float(np.ceil(diameter.max())) + diameter_bin_um)
    edges = np.arange(d_min, d_max + diameter_bin_um, diameter_bin_um)
    hist, edges = np.histogram(diameter, bins=edges, weights=weights)
    percent = hist * 100.0
    if percent.sum() > 0:
        percent = gaussian_filter1d(percent, sigma=0.8)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, percent


def create_diameter_figure(
    result,
    figsize: tuple[float, float] = (7.6, 3.6),
) -> Figure:
    x, y = build_diameter_distribution_from_ncvd(result)
    fig = Figure(figsize=figsize, dpi=110, facecolor=INPUT_BG)
    ax = fig.add_subplot(111)
    ax.plot(x, y, linewidth=2.3)
    ax.set_xlabel("Fiber diameter (um)")
    ax.set_ylabel("Relative number of fibers (%)")
    ax.set_title("Estimated Fiber Diameter Distribution", pad=10)
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.20, top=0.87)
    return fig


def save_diameter_figure(result, output_path: Path) -> None:
    fig = create_diameter_figure(result, figsize=(10, 5))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")


def build_run_output_dir(base_dir: Path) -> Path:
    run_dir = base_dir / f"NCVD_Results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class NCVDGui(BaseTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Two-CAP NCVD Tool")
        self.geometry("1480x940")
        self.minsize(1320, 840)
        self.resizable(True, True)
        self.configure(bg=APP_BG)

        self.input_path = tk.StringVar(value="")
        self.loaded_file_text = tk.StringVar(value="Loaded file: none")
        self.output_dir = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self.input_format = tk.StringVar(value="standard")
        self.distance_cm = tk.StringVar(value="4.0")
        self.time_unit = tk.StringVar(value="ms")
        self.method = tk.StringVar(value="fft")
        self.cap_view_mode = tk.StringVar(value="standard")
        self.align = tk.BooleanVar(value=False)
        self.preprocess = tk.BooleanVar(value=True)
        self.window_mode = tk.StringVar(value="global")

        self.time_column = tk.StringVar(value="A")
        self.cap_column = tk.StringVar(value="B")
        self.near_start_ms = tk.StringVar(value="5.0")
        self.near_end_ms = tk.StringVar(value="7.0")
        self.far_start_ms = tk.StringVar(value="7.2")
        self.far_end_ms = tk.StringVar(value="9.4")
        self.common_start_ms = tk.StringVar(value="4.8")
        self.common_end_ms = tk.StringVar(value="9.6")

        self.k_len_ms = tk.StringVar(value="8.0")
        self.l2 = tk.StringVar(value="0.001")
        self.v_min = tk.StringVar(value="5.0")
        self.v_max = tk.StringVar(value="120.0")
        self.bins = tk.StringVar(value="80")
        self.sigma_bins = tk.StringVar(value="3.0")
        self.analysis_start_ms = tk.StringVar(value="")
        self.analysis_end_ms = tk.StringVar(value="")
        self.last_run_dir: Path | None = None
        self.current_run: dict[str, object] | None = None

        self.ab_widgets: list[tk.Widget] = []
        self.ab_box: ttk.LabelFrame | None = None
        self.drop_zone: tk.Label | None = None
        self.cap_preview_host: ttk.Frame | None = None
        self.ncvd_preview_host: ttk.Frame | None = None
        self.diameter_preview_host: ttk.Frame | None = None
        self.cap_canvas: FigureCanvasTkAgg | None = None
        self.ncvd_canvas: FigureCanvasTkAgg | None = None
        self.diameter_canvas: FigureCanvasTkAgg | None = None
        self.export_button: ttk.Button | None = None
        self.open_export_button: ttk.Button | None = None
        self.run_button: ttk.Button | None = None
        self.busy_bar: ttk.Progressbar | None = None
        self._dialog_open = False
        self._is_running = False
        self._busy_started_at = 0.0
        self._busy_min_seconds = 2.2
        self._busy_stage_job: str | None = None
        self._busy_poll_job: str | None = None
        self._busy_stage_index = 0
        self._pending_result: dict[str, object] | None = None
        self._pending_error: str | None = None
        self._configure_styles()
        self.input_path.trace_add("write", self._on_input_path_change)
        self._build()
        self._update_input_mode()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=APP_BG, foreground=TEXT)
        style.configure("App.TFrame", background=APP_BG)
        style.configure("Card.TLabelframe", background=CARD_BG, bordercolor=BORDER, relief="solid", borderwidth=1)
        style.configure("Card.TLabelframe.Label", background=CARD_BG, foreground=TEXT, font=("Segoe UI Semibold", 11))
        style.configure("Header.TLabel", background=APP_BG, foreground=TEXT, font=("Segoe UI Semibold", 20))
        style.configure("Subheader.TLabel", background=APP_BG, foreground=MUTED, font=("Segoe UI", 10))
        style.configure("Field.TLabel", background=CARD_BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Hint.TLabel", background=CARD_BG, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("Status.TLabel", background=APP_BG, foreground=TEXT, font=("Segoe UI Semibold", 10))
        style.configure("Input.TEntry", fieldbackground=INPUT_BG, foreground=TEXT, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=6)
        style.configure("TCombobox", fieldbackground=INPUT_BG, foreground=TEXT, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=4)
        style.map("TCombobox", fieldbackground=[("readonly", INPUT_BG)])
        style.configure("PreviewCard.TFrame", background=INPUT_BG, bordercolor=BORDER, relief="solid", borderwidth=1)
        style.configure("Accent.TButton", background=ACCENT, foreground="white", borderwidth=0, padding=(14, 8), font=("Segoe UI Semibold", 10))
        style.map("Accent.TButton", background=[("active", ACCENT_ACTIVE)])
        style.configure("Secondary.TButton", background=SECONDARY, foreground="white", borderwidth=0, padding=(12, 8), font=("Segoe UI Semibold", 10))
        style.map("Secondary.TButton", background=[("active", SECONDARY_ACTIVE)])
        style.configure("Ghost.TButton", background=CARD_BG, foreground=TEXT, bordercolor=BORDER, borderwidth=1, padding=(12, 8), font=("Segoe UI Semibold", 10))
        style.map("Ghost.TButton", background=[("active", "#f6efe3")])
        style.configure("Muted.TButton", background="#d4cec4", foreground=TEXT, borderwidth=0, padding=(12, 8), font=("Segoe UI Semibold", 10))
        style.map("Muted.TButton", background=[("active", "#c9c1b5")])
        style.configure("Card.TCheckbutton", background=CARD_BG, foreground=TEXT, font=("Segoe UI", 10))

    def _add_labeled_entry(self, parent, row, label, variable, width=18) -> tuple[ttk.Label, ttk.Entry]:
        label_widget = ttk.Label(parent, text=label, style="Field.TLabel")
        entry_widget = ttk.Entry(parent, textvariable=variable, width=width, style="Input.TEntry")
        label_widget.grid(row=row, column=0, sticky="w", padx=6, pady=4)
        entry_widget.grid(row=row, column=1, sticky="w", padx=6, pady=4)
        return label_widget, entry_widget

    def _set_widget_enabled(self, widget: tk.Widget, enabled: bool) -> None:
        if isinstance(widget, ttk.Combobox):
            widget.configure(state="readonly" if enabled else "disabled")
            return
        try:
            widget.configure(state="normal" if enabled else "disabled")
        except tk.TclError:
            pass

    def _register_ab_widgets(self, *widgets: tk.Widget) -> None:
        self.ab_widgets.extend(widgets)

    def _update_input_mode(self, *_args) -> None:
        use_ab = self.input_format.get() == "ab_windows"
        for widget in self.ab_widgets:
            self._set_widget_enabled(widget, use_ab)
        if self.ab_box is not None:
            if use_ab:
                self.ab_box.pack(fill="x", pady=(10, 0))
            else:
                self.ab_box.pack_forget()

    def _build(self) -> None:
        main = ttk.Frame(self, padding=16, style="App.TFrame")
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main, style="App.TFrame")
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="Two-CAP NCVD Tool", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Load a CAP1/CAP2 file, enter the recording distance, and export a clean CAP plot plus the NCVD curve.",
            style="Subheader.TLabel",
        ).pack(anchor="w", pady=(4, 0))

        content = ttk.Frame(main, style="App.TFrame")
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=0)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        left_panel = ttk.Frame(content, style="App.TFrame")
        left_panel.grid(row=0, column=0, sticky="nsw", padx=(0, 14))

        right_panel = ttk.Frame(content, style="App.TFrame")
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=1)
        right_panel.rowconfigure(1, weight=1)

        file_box = ttk.LabelFrame(left_panel, text="Files", padding=12, style="Card.TLabelframe")
        file_box.pack(fill="x")

        ttk.Label(file_box, text="Input", style="Field.TLabel").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(file_box, textvariable=self.input_path, width=42, style="Input.TEntry").grid(row=0, column=1, sticky="w", padx=6, pady=4)
        ttk.Button(file_box, text="Browse", command=self.pick_input, style="Secondary.TButton").grid(row=0, column=2, padx=6, pady=4)

        ttk.Label(file_box, text="Export base", style="Field.TLabel").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(file_box, textvariable=self.output_dir, width=42, style="Input.TEntry").grid(row=1, column=1, sticky="w", padx=6, pady=4)
        ttk.Button(file_box, text="Browse", command=self.pick_output, style="Secondary.TButton").grid(row=1, column=2, padx=6, pady=4)

        ttk.Label(
            file_box,
            text="Run only shows preview on the right. Export creates files inside a new NCVD_Results_... folder.",
            style="Hint.TLabel",
            wraplength=430,
        ).grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=(4, 0))

        drop_text = (
            "DROP EXCEL / CSV FILE HERE\n\nor click Browse above"
            if DND_AVAILABLE
            else "DRAG AND DROP UNAVAILABLE\n\nUse Browse above"
        )
        self.drop_zone = tk.Label(
            file_box,
            text=drop_text,
            bg="#f8efe6",
            fg=TEXT,
            relief="ridge",
            bd=2,
            padx=20,
            pady=22,
            cursor="hand2",
            font=("Segoe UI Semibold", 12),
            justify="center",
            anchor="center",
            width=48,
            height=5,
            highlightthickness=2,
            highlightbackground=SECONDARY,
            highlightcolor=SECONDARY,
            wraplength=540,
        )
        self.drop_zone.grid(row=3, column=0, columnspan=3, sticky="ew", padx=6, pady=(10, 0))
        self.drop_zone.bind("<Button-1>", lambda _event: self.pick_input())
        if DND_AVAILABLE:
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind("<<Drop>>", self.on_file_drop)

        ttk.Label(
            file_box,
            textvariable=self.loaded_file_text,
            style="Hint.TLabel",
            wraplength=560,
        ).grid(row=4, column=0, columnspan=3, sticky="w", padx=6, pady=(10, 0))

        general_box = ttk.LabelFrame(left_panel, text="General", padding=12, style="Card.TLabelframe")
        general_box.pack(fill="x", pady=(10, 0))
        self._add_labeled_entry(general_box, 0, "Distance (cm)", self.distance_cm)
        self._add_labeled_entry(general_box, 1, "k_len (ms)", self.k_len_ms)
        self._add_labeled_entry(general_box, 2, "L2", self.l2)
        self._add_labeled_entry(general_box, 3, "v_min", self.v_min)
        self._add_labeled_entry(general_box, 4, "v_max", self.v_max)
        self._add_labeled_entry(general_box, 5, "bins", self.bins)
        self._add_labeled_entry(general_box, 6, "sigma_bins", self.sigma_bins)
        self._add_labeled_entry(general_box, 7, "Analysis start (ms)", self.analysis_start_ms)
        self._add_labeled_entry(general_box, 8, "Analysis end (ms)", self.analysis_end_ms)

        ttk.Label(general_box, text="Input format", style="Field.TLabel").grid(row=0, column=2, sticky="w", padx=20, pady=4)
        input_format_box = ttk.Combobox(
            general_box,
            textvariable=self.input_format,
            values=["standard", "ab_windows"],
            width=15,
            state="readonly",
        )
        input_format_box.grid(row=0, column=3, sticky="w", padx=6, pady=4)
        input_format_box.bind("<<ComboboxSelected>>", self._update_input_mode)

        ttk.Label(general_box, text="Time unit", style="Field.TLabel").grid(row=1, column=2, sticky="w", padx=20, pady=4)
        time_unit_box = ttk.Combobox(
            general_box,
            textvariable=self.time_unit,
            values=["ms", "s"],
            width=15,
            state="readonly",
        )
        time_unit_box.grid(row=1, column=3, sticky="w", padx=6, pady=4)

        ttk.Label(general_box, text="Method", style="Field.TLabel").grid(row=2, column=2, sticky="w", padx=20, pady=4)
        method_box = ttk.Combobox(
            general_box,
            textvariable=self.method,
            values=["fft", "nnls"],
            width=15,
            state="readonly",
        )
        method_box.grid(row=2, column=3, sticky="w", padx=6, pady=4)

        ttk.Label(general_box, text="CAP preview", style="Field.TLabel").grid(row=3, column=2, sticky="w", padx=20, pady=4)
        cap_view_box = ttk.Combobox(
            general_box,
            textvariable=self.cap_view_mode,
            values=["standard", "normalized", "stacked"],
            width=15,
            state="readonly",
        )
        cap_view_box.grid(row=3, column=3, sticky="w", padx=6, pady=4)
        cap_view_box.bind("<<ComboboxSelected>>", self._refresh_previews_if_available)

        ttk.Checkbutton(general_box, text="Preprocess", variable=self.preprocess, style="Card.TCheckbutton").grid(row=4, column=2, sticky="w", padx=20, pady=4)
        ttk.Checkbutton(general_box, text="Align (usually off)", variable=self.align, style="Card.TCheckbutton").grid(row=5, column=2, sticky="w", padx=20, pady=4)
        ttk.Label(
            general_box,
            text="For near/far two-CAP analysis, keep Align off so the physical delay is preserved. Analysis window can exclude the initial stimulus artifact.",
            style="Hint.TLabel",
            wraplength=330,
        ).grid(row=6, column=2, columnspan=2, sticky="w", padx=20, pady=(2, 4))

        action_box = ttk.Frame(left_panel, style="App.TFrame")
        action_box.pack(fill="x", pady=(14, 0))
        self.run_button = ttk.Button(action_box, text="Run NCVD", command=self.run_analysis, style="Accent.TButton")
        self.run_button.grid(row=0, column=0, sticky="ew")
        self.export_button = ttk.Button(action_box, text="Export Results", command=self.export_results, style="Secondary.TButton", state="disabled")
        self.export_button.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.open_export_button = ttk.Button(action_box, text="Open Last Export", command=self.open_output_folder, style="Ghost.TButton", state="disabled")
        self.open_export_button.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(action_box, text="Open Guide", command=self.open_readme, style="Ghost.TButton").grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(8, 0))
        self.busy_bar = ttk.Progressbar(action_box, mode="indeterminate")
        self.busy_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.busy_bar.grid_remove()
        action_box.columnconfigure(0, weight=1)
        action_box.columnconfigure(1, weight=1)

        self.status = tk.StringVar(value="Ready.")
        ttk.Label(left_panel, textvariable=self.status, style="Status.TLabel", wraplength=470).pack(anchor="w", pady=(12, 0))

        self.ab_box = ttk.LabelFrame(left_panel, text="A/B Window Extraction (Advanced)", padding=12, style="Card.TLabelframe")
        self.ab_box.pack(fill="x", pady=(10, 0))
        for row, label, variable in [
            (0, "Time column", self.time_column),
            (1, "CAP column", self.cap_column),
            (2, "Near start (ms)", self.near_start_ms),
            (3, "Near end (ms)", self.near_end_ms),
            (4, "Far start (ms)", self.far_start_ms),
            (5, "Far end (ms)", self.far_end_ms),
            (6, "Common start (ms)", self.common_start_ms),
            (7, "Common end (ms)", self.common_end_ms),
        ]:
            widgets = self._add_labeled_entry(self.ab_box, row, label, variable)
            self._register_ab_widgets(*widgets)

        ttk.Label(self.ab_box, text="Window mode", style="Field.TLabel").grid(row=0, column=2, sticky="w", padx=20, pady=4)
        window_mode_box = ttk.Combobox(
            self.ab_box,
            textvariable=self.window_mode,
            values=["global", "local"],
            width=15,
            state="readonly",
        )
        window_mode_box.grid(row=0, column=3, sticky="w", padx=6, pady=4)
        self._register_ab_widgets(window_mode_box)

        cap_preview_box = ttk.LabelFrame(right_panel, text="CAP Preview", padding=10, style="Card.TLabelframe")
        cap_preview_box.grid(row=0, column=0, sticky="nsew")
        cap_preview_box.columnconfigure(0, weight=1)
        cap_preview_box.rowconfigure(0, weight=1)
        self.cap_preview_host = ttk.Frame(cap_preview_box, style="PreviewCard.TFrame")
        self.cap_preview_host.grid(row=0, column=0, sticky="nsew")

        ncvd_preview_box = ttk.LabelFrame(right_panel, text="NCVD Preview", padding=10, style="Card.TLabelframe")
        ncvd_preview_box.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        ncvd_preview_box.columnconfigure(0, weight=1)
        ncvd_preview_box.rowconfigure(0, weight=1)
        preview_tabs = ttk.Notebook(ncvd_preview_box)
        preview_tabs.grid(row=0, column=0, sticky="nsew")

        ncvd_tab = ttk.Frame(preview_tabs, style="PreviewCard.TFrame")
        ncvd_tab.columnconfigure(0, weight=1)
        ncvd_tab.rowconfigure(0, weight=1)
        self.ncvd_preview_host = ttk.Frame(ncvd_tab, style="PreviewCard.TFrame")
        self.ncvd_preview_host.grid(row=0, column=0, sticky="nsew")
        preview_tabs.add(ncvd_tab, text="Velocity NCVD")

        diameter_tab = ttk.Frame(preview_tabs, style="PreviewCard.TFrame")
        diameter_tab.columnconfigure(0, weight=1)
        diameter_tab.rowconfigure(0, weight=1)
        self.diameter_preview_host = ttk.Frame(diameter_tab, style="PreviewCard.TFrame")
        self.diameter_preview_host.grid(row=0, column=0, sticky="nsew")
        preview_tabs.add(diameter_tab, text="Fiber Diameter")

        self._show_placeholder(self.cap_preview_host, "Run NCVD to preview CAP1 and CAP2.")
        self._show_placeholder(self.ncvd_preview_host, "Run NCVD to preview the NCVD curve.")
        self._show_placeholder(self.diameter_preview_host, "Run NCVD to preview the estimated fiber diameter distribution.")

    def _clear_host(self, host: ttk.Frame) -> None:
        for child in host.winfo_children():
            child.destroy()

    def _show_placeholder(self, host: ttk.Frame, text: str) -> None:
        self._clear_host(host)
        label = ttk.Label(host, text=text, style="Subheader.TLabel", anchor="center", justify="center")
        label.place(relx=0.5, rely=0.5, anchor="center")

    def _render_figure(self, host: ttk.Frame, figure: Figure) -> FigureCanvasTkAgg:
        self._clear_host(host)
        canvas = FigureCanvasTkAgg(figure, master=host)
        widget = canvas.get_tk_widget()
        widget.pack(fill="both", expand=True)
        canvas.draw()
        return canvas

    def _update_previews(self, time_ms, result) -> None:
        if self.cap_preview_host is None or self.ncvd_preview_host is None or self.diameter_preview_host is None:
            return
        self.cap_canvas = self._render_figure(
            self.cap_preview_host,
            create_cap_figure(time_ms, result, figsize=(8.6, 4.2), view_mode=self.cap_view_mode.get()),
        )
        self.ncvd_canvas = self._render_figure(
            self.ncvd_preview_host,
            create_ncvd_figure(result, figsize=(8.6, 4.2)),
        )
        self.diameter_canvas = self._render_figure(
            self.diameter_preview_host,
            create_diameter_figure(result, figsize=(8.6, 4.2)),
        )

    def _refresh_previews_if_available(self, *_args) -> None:
        if self.current_run is None:
            return
        self._update_previews(self.current_run["time_ms"], self.current_run["result"])

    def _set_busy_cursor(self, busy: bool) -> None:
        self.configure(cursor="watch" if busy else "")
        self.update_idletasks()

    def _sync_input_metadata(self) -> None:
        raw = self.input_path.get().strip()
        if not raw:
            self.loaded_file_text.set("Loaded file: none")
        else:
            path = Path(raw).expanduser()
            if path.exists() and path.is_file():
                self.loaded_file_text.set(f"Loaded file: {path.name}")
            elif path.exists() and path.is_dir():
                self.loaded_file_text.set(f"Selected path is a folder: {path.name}. Choose a file.")
            else:
                self.loaded_file_text.set(f"Input path: {path.name}")

    def _on_input_path_change(self, *_args) -> None:
        self._sync_input_metadata()

    def _cancel_busy_jobs(self) -> None:
        if self._busy_stage_job is not None:
            self.after_cancel(self._busy_stage_job)
            self._busy_stage_job = None
        if self._busy_poll_job is not None:
            self.after_cancel(self._busy_poll_job)
            self._busy_poll_job = None

    def _busy_stage_text(self) -> str:
        stages = [
            "Loading input data...",
            "Preprocessing CAP signals...",
            "Estimating NCVD...",
            "Preparing previews...",
        ]
        return stages[self._busy_stage_index % len(stages)]

    def _tick_busy_stage(self) -> None:
        if not self._is_running:
            return
        self.status.set(self._busy_stage_text())
        self._busy_stage_index += 1
        self._busy_stage_job = self.after(700, self._tick_busy_stage)

    def _set_running_state(self, running: bool) -> None:
        self._is_running = running
        if self.run_button is not None:
            self.run_button.configure(text="Calculating..." if running else "Run NCVD", state="disabled" if running else "normal")
        if self.export_button is not None:
            self.export_button.configure(state="disabled" if running or self.current_run is None else "normal")
        if self.open_export_button is not None:
            self.open_export_button.configure(state="disabled" if running or self.last_run_dir is None else "normal")
        if self.busy_bar is not None:
            if running:
                self.busy_bar.grid()
                self.busy_bar.start(12)
            else:
                self.busy_bar.stop()
                self.busy_bar.grid_remove()
        self._set_busy_cursor(running)

    def _finish_run_success(self, payload: dict[str, object]) -> None:
        time_ms = payload["time_ms"]
        result = payload["result"]
        input_path = payload["input_path"]
        self.current_run = {
            "time_ms": time_ms,
            "result": result,
            "input_path": input_path,
        }
        self._update_previews(time_ms, result)
        if self.export_button is not None:
            self.export_button.configure(state="normal")
        peak_idx = int(pd.Series(result.density).idxmax())
        elapsed = time.perf_counter() - self._busy_started_at
        self.status.set(
            f"Done in {elapsed:.2f} s. Peak NCVD = {result.velocity_m_s[peak_idx]:.2f} m/s. "
            "Preview updated on the right. Use Export Results to save files."
        )

    def _finish_run_error(self, error_text: str) -> None:
        self.status.set("Run failed.")
        messagebox.showerror("NCVD failed", error_text)

    def _poll_worker_completion(self) -> None:
        if not self._is_running:
            return
        elapsed = time.perf_counter() - self._busy_started_at
        ready = self._pending_result is not None or self._pending_error is not None
        if not ready or elapsed < self._busy_min_seconds:
            if ready and elapsed >= 1.6:
                self.status.set("Finalizing previews...")
            self._busy_poll_job = self.after(60, self._poll_worker_completion)
            return

        payload = self._pending_result
        error_text = self._pending_error
        self._pending_result = None
        self._pending_error = None
        self._cancel_busy_jobs()
        self._set_running_state(False)

        if error_text is not None:
            self._finish_run_error(error_text)
            return
        if payload is not None:
            self._finish_run_success(payload)

    def _get_input_initial_dir(self) -> Path:
        current = self.input_path.get().strip()
        if current:
            current_path = Path(current)
            if current_path.exists():
                return current_path.parent if current_path.is_file() else current_path
        return DEFAULT_OUTPUT_DIR

    def _get_output_initial_dir(self) -> Path:
        current = self.output_dir.get().strip()
        if current:
            current_path = Path(current).expanduser()
            if current_path.exists():
                return current_path
        return DEFAULT_OUTPUT_DIR

    def pick_input(self) -> None:
        if self._dialog_open or self._is_running:
            return
        self._dialog_open = True
        self.status.set("Select an Excel or CSV input file...")
        self._set_busy_cursor(True)
        try:
            path = filedialog.askopenfilename(
                title="Select input file",
                parent=self,
                initialdir=str(self._get_input_initial_dir()),
                filetypes=[("Data files", "*.csv *.xlsx *.xls"), ("All files", "*.*")],
            )
        finally:
            self._set_busy_cursor(False)
            self._dialog_open = False
        if path:
            self.input_path.set(path)
            self.status.set(f"Input selected: {Path(path).name}")
        else:
            self.status.set("Ready.")

    def on_file_drop(self, event) -> None:
        try:
            dropped = self.tk.splitlist(event.data)
            if not dropped:
                return
            path = Path(dropped[0]).resolve()
            if path.suffix.lower() not in {".csv", ".xlsx", ".xls"}:
                messagebox.showerror("Unsupported file", "Drop a CSV or Excel file.")
                return
            self.input_path.set(str(path))
            self.status.set(f"Loaded input: {path.name}")
        except Exception as exc:
            messagebox.showerror("Drop failed", str(exc))

    def pick_output(self) -> None:
        if self._dialog_open or self._is_running:
            return
        self._dialog_open = True
        self.status.set("Select an export base folder...")
        self._set_busy_cursor(True)
        try:
            path = filedialog.askdirectory(
                title="Select output folder",
                parent=self,
                initialdir=str(self._get_output_initial_dir()),
            )
        finally:
            self._set_busy_cursor(False)
            self._dialog_open = False
        if path:
            self.output_dir.set(path)
            self.status.set(f"Export base selected: {path}")
        else:
            self.status.set("Ready.")

    def open_output_folder(self) -> None:
        path = self.last_run_dir or Path(self.output_dir.get()).resolve()
        path.mkdir(parents=True, exist_ok=True)
        try:
            import os

            os.startfile(str(path))
        except Exception as exc:
            messagebox.showerror("Open folder failed", str(exc))

    def open_readme(self) -> None:
        readme = APP_ROOT / "README.md"
        if readme.exists():
            webbrowser.open(readme.as_uri())
        else:
            messagebox.showinfo("Guide", "README.md was not found next to the application.")

    def export_results(self) -> None:
        if self.current_run is None:
            messagebox.showinfo("Export unavailable", "Run the analysis first.")
            return

        try:
            base_output_dir = Path(self.output_dir.get()).resolve()
            base_output_dir.mkdir(parents=True, exist_ok=True)
            output_dir = build_run_output_dir(base_output_dir)

            time_ms = self.current_run["time_ms"]
            result = self.current_run["result"]
            save_cap_figure(time_ms, result, output_dir / "cap1_cap2_graph.png", view_mode=self.cap_view_mode.get())
            save_ncvd_figure(
                result,
                output_dir / "ncvd_graph.png",
            )
            save_diameter_figure(result, output_dir / "diameter_graph.png")
            pd.DataFrame({"velocity_m_s": result.velocity_m_s, "density": result.density}).to_csv(
                output_dir / "ncvd_result.csv", index=False
            )

            self.last_run_dir = output_dir
            if self.open_export_button is not None:
                self.open_export_button.configure(state="normal")
            messagebox.showinfo("Export complete", f"Files written to:\n{output_dir}")
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))

    def run_analysis(self) -> None:
        if self._is_running:
            return

        try:
            input_path = Path(self.input_path.get()).resolve()
            if not input_path.exists() or not input_path.is_file():
                raise FileNotFoundError("Select a valid input file.")

            analysis_start_ms = self.analysis_start_ms.get().strip()
            analysis_end_ms = self.analysis_end_ms.get().strip()

            run_args = {
                "input_path": input_path,
                "input_format": self.input_format.get(),
                "time_unit": self.time_unit.get(),
                "window_mode": self.window_mode.get(),
                "time_column": self.time_column.get(),
                "cap_column": self.cap_column.get(),
                "near_start_ms": float(self.near_start_ms.get()),
                "near_end_ms": float(self.near_end_ms.get()),
                "far_start_ms": float(self.far_start_ms.get()),
                "far_end_ms": float(self.far_end_ms.get()),
                "common_start_ms": float(self.common_start_ms.get()),
                "common_end_ms": float(self.common_end_ms.get()),
                "distance_m": float(self.distance_cm.get()) / 100.0,
                "preprocess": self.preprocess.get(),
                "align": self.align.get(),
                "k_len_ms": float(self.k_len_ms.get()),
                "l2": float(self.l2.get()),
                "method": self.method.get(),
                "v_min": float(self.v_min.get()),
                "v_max": float(self.v_max.get()),
                "n_bins": int(self.bins.get()),
                "sigma_bins": float(self.sigma_bins.get()),
                "analysis_start_ms": float(analysis_start_ms) if analysis_start_ms else None,
                "analysis_end_ms": float(analysis_end_ms) if analysis_end_ms else None,
            }
        except Exception as exc:
            self.status.set("Run failed.")
            messagebox.showerror("NCVD failed", str(exc))
            return

        self.current_run = None
        self._pending_result = None
        self._pending_error = None
        self._busy_started_at = time.perf_counter()
        self._busy_stage_index = 0
        self._cancel_busy_jobs()
        self._set_running_state(True)
        self._tick_busy_stage()

        def worker() -> None:
            try:
                if run_args["input_format"] == "ab_windows":
                    time_ms, cap1, cap2, fs_hz = load_cap_pair_from_ab_windows(
                        run_args["input_path"],
                        near_start=run_args["near_start_ms"],
                        near_end=run_args["near_end_ms"],
                        far_start=run_args["far_start_ms"],
                        far_end=run_args["far_end_ms"],
                        time_unit=run_args["time_unit"],
                        time_column=run_args["time_column"],
                        cap_column=run_args["cap_column"],
                        window_mode=run_args["window_mode"],
                        common_start=run_args["common_start_ms"],
                        common_end=run_args["common_end_ms"],
                    )
                else:
                    time_ms, cap1, cap2, fs_hz = load_cap_pair(run_args["input_path"], time_unit=run_args["time_unit"])

                time_ms, cap1, cap2 = crop_analysis_window(
                    time_ms,
                    cap1,
                    cap2,
                    run_args["analysis_start_ms"],
                    run_args["analysis_end_ms"],
                )

                result = compute_ncvd_from_two_caps(
                    cap1,
                    cap2,
                    fs_hz=fs_hz,
                    distance_m=run_args["distance_m"],
                    preprocess=run_args["preprocess"],
                    align=run_args["align"],
                    k_len_ms=run_args["k_len_ms"],
                    l2=run_args["l2"],
                    method=run_args["method"],
                    v_min=run_args["v_min"],
                    v_max=run_args["v_max"],
                    n_bins=run_args["n_bins"],
                    sigma_bins=run_args["sigma_bins"],
                )

                self._pending_result = {
                    "time_ms": time_ms,
                    "result": result,
                    "input_path": run_args["input_path"],
                }
            except Exception as exc:
                self._pending_error = str(exc)

        threading.Thread(target=worker, daemon=True).start()
        self._busy_poll_job = self.after(80, self._poll_worker_completion)


def main() -> int:
    app = NCVDGui()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
