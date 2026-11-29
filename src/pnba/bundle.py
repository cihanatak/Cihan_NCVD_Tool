from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


RAT_SCIATIC_LITERATURE_PROFILE = {
    # Myelinated-fiber category weights are taken from a reconstruction study
    # of normal rat sciatic nerve that reported approximately 5.7% small
    # (<4 um), 37.3% medium (4-7 um), and 57.7% large (>7 um) myelinated fibers.
    # Source used for calibration: reconstructed rat sciatic nerve analysis
    # accessible via PMC search result snippet.
    "myelinated_categories": [
        {"label": "small", "weight": 0.057, "mean": 3.1, "std": 0.45, "low": 1.0, "high": 4.0},
        {"label": "medium", "weight": 0.373, "mean": 5.4, "std": 0.75, "low": 4.0, "high": 7.0},
        {"label": "large", "weight": 0.577, "mean": 8.9, "std": 1.60, "low": 7.0, "high": 16.5},
    ],
    # Mean unmyelinated-fiber area in rat peripheral nerve has been reported
    # around 0.55 um^2, corresponding to an equivalent diameter of ~0.84 um.
    # We use this as the center of the unmyelinated diameter profile.
    "unmyelinated": {"mean": 0.84, "std": 0.18, "low": 0.2, "high": 1.6},
    # Adult rat sciatic nerve g-ratio has been reported close to 0.6.
    "g_ratio": 0.60,
    # The thesis Table 3.1 implies a fiber-diameter-to-velocity factor around
    # 5.3-5.5 for myelinated fibers.
    "myelinated_cv_factor": 5.4,
    # Unmyelinated fibers conduct much more slowly; a conservative linear rule
    # keeps them close to the sub-1 to low-2 m/s range.
    "unmyelinated_cv_factor": 1.1,
    "unmyelinated_cv_offset": 0.15,
    # Extracellular CAPs are dominated by larger myelinated fibers, so a much
    # smaller contribution is assigned to unmyelinated fibers in the forward model.
    "unmyelinated_amplitude_scale": 0.06,
}


@dataclass
class Fiber:
    fiber_id: int
    x_um: float
    y_um: float
    diameter_um: float
    radius_um: float
    myelinated: bool
    group_label: str
    fiber_type: str
    velocity_m_s: float
    amplitude_weight: float


@dataclass
class BundleModel:
    bundle_radius_um: float
    fibers: list[Fiber]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "fiber_id": fiber.fiber_id,
                    "x_um": fiber.x_um,
                    "y_um": fiber.y_um,
                    "diameter_um": fiber.diameter_um,
                    "radius_um": fiber.radius_um,
                    "myelinated": fiber.myelinated,
                    "group_label": fiber.group_label,
                    "fiber_type": fiber.fiber_type,
                    "velocity_m_s": fiber.velocity_m_s,
                    "amplitude_weight": fiber.amplitude_weight,
                }
                for fiber in self.fibers
            ]
        )

    def save_csv(self, path: str | Path) -> None:
        self.to_dataframe().to_csv(path, index=False)

    def save_histology_plot(self, path: str | Path) -> None:
        fig, ax = plt.subplots(figsize=(7, 7))
        bundle_outline = plt.Circle((0.0, 0.0), self.bundle_radius_um, fill=False, linewidth=2)
        ax.add_patch(bundle_outline)

        for fiber in self.fibers:
            color = "#2E86AB" if fiber.myelinated else "#F18F01"
            patch = plt.Circle((fiber.x_um, fiber.y_um), fiber.radius_um, color=color, alpha=0.75)
            ax.add_patch(patch)

        ax.set_aspect("equal")
        ax.set_xlim(-self.bundle_radius_um * 1.05, self.bundle_radius_um * 1.05)
        ax.set_ylim(-self.bundle_radius_um * 1.05, self.bundle_radius_um * 1.05)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
        ax.set_title("Simulated Histological Nerve Bundle Cross-section")
        ax.grid(False)

        legend_handles = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2E86AB", label="Myelinated", markersize=10),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F18F01", label="Unmyelinated", markersize=10),
        ]
        ax.legend(handles=legend_handles, loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def _truncated_normal(
    rng: np.random.Generator,
    n: int,
    mean: float,
    std: float,
    low: float,
    high: float,
) -> np.ndarray:
    values = []
    while len(values) < n:
        draw = rng.normal(mean, std, size=max(32, n))
        draw = draw[(draw >= low) & (draw <= high)]
        values.extend(draw.tolist())
    return np.asarray(values[:n], dtype=float)


def _myelinated_velocity(diameter_um: float, cv_factor: float = 5.4) -> float:
    # Hursh-like fiber-diameter-to-velocity relation.
    return float(np.clip(cv_factor * diameter_um, 5.0, 120.0))


def _unmyelinated_velocity(
    diameter_um: float,
    cv_factor: float = 1.1,
    cv_offset: float = 0.15,
) -> float:
    return float(np.clip(cv_offset + cv_factor * diameter_um, 0.2, 2.5))


def _amplitude_weight(diameter_um: float, myelinated: bool, unmyelinated_scale: float = 0.06) -> float:
    base = diameter_um ** 2
    return float(base if myelinated else unmyelinated_scale * base)


def _allocate_counts(total_count: int, weights: list[float]) -> list[int]:
    raw = np.asarray(weights, dtype=float)
    raw = raw / raw.sum()
    counts = np.floor(total_count * raw).astype(int)
    remainder = int(total_count - counts.sum())
    if remainder > 0:
        order = np.argsort((total_count * raw) - counts)[::-1]
        for idx in order[:remainder]:
            counts[idx] += 1
    return counts.tolist()


def _classify_fiber_type(diameter_um: float, myelinated: bool) -> str:
    if not myelinated:
        return "C"
    if diameter_um >= 13.0:
        return "A_alpha"
    if diameter_um >= 8.0:
        return "A_beta"
    if diameter_um >= 4.0:
        return "A_gamma"
    return "A_delta"


def _sample_myelinated_diameters_from_profile(
    rng: np.random.Generator,
    n_myelinated: int,
    profile: dict,
) -> tuple[np.ndarray, list[str]]:
    categories = profile["myelinated_categories"]
    counts = _allocate_counts(n_myelinated, [cat["weight"] for cat in categories])
    values: list[np.ndarray] = []
    labels: list[str] = []
    for cat, count in zip(categories, counts):
        if count <= 0:
            continue
        draw = _truncated_normal(
            rng,
            count,
            mean=cat["mean"],
            std=cat["std"],
            low=cat["low"],
            high=cat["high"],
        )
        values.append(draw)
        labels.extend([cat["label"]] * count)
    if not values:
        return np.zeros(0, dtype=float), []
    return np.concatenate(values), labels


def generate_bundle_model(
    bundle_radius_um: float = 150.0,
    number_of_axons: int = 500,
    p_A: float = 0.2,
    p_C: float = 0.8,
    seed: int | None = None,
    profile_name: str = "rat_sciatic_literature",
    myelinated_category_weights: dict[str, float] | None = None,
) -> BundleModel:
    """Generate a thesis-style nerve bundle cross-section model.

    Notes:
    - The thesis explicitly defines bundle radius, axon count, and myelinated/unmyelinated
      percentages, but does not provide the lost source formulas. The implementation below
      reconstructs a thesis-consistent model using bounded physiological distributions.
    - Fibers are represented as circles, matching the simplification stated in the thesis.
    """

    if profile_name != "rat_sciatic_literature":
        raise ValueError("Only 'rat_sciatic_literature' is currently implemented.")

    profile = RAT_SCIATIC_LITERATURE_PROFILE
    if myelinated_category_weights is not None:
        categories = []
        for category in profile["myelinated_categories"]:
            weight = float(myelinated_category_weights.get(category["label"], category["weight"]))
            if weight < 0:
                raise ValueError("Myelinated category weights must be non-negative.")
            categories.append({**category, "weight": weight})
        total_weight = float(sum(category["weight"] for category in categories))
        if total_weight <= 0:
            raise ValueError("At least one myelinated category weight must be positive.")
        profile = {
            **profile,
            "myelinated_categories": [
                {**category, "weight": float(category["weight"]) / total_weight}
                for category in categories
            ],
        }
    rng = np.random.default_rng(seed)

    total_fraction = p_A + p_C
    if total_fraction <= 0:
        raise ValueError("p_A + p_C must be positive.")
    p_A = p_A / total_fraction
    p_C = p_C / total_fraction

    n_myelinated = int(round(number_of_axons * p_A))
    n_unmyelinated = max(0, number_of_axons - n_myelinated)

    d_myelinated, myelinated_labels = _sample_myelinated_diameters_from_profile(
        rng, n_myelinated, profile
    )
    unmy_profile = profile["unmyelinated"]
    d_unmyelinated = _truncated_normal(
        rng,
        n_unmyelinated,
        mean=unmy_profile["mean"],
        std=unmy_profile["std"],
        low=unmy_profile["low"],
        high=unmy_profile["high"],
    )
    unmyelinated_labels = ["unmyelinated"] * n_unmyelinated

    diameters = np.r_[d_myelinated, d_unmyelinated]
    flags = np.r_[np.ones(n_myelinated, dtype=bool), np.zeros(n_unmyelinated, dtype=bool)]
    labels = np.array(myelinated_labels + unmyelinated_labels, dtype=object)

    order = np.argsort(diameters)[::-1]
    diameters = diameters[order]
    flags = flags[order]
    labels = labels[order]

    fibers: list[Fiber] = []
    for fiber_id, (diameter_um, myelinated, group_label) in enumerate(
        zip(diameters, flags, labels),
        start=1,
    ):
        radius_um = diameter_um / 2.0
        placed = False

        for _ in range(5000):
            r = (bundle_radius_um - radius_um) * np.sqrt(rng.random())
            theta = 2.0 * np.pi * rng.random()
            x_um = float(r * np.cos(theta))
            y_um = float(r * np.sin(theta))

            overlap = False
            for other in fibers:
                dx = x_um - other.x_um
                dy = y_um - other.y_um
                min_dist = radius_um + other.radius_um + 0.25
                if dx * dx + dy * dy < min_dist * min_dist:
                    overlap = True
                    break

            if overlap:
                continue

            velocity_m_s = (
                _myelinated_velocity(diameter_um, cv_factor=profile["myelinated_cv_factor"])
                if myelinated
                else _unmyelinated_velocity(
                    diameter_um,
                    cv_factor=profile["unmyelinated_cv_factor"],
                    cv_offset=profile["unmyelinated_cv_offset"],
                )
            )
            fibers.append(
                Fiber(
                    fiber_id=fiber_id,
                    x_um=x_um,
                    y_um=y_um,
                    diameter_um=float(diameter_um),
                    radius_um=float(radius_um),
                    myelinated=bool(myelinated),
                    group_label=str(group_label),
                    fiber_type=_classify_fiber_type(float(diameter_um), bool(myelinated)),
                    velocity_m_s=velocity_m_s,
                    amplitude_weight=_amplitude_weight(
                        float(diameter_um),
                        bool(myelinated),
                        unmyelinated_scale=profile["unmyelinated_amplitude_scale"],
                    ),
                )
            )
            placed = True
            break

        if not placed:
            raise RuntimeError(
                "Could not place all fibers inside the bundle. Try reducing the fiber count "
                "or bundle density, or use a different random seed."
            )

    return BundleModel(bundle_radius_um=bundle_radius_um, fibers=fibers)


def estimate_true_ncvd(
    bundle: BundleModel,
    v_min: float = 0.5,
    v_max: float = 120.0,
    n_bins: int = 100,
    sigma_bins: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    velocities = np.asarray([fiber.velocity_m_s for fiber in bundle.fibers], dtype=float)
    weights = np.asarray([fiber.amplitude_weight for fiber in bundle.fibers], dtype=float)
    hist, edges = np.histogram(
        velocities,
        bins=n_bins,
        range=(v_min, v_max),
        weights=weights,
        density=False,
    )
    density = hist.astype(float)
    if sigma_bins > 0:
        density = gaussian_filter1d(density, sigma=sigma_bins)
    if density.sum() > 0:
        density /= density.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, density
