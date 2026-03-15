from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


def clean_inline_markdown(text: str) -> str:
    return text.replace("**", "").replace("`", "")


def set_document_style(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)


def flush_paragraph(doc: Document, lines: list[str]) -> None:
    if not lines:
        return
    text = clean_inline_markdown(" ".join(line.strip() for line in lines if line.strip()))
    if text:
        doc.add_paragraph(text)
    lines.clear()


def is_ordered_list_item(line: str) -> bool:
    return re.match(r"^\d+\.\s+", line) is not None


def parse_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_separator_row(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(cell and set(cell) <= {"-", ":"} for cell in cells)


def add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    rows = [parse_markdown_row(line) for line in table_lines if line.strip()]
    if not rows:
        return

    if len(rows) >= 2 and is_separator_row(rows[1]):
        header = rows[0]
        data_rows = rows[2:]
    else:
        header = rows[0]
        data_rows = rows[1:]

    column_count = len(header)
    table = doc.add_table(rows=1 + len(data_rows), cols=column_count)
    table.style = "Table Grid"

    for idx, cell_text in enumerate(header):
        paragraph = table.rows[0].cells[idx].paragraphs[0]
        run = paragraph.add_run(clean_inline_markdown(cell_text))
        run.bold = True

    for row_idx, row in enumerate(data_rows, start=1):
        for col_idx in range(column_count):
            value = row[col_idx] if col_idx < len(row) else ""
            table.rows[row_idx].cells[col_idx].text = clean_inline_markdown(value)


def add_markdown_image(doc: Document, alt_text: str, image_path: str) -> None:
    path = Path(image_path)
    if not path.exists():
        doc.add_paragraph(f"[Missing image: {image_path}]")
        return

    picture_paragraph = doc.add_paragraph()
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = picture_paragraph.add_run()
    run.add_picture(str(path), width=Inches(5.8))

    if alt_text:
        caption = doc.add_paragraph(clean_inline_markdown(alt_text))
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER


def markdown_to_docx(input_path: Path, output_path: Path) -> None:
    doc = Document()
    set_document_style(doc)

    paragraph_buffer: list[str] = []
    lines = input_path.read_text(encoding="utf-8").splitlines()
    line_index = 0

    while line_index < len(lines):
        line = lines[line_index].rstrip()
        stripped = line.strip()

        if not stripped:
            flush_paragraph(doc, paragraph_buffer)
            line_index += 1
            continue

        if stripped.startswith("# "):
            flush_paragraph(doc, paragraph_buffer)
            doc.add_heading(clean_inline_markdown(stripped[2:].strip()), level=0)
            line_index += 1
            continue

        if stripped.startswith("## "):
            flush_paragraph(doc, paragraph_buffer)
            doc.add_heading(clean_inline_markdown(stripped[3:].strip()), level=1)
            line_index += 1
            continue

        if stripped.startswith("### "):
            flush_paragraph(doc, paragraph_buffer)
            doc.add_heading(clean_inline_markdown(stripped[4:].strip()), level=2)
            line_index += 1
            continue

        image_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if image_match:
            flush_paragraph(doc, paragraph_buffer)
            add_markdown_image(doc, image_match.group(1).strip(), image_match.group(2).strip())
            line_index += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph(doc, paragraph_buffer)
            table_lines: list[str] = []
            while line_index < len(lines) and lines[line_index].strip().startswith("|"):
                table_lines.append(lines[line_index].strip())
                line_index += 1
            add_markdown_table(doc, table_lines)
            continue

        if stripped.startswith("- "):
            flush_paragraph(doc, paragraph_buffer)
            doc.add_paragraph(clean_inline_markdown(stripped[2:].strip()), style="List Bullet")
            line_index += 1
            continue

        if is_ordered_list_item(stripped):
            flush_paragraph(doc, paragraph_buffer)
            doc.add_paragraph(clean_inline_markdown(stripped), style="List Number")
            line_index += 1
            continue

        paragraph_buffer.append(stripped)
        line_index += 1

    flush_paragraph(doc, paragraph_buffer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export the article markdown draft to DOCX.")
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[1] / "article_full_draft_v10.md"),
        help="Markdown draft path.",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "outputs" / "article_package" / "article_full_draft_v10.docx"),
        help="DOCX output path.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    markdown_to_docx(Path(args.input).resolve(), Path(args.output).resolve())
    print(f"DOCX written to: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
