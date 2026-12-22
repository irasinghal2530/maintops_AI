import json
import re
from pathlib import Path

import pypdfium2
from docling.document_converter import DocumentConverter
from docling_core.types.doc import DocItemLabel

from maintops_ai.config import RAW_DIR, PROCESSED_DIR

SUPPORTED_EXTENSIONS = {".pdf"}

# Runs of dot leaders in a table of contents, e.g. "Validity . . . . . 5"
DOT_LEADER = re.compile(r"\s*(?:\.\s*){3,}")


def discover_manuals(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Return every supported manual under raw_dir, including subfolders."""
    return sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def parse_pdf(pdf_path: Path, converter: DocumentConverter | None = None):
    converter = converter or DocumentConverter()
    document = converter.convert(pdf_path).document
    fix_table_of_contents(document, pdf_path)
    fix_column_order(document)
    return document


HEADING_LABELS = (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE)


def _position(item, document):
    """Return (page, bbox) of an item in bottom-left coordinates, or None."""
    if getattr(item, "prov", None):
        prov = item.prov[0]
        page_height = document.pages[prov.page_no].size.height
        return prov.page_no, prov.bbox.to_bottom_left_origin(page_height)
    # Groups (e.g. lists) have no position of their own: use their first child
    for child in getattr(item, "children", []):
        position = _position(child.resolve(document), document)
        if position:
            return position
    return None


def _is_page_divider(heading, page, document, items, positions) -> bool:
    """
    A heading divides the page if nothing sits beside it and it is not
    inside a column: it starts left of the body text or crosses the middle.
    """
    others = [
        (item, pos[1]) for item, pos in zip(items, positions)
        if pos and pos[0] == page and pos[1] is not heading
    ]

    has_neighbour = any(b.b < heading.t and b.t > heading.b for _, b in others)
    if has_neighbour:
        return False

    # Body text = non-heading blocks wide enough to be paragraphs (skips labels, icons, rules)
    min_width = document.pages[page].size.width / 4
    body = [b for item, b in others if item.label not in HEADING_LABELS and b.r - b.l > min_width]
    if not body:
        return True
    body_left = min(b.l for b in body)
    body_middle = (body_left + max(b.r for b in body)) / 2
    return heading.l < body_left - 5 or heading.l < body_middle < heading.r


def fix_column_order(document) -> None:
    """
    Docling reads a two-column page column by column, so text from the right
    column of one section can end up after the next section. Here a section
    heading across the page counts as a divider, and every item is kept
    between the dividers it sits between.
    """
    children = document.body.children
    items = [ref.resolve(document) for ref in children]
    positions = [_position(item, document) for item in items]

    dividers = {}  # page -> list of divider tops
    for item, pos in zip(items, positions):
        if pos and item.label in HEADING_LABELS and _is_page_divider(pos[1], pos[0], document, items, positions):
            dividers.setdefault(pos[0], []).append(pos[1].t)

    # Sort key: (page, how many dividers are at or above the item)
    keys = []
    last_key = (0, 0)
    for pos in positions:
        if pos:
            page, bbox = pos
            band = sum(1 for divider_top in dividers.get(page, []) if divider_top >= bbox.t - 1)
            last_key = (page, band)
        keys.append(last_key)  # items without a position stay with the item before them

    # Stable sort keeps Docling's own order inside each band
    order = sorted(range(len(children)), key=lambda i: keys[i])
    document.body.children = [children[i] for i in order]


def fix_table_of_contents(document, pdf_path: Path) -> None:
    """
    Docling parses a table of contents as a table, which repeats and merges
    entries. Replace each one with the PDF's own text lines from the same area.
    """
    toc_tables = [t for t in document.tables if t.label == DocItemLabel.DOCUMENT_INDEX and t.prov]
    if not toc_tables:
        return

    pdf = pypdfium2.PdfDocument(pdf_path)
    try:
        for table in toc_tables:
            prov = table.prov[0]
            page_height = document.pages[prov.page_no].size.height
            bbox = prov.bbox.to_bottom_left_origin(page_height)
            text = pdf[prov.page_no - 1].get_textpage().get_text_bounded(
                left=bbox.l, bottom=bbox.b, right=bbox.r, top=bbox.t
            )

            lines = [DOT_LEADER.sub(" ... ", line).strip() for line in text.splitlines()]
            previous = table
            for line in filter(None, lines):
                previous = document.insert_text(
                    sibling=previous, label=DocItemLabel.TEXT, text=line
                )
            document.delete_items(node_items=[table])
    finally:
        pdf.close()


def save_document(document, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    # Save Markdown for human inspection
    output_stem.with_suffix(".md").write_text(
        document.export_to_markdown(),
        encoding="utf-8",
    )

    # Save structured JSON for downstream processing
    output_stem.with_suffix(".json").write_text(
        json.dumps(document.export_to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def ingest_manuals(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    manuals = discover_manuals(raw_dir)

    if not manuals:
        print(f"No manuals found in {raw_dir}")
        return

    # Reuse one converter: loading the models is the slow part
    converter = DocumentConverter()
    failed = []

    for index, pdf_path in enumerate(manuals, start=1):
        # Mirror the raw folder layout so same-named files in subfolders don't collide
        relative = pdf_path.relative_to(raw_dir)
        output_stem = processed_dir / relative.with_suffix("")

        print(f"[{index}/{len(manuals)}] Parsing {relative}")

        try:
            document = parse_pdf(pdf_path, converter)
            save_document(document, output_stem)
        except Exception as exc:
            print(f"  Failed: {exc}")
            failed.append(relative)

    print(f"Parsing completed: {len(manuals) - len(failed)} succeeded, {len(failed)} failed.")
    for relative in failed:
        print(f"  - {relative}")


if __name__ == "__main__":
    ingest_manuals()
