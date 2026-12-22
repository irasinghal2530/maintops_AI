import json
from pathlib import Path

from maintops_ai.config import RAW_DIR, PROCESSED_DIR
from maintops_ai.ingestion.parser import discover_manuals

MIN_MARKDOWN_CHARS = 100


def validate_manual(pdf_path: Path) -> list[str]:
    """Return a list of problems with a manual's parsed output (empty if fine)."""
    output_stem = PROCESSED_DIR / pdf_path.relative_to(RAW_DIR).with_suffix("")
    md_path = output_stem.with_suffix(".md")
    json_path = output_stem.with_suffix(".json")
    problems = []

    if not md_path.exists():
        problems.append("missing .md")
    elif len(md_path.read_text(encoding="utf-8").strip()) < MIN_MARKDOWN_CHARS:
        problems.append(f".md has under {MIN_MARKDOWN_CHARS} characters")

    if not json_path.exists():
        problems.append("missing .json")
    else:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if not data.get("texts"):
                problems.append(".json has no text items")
        except json.JSONDecodeError:
            problems.append(".json is not valid JSON")

    return problems


def validate_all() -> bool:
    manuals = discover_manuals()
    failed = 0

    for pdf_path in manuals:
        problems = validate_manual(pdf_path)
        name = pdf_path.relative_to(RAW_DIR)
        if problems:
            failed += 1
            print(f"FAIL {name}: {', '.join(problems)}")
        else:
            print(f"OK   {name}")

    print(f"\n{len(manuals) - failed}/{len(manuals)} manuals valid.")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if validate_all() else 1)
