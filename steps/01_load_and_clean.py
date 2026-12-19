"""Step 1 CLI Walkthrough: Load and Clean Documents (Garbage In, Garbage Out).

Run:
    python steps/01_load_and_clean.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.cleaner import load_document
from rag.config import DOCS_DIR


def main() -> None:
    targets = [
        DOCS_DIR / "01_it_security_and_accounts.html",
        DOCS_DIR / "02_hardware_parts_catalog.md",
    ]

    print("=" * 72)
    print("STEP 1: LOAD AND CLEAN DOCUMENTS (GARBAGE IN, GARBAGE OUT)")
    print("=" * 72)

    for path in targets:
        doc = load_document(path, clean_enabled=True)
        stats = doc["stats"]
        print(f"\n>>> File: {doc['filename']} (Title: {doc['metadata']['title']})")
        print(
            f"    Raw: {stats['raw_chars']} chars  ->  Cleaned: {stats['cleaned_chars']} chars "
            f"({stats['reduction_pct']}% noise removed)"
        )
        print(
            f"    HTML blocks stripped: {stats['html_blocks_removed']} | "
            f"Tags stripped: {stats['html_tags_removed']} | "
            f"Header/footer lines stripped: {stats['noise_lines_removed']} | "
            f"Hyphenations repaired: {stats['hyphenations_repaired']} | "
            f"Table lines normalized: {stats['table_lines_normalized']}"
        )
        print("\n  --- BEFORE (first 380 raw chars) ---")
        for line in doc["raw_text"][:380].splitlines():
            print(f"  | {line}")
        print("\n  --- AFTER (first 380 cleaned chars) ---")
        for line in doc["cleaned_text"][:380].splitlines():
            print(f"  | {line}")


if __name__ == "__main__":
    main()
