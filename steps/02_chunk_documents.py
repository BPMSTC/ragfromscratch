"""Step 2 CLI Walkthrough: Chunking (Fixed Characters vs. Paragraph Breaks).

Shows how naive fixed-character chunking with 0 overlap can slice a crucial
policy sentence right in half, leaving neither chunk with the complete answer!

Run:
    python steps/02_chunk_documents.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import chunk_document
from rag.cleaner import load_document
from rag.config import DOCS_DIR


def main() -> None:
    path = DOCS_DIR / "03_academic_policies_fall_2026.txt"
    doc = load_document(path, clean_enabled=True)

    print("=" * 72)
    print("STEP 2: CHUNKING — FIXED CHARACTER COUNT vs. PARAGRAPH BREAKS")
    print("=" * 72)
    print(f"Document: {doc['filename']} ({len(doc['text'])} cleaned chars)\n")

    fixed_chunks = chunk_document(doc, strategy="fixed_chars", chunk_size=180, chunk_overlap=0)
    mid_cuts = sum(1 for c in fixed_chunks if c["cut_mid_word"])
    print(f"[A] FIXED-CHAR CHUNKING (size=180, overlap=0): {len(fixed_chunks)} chunks ({mid_cuts} cut mid-word!)")
    for c in fixed_chunks:
        if "override" in c["text"].lower() or "elena vance" in c["text"].lower():
            tag = " [CUT MID-WORD!]" if c["cut_mid_word"] else ""
            print(f"    {c['chunk_id']} ({c['start_char']}..{c['end_char']}){tag}:")
            print(f"      \"{c['text'].replace(chr(10), ' ')}\"")

    para_chunks = chunk_document(doc, strategy="paragraph", chunk_size=480, chunk_overlap=80)
    print(f"\n[B] PARAGRAPH CHUNKING (size=480, overlap=80): {len(para_chunks)} chunks")
    for c in para_chunks:
        if "elena vance" in c["text"].lower():
            print(f"    {c['chunk_id']} ({c['start_char']}..{c['end_char']}, overlap={c['overlap_from_prev_chars']} chars):")
            print(f"      \"{c['text'].replace(chr(10), ' ')}\"")

    print("\nNotice how Paragraph Chunking keeps the entire keycard override rule together!")


if __name__ == "__main__":
    main()
