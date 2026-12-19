"""Step 2: Chunking (Cut the Text Into Index Cards).

Two transparent strategies implemented from scratch:
  1. `fixed_chars`: Cuts blindly every `chunk_size` characters with `chunk_overlap`.
     Easy to write, BUT frequently slices key sentences right in half!
  2. `paragraph`: Splits along paragraph (and sentence) boundaries so ideas stay whole,
     while carrying trailing overlap across chunk boundaries.

Every chunk records its exact `(start_char, end_char)` offsets inside the document
text so the Web UI can draw color-coded chunk boundaries and overlap zones directly
on top of the document.
"""

from __future__ import annotations

import re
from typing import List, Dict, Any, Tuple


def _approx_tokens(text: str) -> int:
    """Rough educational token estimate (~4 characters per token in English)."""
    return max(1, round(len(text) / 4))


def _chunk_fixed_chars(text: str, chunk_size: int, chunk_overlap: int) -> List[Tuple[int, int, str]]:
    """Slice blindly every `chunk_size` characters with `chunk_overlap` overlap."""
    size = max(50, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size - 10))
    step = size - overlap

    spans: List[Tuple[int, int, str]] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(length, start + size)
        piece = text[start:end]
        if piece.strip():
            spans.append((start, end, piece))
        if end >= length:
            break
        start += step

    return spans


def _split_paragraphs_with_offsets(text: str) -> List[Tuple[int, int, str]]:
    """Find non-empty paragraphs along with their exact character offsets."""
    units: List[Tuple[int, int, str]] = []
    cursor = 0
    for match in re.finditer(r"\n\s*\n+", text):
        seg_end = match.start()
        if text[cursor:seg_end].strip():
            units.append((cursor, seg_end, text[cursor:seg_end]))
        cursor = match.end()
    if cursor < len(text) and text[cursor:].strip():
        units.append((cursor, len(text), text[cursor:]))
    return units


def _split_sentences_with_offsets(text: str, base_offset: int) -> List[Tuple[int, int, str]]:
    """Split a long paragraph into sentence spans with original character offsets."""
    sentences: List[Tuple[int, int, str]] = []
    cursor = 0
    for match in re.finditer(r"(?<=[.!?])\s+", text):
        end = match.start()
        if text[cursor:end].strip():
            sentences.append((base_offset + cursor, base_offset + end, text[cursor:end]))
        cursor = match.end()
    if cursor < len(text) and text[cursor:].strip():
        sentences.append((base_offset + cursor, base_offset + len(text), text[cursor:]))
    return sentences


def _chunk_paragraph(text: str, chunk_size: int, chunk_overlap: int) -> List[Tuple[int, int, str]]:
    """Group paragraphs (or sentences if a paragraph is oversized) up to `chunk_size`."""
    size = max(80, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size - 20))

    raw_units = _split_paragraphs_with_offsets(text)
    if not raw_units:
        return []

    # Break any paragraph longer than `size` into sentences so it stays cleanly bounded.
    units: List[Tuple[int, int, str]] = []
    for u_start, u_end, u_text in raw_units:
        if len(u_text) <= size:
            units.append((u_start, u_end, u_text))
        else:
            sents = _split_sentences_with_offsets(u_text, u_start)
            for s_start, s_end, s_text in sents:
                if len(s_text) <= size:
                    units.append((s_start, s_end, s_text))
                else:
                    # Extreme fallback for giant unbroken strings (e.g., minified HTML)
                    for sub_start, sub_end, sub_text in _chunk_fixed_chars(s_text, size, overlap):
                        units.append((s_start + sub_start, s_start + sub_end, sub_text))

    spans: List[Tuple[int, int, str]] = []
    group: List[Tuple[int, int, str]] = []

    for unit in units:
        u_start, u_end, _ = unit
        if group and (u_end - group[0][0]) > size:
            c_start = group[0][0]
            c_end = group[-1][1]
            spans.append((c_start, c_end, text[c_start:c_end]))

            # Keep trailing units whose combined span stays within `overlap`
            carry: List[Tuple[int, int, str]] = []
            if overlap > 0:
                for prev in reversed(group):
                    if (c_end - prev[0]) <= overlap:
                        carry.insert(0, prev)
                    else:
                        break
            group = carry

        group.append(unit)

    if group:
        c_start = group[0][0]
        c_end = group[-1][1]
        spans.append((c_start, c_end, text[c_start:c_end]))

    return spans


def chunk_document(
    doc: Dict[str, Any],
    strategy: str = "paragraph",
    chunk_size: int = 480,
    chunk_overlap: int = 80,
) -> List[Dict[str, Any]]:
    """Chunk a loaded document dict and attach metadata + exact character spans."""
    text = doc["text"]
    metadata_base = dict(doc["metadata"])
    strat = strategy.lower().strip()
    if strat not in {"fixed_chars", "paragraph"}:
        strat = "paragraph"

    if strat == "fixed_chars":
        raw_spans = _chunk_fixed_chars(text, chunk_size, chunk_overlap)
    else:
        raw_spans = _chunk_paragraph(text, chunk_size, chunk_overlap)

    stem = doc["filename"].rsplit(".", 1)[0]
    chunks: List[Dict[str, Any]] = []
    for idx, (start_char, end_char, chunk_text) in enumerate(raw_spans):
        prev_overlap_end = start_char
        if idx > 0 and raw_spans[idx - 1][1] > start_char:
            prev_overlap_end = min(end_char, raw_spans[idx - 1][1])

        next_overlap_chars = 0
        if idx + 1 < len(raw_spans) and raw_spans[idx + 1][0] < end_char:
            next_overlap_chars = max(0, end_char - raw_spans[idx + 1][0])

        cut_mid_word = bool(
            strat == "fixed_chars"
            and end_char < len(text)
            and end_char > 0
            and text[end_char - 1].isalnum()
            and text[end_char].isalnum()
        )

        # Diagnose boundary health at the END of this chunk
        if end_char >= len(text):
            cut_mid_sentence = False
            boundary_status = "end_of_doc"
        elif cut_mid_word:
            cut_mid_sentence = True
            boundary_status = "mid_word"
        else:
            trailing = text[max(0, end_char - 3) : end_char].rstrip()
            upcoming = text[end_char : min(len(text), end_char + 6)]
            is_para_break = "\n\n" in (text[max(0, end_char - 2) : end_char] + upcoming[:4])
            is_sent_end = bool(trailing) and trailing[-1] in ".!?:)"
            if strat == "paragraph" and is_para_break:
                cut_mid_sentence = False
                boundary_status = "paragraph"
            elif is_sent_end:
                cut_mid_sentence = False
                boundary_status = "sentence"
            else:
                cut_mid_sentence = True
                boundary_status = "mid_sentence"

        chunks.append(
            {
                "chunk_id": f"{stem}::chunk_{idx:03d}",
                "doc_index": idx,
                "source": doc["filename"],
                "text": chunk_text.strip(),
                "raw_slice": chunk_text,
                "start_char": start_char,
                "end_char": end_char,
                "overlap_from_prev_chars": max(0, prev_overlap_end - start_char),
                "overlap_to_next_chars": next_overlap_chars,
                "cut_mid_word": cut_mid_word,
                "cut_mid_sentence": cut_mid_sentence,
                "boundary_status": boundary_status,
                "metadata": {
                    **metadata_base,
                    "chunk_index": idx,
                    "strategy": strat,
                    "chunk_size_setting": int(chunk_size),
                    "chunk_overlap_setting": int(chunk_overlap),
                    "char_count": len(chunk_text.strip()),
                    "approx_tokens": _approx_tokens(chunk_text.strip()),
                },
            }
        )
    return chunks
