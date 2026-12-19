"""Step 8: Build the Exact Open-Book Prompt.

This is often the biggest "aha" moment for students: RAG is mostly well-organized
copy-and-paste into a prompt!

Supports:
  - `strict`: Answer ONLY from the numbered passages and cite [S1], [S2], etc.
  - `loose`: Weak instructions so students can observe hallucination bleed-through.
  - `closed_book`: No retrieved passages at all (baseline comparison).
  - `bury_in_middle`: Deliberately moves the #1 chunk into the middle of the context
    to demonstrate the "Lost in the Middle" position-bias failure mode.
"""

from __future__ import annotations

from typing import List, Dict, Any, Tuple


def reorder_for_lost_in_middle(passages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int | None]:
    """Move the highest-ranked passage (index 0) right into the middle position."""
    if len(passages) < 3:
        return list(passages), None
    reordered = list(passages)
    best = reordered.pop(0)
    mid_idx = len(reordered) // 2
    reordered.insert(mid_idx, best)
    return reordered, mid_idx + 1  # 1-based position


def build_prompt(
    question: str,
    passages: List[Dict[str, Any]],
    *,
    prompt_mode: str = "strict",
    bury_in_middle: bool = False,
) -> Dict[str, Any]:
    """Assemble the exact system prompt, user prompt, and combined raw view."""
    ordered = list(passages)
    buried_position = None
    if bury_in_middle and prompt_mode != "closed_book" and len(ordered) >= 3:
        ordered, buried_position = reorder_for_lost_in_middle(ordered)

    if prompt_mode == "closed_book" or not ordered:
        system_prompt = (
            "You are a helpful AI assistant. Answer the user's question concisely "
            "using your general knowledge."
        )
        user_prompt = f"Question: {question}\n\nAnswer:"
        full_prompt = f"=== SYSTEM PROMPT ===\n{system_prompt}\n\n=== USER PROMPT ===\n{user_prompt}"
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "full_prompt": full_prompt,
            "ordered_passages": [],
            "buried_position": None,
            "approx_tokens": max(1, round(len(full_prompt) / 4)),
            "char_count": len(full_prompt),
        }

    if prompt_mode == "loose":
        system_prompt = (
            "You are a helpful assistant. Feel free to answer using the passages below "
            "and your own general background knowledge. Citations are optional."
        )
    else:
        system_prompt = (
            "You are a careful open-book research assistant.\n"
            "Rules:\n"
            "1. Answer ONLY using the numbered source passages below.\n"
            "2. Do NOT use outside training knowledge to fill in missing facts.\n"
            "3. Cite every factual claim with its exact tag, such as [S1] or [S2].\n"
            "4. If the passages do not contain enough information to answer, say: "
            "\"I couldn't find the answer in the provided documents.\""
        )

    formatted_blocks: List[str] = []
    for idx, p in enumerate(ordered, start=1):
        meta = p.get("metadata", {})
        date_str = meta.get("effective_date", "unknown")
        outdated_tag = " | OUTDATED" if meta.get("is_outdated") else ""
        header = f"[S{idx}] Source: {p['source']} | Chunk: {p['chunk_id']} | Date: {date_str}{outdated_tag}"
        formatted_blocks.append(f"{header}\n{p['text']}")

    context_block = "\n\n---\n\n".join(formatted_blocks)
    user_prompt = (
        f"SOURCE PASSAGES:\n\n{context_block}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "ANSWER:"
    )
    full_prompt = f"=== SYSTEM PROMPT ===\n{system_prompt}\n\n=== USER PROMPT ===\n{user_prompt}"

    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "full_prompt": full_prompt,
        "ordered_passages": ordered,
        "buried_position": buried_position,
        "approx_tokens": max(1, round(len(full_prompt) / 4)),
        "char_count": len(full_prompt),
    }
