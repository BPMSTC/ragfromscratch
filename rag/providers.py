"""Direct HTTP model providers + deterministic offline Semantic Demo Mode.

No heavy SDKs — just plain HTTPS/HTTP JSON calls with `httpx` so students can
literally read the request body sent to Ollama, Gemini, or OpenAI.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List, Dict, Any, Tuple

import httpx

from rag.config import RAGConfig, resolve_active_provider
from rag.similarity import normalize

# Curated semantic concept clusters used ONLY by the offline SemanticDemoProvider
# so that synonyms ("reset password" <-> "forgot login") score high before students
# even start Ollama or add an API key.
_CONCEPT_CLUSTERS: List[Tuple[str, float, List[str]]] = [
    ("auth_recovery", 2.2, [
        "password", "passphrase", "login", "log", "signin", "sign", "credential",
        "credentials", "account", "access", "reset", "forgot", "forget", "recover",
        "recovery", "unlock", "locked", "mfa", "token", "fob", "authenticator",
        "authentication", "verify", "verification", "cooldown", "self-service",
    ]),
    ("wifi_network", 2.0, [
        "wifi", "wi-fi", "wireless", "network", "northstar-secure", "wpa3",
        "guest", "vlan", "ssh", "mqtt", "mac", "net-40", "internet", "connect", "laptop",
    ]),
    ("backup_cloud", 2.0, [
        "backup", "backups", "storage", "cloud", "snapshot", "snapshots",
        "archive", "virtual", "machine", "gb", "vol-arc-3", "retention", "security",
        "phishing", "breach", "incident", "4911",
    ]),
    ("parts_defective", 1.9, [
        "part", "parts", "component", "components", "broken", "defective", "damaged",
        "fault", "faulty", "malfunction", "replacement", "replace", "sensor", "relay",
        "encoder", "probe", "voltage", "amperage", "temp", "temperature", "shelf", "bay",
        "cryogenic", "thermal", "servo", "optical", "differential", "pressure",
        "stockroom", "checkout", "ticket", "zx", "qx",
    ]),
    ("courses_kits", 1.9, [
        "course", "courses", "class", "classes", "code", "enrollment", "enrollments",
        "instructor", "professor", "prof", "kit", "kits", "room", "ai", "mobile",
        "robotics", "cloud", "microservices", "capstone", "hardware", "10-152",
    ]),
    ("late_policy", 2.1, [
        "late", "deadline", "grace", "period", "extension", "overdue", "submission",
        "submissions", "submit", "flex", "token", "tokens", "penalty", "deduction",
        "percent", "hours", "policy", "policies", "fall", "grading", "grade",
        "passing", "minimum", "academic", "2025", "2026",
    ]),
    ("lab_override", 2.1, [
        "emergency", "override", "overrides", "keycard", "badge", "overnight",
        "after-hours", "dean", "elena", "vance", "building", "410", "lr-9", "form",
        "approved", "approve", "approval", "restricted", "advisor",
    ]),
    ("green_compute", 2.1, [
        "port", "ports", "server", "servers", "http", "dev", "development",
        "9443", "8000", "8080", "gpu", "runtime", "minutes", "37", "120",
        "green", "compute", "charter", "telemetry", "tls", "proxy", "bind",
    ]),
    ("ai_citations", 2.0, [
        "citation", "citations", "cite", "disclose", "disclosure", "fabricated",
        "integrity", "exam", "exams", "open-book", "assistant", "assistants",
        "retrieved", "documents",
    ]),
    ("safety_estop", 2.2, [
        "emergency", "shutoff", "stop", "mushroom", "switch", "e-stop-7", "estop",
        "brakes", "actuator", "latch", "supervisor", "reset", "yellow", "tag",
        "robotics", "workcell", "safety",
    ]),
    ("safety_laser", 2.2, [
        "laser", "lasers", "optical", "goggles", "glasses", "eyewear", "infrared",
        "1064nm", "od", "opt-2", "class", "amber", "beacon", "curtained", "radiation",
    ]),
    ("safety_lipo", 2.2, [
        "lipo", "battery", "batteries", "lithium", "polymer", "cell", "3.80v",
        "charge", "discharge", "storage", "fireproof", "cabinet", "cab-l4",
        "swollen", "dented", "saltwater", "quarantine", "bucket", "thermal", "runaway",
    ]),
    ("safety_buddy_ppe", 2.1, [
        "buddy", "alone", "after", "weekends", "cnc", "soldering", "reflow", "ppe",
        "shoes", "glasses", "gloves", "nitrile", "hair", "jewelry", "extinguisher",
        "eyewash", "pillar", "drill", "lathe", "calibration", "lockout", "tagout",
    ]),
    ("cost_money", 1.8, [
        "cost", "price", "fee", "fees", "tuition", "charge", "fine", "money",
        "dollar", "dollars", "pay", "late", "hold", "25",
    ]),
]

DEMO_DIM = 128


def _demo_embed_single(text: str) -> List[float]:
    """Build a deterministic 128-dim semantic concept + n-gram vector in pure Python.

    Key teaching property:
      1. Synonyms sharing a concept cluster (e.g. "reset password" & "forgot login")
         produce high cosine similarity (~0.75-0.90) with zero word overlap.
      2. Visually similar part numbers ("ZX-4821" & "ZX-4812") share prefix +
         concept features so vector search alone blurs them — proving why BM25
         hybrid search matters!
    """
    vec = [0.0] * DEMO_DIM
    lower = text.lower()
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", lower)
    subwords = re.findall(r"[a-z0-9]+", lower)

    # Dimensions 0..31: semantic concept clusters (2 dims per cluster for smooth projection)
    matched_concepts = 0
    for idx, (_name, weight, terms) in enumerate(_CONCEPT_CLUSTERS):
        term_set = set(terms)
        hits = sum(1 for w in words if w in term_set) + sum(
            1 for sw in subwords if sw in term_set and sw not in words
        )
        # Also detect phrase-like tokens
        if _name == "auth_recovery" and ("sign in" in lower or "log in" in lower or "can't log" in lower):
            hits += 2
        if _name == "parts_defective" and any(p in lower for p in ("zx-", "qx-")):
            hits += 2
        if _name == "courses_kits" and "10-152-" in lower:
            hits += 2

        if hits > 0:
            matched_concepts += 1
            scaled = weight * (1.0 + math.log1p(hits))
            base = (idx * 2) % 32
            vec[base] += scaled
            vec[base + 1] += scaled * 0.7

    # Dimensions 32..95: hashed word features (gives lexical signal without drowning concepts)
    for w in subwords:
        if len(w) <= 2:
            continue
        h = int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16)
        bucket = 32 + (h % 64)
        sign = 1.0 if ((h >> 8) & 1) else -1.0
        vec[bucket] += 0.35 * sign

    # Dimensions 96..127: hashed character 3-gram features (captures morphology & fuzzy codes)
    # Deliberately causes "ZX-4821" and "ZX-4812" to sit close in vector space!
    compact = re.sub(r"[^a-z0-9]", "", lower)
    for i in range(max(0, len(compact) - 2)):
        tri = compact[i : i + 3]
        h = int(hashlib.sha1(tri.encode("utf-8")).hexdigest()[:8], 16)
        bucket = 96 + (h % 32)
        sign = 1.0 if ((h >> 7) & 1) else -1.0
        vec[bucket] += 0.14 * sign

    # If a query matched NO domain concepts at all (e.g. pizza menu, weather in Mars),
    # keep energy in higher hash buckets so cosine similarity to library docs stays low.
    if matched_concepts == 0:
        for i in range(32):
            vec[i] = 0.0

    return normalize(vec)


def _demo_generate_answer(
    prompt: str,
    passages: List[Dict[str, Any]],
    question: str,
    prompt_mode: str = "strict",
    bury_in_middle: bool = False,
) -> str:
    """Offline extractive citation-aware generator (clearly labeled as Demo Mode).

    When Ollama, Gemini, or OpenAI is connected, real LLM generation replaces this!
    """
    if not passages or prompt_mode == "closed_book":
        if "9443" in question.lower() or "port" in question.lower():
            return (
                "[Offline Demo Mode — Closed Book, No Documents]\n"
                "Standard local HTTP development servers typically bind to port 8000, 8080, or 3000. "
                "(Notice: without RAG, the model answers from generic training habits and misses Northstar's custom port 9443 rule!)"
            )
        if "zx-4821" in question.lower() or "zx-4812" in question.lower():
            return (
                "[Offline Demo Mode — Closed Book, No Documents]\n"
                "I do not know the voltage, temperature rating, or shelf location for part ZX-4821 or ZX-4812 "
                "because those private inventory codes are not in general training knowledge."
            )
        return (
            "[Offline Demo Mode — Closed Book, No Documents]\n"
            "Without retrieved documents, I can only guess from general knowledge and cannot verify "
            "Northstar Institute's specific policies, codes, room numbers, or current dates."
        )

    q_lower = question.lower()

    # Big-picture / aggregation detection (teaches students why RAG fails at "summarize all")
    if any(kw in q_lower for kw in ("all documents", "entire institute", "how many total", "count every", "every safety rule")):
        labels = ", ".join(f"[S{i+1}]" for i in range(min(3, len(passages))))
        return (
            "[Offline Demo Mode — Extractive Answer]\n"
            f"Based only on the {len(passages)} retrieved passages ({labels}), I cannot reliably count or "
            "summarize the entire library. RAG only sees a small top-k slice of chunks at a time — it never "
            "reads every document in your collection."
        )

    # Simulate "Lost in the Middle" degradation when the teacher deliberately buries the best chunk
    effective_passages = list(passages)
    lost_middle_note = ""
    if bury_in_middle and len(effective_passages) >= 5:
        mid_start = len(effective_passages) // 3
        mid_end = max(mid_start + 1, (2 * len(effective_passages)) // 3)
        # Keep first & last passages strongly weighted; downweight middle slice just like LLM U-shaped attention
        edge_passages = effective_passages[:mid_start] + effective_passages[mid_end:]
        effective_passages = edge_passages
        lost_middle_note = (
            "\n\n*(Note: Lost-in-the-Middle simulation active — attention prioritized the first and last "
            "chunks in the prompt and overlooked the middle slice where the answer was buried!)*"
        )

    # Score individual sentences across the visible passages against the question
    q_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", q_lower)) - {
        "the", "and", "for", "with", "that", "this", "what", "when", "where", "who",
        "how", "does", "are", "was", "were", "can", "should", "from", "into", "about",
        "your", "our", "you", "is", "in", "on", "at", "to", "of", "a", "an",
    }

    # Expand common synonym words for demo extractive selection
    synonym_hints = {
        "login": {"credential", "account", "passphrase", "recover", "access", "sign-in"},
        "forgot": {"lost", "cannot", "recover", "recovery"},
        "password": {"passphrase", "credential", "recover", "token"},
        "broken": {"defective", "damaged", "faulty"},
        "deadline": {"late", "grace", "submission", "flex"},
        "goggles": {"glasses", "eyewear", "od", "1064nm"},
    }
    expanded = set(q_tokens)
    for t in q_tokens:
        expanded.update(synonym_hints.get(t, set()))

    scored_sents: List[Tuple[float, int, str]] = []
    for idx, p in enumerate(effective_passages, start=1):
        # Map back to original [S#] citation index
        orig_idx = passages.index(p) + 1
        text = p["text"]
        sents = re.split(r"(?<=[.!?])\s+|\n+", text)
        for sent in sents:
            s_clean = sent.strip()
            if len(s_clean) < 18:
                continue
            s_lower = s_clean.lower()
            s_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", s_lower))
            overlap = len(s_tokens & expanded)
            exact_codes = sum(2.5 for t in q_tokens if any(ch.isdigit() for ch in t) and t in s_lower)
            score = overlap + exact_codes + (0.4 / orig_idx)
            if score > 0.6:
                scored_sents.append((score, orig_idx, s_clean))

    scored_sents.sort(key=lambda x: x[0], reverse=True)

    if not scored_sents:
        if prompt_mode == "loose":
            return (
                "[Offline Demo Mode — Loose Prompt Warning]\n"
                "The retrieved passages did not clearly answer this, so under a loose prompt the model "
                "might invent a plausible-sounding answer from training memory (for example guessing "
                "standard campus hours or generic port 8000)."
            )
        return (
            "[Offline Demo Mode — Extractive Answer]\n"
            "I could not find a clear answer to that question inside the retrieved passages."
        )

    # Pick top 2-3 non-duplicate sentences and attach [S#] citations
    selected_lines: List[str] = []
    seen = set()
    for _score, s_idx, sent in scored_sents:
        norm = sent.lower()[:60]
        if norm in seen:
            continue
        seen.add(norm)
        selected_lines.append(f"{sent} [S{s_idx}]")
        if len(selected_lines) >= 3:
            break

    loose_note = ""
    if prompt_mode == "loose":
        loose_note = (
            "\n\n*(Loose Prompt Active: Without strict grounding instructions, a live LLM may mix "
            "outside training memory into this answer — e.g., defaulting to port 8000/8080 instead of "
            "strictly trusting the retrieved charter.)*"
        )

    header = "[Offline Demo Mode — Extractive Answer with Citations]\n"
    return header + " ".join(selected_lines) + lost_middle_note + loose_note


def embed_texts(texts: List[str], config: RAGConfig) -> Tuple[List[List[float]], str, str]:
    """Embed a batch of texts using the active provider.

    Returns `(vectors, provider_used, model_used)`.
    """
    provider = resolve_active_provider(config)

    if provider == "ollama":
        url = f"{config.ollama_base_url}/api/embed"
        try:
            resp = httpx.post(
                url,
                json={"model": config.ollama_embed_model, "input": texts},
                timeout=60.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data["embeddings"], "ollama", config.ollama_embed_model
        except Exception:
            pass

        # Fallback for older Ollama servers (/api/embeddings handles one string at a time)
        vectors: List[List[float]] = []
        for t in texts:
            resp = httpx.post(
                f"{config.ollama_base_url}/api/embeddings",
                json={"model": config.ollama_embed_model, "prompt": t},
                timeout=60.0,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        return vectors, "ollama", config.ollama_embed_model

    if provider == "gemini":
        if not config.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        vectors = []
        model = config.gemini_embed_model
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
        headers = {"x-goog-api-key": config.gemini_api_key, "Content-Type": "application/json"}
        for t in texts:
            payload = {"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
            resp = httpx.post(endpoint, headers=headers, json=payload, timeout=45.0)
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"]["values"])
        return vectors, "gemini", model

    if provider == "openai":
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        endpoint = "https://api.openai.com/v1/embeddings"
        headers = {"Authorization": f"Bearer {config.openai_api_key}", "Content-Type": "application/json"}
        resp = httpx.post(
            endpoint,
            headers=headers,
            json={"model": config.openai_embed_model, "input": texts},
            timeout=45.0,
        )
        resp.raise_for_status()
        items = sorted(resp.json()["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items], "openai", config.openai_embed_model

    # Default: zero-setup deterministic offline demo mode
    return [_demo_embed_single(t) for t in texts], "demo", "concept-hash-128d"


def generate_text(
    system_prompt: str,
    user_prompt: str,
    config: RAGConfig,
    *,
    passages: List[Dict[str, Any]] | None = None,
    question: str = "",
    prompt_mode: str = "strict",
    bury_in_middle: bool = False,
) -> Tuple[str, str, str]:
    """Generate an answer from the active provider using direct REST calls.

    Returns `(answer_text, provider_used, model_used)`.
    """
    provider = resolve_active_provider(config)

    if provider == "ollama":
        resp = httpx.post(
            f"{config.ollama_base_url}/api/chat",
            json={
                "model": config.ollama_chat_model,
                "stream": False,
                "options": {"temperature": 0.1},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=90.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip(), "ollama", config.ollama_chat_model

    if provider == "gemini":
        if not config.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        model = config.gemini_chat_model
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": config.gemini_api_key, "Content-Type": "application/json"}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        resp = httpx.post(endpoint, headers=headers, json=payload, timeout=60.0)
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        text = candidates[0]["content"]["parts"][0]["text"] if candidates else ""
        return text.strip(), "gemini", model

    if provider == "openai":
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        endpoint = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {config.openai_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": config.openai_chat_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = httpx.post(endpoint, headers=headers, json=payload, timeout=60.0)
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return text.strip(), "openai", config.openai_chat_model

    # Offline Demo Mode fallback
    answer = _demo_generate_answer(
        f"{system_prompt}\n\n{user_prompt}",
        passages or [],
        question,
        prompt_mode=prompt_mode,
        bury_in_middle=bury_in_middle,
    )
    return answer, "demo", "extractive-citation-sim"
