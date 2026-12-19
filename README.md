# RAG From Scratch — 11-Step Glass-Box Teaching Lab

A completely **framework-free** Retrieval-Augmented Generation (RAG) system built so students can inspect every single step, equation, prompt, and failure mode.

- **No LangChain**
- **No LlamaIndex**
- **No Chroma / FAISS / pgvector SDKs**
- Pure Python math (`cosine_similarity`, `dot_product`, `project_to_2d` PCA), pure Python **Okapi BM25**, pure Python **Reciprocal Rank Fusion (RRF)**, readable JSON vector catalog (`data/vector_store.json`), and direct HTTP REST calls to **Ollama**, **Gemini**, or **OpenAI** (plus a zero-setup **Offline Demo Mode** so everything works immediately before installing models or adding API keys).

---

## The Big Picture: Two Phases

> **Key insight:** The AI model is only the *last* step. Most of the work — and most of the failures — happen *before* the model ever sees the question.

### Phase 1: Preparing the Library (Ingestion — runs ahead of time)
1. **Load & clean documents** (`rag/cleaner.py`): Strips HTML nav menus, `<script>`/`<style>` blocks, cookie banners, print headers (`Page X of Y`), broken hyphenations (`au-\nthentication` → `authentication`), and normalizes ASCII/Markdown tables.
2. **Chunking** (`rag/chunker.py`): Splits text into index cards with exact character offsets. Compare blind **fixed character slicing** (`chunk_size=180, overlap=0`) vs. **paragraph-aware chunking** with overlap.
3. **Embeddings** (`rag/providers.py`, `rag/similarity.py`): Turns meaning into a list of floating-point coordinates so similar ideas land close together on a 2D PCA "Meaning Map."
4. **Vector Store** (`rag/vector_store.py`): Stores chunks, vectors, metadata, and SHA-256 file hashes in readable `data/vector_store.json`. Uses a plain Python `for` loop to search and detects **stale indexes** when files change on disk.

### Phase 2: Answering a Question (Query Time — runs on every question)
5. **Embed & Vector Search**: Turns the question into coordinates and finds the Top-K nearest chunks.
6. **Keyword Search + Hybrid Merge** (`rag/bm25.py`, `rag/hybrid.py`): Runs 1994 Okapi BM25 alongside vector search and merges both with Reciprocal Rank Fusion so exact part/course codes (`ZX-4821` vs. `ZX-4812`, `10-152-178`) never get blurred.
7. **Reranking** (`rag/reranker.py`): Second, pickier judge that rereads top candidates and reports before/after rank deltas (`▲ +3` / `▼ -2`).
8. **Build the Prompt** (`rag/prompt_builder.py`): Reveals the exact prompt handed to the LLM — demystifying RAG as well-organized copy-and-paste.
9. **Generate with Citations**: Clickable `[S1]`, `[S2]` tags jump straight back to the retrieved passage.
10. **"I Don't Know" Exit**: Confidence threshold blocks guesses when the best match scores too low.

### Verification
11. **25-Question Split Evaluation** (`rag/evaluator.py`, `eval/questions.json`): Grades **Retrieval** separately from **Generation** (plus abstention checks on out-of-scope questions) so you always know *which half broke*.

---

## Quickstart (Windows / macOS / Linux)

### 1. Create a virtual environment & install minimal dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Optional: Configure a live model provider
By default, `RAG_PROVIDER=auto` runs in **Offline Demo Mode** (deterministic semantic concept vectors + extractive citations) if no API key or local Ollama server is detected — so you can explore the entire lab immediately with zero setup!

To use live models, copy `.env.example` to `.env`:
- **Local via Ollama (free):** Start Ollama and pull `nomic-embed-text` + `llama3.2`.
- **Google Gemini:** Set `GEMINI_API_KEY=...` in `.env`.
- **OpenAI:** Set `OPENAI_API_KEY=...` in `.env`.

*(You can also switch providers live inside the Web UI via the **Provider** button in the top bar. Remember to re-run Phase 1 ingestion whenever you change embedding providers.)*

---

## Option A: Launch the Interactive Two-Phase Web Lab

```bash
python -m uvicorn web.server:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

### 8 Built-In "Break It On Purpose" Classroom Experiments
1. **Synonym Match**: *"I forgot my login"* → Vector search nails `"Credential Recovery Portal"` even with no shared words.
2. **Exact Part Number Trap**: `ZX-4821` (3.3V Thermal Sensor, Bay B-14) vs. `ZX-4812` (48V Servo Relay, Bay D-02) → Compare **Meaning Only** vs. **Keyword BM25** vs. **Hybrid (RRF)**.
3. **Sliced Sentence Bug**: In Phase 1, click **Try Broken Slice (180 / 0)** and re-index → watch how fixed-char slicing chops the `Form LR-9` / `Dean Elena Vance` rule right in half.
4. **Lost in the Middle**: Sets `Top-K = 12` and buries the #1 passage right into the middle of the prompt to show position bias.
5. **"I Don't Know" Exit**: Asks about Friday gluten-free cafeteria pizza → toggle the Step 10 confidence gate **ON** vs. **OFF**.
6. **Outdated Lookalike**: Activates `docs_optional/05_academic_policies_fall_2025_OUTDATED.txt` alongside Fall 2026 to demonstrate near-miss policy conflicts.
7. **Big-Picture Failure**: *"Summarize all documents and count every safety rule"* → shows why Top-K retrieval cannot read an entire corpus.
8. **Counter-Memory Trap**: Compares Open-Book RAG vs. Closed-Book on Northstar's custom rule (local HTTP dev servers must bind to **port 9443**, not 8000/8080).

---

## Option B: Run the 7 Step-by-Step CLI Walkthroughs

```bash
python steps/01_load_and_clean.py
python steps/02_chunk_documents.py
python steps/03_embeddings_and_meaning.py
python steps/04_build_vector_store.py
python steps/05_hybrid_and_rerank.py
python steps/06_open_book_answer.py
python steps/07_evaluate_rag.py
```

---

## Project Layout

```text
ragfromscratch/
├── docs/                  # Engineered Northstar Institute sample library (.html, .md, .txt)
├── docs_optional/         # Toggleable Fall 2025 outdated policy lookalike trap
├── eval/questions.json    # 25 hand-crafted benchmark questions (incl. 3 out-of-scope)
├── rag/                   # Framework-free core engine
│   ├── config.py          # Runtime settings & provider auto-detection
│   ├── cleaner.py         # Step 1: Load & clean + SHA-256 hashing
│   ├── chunker.py         # Step 2: Fixed-char vs paragraph chunking w/ offsets
│   ├── similarity.py      # Step 3: Pure-Python cosine/dot/Euclidean + 2D PCA
│   ├── providers.py       # Direct HTTP REST clients (Ollama/Gemini/OpenAI) + Demo Mode
│   ├── vector_store.py    # Step 4: JSON catalog + linear scan + stale-index detector
│   ├── bm25.py            # Step 6a: Pure-Python Okapi BM25 preserving part/course codes
│   ├── hybrid.py          # Step 6b: Reciprocal Rank Fusion (RRF)
│   ├── reranker.py        # Step 7: Precision cross-feature + LLM-as-judge reranker
│   ├── prompt_builder.py  # Step 8: Strict / Loose / Closed-Book / Lost-in-the-Middle
│   ├── pipeline.py        # Steps 1-10 orchestrator + "I Don't Know" gate + warnings
│   └── evaluator.py       # Step 11: Split Retrieval vs Generation scorecard
├── steps/                 # 7 runnable terminal walkthrough scripts
├── web/                   # FastAPI server + zero-build HTML/CSS/JS Teaching Lab UI
└── tests/                 # Automated pytest suite
```

## Running Tests

```bash
python -m pytest -v
```
