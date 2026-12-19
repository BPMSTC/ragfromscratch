"""End-to-end tests for the framework-free 11-step RAG teaching lab."""

from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.bm25 import BM25Index
from rag.chunker import chunk_document
from rag.cleaner import load_document, set_outdated_doc_enabled
from rag.config import DOCS_DIR, RAGConfig
from rag.evaluator import run_evaluation
from rag.hybrid import reciprocal_rank_fusion
from rag.pipeline import answer_question, ingest_library
from rag.providers import embed_texts
from rag.reranker import rerank_candidates
from rag.similarity import cosine_similarity, dot_product, project_to_2d
from rag.vector_store import VectorStore
from web.server import app


@pytest.fixture
def demo_config() -> RAGConfig:
    return RAGConfig(provider="demo")


@pytest.fixture
def temp_store(tmp_path: Path, demo_config: RAGConfig) -> VectorStore:
    set_outdated_doc_enabled(False)
    store_path = tmp_path / "vector_store.json"
    ingest_library(
        demo_config,
        clean_enabled=True,
        strategy="paragraph",
        chunk_size=480,
        chunk_overlap=80,
        store_path=store_path,
    )
    store = VectorStore(store_path)
    assert store.load()
    return store


def test_step1_html_and_table_cleaning():
    doc = load_document(DOCS_DIR / "01_it_security_and_accounts.html", clean_enabled=True)
    assert doc["stats"]["html_blocks_removed"] >= 4
    assert doc["stats"]["hyphenations_repaired"] >= 1
    assert doc["stats"]["noise_lines_removed"] >= 2
    assert "authentication" in doc["cleaned_text"]
    assert "<script>" not in doc["cleaned_text"]
    assert "cookie" not in doc["cleaned_text"].lower()
    assert "CONFIDENTIAL - INTERNAL PORTAL" not in doc["cleaned_text"]


def test_step2_chunking_offsets_and_strategies():
    doc = load_document(DOCS_DIR / "03_academic_policies_fall_2026.txt", clean_enabled=True)
    fixed = chunk_document(doc, strategy="fixed_chars", chunk_size=180, chunk_overlap=0)
    para = chunk_document(doc, strategy="paragraph", chunk_size=480, chunk_overlap=80)

    assert len(fixed) > len(para)
    assert any(c["cut_mid_word"] for c in fixed)
    # Offsets must accurately slice the original document text
    for c in para:
        assert doc["text"][c["start_char"] : c["end_char"]].strip() == c["text"]
    assert any("elena vance" in c["text"].lower() and "lr-9" in c["text"].lower() for c in para)


def test_step3_pure_python_similarity_and_pca(demo_config: RAGConfig):
    texts = [
        "How do I reset my password?",
        "I forgot my login",
        "Where are LiPo batteries stored?",
    ]
    vecs, provider, _model = embed_texts(texts, demo_config)
    assert provider == "demo"
    assert abs(cosine_similarity(vecs[0], vecs[0]) - 1.0) < 1e-6
    assert abs(dot_product(vecs[0], vecs[0]) - 1.0) < 1e-5
    syn_score = cosine_similarity(vecs[0], vecs[1])
    diff_score = cosine_similarity(vecs[0], vecs[2])
    assert syn_score > 0.55
    assert syn_score > diff_score + 0.35

    coords, model = project_to_2d(vecs)
    assert len(coords) == 3
    assert len(model["pc1"]) == len(vecs[0])


def test_step4_and_step6_bm25_and_hybrid_exact_code(temp_store: VectorStore, demo_config: RAGConfig):
    assert not temp_store.check_staleness()["is_stale"]

    bm25 = BM25Index(temp_store.records)
    hits = bm25.search("What voltage and shelf bay is part ZX-4821?", top_k=3)
    assert "zx-4821" in hits[0]["text"].lower()
    assert "bay b-14" in hits[0]["text"].lower()

    q_vec = embed_texts(["What voltage and shelf bay is part ZX-4821?"], demo_config)[0][0]
    vec_hits = temp_store.search(q_vec, top_k=10)
    hyb_hits = reciprocal_rank_fusion(vec_hits, hits, top_k=5)
    assert "zx-4821" in hyb_hits[0]["text"].lower()


def test_step7_reranker_deltas(temp_store: VectorStore):
    candidates = temp_store.records[:6]
    res = rerank_candidates(
        "Where is part ZX-4821 stored?",
        [{**c, "vector_score": 0.5} for c in candidates],
        reranker_type="feature",
        top_k=4,
    )
    assert len(res["results"]) == 4
    assert len(res["comparison"]) == 6
    assert all("rank_delta" in row for row in res["comparison"])


def test_step10_idk_threshold_gate(temp_store: VectorStore, demo_config: RAGConfig):
    res_on = answer_question(
        "Does the campus cafeteria serve gluten-free pepperoni pizza on Fridays?",
        demo_config,
        store=temp_store,
        threshold_enabled=True,
        threshold=0.35,
    )
    assert res_on["threshold_check"]["abstained"] is True
    assert "couldn't find" in res_on["answer"].lower()

    res_off = answer_question(
        "Does the campus cafeteria serve gluten-free pepperoni pizza on Fridays?",
        demo_config,
        store=temp_store,
        threshold_enabled=False,
        threshold=0.35,
    )
    assert res_off["threshold_check"]["abstained"] is False
    assert any(w["type"] == "threshold_bypassed" for w in res_off["warnings"])


def test_step11_evaluator_split_grades(temp_store: VectorStore, demo_config: RAGConfig):
    report = run_evaluation(
        demo_config,
        store=temp_store,
        search_mode="hybrid",
        top_k=4,
        use_reranker=True,
        threshold_enabled=True,
        threshold=0.35,
    )
    assert report["total_questions"] == 25
    assert report["unanswerable_count"] == 3
    assert report["retrieval_score_pct"] >= 80.0
    assert report["generation_score_pct"] >= 70.0
    assert report["abstention_passes"] == 3


def test_web_api_endpoints():
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "RAG From Scratch" in r_root.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.json()["index_meta"]["num_chunks"] > 0

    r_docs = client.get("/api/documents?clean_enabled=true&strategy=paragraph&chunk_size=480&chunk_overlap=80")
    assert r_docs.status_code == 200
    assert r_docs.json()["total_documents"] >= 4

    r_sim = client.post("/api/similarity-demo", json={"text_a": "How do I reset my password?", "text_b": "I forgot my login"})
    assert r_sim.status_code == 200
    assert r_sim.json()["cosine_similarity"] > 0.5

    r_q = client.post(
        "/api/query",
        json={
            "question": "What voltage and shelf bay is part ZX-4821?",
            "search_mode": "hybrid",
            "top_k": 4,
            "use_reranker": True,
            "threshold_enabled": True,
            "threshold": 0.35,
            "include_closed_book": True,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert "zx-4821" in data["answer"].lower()
    assert data["exact_prompt"]
    assert data["closed_book_answer"]
    assert len(data["bm25_results"]) > 0
    assert len(data["vector_results"]) > 0
    assert len(data["hybrid_results"]) > 0

    r_eval = client.post("/api/evaluate", json={"search_mode": "hybrid", "top_k": 4})
    assert r_eval.status_code == 200
    assert r_eval.json()["total_questions"] == 25
