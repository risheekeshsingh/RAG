import json
import logging

from fastapi.testclient import TestClient
import numpy as np
import pymupdf
import pytest

from app.api import chat as chat_api
from app.api import documents as documents_api
from app.core.config import settings
from app.main import app
from app.services import chunker, embedding_service
from app.services.document_parser import _page_may_contain_table, extract_document
from app.services.rag_service import NOT_FOUND_MESSAGE, build_rag_messages
from app.services.session_store import DocumentRecord, SessionStore, session_store
from app.services.vector_store import add_document_to_session, search_session


def _build_guide_like_pdf(*, include_token_size: bool = False) -> bytes:
    """Create a multi-part PDF modeled after the Private RAG build guide (4 pages)."""
    pdf = pymupdf.open()

    p1 = pdf.new_page()
    # Add full-width callout box like a structured guide PDF (must NOT slow extraction).
    p1.draw_rect(pymupdf.Rect(45, 50, 550, 760))
    p1.insert_text((60, 75), "Private RAG System: Part-by-Part Build Prompts")
    p1.insert_text((60, 100), "Part 0: Master context")
    p1.insert_text(
        (60, 120),
        "Stack: Python 3.11, FastAPI, PyMuPDF, sentence-transformers (BAAI/bge-small-en-v1.5), "
        "FAISS in memory, Ollama, and plain HTML/CSS/JS.",
    )
    p1.insert_text(
        (60, 145),
        "Keep all user documents, chunks, embeddings, and sessions strictly in RAM only.",
    )

    p2 = pdf.new_page()
    p2.draw_rect(pymupdf.Rect(45, 70, 550, 180))
    p2.draw_rect(pymupdf.Rect(45, 210, 550, 390))
    p2.draw_rect(pymupdf.Rect(45, 420, 550, 610))
    p2.insert_text((60, 90), "Part 1: Project skeleton")
    p2.insert_text(
        (60, 110),
        "Part 1: Create the folder structure, requirements.txt with pinned versions, "
        ".env.example, and a FastAPI app with a /health endpoint.",
    )
    p2.insert_text((60, 230), "Part 2: Upload and text extraction")
    p2.insert_text(
        (60, 250),
        "Part 2: Accept raw bytes via request.stream() into memory up to 20 MB. "
        "Check real file contents, enforce limits, and extract text with citations.",
    )
    p2.insert_text((60, 440), "Part 3: Sessions, chunking and search")
    token_line = (
        "Part 3: Create an in-memory session store keyed by a 32-byte (256-bit) random token in an\n"
        if include_token_size
        else "Part 3: Create an in-memory session store keyed by a random token in an\n"
    )
    p2.insert_text(
        (60, 465),
        token_line
        + "HttpOnly, Secure, SameSite=Strict cookie (Secure can be off on localhost).\n"
        "Split text into chunks of about 400 tokens with 60 overlap, keeping file name\n"
        "and page/slide number. Embed in batches and build one FAISS index per session.\n"
        "Add delete-file, delete-my-data and a 30-minute idle cleanup task.",
    )

    p3 = pdf.new_page()
    p3.draw_rect(pymupdf.Rect(45, 70, 550, 360))
    p3.insert_text((60, 90), "Part 4: Question answering")
    p3.insert_text(
        (60, 115),
        "Part 4: Build POST /ask. Retrieve the top 5 chunks from this session only "
        "and call Ollama with streaming. Keep the last 4 turns in memory.",
    )
    p3.insert_text((60, 165), "Part 5: Suggested questions")
    p3.insert_text(
        (60, 190),
        "Part 5: Generate 5 suggested questions sampled across the whole document.",
    )

    p4 = pdf.new_page()
    p4.insert_text((60, 90), "Part 8: Handling many users")
    p4.insert_text((60, 115), "Run one Uvicorn worker because sessions live in RAM.")

    raw = pdf.tobytes()
    pdf.close()
    return raw


class TestPart3RetrievalAndVariations:
    def test_extraction_unwraps_proper_nouns_and_preserves_part3_and_pages(self):
        raw = _build_guide_like_pdf(include_token_size=False)
        extracted = extract_document(raw, "guide.pdf")
        assert len(extracted) == 4
        assert extracted[1]["location"] == "Page 2"
        page2 = extracted[1]["text"]
        assert "Part 3: Sessions, chunking and search" in page2
        assert "keyed by a random token in an HttpOnly, Secure, SameSite=Strict cookie" in page2

    def test_chunks_keep_part3_intact_with_correct_metadata(self):
        raw = _build_guide_like_pdf(include_token_size=False)
        extracted = extract_document(raw, "guide.pdf")
        chunks = chunker.chunk_document(extracted, document_id="g1", filename="guide.pdf")

        part3_chunks = [c for c in chunks if "Part 3: Sessions" in c.text]
        assert len(part3_chunks) == 1
        part3 = part3_chunks[0]
        assert part3.filename == "guide.pdf"
        assert part3.location == "Page 2"
        # Entire Part 3 sentence remains intact inside one chunk (not split mid-sentence)
        assert "random token in an HttpOnly" in part3.text
        assert "400 tokens with 60 overlap" in part3.text
        assert "Part 1: Project skeleton" not in part3.text

    def test_part3_query_variations_rank_page_2_first(self):
        raw = _build_guide_like_pdf(include_token_size=True)
        extracted = extract_document(raw, "guide.pdf")
        chunks = chunker.chunk_document(extracted, document_id="g1", filename="guide.pdf")
        embs = embedding_service.embed_texts([c.text for c in chunks])

        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()
        add_document_to_session(
            sess,
            DocumentRecord("g1", "guide.pdf", len(extracted), len(chunks)),
            chunks,
            embs,
        )

        variations = [
            "What is the size of the token used to key the in-memory session store in Part 3 of the Private RAG System?",
            "What is the size of the session token?",
            "How many bytes is the session token?",
            "What token is used in the in-memory session store?",
            "What is the token length in Part 3?",
            "How should text be chunked in Part 3?",
        ]

        for q in variations:
            q_emb = embedding_service.embed_query(q)
            hits = search_session(sess, q_emb, top_k=5, query_text=q)
            assert hits, f"No results for {q!r}"
            assert hits[0]["location"] == "Page 2", (
                f"Expected Page 2 first for {q!r}, got {hits[0]['location']} ({hits[0]['text'][:60]})"
            )
            assert "Part 3" in hits[0]["text"]
            assert "32-byte" in hits[0]["text"]

    def test_missing_info_refuses_and_present_info_cites_page_via_ask_endpoint(self, monkeypatch):
        session_store.clear_all()
        try:
            async def mock_grounded_stream(messages):
                user_msg = messages[-1]["content"]
                if "byte size" in user_msg.lower() or "orbit of mars" in user_msg.lower():
                    yield NOT_FOUND_MESSAGE
                else:
                    yield "The store uses a random token in an HttpOnly cookie [guide.pdf | Page 2]."

            monkeypatch.setattr(chat_api, "stream_chat", mock_grounded_stream)

            client = TestClient(app)
            up = client.post(
                "/documents/upload",
                params={"filename": "guide.pdf"},
                content=_build_guide_like_pdf(include_token_size=False),
            )
            assert up.status_code == 200

            # Present qualitative answer
            r_found = client.post(
                "/chat/ask",
                json={"question": "What token is used in the in-memory session store?"},
            )
            assert r_found.status_code == 200
            ev_found = [json.loads(l) for l in r_found.text.splitlines() if l.strip()]
            assert ev_found[-1]["answer"].startswith("The store uses a random token")
            assert ev_found[-1]["citations"][0]["filename"] == "guide.pdf"
            assert ev_found[-1]["citations"][0]["location"] == "Page 2"

            # Unrelated / missing question still gets honest refusal and empty citations
            r_missing = client.post(
                "/chat/ask",
                json={"question": "What is the orbit of Mars around Jupiter?"},
            )
            ev_missing = [json.loads(l) for l in r_missing.text.splitlines() if l.strip()]
            assert ev_missing[-1]["answer"] == NOT_FOUND_MESSAGE
            assert ev_missing[-1]["citations"] == []
        finally:
            session_store.clear_all()


class TestSessionIsolationAndPerformanceGuards:
    def test_session_isolation_prevents_cross_session_part3_access(self, make_pdf_bytes):
        session_store.clear_all()
        try:
            client_a = TestClient(app)
            client_b = TestClient(app)

            up_a = client_a.post(
                "/documents/upload",
                params={"filename": "secret_guide.pdf"},
                content=_build_guide_like_pdf(include_token_size=True),
            )
            up_b = client_b.post(
                "/documents/upload",
                params={"filename": "other.pdf"},
                content=make_pdf_bytes(["Cooking recipe for tomato soup."]),
            )
            assert up_a.status_code == 200
            assert up_b.status_code == 200

            res_b = client_b.post(
                "/documents/search",
                json={"query": "What is the size of the session token in Part 3?", "top_k": 5},
            ).json()
            assert all(r["filename"] == "other.pdf" for r in res_b["results"])
        finally:
            session_store.clear_all()

    def test_table_precheck_skips_callout_boxes_but_catches_real_tables(self):
        # Guide-style single-column callout boxes on Page 1/3/4 -> False
        pdf = pymupdf.open(stream=_build_guide_like_pdf(), filetype="pdf")
        assert _page_may_contain_table(pdf[0]) is False
        assert _page_may_contain_table(pdf[1]) is False
        assert _page_may_contain_table(pdf[2]) is False
        pdf.close()

        # Real multi-column cell table -> True
        tpdf = pymupdf.open()
        tp = tpdf.new_page()
        x_cols = [60, 200, 360]
        for r in range(3):
            for c in range(2):
                tp.draw_rect(pymupdf.Rect(x_cols[c], 80 + r * 24, x_cols[c + 1], 104 + r * 24))
                tp.insert_text((x_cols[c] + 5, 96 + r * 24), f"R{r}C{c}")
        assert _page_may_contain_table(tp) is True
        tpdf.close()

    def test_embedding_model_cached_and_batch_processing_works(self):
        embedding_service.warmup_embedding_model()
        assert embedding_service.is_embedding_model_loaded() is True
        texts = [f"Batch chunk number {i} for Private RAG RAM testing." for i in range(10)]
        vecs = embedding_service.embed_texts(texts, batch_size=4)
        assert vecs.shape == (10, 384)
        assert vecs.dtype == np.float32

    def test_upload_logs_safe_numeric_timings_without_sensitive_content(self, caplog):
        session_store.clear_all()
        caplog.set_level(logging.INFO, logger=documents_api.logger.name)
        try:
            client = TestClient(app)
            secret_marker = "TOP_SECRET_TIMING_MARKER_42"
            d = pymupdf.open()
            d.new_page().insert_text((60, 60), f"{secret_marker} confidential salary notes.")
            raw = d.tobytes()
            d.close()

            resp = client.post(
                "/documents/upload",
                params={"filename": "unique_confidential_name.pdf"},
                content=raw,
            )
            assert resp.status_code == 200

            timing_logs = [r.message for r in caplog.records if "Upload indexed:" in r.message]
            assert timing_logs, "Expected numeric upload timing log entry"
            log_text = " ".join(timing_logs)
            assert "extract=" in log_text
            assert "embed=" in log_text
            assert "total=" in log_text
            # Privacy: never log filename or document contents
            assert "unique_confidential_name" not in log_text
            assert secret_marker not in log_text
        finally:
            session_store.clear_all()

    def test_existing_20mb_upload_limit_preserved(self):
        client = TestClient(app)
        oversized = b"%PDF-1.4\n" + b"0" * (settings.max_upload_bytes + 1)
        resp = client.post(
            "/documents/upload",
            params={"filename": "over20mb.pdf"},
            content=oversized,
        )
        assert resp.status_code == 413
        assert f"{settings.max_upload_mb} MB" in resp.json()["detail"]


class TestRelevanceCalibrationAndDisplay:
    def test_high_moderate_and_unrelated_queries_produce_distinct_calibrated_labels(self):
        raw = _build_guide_like_pdf(include_token_size=True)
        extracted = extract_document(raw, "guide.pdf")
        chunks = chunker.chunk_document(extracted, document_id="g1", filename="guide.pdf")
        embs = embedding_service.embed_texts([c.text for c in chunks])

        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()
        add_document_to_session(
            sess,
            DocumentRecord("g1", "guide.pdf", len(extracted), len(chunks)),
            chunks,
            embs,
        )

        # 1. Highly relevant query
        high_q = "How should text be chunked in Part 3?"
        high_hits = search_session(sess, embedding_service.embed_query(high_q), top_k=5, query_text=high_q)
        assert high_hits[0]["location"] == "Page 2"
        assert high_hits[0]["relevance_label"] == "High relevance"
        assert high_hits[0]["score"] >= 0.65

        # Multiple chunks produce varying calibrated scores (not clustered around 0.63)
        assert high_hits[0]["score"] > high_hits[-1]["score"]
        assert round(high_hits[0]["score"], 2) != round(high_hits[-1]["score"], 2)

        # 2. Moderately relevant query (partial topical overlap across fewer terms)
        mod_q = "What happens after 30 minutes?"
        mod_hits = search_session(sess, embedding_service.embed_query(mod_q), top_k=5, query_text=mod_q)
        assert mod_hits[0]["location"] == "Page 2"
        assert mod_hits[0]["relevance_label"] in {"High relevance", "Moderate relevance"}
        assert mod_hits[0]["score"] < high_hits[0]["score"]

        # 3. Unrelated query stays below refusal threshold with Low relevance
        unrel_q = "What ingredients are needed for chocolate chip cookies?"
        unrel_hits = search_session(sess, embedding_service.embed_query(unrel_q), top_k=5, query_text=unrel_q)
        assert unrel_hits[0]["relevance_label"] == "Low relevance"
        assert unrel_hits[0]["score"] < settings.rag_min_relevance_score

    def test_different_documents_and_empty_results_behave_cleanly(self):
        store = SessionStore(ttl_seconds=1800)
        empty_sess = store.create_session()
        assert search_session(empty_sess, embedding_service.embed_query("anything"), top_k=5, query_text="anything") == []

        # Second document on a completely different domain (botany/biology)
        d = pymupdf.open()
        d.new_page().insert_text(
            (60, 60),
            "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts using chlorophyll.",
        )
        d.new_page().insert_text(
            (60, 60),
            "Root hairs absorb water and dissolved mineral nutrients from surrounding soil.",
        )
        bio_bytes = d.tobytes()
        d.close()

        bio_ext = extract_document(bio_bytes, "botany.pdf")
        bio_chunks = chunker.chunk_document(bio_ext, document_id="bio1", filename="botany.pdf")
        bio_embs = embedding_service.embed_texts([c.text for c in bio_chunks])
        bio_sess = store.create_session()
        add_document_to_session(
            bio_sess,
            DocumentRecord("bio1", "botany.pdf", len(bio_ext), len(bio_chunks)),
            bio_chunks,
            bio_embs,
        )

        exact_bio = search_session(
            bio_sess,
            embedding_service.embed_query("How does photosynthesis convert sunlight using chlorophyll?"),
            top_k=2,
            query_text="How does photosynthesis convert sunlight using chlorophyll?",
        )
        partial_bio = search_session(
            bio_sess,
            embedding_service.embed_query("Where do plants take in soil water?"),
            top_k=2,
            query_text="Where do plants take in soil water?",
        )
        assert exact_bio[0]["location"] == "Page 1"
        assert exact_bio[0]["relevance_label"] == "High relevance"
        assert partial_bio[0]["location"] == "Page 2"
        assert exact_bio[0]["score"] != partial_bio[0]["score"]

    def test_frontend_uses_relevance_label_without_fake_percentage_math(self):
        from pathlib import Path

        js_dir = Path(r"C:\Users\rishe\OneDrive\Desktop\private-rag\app\static\js")
        components_js = (js_dir / "components.js").read_text(encoding="utf-8")
        app_js = (js_dir / "app.js").read_text(encoding="utf-8")

        assert "Math.round(cite.score * 100)" not in components_js
        assert "Math.round(src.score * 100)" not in app_js
        assert "cite.relevance_label" in components_js
        assert "src.relevance_label" in app_js


class TestUploadErrorHandlingAndBoundaries:
    def test_frontend_distinguishes_http_errors_network_timeout_and_retry_guard(self):
        from pathlib import Path

        js_dir = Path(r"C:\Users\rishe\OneDrive\Desktop\private-rag\app\static\js")
        api_js = (js_dir / "api.js").read_text(encoding="utf-8")
        app_js = (js_dir / "app.js").read_text(encoding="utf-8")

        for code in ("400", "413", "415", "422", "500", "503"):
            assert f"status === {code}" in api_js or f"status >= {code}" in api_js
        assert "Array.isArray(payload.detail)" in api_js
        assert 'errorType: "network"' in api_js
        assert 'errorType: "timeout"' in api_js
        assert "inFlightUploads" in app_js
        assert 'is-done' in app_js

    def test_upload_2_5mb_and_near_20mb_valid_pdfs_plus_error_codes(self, monkeypatch):
        session_store.clear_all()
        try:
            client = TestClient(app)

            # 2.5 MB valid PDF (constructed with valid high-entropy embedded image stream)
            import os

            d25 = pymupdf.open()
            pix = pymupdf.Pixmap(pymupdf.csRGB, 1000, 900, os.urandom(1000 * 900 * 3), False)
            p0 = d25.new_page()
            p0.insert_text((60, 60), "Valid 2.5 MB PDF document text for upload verification.")
            p0.insert_image(pymupdf.Rect(60, 100, 260, 280), pixmap=pix)
            raw_25 = d25.tobytes()
            d25.close()
            assert len(raw_25) > 2_500_000

            r_25 = client.post(
                "/documents/upload",
                params={"filename": "sample_2_5mb.pdf"},
                content=raw_25,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert r_25.status_code == 200
            assert r_25.json()["chunk_count"] >= 1

            # Near-20 MB (~19 MB) valid PDF
            base_doc = pymupdf.open()
            base_doc.new_page().insert_text((60, 60), "Valid near 19 MB PDF document text.")
            base_pdf = base_doc.tobytes()
            base_doc.close()
            pad_needed = (19 * 1024 * 1024) - len(base_pdf)
            raw_19 = base_pdf + (b"\n% " + (b"0" * max(0, pad_needed - 3)))

            r_19 = client.post(
                "/documents/upload",
                params={"filename": "sample_19mb.pdf"},
                content=raw_19,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert r_19.status_code == 200
            assert r_19.json()["filename"] == "sample_19mb.pdf"

            # Invalid corrupted PDF -> HTTP 400
            r_bad = client.post(
                "/documents/upload",
                params={"filename": "corrupt.pdf"},
                content=b"%PDF-1.4\ncorrupted-payload-without-trailer",
            )
            assert r_bad.status_code == 400

            # Missing filename query param -> HTTP 422
            r_422 = client.post("/documents/upload", content=raw_25[:100])
            assert r_422.status_code == 422

            # Backend embedding failure -> HTTP 500 without leaking traceback
            def fail_embed(texts, batch_size=None):
                raise RuntimeError("INTERNAL_EMBEDDING_CRASH_DETAIL")

            monkeypatch.setattr(documents_api, "embed_texts", fail_embed)
            r_500 = client.post(
                "/documents/upload",
                params={"filename": "trigger500.pdf"},
                content=base_pdf,
            )
            assert r_500.status_code == 500
            assert "INTERNAL_EMBEDDING_CRASH_DETAIL" not in r_500.text
        finally:
            session_store.clear_all()
