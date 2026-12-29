import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.api import documents as documents_api
from app.core.config import settings
from app.main import app
from app.services import chunker, embedding_service
from app.services.document_parser import OLE2_MAGIC
from app.services.session_store import ChunkRecord, DocumentRecord, SessionStore, session_store
from app.services.vector_store import (
    add_document_to_session,
    remove_document_from_session,
    search_session,
)


class _WordTokenizer:
    """Deterministic whitespace tokenizer for exact chunk-size/overlap tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(
        self,
        token_ids: list[str],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        return " ".join(token_ids)


def _deterministic_embed(texts: list[str]) -> np.ndarray:
    """Topic-aware normalized 4D vectors so semantic FAISS ranking is deterministic."""
    vecs = np.zeros((len(texts), 4), dtype=np.float32)
    for idx, text in enumerate(texts):
        lower = text.lower()
        if any(word in lower for word in ("python", "fastapi", "backend", "api")):
            vecs[idx, 0] += 1.0
        if any(word in lower for word in ("solar", "planet", "mars", "orbit")):
            vecs[idx, 1] += 1.0
        if any(word in lower for word in ("recipe", "pasta", "garlic", "bake")):
            vecs[idx, 2] += 1.0
        if not np.any(vecs[idx]):
            vecs[idx, 3] = 1.0
        norm = np.linalg.norm(vecs[idx])
        if norm > 0:
            vecs[idx] /= norm
    return vecs


@pytest.fixture
def isolated_env(monkeypatch):
    session_store.clear_all()
    tok = _WordTokenizer()
    monkeypatch.setattr(chunker, "get_tokenizer", lambda: tok)
    monkeypatch.setattr(
        documents_api,
        "embed_texts",
        lambda texts, batch_size=None: _deterministic_embed(texts),
    )
    monkeypatch.setattr(
        documents_api,
        "embed_query",
        lambda query: _deterministic_embed([query]),
    )
    yield
    session_store.clear_all()


class TestSessionStoreAndExpiration:
    def test_creates_unique_cryptographic_tokens_without_repr_leak(self):
        store = SessionStore(ttl_seconds=1800)
        s1 = store.create_session()
        s2 = store.create_session()
        assert s1.token != s2.token
        assert len(s1.token) >= 40
        assert s1.token not in repr(s1)

    def test_updates_last_activity_on_valid_access(self, monkeypatch):
        fake_now = [1000.0]
        monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])

        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()
        assert sess.last_activity == 1000.0

        fake_now[0] = 2000.0
        fetched = store.get_session(sess.token, touch=True)
        assert fetched is sess
        assert fetched.last_activity == 2000.0

        # Still alive at 2000 + 1799 (would have expired without touch)
        fake_now[0] = 3799.0
        assert store.get_session(sess.token, touch=False) is sess

    def test_expires_sessions_after_30_minutes_and_frees_memory(self, monkeypatch):
        fake_now = [1000.0]
        monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])

        store = SessionStore(ttl_seconds=30 * 60)
        sess = store.create_session()

        doc = DocumentRecord(
            document_id="doc1",
            filename="notes.pdf",
            pages_or_slides=1,
            chunk_count=1,
        )
        chunk = ChunkRecord(
            chunk_id="c1",
            document_id="doc1",
            filename="notes.pdf",
            location="Page 1",
            chunk_index=0,
            token_count=3,
            text="python api guide",
        )
        add_document_to_session(sess, doc, [chunk], _deterministic_embed([chunk.text]))
        assert store.active_session_count() == 1
        assert sess.index is not None

        # Advance past 30 minutes of inactivity
        fake_now[0] = 1000.0 + (30 * 60) + 1.0
        removed = store.cleanup_expired()

        assert removed == 1
        assert store.active_session_count() == 0
        assert store.get_session(sess.token) is None
        assert sess.documents == {}
        assert sess.chunks == []
        assert sess.embeddings is None
        assert sess.index is None


class TestChunking:
    def test_chunk_size_400_and_overlap_60_preserves_all_tokens(self):
        tok = _WordTokenizer()
        words = [f"w{i}" for i in range(950)]
        text = " ".join(words)

        chunks = chunker.chunk_document(
            [{"location": "Page 3", "text": text}],
            document_id="doc-1",
            filename="lecture.pdf",
            tokenizer=tok,
            chunk_size=400,
            chunk_overlap=60,
        )

        # Windows: [0:400], [340:740], [680:950] -> 3 chunks
        assert len(chunks) == 3
        assert [c.token_count for c in chunks] == [400, 400, 270]

        c0 = chunks[0].text.split()
        c1 = chunks[1].text.split()
        c2 = chunks[2].text.split()

        # Verify exact 60-token overlap between consecutive chunks
        assert c0[-60:] == c1[:60]
        assert c1[-60:] == c2[:60]

        # Verify zero tokens lost from start to end
        reconstructed = c0 + c1[60:] + c2[60:]
        assert reconstructed == words

    def test_preserves_filename_and_page_or_slide_metadata(self):
        tok = _WordTokenizer()
        extracted = [
            {"location": "Slide 1", "text": "intro slide text"},
            {"location": "Slide 2", "text": "second slide details"},
        ]
        chunks = chunker.chunk_document(
            extracted,
            document_id="deck-1",
            filename="biology.pptx",
            tokenizer=tok,
        )
        assert len(chunks) == 2
        assert chunks[0].filename == "biology.pptx"
        assert chunks[0].location == "Slide 1"
        assert chunks[0].chunk_index == 0
        assert chunks[1].filename == "biology.pptx"
        assert chunks[1].location == "Slide 2"
        assert chunks[1].chunk_index == 1


class TestFaissVectorStore:
    def test_search_returns_most_relevant_chunk_and_handles_deletion(self):
        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()

        d1 = DocumentRecord("d1", "backend.pdf", 1, 1)
        c1 = ChunkRecord("c1", "d1", "backend.pdf", "Page 1", 0, 4, "Python FastAPI backend guide")
        add_document_to_session(sess, d1, [c1], _deterministic_embed([c1.text]))

        d2 = DocumentRecord("d2", "space.pdf", 1, 1)
        c2 = ChunkRecord("c2", "d2", "space.pdf", "Page 2", 0, 4, "Solar planet Mars orbit")
        add_document_to_session(sess, d2, [c2], _deterministic_embed([c2.text]))

        hits = search_session(sess, _deterministic_embed(["Mars planet"]), top_k=2)
        assert len(hits) == 2
        assert hits[0]["filename"] == "space.pdf"
        assert hits[0]["location"] == "Page 2"

        # Delete space.pdf and confirm FAISS index is rebuilt without it
        assert remove_document_from_session(sess, "d2") is True
        assert sess.index.ntotal == 1

        after_hits = search_session(sess, _deterministic_embed(["Mars planet"]), top_k=5)
        assert len(after_hits) == 1
        assert after_hits[0]["filename"] == "backend.pdf"

        # Deleting missing document returns False
        assert remove_document_from_session(sess, "does-not-exist") is False


class TestSessionApiAndIsolation:
    def test_session_cookie_attributes_http_and_https(self, isolated_env):
        # Localhost HTTP -> HttpOnly, SameSite=Strict, Secure=False
        http_client = TestClient(app, base_url="http://127.0.0.1:8000")
        resp_http = http_client.post("/sessions")
        assert resp_http.status_code == 200
        set_cookie_http = resp_http.headers["set-cookie"].lower()
        assert "httponly" in set_cookie_http
        assert "samesite=strict" in set_cookie_http
        assert "; secure" not in set_cookie_http
        # Token must never appear in response body
        cookie_token = http_client.cookies.get(settings.session_cookie_name)
        assert cookie_token is not None
        assert cookie_token not in resp_http.text

        # HTTPS -> Secure=True
        https_client = TestClient(app, base_url="https://example.com")
        resp_https = https_client.post("/sessions")
        assert resp_https.status_code == 200
        set_cookie_https = resp_https.headers["set-cookie"].lower()
        assert "httponly" in set_cookie_https
        assert "samesite=strict" in set_cookie_https
        assert "secure" in set_cookie_https

    def test_two_sessions_are_completely_isolated(self, isolated_env, make_pdf_bytes):
        client_a = TestClient(app)
        client_b = TestClient(app)

        up_a = client_a.post(
            "/documents/upload",
            params={"filename": "python_notes.pdf"},
            content=make_pdf_bytes(["Python FastAPI backend API architecture"]),
        )
        up_b = client_b.post(
            "/documents/upload",
            params={"filename": "space_notes.pdf"},
            content=make_pdf_bytes(["Mars solar planet orbit astronomy"]),
        )
        assert up_a.status_code == 200
        assert up_b.status_code == 200
        doc_a_id = up_a.json()["document_id"]
        doc_b_id = up_b.json()["document_id"]

        # Each session lists only its own document
        list_a = client_a.get("/documents").json()
        list_b = client_b.get("/documents").json()
        assert [d["filename"] for d in list_a["documents"]] == ["python_notes.pdf"]
        assert [d["filename"] for d in list_b["documents"]] == ["space_notes.pdf"]

        # Searching session A for session B's topic must NOT return session B's document
        search_a = client_a.post("/documents/search", json={"query": "Mars orbit", "top_k": 5}).json()
        assert all(r["filename"] == "python_notes.pdf" for r in search_a["results"])

        search_b = client_b.post("/documents/search", json={"query": "Mars orbit", "top_k": 5}).json()
        assert search_b["results"][0]["filename"] == "space_notes.pdf"

        # Cross-session delete must return 404 and leave session B intact
        cross_del = client_a.delete(f"/documents/{doc_b_id}")
        assert cross_del.status_code == 404
        assert client_b.get("/documents").json()["count"] == 1

        # Deleting own document works and removes it from session A's FAISS index
        own_del = client_a.delete(f"/documents/{doc_a_id}")
        assert own_del.status_code == 200
        assert own_del.json()["remaining_documents"] == 0
        assert own_del.json()["remaining_chunks"] == 0
        assert client_a.post("/documents/search", json={"query": "Python"}).json()["count"] == 0

    def test_delete_my_data_wipes_session_and_clears_cookie(self, isolated_env, make_pdf_bytes):
        client = TestClient(app)
        up = client.post(
            "/documents/upload",
            params={"filename": "private.pdf"},
            content=make_pdf_bytes(["Confidential recipe pasta garlic bake"]),
        )
        assert up.status_code == 200
        token = client.cookies.get(settings.session_cookie_name)
        assert session_store.active_session_count() == 1

        wipe = client.delete("/sessions/me")
        assert wipe.status_code == 200
        assert wipe.json()["deleted"] is True
        assert session_store.active_session_count() == 0
        assert session_store.get_session(token) is None

        # Response includes cookie clearing instruction
        set_cookie = wipe.headers.get("set-cookie", "").lower()
        assert settings.session_cookie_name.lower() in set_cookie
        assert "max-age=0" in set_cookie

        # Subsequent status check shows inactive session
        status = client.get("/sessions/status").json()
        assert status["active"] is False
        assert status["document_count"] == 0

    def test_invalid_upload_does_not_create_session(self, isolated_env):
        client = TestClient(app)
        resp = client.post(
            "/documents/upload",
            params={"filename": "legacy.doc"},
            content=OLE2_MAGIC + b"\x00" * 64,
        )
        assert resp.status_code == 415
        assert session_store.active_session_count() == 0


class TestRealEmbeddingAndFaissIntegration:
    def test_bge_small_embeddings_and_faiss_search(self):
        texts = [
            "FastAPI is a modern Python web framework for building REST APIs.",
            "Mars is the fourth planet from the Sun in our solar system.",
            "Boil pasta in salted water and sauté garlic in olive oil.",
        ]
        tokenizer = embedding_service.get_tokenizer()
        assert tokenizer is not None

        embeddings = embedding_service.embed_texts(texts, batch_size=2)
        assert embeddings.dtype == np.float32
        assert embeddings.shape[0] == 3
        assert embeddings.shape[1] == 384
        # Check L2 normalization (~1.0)
        norms = np.linalg.norm(embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)

        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()
        doc = DocumentRecord("real-doc", "mix.pdf", 3, 3)
        chunks = [
            ChunkRecord(f"rc-{i}", "real-doc", "mix.pdf", f"Page {i + 1}", i, 12, text)
            for i, text in enumerate(texts)
        ]
        add_document_to_session(sess, doc, chunks, embeddings)

        q_emb = embedding_service.embed_query("Which framework builds Python APIs?")
        hits = search_session(sess, q_emb, top_k=2)
        assert hits[0]["location"] == "Page 1"
        assert "FastAPI" in hits[0]["text"]
        assert hits[0]["score"] > hits[1]["score"]
