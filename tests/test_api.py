from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from app.api import documents as documents_api
from app.core.config import settings
from app.main import app
from app.services import chunker, document_parser
from app.services.document_parser import OLE2_MAGIC
from app.services.session_store import session_store


client = TestClient(app)


class _SimpleWordTokenizer:
    """Fast deterministic tokenizer for Part 2 API routing tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(
        self,
        token_ids: list[str],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        return " ".join(token_ids)


@pytest.fixture(autouse=True)
def _isolate_sessions_and_fast_embedder(monkeypatch):
    session_store.clear_all()
    client.cookies.clear()

    tok = _SimpleWordTokenizer()
    monkeypatch.setattr(chunker, "get_tokenizer", lambda: tok)

    def fake_embed_texts(texts: list[str], *, batch_size=None) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecs = np.zeros((len(texts), 4), dtype=np.float32)
        for i, text in enumerate(texts):
            vecs[i, i % 4] = 1.0
        return vecs

    monkeypatch.setattr(documents_api, "embed_texts", fake_embed_texts)
    yield
    session_store.clear_all()
    client.cookies.clear()


class TestHealthEndpoint:
    def test_health_reports_connected_ollama(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"models": [{"name": settings.ollama_model}]}

        class FakeAsyncClient:
            def __init__(self, timeout):
                self.timeout = timeout

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def get(self, url):
                assert url.endswith("/api/tags")
                return FakeResponse()

        monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "app": "working",
            "ollama": "connected",
            "model": settings.ollama_model,
            "model_available": True,
        }

    def test_health_reports_disconnected_when_ollama_unreachable(self, monkeypatch):
        class FailingAsyncClient:
            def __init__(self, timeout):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def get(self, url):
                raise httpx.ConnectError("Connection refused")

        monkeypatch.setattr(httpx, "AsyncClient", FailingAsyncClient)

        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["app"] == "working"
        assert response.json()["ollama"] == "disconnected"
        assert response.json()["model_available"] is False


class TestUploadEndpoint:
    def test_upload_valid_pdf(self, make_pdf_bytes):
        pdf_bytes = make_pdf_bytes(["Hello from API test."])
        response = client.post(
            "/documents/upload",
            params={"filename": "../../unsafe/sample.pdf"},
            content=pdf_bytes,
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "sample.pdf"
        assert data["pages_or_slides"] == 1
        assert "Hello from API test." in data["content"][0]["text"]

    def test_upload_valid_docx(self, make_docx_bytes):
        response = client.post(
            "/documents/upload",
            params={"filename": "notes.docx"},
            content=make_docx_bytes(),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["pages_or_slides"] == 2
        assert data["content"][0]["location"] == "Section 1: Introduction"

    def test_upload_valid_pptx(self, make_pptx_bytes):
        response = client.post(
            "/documents/upload",
            params={"filename": "deck.pptx"},
            content=make_pptx_bytes(),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["pages_or_slides"] == 1
        assert "Presenter speaker note content" in data["content"][0]["text"]

    def test_upload_rejects_empty_file(self):
        response = client.post(
            "/documents/upload",
            params={"filename": "empty.pdf"},
            content=b"",
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "Empty file."

    def test_upload_rejects_legacy_doc_and_renamed_ole2(self):
        resp_ext = client.post(
            "/documents/upload",
            params={"filename": "old.doc"},
            content=b"irrelevant",
        )
        assert resp_ext.status_code == 415
        assert ".doc and .ppt" in resp_ext.json()["detail"]

        resp_renamed = client.post(
            "/documents/upload",
            params={"filename": "renamed.docx"},
            content=OLE2_MAGIC + b"\x00" * 64,
        )
        assert resp_renamed.status_code == 415
        assert ".doc and .ppt" in resp_renamed.json()["detail"]

    def test_upload_rejects_extension_content_mismatch(self, make_docx_bytes):
        response = client.post(
            "/documents/upload",
            params={"filename": "wrong_ext.pptx"},
            content=make_docx_bytes(),
        )
        assert response.status_code == 400
        assert "does not match" in response.json()["detail"]

    def test_upload_rejects_oversized_file(self, monkeypatch):
        monkeypatch.setattr(settings, "max_upload_mb", 1)
        too_big = b"%PDF-1.4\n" + b"0" * (1 * 1024 * 1024 + 1)
        response = client.post(
            "/documents/upload",
            params={"filename": "big.pdf"},
            content=too_big,
        )
        assert response.status_code == 413
        assert "1 MB" in response.json()["detail"]

    def test_upload_rejects_pdf_over_page_limit(self, make_pdf_bytes, monkeypatch):
        monkeypatch.setattr(settings, "max_pdf_pages", 1)
        response = client.post(
            "/documents/upload",
            params={"filename": "two_pages.pdf"},
            content=make_pdf_bytes(["One", "Two"]),
        )
        assert response.status_code == 413
        assert "1 pages" in response.json()["detail"]

    def test_upload_returns_503_when_tesseract_missing_for_scan(
        self, make_scanned_pdf_bytes, monkeypatch
    ):
        monkeypatch.setattr(document_parser, "_find_tesseract_executable", lambda: None)
        response = client.post(
            "/documents/upload",
            params={"filename": "scan.pdf"},
            content=make_scanned_pdf_bytes(),
        )
        assert response.status_code == 503
        assert "Tesseract OCR is not installed" in response.json()["detail"]

    def test_upload_hides_internal_exception_details(self, make_pdf_bytes, monkeypatch):
        def boom(payload, name):
            raise RuntimeError("SECRET_STACK_TRACE_AND_USER_CONTENT")

        monkeypatch.setattr(documents_api, "extract_document", boom)
        response = client.post(
            "/documents/upload",
            params={"filename": "valid.pdf"},
            content=make_pdf_bytes(["Sensitive text"]),
        )
        assert response.status_code == 500
        detail = response.json()["detail"]
        assert "SECRET_STACK_TRACE_AND_USER_CONTENT" not in detail
        assert "Sensitive text" not in detail
        assert detail == "An unexpected error occurred while processing the document."

    def test_upload_does_not_reject_valid_content_type_check_for_invalid_header(self):
        response = client.post(
            "/documents/upload",
            params={"filename": "sample.pdf"},
            content=b"%PDF-1.4\n",
            headers={"content-length": "not-a-number"},
        )
        assert response.status_code == 400
        assert "Invalid Content-Length" in response.json()["detail"]

    def test_upload_rejects_multipart_with_clear_415_message(self, make_pdf_bytes):
        response = client.post(
            "/documents/upload",
            params={"filename": "sample.pdf"},
            files={"file": ("sample.pdf", make_pdf_bytes(["Hello"]), "application/pdf")},
        )
        assert response.status_code == 415
        assert "raw file bytes" in response.json()["detail"]
        assert session_store.active_session_count() == 0

    def test_upload_mixed_pdf_with_image_cover_page_succeeds_without_tesseract(
        self, make_scanned_pdf_bytes, monkeypatch
    ):
        monkeypatch.setattr(document_parser, "_find_tesseract_executable", lambda: None)
        mixed_pdf = make_scanned_pdf_bytes(include_digital_page=True)
        response = client.post(
            "/documents/upload",
            params={"filename": "mixed_cover.pdf"},
            content=mixed_pdf,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["pages_or_slides"] == 1
        assert "native digital PDF text" in data["content"][0]["text"]

    def test_upload_exact_20mb_limit_boundary_and_no_partial_session(self, make_pdf_bytes):
        max_bytes = 20 * 1024 * 1024
        base = make_pdf_bytes(["Boundary test PDF text."])
        exact_20mb = base + b"\n%" + b"0" * (max_bytes - len(base) - 2)
        assert len(exact_20mb) == max_bytes

        # 20 MB + 1 byte must be rejected with 413 and create no session
        over_1 = client.post(
            "/documents/upload",
            params={"filename": "over_1b.pdf"},
            content=exact_20mb + b"0",
        )
        assert over_1.status_code == 413
        assert "20 MB" in over_1.json()["detail"]
        assert session_store.active_session_count() == 0

        # Exact 20 MB must succeed
        ok = client.post(
            "/documents/upload",
            params={"filename": "exact_20mb.pdf"},
            content=exact_20mb,
        )
        assert ok.status_code == 200
        assert ok.json()["filename"] == "exact_20mb.pdf"
