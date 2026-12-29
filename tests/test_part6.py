import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import numpy as np

from app.api import chat as chat_api
from app.api import documents as documents_api
from app.main import app
from app.services import chunker, rag_service
from app.services.session_store import session_store

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"
JS_DIR = STATIC_DIR / "js"


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(
        self,
        token_ids: list[str],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        return " ".join(token_ids)


def _topic_embed(texts: list[str]) -> np.ndarray:
    vecs = np.zeros((len(texts), 4), dtype=np.float32)
    for idx, text in enumerate(texts):
        lower = text.lower()
        if any(w in lower for w in ("python", "fastapi", "orion", "upload")):
            vecs[idx, 0] += 1.0
        if any(w in lower for w in ("script", "alert", "xss")):
            vecs[idx, 1] += 1.0
        if not np.any(vecs[idx]):
            vecs[idx, 3] = 1.0
        vecs[idx] /= np.linalg.norm(vecs[idx])
    return vecs


def _all_js_sources() -> dict[str, str]:
    files = sorted(JS_DIR.glob("*.js"))
    assert [f.name for f in files] == ["api.js", "app.js", "components.js"]
    return {f.name: f.read_text(encoding="utf-8") for f in files}


class TestFrontendAssetsAndSecurity:
    def test_root_serves_html_with_security_and_no_store_headers(self):
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("referrer-policy") == "no-referrer"
        csp = resp.headers.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "connect-src 'self'" in csp
        assert "Document intelligence, in context." in resp.text

    def test_static_css_and_modular_js_files_are_served(self):
        client = TestClient(app)
        assert not (STATIC_DIR / "app.js").exists()

        css = client.get("/static/styles.css")
        assert css.status_code == 200
        assert "text/css" in css.headers["content-type"]

        for name in ("api.js", "components.js", "app.js"):
            js = client.get(f"/static/js/{name}")
            assert js.status_code == 200
            assert "javascript" in js.headers["content-type"]

    def test_no_external_cdns_frameworks_or_analytics(self):
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        sources = {"index.html": html, "styles.css": css, **_all_js_sources()}

        for name, content in sources.items():
            # Strip line comments and allow the W3C SVG XML namespace identifier constant
            stripped = re.sub(r"//.*", "", content).replace("http://www.w3.org/2000/svg", "")
            assert "http://" not in stripped, f"External HTTP URL found in {name}"
            assert "https://" not in stripped, f"External HTTPS URL found in {name}"
            for forbidden in (
                "react",
                "vue",
                "angular",
                "gtag",
                "analytics",
                "cdnjs",
                "jsdelivr",
                "googleapis",
            ):
                assert forbidden not in content.lower(), f"Forbidden dependency {forbidden} found in {name}"

    def test_no_browser_storage_and_xss_safe_dom_code(self):
        for name, js in _all_js_sources().items():
            code_only = re.sub(r"//.*", "", js)
            for storage_api in ("localStorage", "sessionStorage", "indexedDB", "document.cookie"):
                assert storage_api not in code_only, f"Forbidden browser storage {storage_api} in {name}"
            for unsafe_sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
                assert unsafe_sink not in code_only, f"Unsafe DOM/JS sink {unsafe_sink} in {name}"

    def test_light_dark_themes_3_pane_layout_modals_and_responsive_rules(self):
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

        assert 'name="viewport"' in html
        assert 'data-theme="light"' in html
        assert '[data-theme="dark"]' in css
        assert '[data-theme="light"]' in css

        for required_id in (
            "sidebar",
            "sidebarToggleBtn",
            "newChatBtn",
            "documentList",
            "openSettingsBtn",
            "clearAllBtn",
            "themeToggleBtn",
            "detailsToggleBtn",
            "detailsPanel",
            "tabDocInfo",
            "tabSourcePreview",
            "dropZone",
            "browseBtn",
            "uploadQueue",
            "welcomeView",
            "welcomeUploadBtn",
            "suggestionsSection",
            "chatMessages",
            "questionInput",
            "sendBtn",
            "stopBtn",
            "confirmModal",
            "settingsModal",
            "toastContainer",
        ):
            assert f'id="{required_id}"' in html, f"Missing element id={required_id}"

        assert "@media (max-width: 1180px)" in css
        assert "@media (max-width: 960px)" in css
        assert "@media (max-width: 520px)" in css
        assert "@media (prefers-reduced-motion: reduce)" in css
        assert "@supports not (transform-style: preserve-3d)" in css
        assert 'id="heroStage"' in html
        assert 'id="heroScene"' in html

    def test_all_frontend_api_endpoints_exist_in_backend(self):
        openapi_paths = set(app.openapi()["paths"].keys())
        expected_paths = {
            "/health",
            "/sessions/status",
            "/sessions/me",
            "/documents",
            "/documents/upload",
            "/documents/search",
            "/documents/{document_id}",
            "/chat/ask",
            "/chat/summarize/{document_id}",
            "/chat/suggested-questions",
        }
        assert expected_paths.issubset(openapi_paths)

        api_js = (JS_DIR / "api.js").read_text(encoding="utf-8")
        assert "/viewer" not in api_js
        assert "/documents/view" not in api_js
        assert "/conversations" not in api_js


class TestFrontendBackendWorkflowIntegration:
    def test_full_ui_workflow_including_xss_payload_and_clear_all(
        self, make_pdf_bytes, monkeypatch
    ):
        session_store.clear_all()
        tok = _WordTokenizer()
        monkeypatch.setattr(chunker, "get_tokenizer", lambda: tok)
        monkeypatch.setattr(
            documents_api,
            "embed_texts",
            lambda texts, batch_size=None: _topic_embed(texts),
        )
        monkeypatch.setattr(
            documents_api,
            "embed_query",
            lambda query: _topic_embed([query]),
        )
        monkeypatch.setattr(
            chat_api,
            "embed_query",
            lambda query: _topic_embed([query]),
        )

        async def fake_suggest(messages, *, response_format=None):
            return json.dumps(
                {
                    "questions": [
                        {
                            "question": "What does Project Orion use for its upload API?",
                            "filename": "notes.pdf",
                        }
                    ]
                }
            )

        async def fake_stream(messages):
            yield "Project Orion uses FastAPI. <img src=x onerror=alert(1)>"

        monkeypatch.setattr(rag_service, "generate_chat", fake_suggest)
        monkeypatch.setattr(chat_api, "stream_chat", fake_stream)

        try:
            client = TestClient(app)

            # 1. Upload
            up = client.post(
                "/documents/upload",
                params={"filename": "notes.pdf"},
                content=make_pdf_bytes(["Project Orion uses Python FastAPI for uploads."]),
            )
            assert up.status_code == 200
            doc_id = up.json()["document_id"]
            assert up.json()["content"][0]["location"] == "Page 1"

            # 2. Session status + document list
            st = client.get("/sessions/status")
            assert st.status_code == 200
            assert st.json()["active"] is True
            assert st.json()["document_count"] == 1

            listed = client.get("/documents")
            assert listed.status_code == 200
            assert listed.json()["count"] == 1

            # 3. Suggested questions
            sq = client.post("/chat/suggested-questions")
            assert sq.status_code == 200
            first_q = sq.json()["questions"][0]["question"]

            # 4. Ask & stream (includes XSS string — frontend renders via textContent/DOM nodes)
            ask = client.post("/chat/ask", json={"question": first_q})
            assert ask.status_code == 200
            events = [json.loads(l) for l in ask.text.splitlines() if l.strip()]
            assert events[0]["type"] == "metadata"
            assert events[-1]["type"] == "done"
            assert events[-1]["citations"][0]["filename"] == "notes.pdf"

            # 5. Citation lookup via existing /documents/search endpoint
            search = client.post("/documents/search", json={"query": first_q, "top_k": 5})
            assert search.status_code == 200
            assert search.json()["results"][0]["document_id"] == doc_id

            # 6. Delete individual doc
            d1 = client.delete(f"/documents/{doc_id}")
            assert d1.status_code == 200
            assert d1.json()["remaining_documents"] == 0

            # 7. Clear all session data
            cleared = client.delete("/sessions/me")
            assert cleared.status_code == 200
            assert session_store.active_session_count() == 0
        finally:
            session_store.clear_all()
