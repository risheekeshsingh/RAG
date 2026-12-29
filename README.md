# Private RAG System

A privacy-first, RAM-only Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **FAISS**, **SentenceTransformers**, **Ollama**, and **Vanilla HTML/CSS/JavaScript**.

Users can upload PDF, PPTX, and DOCX documents, inspect extracted sections, generate AI-suggested questions, and ask grounded questions answered with page/slide/section citations—without writing uploaded files, extracted text, embeddings, vector indexes, or chat history to disk or sending data to cloud AI APIs.

---

## Features

- **Strict RAM-Only Privacy & Session Isolation**
  - Raw request-body streaming (`application/octet-stream`) up to **20 MB**—never uses multipart temp-file spooling.
  - Per-browser isolated sessions stored strictly in server memory (`SessionStore`), keyed by a 32-byte cryptographically random token inside an `HttpOnly`, `SameSite=Strict` cookie (`Secure=True` on HTTPS, `False` on localhost HTTP).
  - Automatic cleanup after **30 minutes** of inactivity (`SESSION_TTL_MINUTES`), plus one-click individual document deletion and full session deletion (`DELETE /sessions/me`).
  - Security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`).
  - Zero `localStorage`, `sessionStorage`, `IndexedDB`, CDNs, external fonts, or analytics.

- **Robust Document Validation & Extraction**
  - Validates magic bytes and internal archive structure (not just file extensions).
  - Rejects legacy `.doc` / `.ppt` files (including renamed OLE2 files).
  - Enforces configurable safety limits (`MAX_UPLOAD_MB=20`, `MAX_PDF_PAGES=100`, `MAX_SLIDES=150`, `MAX_UNZIPPED_MB=100`, `MAX_ZIP_ENTRIES=1000`, `MAX_ZIP_COMPRESSION_RATIO=100`) for ZIP-bomb protection.
  - **PDF (`PyMuPDF`):** Extracts digital text, structured tables, and line-unwrapped prose; falls back to **in-memory Tesseract OCR** via stdin/stdout pipes for scanned pages when Tesseract is installed.
  - **DOCX (`python-docx`):** Extracts headings, paragraphs, and merged/nested tables in original document order.
  - **PPTX (`python-pptx`):** Extracts slide text, grouped shapes, tables, and speaker notes.

- **Hybrid Retrieval & Grounded Question Answering**
  - Section- and boundary-aware chunking (`~400` tokens, `60` overlap) preserving filename and original page/slide/section metadata.
  - Local `BAAI/bge-small-en-v1.5` embeddings (`normalize_embeddings=True`, `float32`, batched) with startup preload and local snapshot caching.
  - Per-session **FAISS** (`IndexFlatIP`) vector search combined with **BM25**, typo-tolerant fuzzy matching, safe synonym expansion, exact phrase/ID boosting, and Reciprocal Rank Fusion (RRF).
  - Calibrated relevance labels (`High relevance`, `Moderate relevance`, `Low relevance`) instead of misleading raw rank percentages.
  - Streaming NDJSON answers (`POST /chat/ask`) using a local **Ollama** model (`llama3.2:latest` by default) with prompt-injection delimiting, last-4-turn conversation memory, honest `"I couldn't find this information in the uploaded documents."` refusals, and section-by-section whole-document summarization (`POST /chat/summarize/{document_id}`).
  - AI-suggested questions (`POST /chat/suggested-questions`) sampled across all session documents.

- **Clean Three-Pane Web Interface**
  - Vanilla HTML5, CSS3, and modular ES Modules (`api.js`, `components.js`, `app.js`) using safe DOM text APIs (`textContent` / `createTextNode`, zero `innerHTML`).
  - Light and dark themes (in-memory only), drag-and-drop multi-file upload with live progress and HTTP-aware retry handling, clickable citations with source preview inspector, and responsive desktop/tablet/mobile layouts.

---

## Technologies Used

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic Settings, HTTPX
- **Document Processing:** PyMuPDF (`pymupdf`), `python-docx`, `python-pptx`, Pillow, lxml, optional Tesseract OCR
- **Embeddings & Search:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `faiss-cpu` (with automatic exact NumPy inner-product fallback if the native FAISS DLL is blocked by OS policies), NumPy, custom in-memory Okapi BM25 hybrid scorer
- **Local LLM:** Ollama (`/api/tags`, `/api/chat`)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (ES Modules)
- **Testing & Deployment:** Pytest, Docker, Render (`render.yaml`)

---

## RAG Architecture & Workflow

```text
Browser (Vanilla HTML/CSS/JS)
   │  HttpOnly SameSite=Strict session cookie (token in RAM only)
   ▼
FastAPI Backend (Single Worker, In-Memory State)
   ├── POST /documents/upload
   │      ├── Magic-byte & ZIP-bomb validation (<= 20 MB raw stream)
   │      ├── PDF/DOCX/PPTX extraction (+ optional in-memory Tesseract OCR)
   │      ├── Text normalization & section-aware token chunking (400 / 60 overlap)
   │      ├── Batched BAAI/bge-small-en-v1.5 embeddings (CPU, cached in RAM)
   │      └── Per-session FAISS IndexFlatIP + ChunkRecord store
   │
   ├── POST /chat/ask  ──▶ Query embed + Hybrid FAISS/BM25/RRF top-k search
   │                       ──▶ Prompt-injection-delimited context + last 4 turns
   │                       ──▶ Local Ollama /api/chat (streaming NDJSON + citations)
   │
   └── POST /chat/suggested-questions & POST /chat/summarize/{document_id}
                           ──▶ Local Ollama /api/chat (JSON / map-reduce summary)
```

---

## Project Folder Structure

```text
private-rag/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI entry point, lifespan cleanup/preload, CSP headers, /health
│   ├── api/
│   │   ├── __init__.py
│   │   ├── chat.py                 # /chat/ask, /chat/summarize/{id}, /chat/suggested-questions
│   │   ├── documents.py            # /documents/upload, /documents, /documents/search, /documents/{id}
│   │   ├── session_utils.py        # Cookie parsing, HttpOnly/SameSite/Secure helpers
│   │   └── sessions.py             # /sessions, /sessions/status, /sessions/me
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py               # Environment-backed Pydantic Settings
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chunker.py              # Section- and boundary-aware token chunking
│   │   ├── document_parser.py      # Magic-byte/ZIP validation, PDF/DOCX/PPTX parsing, in-memory OCR
│   │   ├── embedding_service.py    # Singleton BGE model loader, warmup, batched embeddings
│   │   ├── ollama_service.py       # Async local Ollama streaming & non-streaming client
│   │   ├── rag_service.py          # Prompt safety framing, citations, summarization, suggestions
│   │   ├── session_store.py        # Thread-safe RAM-only session store & TTL cleanup
│   │   ├── text_normalization.py   # Extraction cleaning, tokenization, BM25/fuzzy scoring
│   │   └── vector_store.py         # Per-session FAISS index, hybrid RRF, relevance labels
│   └── static/
│       ├── index.html              # Application UI markup
│       ├── styles.css              # Light/dark themes & responsive styling
│       └── js/
│           ├── api.js              # XHR upload progress/error handling & fetch API client
│           ├── app.js              # UI state, chat streaming, citation inspector, retry logic
│           └── components.js       # XSS-safe DOM builders (no innerHTML)
├── tests/
│   ├── conftest.py                 # Pytest fixtures for synthetic PDF, scanned PDF, DOCX, PPTX, ZIP
│   ├── test_accuracy.py            # Text normalization, BM25 hybrid, and synthetic medical retrieval
│   ├── test_api.py                 # Health, upload validation, limits, OCR error, 20 MB boundary
│   ├── test_document_parser.py     # Filename, magic bytes, ZIP-bomb, DOCX/PPTX/PDF extraction
│   ├── test_part3.py               # Sessions, cookies, chunking, FAISS isolation, cleanup, BGE search
│   ├── test_part4.py               # Streaming Q&A, refusals, 4-turn history, prompt injection, summary
│   ├── test_part5.py               # Suggested questions count, validation, isolation, error codes
│   ├── test_part6.py               # Frontend security headers, CSP, no storage/CDNs, integration
│   └── test_rag_accuracy_and_perf.py # Retrieval variations, relevance calibration, upload timings/errors
├── .dockerignore
├── .env.example
├── .gitignore
├── DEPLOYMENT.md                   # Detailed Docker & Render deployment guide
├── Dockerfile
├── README.md
├── render.yaml                     # Single-instance Render Blueprint configuration
└── requirements.txt
```

---

## Installation & Setup (Local Development)

### Prerequisites

- **Python 3.11**
- **Ollama** installed locally (`https://ollama.com`)
- *(Optional, only for scanned image-only PDFs)* **Tesseract OCR** (`tesseract` on `PATH` or installed in standard Windows/Linux paths)

### 1. Clone the repository

```powershell
git clone https://github.com/risheekeshsingh/RAG.git
cd RAG
```

### 2. Create and activate a Python 3.11 virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Ubuntu / Linux:**

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install Ollama and pull the model

Start Ollama and verify `llama3.2:latest` is available:

```powershell
ollama pull llama3.2:latest
```

Confirm Ollama is reachable:

```powershell
curl http://localhost:11434/api/tags
```

### 4. Configure environment variables

Copy `.env.example` to `.env` (keep `.env` private and untracked):

```powershell
Copy-Item .env.example .env
```

Default `.env.example` values:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:latest
APP_HOST=127.0.0.1
APP_PORT=8000

# Upload and document safety limits
MAX_UPLOAD_MB=20
MAX_PDF_PAGES=100
MAX_SLIDES=150
MAX_UNZIPPED_MB=100
MAX_ZIP_ENTRIES=1000
MAX_ZIP_COMPRESSION_RATIO=100

# Optional Tesseract OCR settings (in-memory stdin/stdout, no temp files)
OCR_ENABLED=true
OCR_LANGUAGE=eng
OCR_DPI=200
OCR_TIMEOUT_SECONDS=30
OCR_MIN_TEXT_CHARS=20
TESSERACT_CMD=

# In-memory session settings
SESSION_COOKIE_NAME=private_rag_session
SESSION_TTL_MINUTES=30
SESSION_CLEANUP_INTERVAL_SECONDS=60

# Chunking, embeddings, and search settings
CHUNK_SIZE_TOKENS=400
CHUNK_OVERLAP_TOKENS=60
EMBEDDING_MODEL_NAME=BAAI/bge-small-en-v1.5
EMBEDDING_BATCH_SIZE=32
SEARCH_DEFAULT_TOP_K=5
SEARCH_MAX_TOP_K=20

# RAG settings
RAG_TOP_K=5
RAG_MAX_HISTORY_TURNS=4
RAG_MIN_RELEVANCE_SCORE=0.25
OLLAMA_TIMEOUT_SECONDS=120
OLLAMA_NUM_CTX=8192
PRELOAD_EMBEDDING_MODEL=true
SUMMARIZE_SECTION_MAX_CHARS=6000
```

---

## Running the Application

Because session data lives strictly in process memory, always run with **one Uvicorn worker**:

```powershell
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

- **Web UI:** `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

Expected `/health` response when Ollama is running with `llama3.2:latest`:

```json
{
  "app": "working",
  "ollama": "connected",
  "model": "llama3.2:latest",
  "model_available": true
}
```

---

## Supported Formats & Usage

| Format | Max Size | Structure & Content Extracted | Rejected Formats |
| --- | --- | --- | --- |
| `.pdf` | 20 MB (`<= 100` pages) | Digital text, structured tables, optional in-memory Tesseract OCR | Legacy `.doc` / `.ppt` (415) |
| `.docx` | 20 MB (`<= 100` MB unzipped) | Headings, paragraphs, nested/merged tables in document order | Renamed executables / ZIP bombs |
| `.pptx` | 20 MB (`<= 150` slides) | Slide text, tables, grouped shapes, presenter speaker notes | Password-protected PDFs / Office ZIPs |

### Typical Workflow

1. Open `http://127.0.0.1:8000/` and check that the top status pill shows **Ready · llama3.2:latest**.
2. Drag and drop (or browse for) `.pdf`, `.pptx`, or `.docx` files. Uploads send raw bytes directly to `POST /documents/upload?filename=...`.
3. Click any generated suggested question or type a question in the chat composer (`Enter` to send, `Shift + Enter` for a newline).
4. Click citation chips beneath an answer to inspect the referenced page/slide/section and relevance tier (`High relevance`, `Moderate relevance`, `Low relevance`).
5. Click **Delete** on individual documents or **Clear session** (`DELETE /sessions/me`) to immediately wipe all session data from RAM.

---

## Docker & Render Deployment

The project includes a production `Dockerfile`, `.dockerignore`, and `render.yaml` Blueprint. See [DEPLOYMENT.md](DEPLOYMENT.md) for full instructions, environment variable tables, and hosting/Ollama networking details.

Build and run locally with Docker (connecting to Ollama running on the host):

```powershell
docker build -t private-rag:local .
docker run --rm --name private-rag `
  -p 8000:8000 `
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
  -e OLLAMA_MODEL=llama3.2:latest `
  -e SESSION_COOKIE_SECURE=false `
  private-rag:local
```

---

## Testing

Run the full automated test suite (`115` tests covering document validation, OCR error handling, ZIP-bomb protection, session isolation, chunking, FAISS + BM25 hybrid retrieval, streaming Q&A, prompt injection framing, suggested questions, relevance calibration, and UI security):

```powershell
.\venv\Scripts\pytest.exe -v
```

*(Note: Most unit tests run offline using deterministic mocks/synthetic files; `test_part3.py::TestRealEmbeddingAndFaissIntegration` and `test_rag_accuracy_and_perf.py` exercise real `BAAI/bge-small-en-v1.5` embeddings.)*

---

## Security & Privacy Notes

- **In-memory storage only:** Uploaded bytes, extracted text, chunks, embeddings, FAISS indexes, and conversation history stay in Python process memory (`RAM`) and are cleared on document delete, session wipe (`DELETE /sessions/me`), 30-minute idle expiry, or server restart.
- **No PII logging:** Server upload logs record numeric sizes and stage timings only—never filenames, document contents, or queries.
- **Prompt injection hardening:** Document excerpts are wrapped in `<untrusted_document_context>` delimiters with explicit system rules treating document text strictly as untrusted data.
- **XSS & CSP protection:** Frontend rendering uses DOM text APIs (`textContent` / `createTextNode`) with strict `Content-Security-Policy` headers (`script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`).

---

## Known Limitations

- **Single-process architecture:** Because sessions reside in server RAM, the app must run with `--workers 1` and `numInstances: 1`. Any server restart clears all active sessions.
- **Anonymous sessions:** Sessions are isolated per browser via `HttpOnly` cookies; there is no user account login/password layer built in. Deploy behind private network controls or an auth gateway if public access is unintended.
- **Small local LLM behavior (`llama3.2:latest`, 3B):** On ambiguous phrasing or qualitative descriptions without explicit numbers, a 3B model can occasionally over-refuse or generate suggested questions that omit exact document filenames. Using a larger 7B–8B Ollama model improves answer quality.
- **Scanned PDF OCR:** Requires Tesseract OCR installed locally (`tesseract-ocr` is included in the Docker image).

---

## Future Improvements

- Optional invite-code or reverse-proxy authentication layer for multi-user deployments.
- LLM concurrency queue and memory budget caps per session/server.
- Optional evaluation benchmark suite for comparing chunk sizes and embedding/LLM models.

---

## Contributing

1. Fork the repository and create a feature branch from `main`.
2. Set up a local Python 3.11 virtual environment and verify `pytest -v` passes before and after changes.
3. Keep all document, embedding, and chat data strictly in RAM (never commit `.env`, virtual environments, caches, or sample documents).
4. Open a pull request describing your changes and test results.
