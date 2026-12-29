# Docker and Render deployment

## What this deploys

The image runs the existing FastAPI application and serves its existing frontend
from the same origin. It keeps the existing PDF, PPTX, and DOCX parsing, OCR,
embedding, FAISS, hybrid retrieval, reranking, and Ollama RAG paths. Uvicorn
starts with one worker and Render is configured for one instance.

Ollama is a separate service. The app does not install Ollama, include an
Ollama model, or fall back to a hosted AI API. Configure `OLLAMA_BASE_URL` to
the reachable Ollama server URL, such as `http://host.docker.internal:11434`
for Docker Desktop talking to Ollama on the same development computer. On
Render, use a reachable, secured Ollama endpoint; do not use `localhost`, which
would refer to the app container itself.

The existing small `BAAI/bge-small-en-v1.5` embedding model is still required
by the application's embedding pipeline. It is not copied into the image:
the first embedding request downloads it into the container's temporary
`HF_HOME=/tmp/huggingface` cache. This is model data, not user documents.
The application does not send documents or prompts to Hugging Face for
inference. Allow outbound HTTPS for this initial model download, or make the
model available through an approved build/runtime cache if outbound access is
restricted.

## Build and run locally

Run these commands from the project root (PowerShell examples):

```powershell
docker build -t private-rag:local .
docker run --rm --name private-rag `
  -p 8000:8000 `
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
  -e OLLAMA_MODEL=llama3.2:latest `
  -e SESSION_COOKIE_SECURE=false `
  private-rag:local
```

Open `http://localhost:8000/`. Check `http://localhost:8000/health` for app and
Ollama connectivity/model status. `PORT` overrides `APP_PORT` in the container;
the Dockerfile defaults to port 8000 and always binds to `0.0.0.0`. The
development cookie setting above is for plain HTTP only; use HTTPS and
`SESSION_COOKIE_SECURE=true` in deployment.

To run the application tests locally:

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

The tests exercise the existing session isolation, document formats, deletion,
citations, and service-error behavior. Live Ollama generation additionally
requires the configured Ollama server to be reachable and to have the selected
model pulled.

## Render deployment

1. Push the project, including `Dockerfile` and `render.yaml`, to a Git
   repository accessible to Render.
2. In Render, create a Blueprint from that repository and review the service
   settings before applying them.
3. Set `OLLAMA_BASE_URL` in the Render dashboard to the separately hosted
   Ollama endpoint. Keep Ollama private or protected by network controls; the
   Ollama API should not be exposed unauthenticated to the public internet.
4. Deploy and wait for `/health` to report `app: working`,
   `ollama: connected`, and `model_available: true`.
5. Keep exactly one app instance. The blueprint selects one instance and a
   `standard` web service plan (1 CPU, 2 GB RAM); scale only after moving
   session state to a deliberately designed shared session service.

Render terminates HTTPS in front of the service and forwards the original
scheme. The blueprint explicitly sets `SESSION_COOKIE_SECURE=true`; session
cookies remain HttpOnly and SameSite=Strict. The UI and API are same-origin,
so no permissive CORS configuration is needed or enabled. If the frontend is
moved to another origin, configure a specific trusted origin and credential
policy before doing so; do not use wildcard CORS for these cookie-authenticated
requests.

## Environment variables

| Variable | Required / default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | Required for deployment; local default `http://localhost:11434` | Base URL of the separate Ollama service. |
| `OLLAMA_MODEL` | `llama3.2:latest` | Model tag already available on that Ollama service. |
| `PORT` | Set by Render; takes precedence | Dynamically assigned listener port. Do not set it in Render manually. |
| `APP_HOST` | `0.0.0.0` in Docker | Listener host. Keep `0.0.0.0` in containers. |
| `APP_PORT` | `8000` | Local/container fallback when `PORT` is absent. |
| `SESSION_COOKIE_SECURE` | `true` in Render; auto-detected if unset | Set `true` behind HTTPS; use `false` only for local plain-HTTP development. |
| `SESSION_COOKIE_NAME` | `private_rag_session` | Name of the HttpOnly session cookie. |
| `SESSION_TTL_MINUTES` | `30` | Idle lifetime of an in-memory session. |
| `SESSION_CLEANUP_INTERVAL_SECONDS` | `60` | Frequency of expired-session cleanup. |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Embedding model used by the existing pipeline. |
| `PRELOAD_EMBEDDING_MODEL` | `false` in the container | Avoids downloading/loading the embedding model at app startup. |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Ollama generation read timeout. |
| `OLLAMA_NUM_CTX` | `8192` | Ollama context window; larger values require more Ollama memory. |
| `MAX_UPLOAD_MB` | `20` | Maximum upload size. |
| `MAX_PDF_PAGES` | `100` | Maximum PDF page count. |
| `MAX_SLIDES` | `150` | Maximum presentation slide count. |
| `MAX_UNZIPPED_MB` | `100` | Maximum expanded Office archive size. |
| `MAX_ZIP_ENTRIES` | `1000` | Maximum Office archive entry count. |
| `MAX_ZIP_COMPRESSION_RATIO` | `100` | Maximum allowed archive compression ratio. |
| `OCR_ENABLED` / `OCR_LANGUAGE` / `OCR_DPI` | `true` / `eng` / `200` | Scanned-PDF OCR controls. Tesseract English is installed in the image. |

Other existing chunking, search, RAG, and summarization settings are optional;
their defaults are in `app/core/config.py` and their environment names use
uppercase snake case. There is no account-password or signing-secret
configuration in this project. Do not put credentials in `OLLAMA_BASE_URL`;
configure endpoint access with private networking or the hosting platform's
secret/network controls. Never commit a real `.env` file.

## Sessions, concurrency, and authentication

The application currently provides anonymous per-browser sessions, not
account-based user authentication. It generates an unguessable random token,
keeps it in an HttpOnly cookie, and does not return the token in response
bodies. A separate browser profile/cookie jar gets a separate session. Anyone
able to reach a public deployment can create an anonymous session; put the
service behind an access-control layer if public access is not intended.

Each token maps to its own in-process `SessionData`, which holds that session's
documents, extracted chunks, embeddings, FAISS index, and chat history.
Session/store locks protect shared mutations and searches. Upload parsing and
indexing run independently, and document/session deletion only clears the
owning session. The existing isolation tests cover separate clients, cross
session reads/deletes, and session cleanup.

This design is intentionally RAM-only and is not shared between processes or
machines. One Uvicorn worker and one Render instance are required:

- Multiple workers would create separate session stores; a request routed to
  another worker would not find the original session.
- Multiple app instances have the same problem. Load balancing does not make
  in-process sessions shared.
- Restarts, deploys, crashes, and idle scale-down discard every session and
  its documents, indexes, and chat history.
- Locks prevent data structure races but do not make concurrent embedding
  inference faster or provide a tested concurrency capacity. No user-count or
  throughput guarantee is made.

Do not add a document volume or database to work around these constraints.
Supporting multiple app instances requires separately designed shared session
infrastructure; that would change the current RAM-only lifecycle and is not
included here.

## Privacy and hosting boundary

The application processes uploaded file bytes, extracted text, embeddings,
questions, answers, and session history in memory. OCR uses the existing
in-memory input/output path. It does not write uploaded documents or session
data to a Docker volume, application filesystem, database, or automatic backup.
The app's upload logs contain numeric timing/size metrics, not filenames or
document text. Do not enable request-body logging in a reverse proxy or
observability agent.

When deployed on Render, uploads travel to and are processed on Render's
infrastructure; processing is not exclusive to the user's computer. The
temporary filesystem cache contains only the embedding model. This application
design does not guarantee how a hosting provider handles infrastructure-level
telemetry, memory, or incident response; review the provider's privacy and
retention terms before uploading sensitive material.

## Resource expectations and free-tier limits

These are practical starting estimates, not measured capacity guarantees:

- App container: start at 2 GB RAM and 1 or more CPU cores for Python,
  PyTorch/sentence-transformers, parsing, and one small embedding model. Peak
  RAM grows with uploads, extracted text, indexes, and concurrent requests.
- Separate Ollama host for `llama3.2:latest` (the 3B-class model): budget at
  least 8 GB RAM and 4 CPU cores for practical CPU inference; more RAM/CPU is
  beneficial, especially with larger context windows or simultaneous
  generation. Quantization and model tag affect actual use.
- Ollama and the web app need separate resources. Do not expect a Render free
  app instance to run both.

Render currently lists Free web services at 512 MB RAM and 0.1 CPU, and
describes free services as unsuitable for production. They spin down after
15 minutes without inbound traffic, can take about a minute to start again,
may restart at any time, and have an ephemeral filesystem. Free services
cannot scale beyond one instance or use persistent disks. These limits can
cause slow cold starts, memory exhaustion, and loss of all in-memory sessions.
The blueprint therefore selects the paid `standard` (1 CPU / 2 GB) plan rather
than assuming Free can host the embedding pipeline. Plan names/resources may
change; confirm Render's current [free service limits](https://render.com/docs/free)
and [compute plans](https://render.com/docs/compute-plans) before deployment.
