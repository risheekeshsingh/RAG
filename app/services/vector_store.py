import numpy as np

from app.core.config import settings
from app.services.session_store import ChunkRecord, DocumentRecord, SessionData
from app.services.text_normalization import score_bm25_hybrid

try:
    import faiss as _faiss

    VECTOR_BACKEND = "faiss"
except (ImportError, OSError):
    _faiss = None
    VECTOR_BACKEND = "numpy-fallback"


class _NumpyFlatIPIndex:
    """Exact in-memory inner-product index matching faiss.IndexFlatIP's interface.

    Used automatically only when faiss-cpu cannot be loaded (for example, when
    Windows Application Control blocks the unsigned _swigfaiss.pyd DLL).
    """

    def __init__(self, dimension: int) -> None:
        self.d = int(dimension)
        self._vectors = np.empty((0, self.d), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self._vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        matrix = _ensure_float32_2d(vectors)
        if matrix.shape[1] != self.d:
            raise ValueError("Vector dimension mismatch.")
        if self._vectors.size == 0:
            self._vectors = matrix.copy()
        else:
            self._vectors = np.ascontiguousarray(
                np.vstack([self._vectors, matrix]),
                dtype=np.float32,
            )

    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        query = _ensure_float32_2d(query_vec)
        if query.shape[1] != self.d:
            raise ValueError("Query vector dimension mismatch.")
        count = self.ntotal
        if count == 0:
            return (
                np.full((query.shape[0], k), -np.inf, dtype=np.float32),
                np.full((query.shape[0], k), -1, dtype=np.int64),
            )

        take = min(max(1, k), count)
        scores_matrix = query @ self._vectors.T
        all_scores = np.full((query.shape[0], k), -np.inf, dtype=np.float32)
        all_indices = np.full((query.shape[0], k), -1, dtype=np.int64)

        for row_idx in range(query.shape[0]):
            row = scores_matrix[row_idx]
            order = np.argsort(-row, kind="stable")[:take]
            all_scores[row_idx, :take] = row[order]
            all_indices[row_idx, :take] = order

        return all_scores, all_indices


def get_vector_backend() -> str:
    """Return the active in-memory vector backend ('faiss' or 'numpy-fallback')."""
    return VECTOR_BACKEND


def _ensure_float32_2d(vectors: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")
    return arr


def _build_index(embeddings: np.ndarray | None):
    """Create a fresh in-memory inner-product index (cosine similarity for normalized vectors)."""
    if embeddings is None or embeddings.size == 0 or len(embeddings) == 0:
        return None

    matrix = _ensure_float32_2d(embeddings)
    if _faiss is not None:
        index = _faiss.IndexFlatIP(matrix.shape[1])
    else:
        index = _NumpyFlatIPIndex(matrix.shape[1])
    index.add(matrix)
    return index


def add_document_to_session(
    session: SessionData,
    document: DocumentRecord,
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
) -> None:
    """Store a document, its chunks, embeddings, and update only that session's index."""
    if chunks and len(chunks) != len(embeddings):
        raise ValueError("Chunk count does not match embedding count.")

    with session.lock:
        session.documents[document.document_id] = document

        if not chunks:
            return

        matrix = _ensure_float32_2d(embeddings)

        if session.embeddings is None or session.embeddings.size == 0:
            session.embeddings = matrix
            session.chunks = list(chunks)
            session.index = _build_index(session.embeddings)
        else:
            if session.embeddings.shape[1] != matrix.shape[1]:
                raise ValueError("Embedding dimension mismatch within session.")
            session.embeddings = np.ascontiguousarray(
                np.vstack([session.embeddings, matrix]),
                dtype=np.float32,
            )
            session.chunks.extend(chunks)
            if session.index is None:
                session.index = _build_index(session.embeddings)
            else:
                session.index.add(matrix)


def remove_document_from_session(session: SessionData, document_id: str) -> bool:
    """Delete one document from the session and rebuild that session's index."""
    with session.lock:
        if document_id not in session.documents:
            return False

        del session.documents[document_id]

        keep_indices = [
            idx
            for idx, chunk in enumerate(session.chunks)
            if chunk.document_id != document_id
        ]

        if not keep_indices or session.embeddings is None:
            session.chunks.clear()
            session.embeddings = None
            session.index = None
            return True

        session.chunks = [session.chunks[idx] for idx in keep_indices]
        session.embeddings = np.ascontiguousarray(
            session.embeddings[keep_indices],
            dtype=np.float32,
        )
        session.index = _build_index(session.embeddings)
        return True


def classify_relevance_label(score: float) -> str:
    """Map calibrated retrieval score [0..1] to an interpretable relevance tier."""
    if score >= 0.65:
        return "High relevance"
    if score >= 0.42:
        return "Moderate relevance"
    return "Low relevance"


def _hybrid_rerank(
    dense_scores: list[float],
    candidate_indices: list[int],
    chunks: list[ChunkRecord],
    query_text: str,
) -> list[tuple[float, int]]:
    """Rank via RRF + multi-signal evidence while returning a calibrated score (never rank %)."""
    count = len(candidate_indices)
    if count == 0:
        return []

    candidate_texts = [chunks[idx].text for idx in candidate_indices]
    bm25_scores, coverages, phrase_boosts = score_bm25_hybrid(query_text, candidate_texts)

    # Dense ranking (1-based)
    dense_order = sorted(range(count), key=lambda i: dense_scores[i], reverse=True)
    dense_ranks = {pos: rank + 1 for rank, pos in enumerate(dense_order)}

    # BM25 ranking (1-based, only for chunks with positive lexical/fuzzy match)
    bm25_positive = [i for i in range(count) if bm25_scores[i] > 0.0]
    bm25_order = sorted(bm25_positive, key=lambda i: bm25_scores[i], reverse=True)
    bm25_ranks = {pos: rank + 1 for rank, pos in enumerate(bm25_order)}

    rrf_k = 60.0
    max_rrf = 1.0 / (rrf_k + 1.0)
    scored: list[tuple[float, float, int]] = []

    for pos in range(count):
        dense = dense_scores[pos]
        bm25 = bm25_scores[pos]
        coverage = coverages[pos]
        boost = phrase_boosts[pos]

        # Calibrated evidence score based purely on query-chunk signals (never rank #1 floor).
        if bm25 <= 0.0 and boost <= 0.0:
            if dense < 0.56:
                evidence_score = max(0.0, dense * 0.35)
            else:
                evidence_score = min(1.0, max(0.0, (dense - 0.35) / 0.65))
            scored.append((float(evidence_score), float(evidence_score), candidate_indices[pos]))
            continue

        dense_norm = min(1.0, max(0.0, (dense - 0.35) / 0.55))
        bm25_sat = bm25 / (bm25 + 3.0)
        evidence_score = min(
            1.0,
            (0.35 * dense_norm) + (0.25 * bm25_sat) + (0.25 * coverage) + boost,
        )

        rrf_dense = 0.50 / (rrf_k + dense_ranks[pos])
        rrf_bm25 = (0.50 / (rrf_k + bm25_ranks[pos])) if pos in bm25_ranks else 0.0
        rrf_norm = (rrf_dense + rrf_bm25) / max_rrf

        rank_key = (0.55 * evidence_score) + (0.45 * rrf_norm)
        scored.append((rank_key, float(evidence_score), candidate_indices[pos]))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(evidence_score, idx) for _, evidence_score, idx in scored]


def search_session(
    session: SessionData,
    query_embedding: np.ndarray,
    *,
    top_k: int = 5,
    document_ids: list[str] | None = None,
    query_text: str | None = None,
) -> list[dict]:
    """Search strictly inside the given session's in-memory index.

    When query_text is provided, uses hybrid retrieval combining dense semantic
    similarity, BM25 lexical/typo-tolerant matching, Reciprocal Rank Fusion (RRF),
    and lightweight exact-phrase/identifier reranking.
    """
    with session.lock:
        if session.index is None or session.index.ntotal == 0 or not session.chunks:
            return []

        query_vec = _ensure_float32_2d(query_embedding)
        if query_vec.shape[0] != 1:
            raise ValueError("Query embedding must represent a single query.")
        if query_vec.shape[1] != session.index.d:
            raise ValueError("Query embedding dimension does not match session index.")

        allowed_ids = set(document_ids) if document_ids else None
        limit = min(max(1, top_k), session.index.ntotal)

        use_hybrid = bool(query_text and query_text.strip())
        if use_hybrid or allowed_ids is not None:
            scores, indices = session.index.search(query_vec, session.index.ntotal)
            dense_scores: list[float] = []
            candidate_indices: list[int] = []
            for score, idx in zip(scores[0], indices[0]):
                idx_int = int(idx)
                if idx_int < 0 or idx_int >= len(session.chunks):
                    continue
                if allowed_ids is not None and session.chunks[idx_int].document_id not in allowed_ids:
                    continue
                dense_scores.append(float(score))
                candidate_indices.append(idx_int)

            if use_hybrid:
                ranked_pairs = _hybrid_rerank(
                    dense_scores,
                    candidate_indices,
                    session.chunks,
                    query_text or "",
                )
            else:
                ranked_pairs = list(zip(dense_scores, candidate_indices))
        else:
            scores, indices = session.index.search(query_vec, limit)
            ranked_pairs = [
                (float(score), int(idx))
                for score, idx in zip(scores[0], indices[0])
                if 0 <= int(idx) < len(session.chunks)
            ]

        results: list[dict] = []
        for score, idx in ranked_pairs:
            chunk = session.chunks[idx]
            rounded_score = round(float(score), 4)
            results.append(
                {
                    "document_id": chunk.document_id,
                    "filename": chunk.filename,
                    "location": chunk.location,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                    "score": rounded_score,
                    "relevance_label": classify_relevance_label(rounded_score),
                    "text": chunk.text,
                }
            )
            if len(results) >= limit:
                break

        return results
