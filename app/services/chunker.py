import re
from typing import Any
from uuid import uuid4

from app.core.config import settings
from app.services.embedding_service import get_tokenizer
from app.services.session_store import ChunkRecord

# Detect explicit multi-section headings inside a page (e.g. "Part 3: ...", "# Heading")
_SUBSECTION_HEADER_RE = re.compile(
    r"^(#{1,6}\s+\S|(?:Part|Section|Chapter|Phase|Appendix)\s+\d+\s*:)",
    re.IGNORECASE,
)


def _split_structural_blocks(text: str) -> list[str]:
    """Split a page into coherent section blocks when distinct subsection headings exist."""
    lines = text.splitlines()
    if len(lines) < 2:
        return [text]

    blocks: list[list[str]] = []
    current: list[str] = []
    current_header_key: str | None = None
    saw_header = False

    for line in lines:
        stripped = line.strip()
        match = _SUBSECTION_HEADER_RE.match(stripped) if stripped else None
        if match:
            saw_header = True
            header_key = " ".join(match.group(1).lower().split())
            # Flush when transitioning to a different heading/section (or after body lines),
            # while keeping "Part N: Title" paired with an immediate "Part N: ..." body line.
            has_body = any(
                not _SUBSECTION_HEADER_RE.match(prev.strip())
                for prev in current
                if prev.strip()
            )
            if current and (has_body or (current_header_key is not None and header_key != current_header_key)):
                blocks.append(current)
                current = [line]
                current_header_key = header_key
                continue
            current_header_key = header_key
        current.append(line)

    if current:
        blocks.append(current)

    if not saw_header or len(blocks) <= 1:
        return [text]

    joined = ["\n".join(b).strip() for b in blocks]
    return [b for b in joined if b]


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")


def _find_clean_boundary_end(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    raw_end: int,
    total_tokens: int,
) -> int:
    """When a long block overflows chunk_size, snap end to a sentence/line break if near the tail."""
    if raw_end >= total_tokens:
        return raw_end

    # Only adjust when there are clear sentence or line boundaries (leaves flat token runs untouched).
    min_keep = start + max(1, int((raw_end - start) * 0.68))
    best_end = raw_end

    for tok_idx in range(raw_end - 1, min_keep - 1, -1):
        c_end = offsets[tok_idx][1]
        c_start = offsets[tok_idx][0]
        if c_end <= c_start:
            continue
        ch = text[c_end - 1]
        next_ch = text[c_end] if c_end < len(text) else "\n"
        if ch in ".!?" and next_ch.isspace():
            best_end = tok_idx + 1
            break
        if next_ch == "\n":
            best_end = tok_idx + 1
            break

    return best_end


def _slice_with_offsets(
    text: str,
    tokenizer: Any,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int]] | None:
    """Use fast-tokenizer character offsets so chunk text preserves exact original casing, names, and numbers."""
    if not callable(tokenizer):
        return None
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
    except (TypeError, NotImplementedError, ValueError):
        return None

    offsets = encoded.get("offset_mapping") if isinstance(encoded, dict) or hasattr(encoded, "get") else None
    if not offsets:
        return None

    total_tokens = len(offsets)
    chunks: list[tuple[str, int]] = []
    start = 0

    while start < total_tokens:
        raw_end = min(start + chunk_size, total_tokens)
        end = _find_clean_boundary_end(text, offsets, start, raw_end, total_tokens)
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        if char_end > char_start:
            slice_text = text[char_start:char_end].strip()
            if slice_text:
                chunks.append((slice_text, end - start))

        if end >= total_tokens:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def split_text_by_tokens(
    text: str,
    *,
    tokenizer: Any,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[tuple[str, int]]:
    """Split text into overlapping token windows and return (chunk_text, token_count) pairs."""
    size = settings.chunk_size_tokens if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap_tokens if chunk_overlap is None else chunk_overlap
    _validate_chunk_params(size, overlap)

    cleaned = text.strip()
    if not cleaned:
        return []

    # Prefer exact character-offset slicing so WordPiece lowercasing never corrupts names/dates/IDs.
    offset_chunks = _slice_with_offsets(cleaned, tokenizer, size, overlap)
    if offset_chunks is not None:
        return offset_chunks

    token_ids = tokenizer.encode(cleaned, add_special_tokens=False)
    if not token_ids:
        return []

    step = size - overlap
    chunks: list[tuple[str, int]] = []
    start = 0

    while start < len(token_ids):
        end = min(start + size, len(token_ids))
        window_ids = token_ids[start:end]
        decoded = tokenizer.decode(
            window_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()

        if decoded:
            chunks.append((decoded, len(window_ids)))

        if end >= len(token_ids):
            break
        start += step

    return chunks


def chunk_document(
    extracted_sections: list[dict],
    *,
    document_id: str,
    filename: str,
    tokenizer: Any | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkRecord]:
    """Chunk extracted document sections while preserving filename and page/slide metadata."""
    active_tokenizer = get_tokenizer() if tokenizer is None else tokenizer
    records: list[ChunkRecord] = []
    chunk_index = 0

    for section in extracted_sections:
        location = str(section.get("location", "Document")).strip() or "Document"
        text = str(section.get("text", ""))

        for block in _split_structural_blocks(text):
            windows = split_text_by_tokens(
                block,
                tokenizer=active_tokenizer,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            for chunk_text, token_count in windows:
                records.append(
                    ChunkRecord(
                        chunk_id=uuid4().hex,
                        document_id=document_id,
                        filename=filename,
                        location=location,
                        chunk_index=chunk_index,
                        token_count=token_count,
                        text=chunk_text,
                    )
                )
                chunk_index += 1

    return records
