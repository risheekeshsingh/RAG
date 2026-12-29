from io import BytesIO
import ntpath
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import zipfile
import zlib

from docx import Document
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
import pymupdf

from app.core.config import settings
from app.services.text_normalization import clean_extracted_text

# Magic-byte signatures used to verify real file contents (not just extensions)
OLE2_MAGIC = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"
ZIP_MAGIC = b"PK\x03\x04"

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx"}
LEGACY_EXTENSIONS = {".doc", ".ppt"}

_ZIP_READ_CHUNK_SIZE = 64 * 1024
_RATIO_CHECK_MIN_BYTES = 1 * 1024 * 1024
_MAX_OCR_PIXEL_DIMENSION = 4000
_MAX_FILENAME_LENGTH = 255
_SAFE_OCR_LANG_RE = re.compile(r"^[A-Za-z0-9_+-]+$")
_HEADING_LEVEL_RE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)


class DocumentError(Exception):
    """Base error for document validation and extraction failures."""


class InvalidDocumentError(DocumentError):
    """Raised when a filename or document payload is invalid or corrupted."""


class UnsupportedFileTypeError(DocumentError):
    """Raised when a file type (including legacy .doc/.ppt) is not supported."""


class DocumentLimitError(DocumentError):
    """Raised when a document exceeds configured size, page, slide, or ZIP limits."""


class OCRUnavailableError(DocumentError):
    """Raised when OCR is needed for a scanned PDF but Tesseract is unavailable."""


class DocumentProcessingError(DocumentError):
    """Raised when document processing fails safely without exposing internals."""


def sanitize_filename(filename: str) -> str:
    """Return a safe basename for the uploaded filename or raise InvalidDocumentError."""
    if not isinstance(filename, str):
        raise InvalidDocumentError("Invalid filename.")

    cleaned = filename.strip()
    if not cleaned:
        raise InvalidDocumentError("Filename is required.")

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise InvalidDocumentError("Filename contains invalid characters.")

    # Strip both Windows and POSIX directory components so paths are never kept.
    basename = posixpath.basename(ntpath.basename(cleaned)).strip()
    if basename in {"", ".", ".."}:
        raise InvalidDocumentError("Invalid filename.")

    if len(basename) > _MAX_FILENAME_LENGTH:
        raise InvalidDocumentError("Filename is too long.")

    return basename


def validate_extension(filename: str) -> str:
    """Validate and return the normalized file extension (e.g. '.pdf')."""
    extension = Path(filename).suffix.lower()

    if extension in LEGACY_EXTENSIONS:
        raise UnsupportedFileTypeError(
            "Legacy .doc and .ppt files are not supported. "
            "Please convert them to .docx or .pptx."
        )

    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            "Only PDF, PPTX and DOCX files are supported."
        )

    return extension


def _validate_zip_archive(file_bytes: bytes) -> set[str]:
    """Safely inspect an Office ZIP archive in RAM with ZIP-bomb protections."""
    max_entries = settings.max_zip_entries
    max_unzipped_bytes = settings.max_unzipped_bytes
    max_ratio = settings.max_zip_compression_ratio

    try:
        with zipfile.ZipFile(BytesIO(file_bytes), mode="r") as archive:
            infos = archive.infolist()

            if len(infos) > max_entries:
                raise DocumentLimitError(
                    f"Document archive exceeds the maximum of {max_entries} entries."
                )

            declared_total = 0
            entry_names: set[str] = set()

            # First pass: reject encrypted entries and obvious header-level bombs.
            for info in infos:
                if info.flag_bits & 0x1:
                    raise InvalidDocumentError(
                        "Password-protected or encrypted documents are not supported."
                    )

                entry_names.add(info.filename)
                declared_total += max(0, info.file_size)

                if declared_total > max_unzipped_bytes:
                    raise DocumentLimitError(
                        f"Unzipped document size exceeds the {settings.max_unzipped_mb} MB limit."
                    )

                if info.file_size > _RATIO_CHECK_MIN_BYTES:
                    if info.compress_size <= 0 or (info.file_size / info.compress_size) > max_ratio:
                        raise DocumentLimitError(
                            "Document archive failed compression safety checks."
                        )

            # Second pass: stream-decompress in RAM to guard against spoofed headers.
            actual_total = 0
            for info in infos:
                if info.is_dir():
                    continue

                entry_bytes = 0
                with archive.open(info, mode="r") as entry_stream:
                    while True:
                        chunk = entry_stream.read(_ZIP_READ_CHUNK_SIZE)
                        if not chunk:
                            break

                        entry_bytes += len(chunk)
                        actual_total += len(chunk)

                        if actual_total > max_unzipped_bytes:
                            raise DocumentLimitError(
                                f"Unzipped document size exceeds the {settings.max_unzipped_mb} MB limit."
                            )

                if entry_bytes > _RATIO_CHECK_MIN_BYTES:
                    if info.compress_size <= 0 or (entry_bytes / info.compress_size) > max_ratio:
                        raise DocumentLimitError(
                            "Document archive failed compression safety checks."
                        )

            return entry_names

    except (DocumentLimitError, InvalidDocumentError):
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError):
        raise InvalidDocumentError("The uploaded document is corrupted or unreadable.")


def detect_file_type(file_bytes: bytes) -> str:
    """Detect real document type from magic bytes and internal structure."""
    if not file_bytes:
        raise InvalidDocumentError("Empty file.")

    # Catch legacy OLE2 Office formats (.doc / .ppt) even if renamed to .docx/.pptx.
    if file_bytes.startswith(OLE2_MAGIC):
        raise UnsupportedFileTypeError(
            "Legacy .doc and .ppt files are not supported. "
            "Please convert them to .docx or .pptx."
        )

    # Check PDF signature within the opening header after optional BOM/whitespace.
    header = file_bytes[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
    if header.startswith(b"%PDF-"):
        return ".pdf"

    # Check Office Open XML (ZIP-based) formats.
    if file_bytes.startswith(ZIP_MAGIC):
        entry_names = _validate_zip_archive(file_bytes)

        if "[Content_Types].xml" not in entry_names:
            raise UnsupportedFileTypeError(
                "Only valid PDF, PPTX and DOCX files are supported."
            )

        has_word = "word/document.xml" in entry_names
        has_ppt = "ppt/presentation.xml" in entry_names

        if has_word and not has_ppt:
            return ".docx"
        if has_ppt and not has_word:
            return ".pptx"

        raise UnsupportedFileTypeError(
            "Only valid PDF, PPTX and DOCX files are supported."
        )

    raise UnsupportedFileTypeError(
        "File content is not a supported PDF, PPTX, or DOCX document."
    )


def _find_tesseract_executable() -> str | None:
    """Locate the Tesseract executable without exposing paths to API callers."""
    configured = settings.tesseract_cmd.strip()
    if configured:
        return configured if Path(configured).is_file() else None

    found = shutil.which("tesseract")
    if found:
        return found

    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return None


def _run_tesseract_ocr_in_memory(png_bytes: bytes, tesseract_cmd: str) -> str:
    """Run Tesseract via stdin/stdout pipes so no temporary files are written to disk."""
    language = settings.ocr_language.strip() or "eng"
    if not _SAFE_OCR_LANG_RE.fullmatch(language):
        raise DocumentProcessingError("OCR language configuration is invalid.")

    try:
        completed = subprocess.run(
            [tesseract_cmd, "stdin", "stdout", "-l", language, "--psm", "3"],
            input=png_bytes,
            capture_output=True,
            timeout=settings.ocr_timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        raise OCRUnavailableError(
            "Scanned PDF detected, but Tesseract OCR is not installed or unavailable."
        )
    except subprocess.TimeoutExpired:
        raise DocumentProcessingError(
            "OCR timed out while processing a scanned PDF page."
        )
    except OSError:
        raise DocumentProcessingError(
            "Unable to execute Tesseract OCR for the scanned PDF page."
        )

    if completed.returncode != 0:
        raise DocumentProcessingError(
            "OCR failed while processing a scanned PDF page."
        )

    return completed.stdout.decode("utf-8", errors="replace").strip()


def _render_pdf_page_png_bytes(page: pymupdf.Page) -> bytes:
    """Render a PDF page to grayscale PNG bytes entirely in RAM."""
    zoom = settings.ocr_dpi / 72.0
    max_dim = max(page.rect.width * zoom, page.rect.height * zoom, 1.0)
    if max_dim > _MAX_OCR_PIXEL_DIMENSION:
        zoom *= _MAX_OCR_PIXEL_DIMENSION / max_dim

    matrix = pymupdf.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csGRAY, alpha=False)
    try:
        return pixmap.tobytes("png")
    finally:
        pixmap = None


def _page_may_contain_table(page: pymupdf.Page) -> bool:
    """Fast structural pre-check (<1 ms) to avoid running find_tables() on pure prose/callout pages."""
    try:
        drawings = page.get_drawings()
    except Exception:
        return False

    if not drawings:
        return False

    page_w = max(float(page.rect.width), 1.0)
    page_h = max(float(page.rect.height), 1.0)

    h_lines: set[int] = set()
    v_lines: set[int] = set()
    cell_rects: list[pymupdf.Rect] = []

    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is not None:
            w = float(rect.width)
            h = float(rect.height)
            # Small/medium boxes (exclude full-page frames and full-width single-column callouts).
            if 8.0 <= w < (page_w * 0.80) and 6.0 <= h < (page_h * 0.45):
                cell_rects.append(rect)

        for item in drawing.get("items", ()):
            if not item or item[0] != "l":
                continue
            p1, p2 = item[1], item[2]
            dx = abs(float(p1.x) - float(p2.x))
            dy = abs(float(p1.y) - float(p2.y))
            if dy < 2.0 and dx > 20.0:
                h_lines.add(round(float(p1.y) / 3.0))
            elif dx < 2.0 and dy > 10.0:
                v_lines.add(round(float(p1.x) / 3.0))

    if len(h_lines) >= 3 and len(v_lines) >= 3:
        return True

    if len(cell_rects) >= 4:
        # True table rows have horizontally side-by-side cells sharing a vertical band.
        for idx, r1 in enumerate(cell_rects):
            for r2 in cell_rects[idx + 1 :]:
                y_overlap = min(r1.y1, r2.y1) - max(r1.y0, r2.y0)
                if y_overlap > 4.0 and (r1.x1 <= r2.x0 + 6.0 or r2.x1 <= r1.x0 + 6.0):
                    return True

    return False


def _extract_pdf_table_lines(page: pymupdf.Page) -> tuple[list[str], set[str]]:
    """Extract structured PDF tables as pipe-delimited rows without duplicating raw cell lines."""
    if not _page_may_contain_table(page):
        return [], set()

    table_lines: list[str] = []
    cell_tokens: set[str] = set()

    try:
        found = page.find_tables()
    except Exception:
        return [], set()

    tables = getattr(found, "tables", None) or []
    for table in tables:
        try:
            rows = table.extract()
        except Exception:
            continue

        for row in rows:
            if not row:
                continue
            normalized_cells: list[str] = []
            for cell in row:
                cleaned_cell = clean_extracted_text(str(cell or "")).replace("\n", " ")
                normalized_cells.append(cleaned_cell)
                if cleaned_cell:
                    cell_tokens.add(cleaned_cell.lower())
            if any(normalized_cells):
                table_lines.append(" | ".join(normalized_cells))

    return table_lines, cell_tokens


def _extract_pdf(file_bytes: bytes | bytearray) -> list[dict]:
    """Extract text and structured tables from PDF pages with optional in-memory OCR fallback."""
    results: list[dict] = []
    tesseract_cmd: str | None = None
    tesseract_checked = False
    ocr_unavailable_pages = 0

    try:
        pdf = pymupdf.open(stream=file_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError):
        raise InvalidDocumentError("The PDF file is corrupted or unreadable.")

    try:
        if not pdf.is_pdf:
            raise UnsupportedFileTypeError(
                "File content is not a valid PDF document."
            )

        if pdf.needs_pass:
            raise InvalidDocumentError(
                "Password-protected PDF files are not supported."
            )

        if len(pdf) > settings.max_pdf_pages:
            raise DocumentLimitError(
                f"PDF exceeds the maximum limit of {settings.max_pdf_pages} pages."
            )

        for page_number, page in enumerate(pdf, start=1):
            raw_text = clean_extracted_text(page.get_text("text"))
            table_lines, table_cell_texts = _extract_pdf_table_lines(page)

            if table_lines:
                # Keep non-table prose while preserving structured row pairs ("Label | Value").
                prose_lines = [
                    line
                    for line in raw_text.splitlines()
                    if line.strip().lower() not in table_cell_texts
                ]
                combined_parts = [p for p in prose_lines if p.strip()]
                combined_parts.extend(table_lines)
                text = "\n".join(combined_parts).strip()
            else:
                text = raw_text

            needs_ocr = (
                settings.ocr_enabled
                and len(text) < settings.ocr_min_text_chars
                and bool(page.get_images(full=True))
            )

            if needs_ocr:
                if not tesseract_checked:
                    tesseract_cmd = _find_tesseract_executable()
                    tesseract_checked = True

                if not tesseract_cmd:
                    ocr_unavailable_pages += 1
                else:
                    png_bytes = _render_pdf_page_png_bytes(page)
                    ocr_text = clean_extracted_text(
                        _run_tesseract_ocr_in_memory(png_bytes, tesseract_cmd)
                    )

                    if ocr_text:
                        text = f"{text}\n{ocr_text}".strip() if text else ocr_text

            if text:
                results.append({
                    "location": f"Page {page_number}",
                    "text": text,
                })

        # Fail with 503 only when the document is genuinely scanned (no usable digital text
        # extracted anywhere) so normal PDFs with cover/diagram images still upload cleanly.
        if ocr_unavailable_pages > 0 and not results:
            raise OCRUnavailableError(
                "Scanned PDF detected, but Tesseract OCR is not installed. "
                "Install Tesseract OCR to extract text from scanned PDFs."
            )
    finally:
        pdf.close()

    return results


def _normalize_cell_text(raw_text: str) -> str:
    """Collapse internal line breaks and extra whitespace inside a table cell."""
    return " ".join(raw_text.split())


def _get_docx_heading_level(paragraph: Paragraph) -> int | None:
    """Return heading level (1-6) if paragraph is a heading or title, else None."""
    style = paragraph.style
    if style is not None and style.name:
        style_name = style.name.strip()
        if style_name.lower() == "title":
            return 1
        match = _HEADING_LEVEL_RE.match(style_name)
        if match:
            return max(1, min(int(match.group(1)), 6))

    p_pr = paragraph._p.find(qn("w:pPr"))
    if p_pr is not None:
        outline_lvl = p_pr.find(qn("w:outlineLvl"))
        if outline_lvl is not None:
            raw_val = outline_lvl.get(qn("w:val"))
            if raw_val is not None and raw_val.isdigit():
                level = int(raw_val) + 1
                if 1 <= level <= 9:
                    return min(level, 6)

    return None


def _extract_docx_table_lines(table: Table) -> list[str]:
    """Extract DOCX table rows as pipe-delimited lines, handling merged and nested cells."""
    lines: list[str] = []
    nested_lines: list[str] = []

    for row in table.rows:
        seen_tcs: set[int] = set()
        cells_text: list[str] = []

        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)

            cell_text = _normalize_cell_text(
                "\n".join(p.text for p in cell.paragraphs if p.text.strip())
            )
            cells_text.append(cell_text)

            for nested_table in cell.tables:
                nested_lines.extend(_extract_docx_table_lines(nested_table))

        if any(cells_text):
            lines.append(" | ".join(cells_text))

    lines.extend(nested_lines)
    return lines


def _extract_docx(file_bytes: bytes) -> list[dict]:
    """Extract DOCX headings, paragraphs, and tables in their original document order."""
    try:
        document = Document(BytesIO(file_bytes))
    except Exception:
        raise InvalidDocumentError("The DOCX file is corrupted or unreadable.")

    results: list[dict] = []
    current_location = "Document"
    current_parts: list[str] = []
    section_count = 0

    def flush_section() -> None:
        nonlocal current_parts
        text = "\n".join(current_parts).strip()
        if text:
            results.append({
                "location": current_location,
                "text": text,
            })
        current_parts = []

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            para_text = paragraph.text.strip()
            if not para_text:
                continue

            heading_level = _get_docx_heading_level(paragraph)
            if heading_level is not None:
                flush_section()
                section_count += 1
                current_location = f"Section {section_count}: {para_text}"
                current_parts.append(f"{'#' * heading_level} {para_text}")
            else:
                current_parts.append(para_text)

        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            table_lines = _extract_docx_table_lines(table)
            if table_lines:
                current_parts.append("\n".join(table_lines))

    flush_section()
    return results


def _extract_pptx_table_lines(table) -> list[str]:
    """Extract PPTX table rows as pipe-delimited lines, skipping merged continuations."""
    lines: list[str] = []

    for row in table.rows:
        seen_tcs: set[int] = set()
        cells_text: list[str] = []

        for cell in row.cells:
            if getattr(cell, "is_spanned", False):
                continue
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)
            cells_text.append(_normalize_cell_text(cell.text))

        if any(cells_text):
            lines.append(" | ".join(cells_text))

    return lines


def _extract_pptx_shape_parts(shapes) -> list[str]:
    """Recursively extract text and tables from shapes, including grouped shapes."""
    parts: list[str] = []

    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            parts.extend(_extract_pptx_shape_parts(shape.shapes))
            continue

        if shape.has_table:
            table_lines = _extract_pptx_table_lines(shape.table)
            if table_lines:
                parts.append("\n".join(table_lines))
            continue

        if shape.has_text_frame:
            text_lines = [
                paragraph.text.strip()
                for paragraph in shape.text_frame.paragraphs
                if paragraph.text.strip()
            ]
            if text_lines:
                parts.append("\n".join(text_lines))

    return parts


def _extract_pptx(file_bytes: bytes) -> list[dict]:
    """Extract PPTX slide text, tables, grouped shapes, and speaker notes."""
    try:
        presentation = Presentation(BytesIO(file_bytes))
    except Exception:
        raise InvalidDocumentError("The PPTX file is corrupted or unreadable.")

    slides = list(presentation.slides)
    if len(slides) > settings.max_slides:
        raise DocumentLimitError(
            f"Presentation exceeds the maximum limit of {settings.max_slides} slides."
        )

    results: list[dict] = []

    for slide_number, slide in enumerate(slides, start=1):
        parts = _extract_pptx_shape_parts(slide.shapes)

        if slide.has_notes_slide:
            try:
                notes_frame = slide.notes_slide.notes_text_frame
            except Exception:
                notes_frame = None

            if notes_frame is not None:
                notes_text = notes_frame.text.strip()
                if notes_text:
                    parts.append(f"[Speaker Notes]\n{notes_text}")

        text = "\n".join(parts).strip()
        if text:
            results.append({
                "location": f"Slide {slide_number}",
                "text": text,
            })

    return results


def extract_document(file_bytes: bytes | bytearray, filename: str) -> list[dict]:
    """Validate and extract text content from PDF, DOCX, or PPTX entirely in RAM."""
    safe_name = sanitize_filename(filename)
    extension = validate_extension(safe_name)
    detected_type = detect_file_type(file_bytes)

    if detected_type != extension:
        raise InvalidDocumentError(
            "File content does not match the file extension."
        )

    if detected_type == ".pdf":
        return _extract_pdf(file_bytes)
    if detected_type == ".docx":
        return _extract_docx(file_bytes)
    if detected_type == ".pptx":
        return _extract_pptx(file_bytes)

    raise UnsupportedFileTypeError("Only PDF, PPTX and DOCX files are supported.")
