from io import BytesIO
import subprocess
import zipfile

import pytest

from app.core.config import settings
from app.services import document_parser
from app.services.document_parser import (
    OLE2_MAGIC,
    DocumentLimitError,
    DocumentProcessingError,
    InvalidDocumentError,
    OCRUnavailableError,
    UnsupportedFileTypeError,
    extract_document,
    sanitize_filename,
)


class TestFilenameSanitization:
    def test_strips_windows_and_posix_paths(self):
        assert sanitize_filename(r"C:\Users\alice\secret\report.pdf") == "report.pdf"
        assert sanitize_filename("../../etc/notes.docx") == "notes.docx"
        assert sanitize_filename("  slides.pptx  ") == "slides.pptx"

    @pytest.mark.parametrize("bad_name", ["", "   ", ".", "..", "bad\x00name.pdf", "bad\n.pdf"])
    def test_rejects_invalid_filenames(self, bad_name):
        with pytest.raises(InvalidDocumentError):
            sanitize_filename(bad_name)

    def test_rejects_overly_long_filename(self):
        with pytest.raises(InvalidDocumentError):
            sanitize_filename("a" * 256 + ".pdf")


class TestFileTypeValidation:
    @pytest.mark.parametrize("legacy_name", ["old.doc", "legacy.ppt", "UPPER.DOC", "Deck.PPT"])
    def test_rejects_legacy_extensions(self, legacy_name):
        with pytest.raises(UnsupportedFileTypeError, match=r"\.doc and \.ppt"):
            extract_document(b"anything", legacy_name)

    @pytest.mark.parametrize("renamed_name", ["fake.docx", "fake.pptx", "fake.pdf"])
    def test_rejects_renamed_ole2_legacy_files(self, renamed_name):
        ole2_payload = OLE2_MAGIC + b"\x00" * 512
        with pytest.raises(UnsupportedFileTypeError, match=r"\.doc and \.ppt"):
            extract_document(ole2_payload, renamed_name)

    def test_rejects_text_renamed_as_pdf(self):
        with pytest.raises(UnsupportedFileTypeError):
            extract_document(b"Just plain text, not a PDF.", "fake.pdf")

    def test_rejects_text_renamed_as_docx(self):
        with pytest.raises(UnsupportedFileTypeError):
            extract_document(b"Just plain text, not a DOCX.", "fake.docx")

    def test_rejects_docx_renamed_as_pptx(self, make_docx_bytes):
        docx_bytes = make_docx_bytes()
        with pytest.raises(InvalidDocumentError, match="does not match"):
            extract_document(docx_bytes, "actually_docx.pptx")

    def test_rejects_pptx_renamed_as_docx(self, make_pptx_bytes):
        pptx_bytes = make_pptx_bytes()
        with pytest.raises(InvalidDocumentError, match="does not match"):
            extract_document(pptx_bytes, "actually_pptx.docx")

    def test_rejects_pdf_renamed_as_docx(self, make_pdf_bytes):
        pdf_bytes = make_pdf_bytes(["Hello"])
        with pytest.raises(InvalidDocumentError, match="does not match"):
            extract_document(pdf_bytes, "actually_pdf.docx")

    def test_rejects_generic_zip_renamed_as_docx(self, make_zip_bytes):
        zip_bytes = make_zip_bytes({"hello.txt": b"world"})
        with pytest.raises(UnsupportedFileTypeError):
            extract_document(zip_bytes, "archive.docx")

    def test_rejects_corrupted_pdf_with_valid_header(self):
        with pytest.raises(InvalidDocumentError):
            extract_document(b"%PDF-1.7\nnot actually valid pdf objects", "broken.pdf")

    def test_rejects_password_protected_pdf(self, make_pdf_bytes):
        encrypted = make_pdf_bytes(["Secret page"], password="secret")
        with pytest.raises(InvalidDocumentError, match="Password-protected"):
            extract_document(encrypted, "locked.pdf")

    def test_rejects_empty_file(self):
        with pytest.raises(InvalidDocumentError, match="Empty file"):
            extract_document(b"", "empty.pdf")


class TestLimitsAndZipBombProtection:
    def test_pdf_page_limit(self, make_pdf_bytes, monkeypatch):
        monkeypatch.setattr(settings, "max_pdf_pages", 2)
        pdf_bytes = make_pdf_bytes(["Page 1", "Page 2", "Page 3"])
        with pytest.raises(DocumentLimitError, match="2 pages"):
            extract_document(pdf_bytes, "too_many.pdf")

    def test_pptx_slide_limit(self, make_pptx_bytes, monkeypatch):
        monkeypatch.setattr(settings, "max_slides", 2)
        pptx_bytes = make_pptx_bytes(slide_count=3, include_notes=False, include_group=False)
        with pytest.raises(DocumentLimitError, match="2 slides"):
            extract_document(pptx_bytes, "too_many.pptx")

    def test_zip_entry_count_limit(self, make_zip_bytes, monkeypatch):
        monkeypatch.setattr(settings, "max_zip_entries", 5)
        entries = {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<document/>",
        }
        for idx in range(5):
            entries[f"word/extra_{idx}.xml"] = b"<x/>"
        zip_bytes = make_zip_bytes(entries)
        with pytest.raises(DocumentLimitError, match="entries"):
            extract_document(zip_bytes, "many_entries.docx")

    def test_zip_unzipped_size_limit_blocks_bomb(self, make_zip_bytes, monkeypatch):
        monkeypatch.setattr(settings, "max_unzipped_mb", 1)
        big_xml = b"A" * (2 * 1024 * 1024)
        zip_bytes = make_zip_bytes({
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": big_xml,
        })
        assert len(zip_bytes) < 50_000  # Confirm payload is tiny compressed
        with pytest.raises(DocumentLimitError, match="1 MB|compression"):
            extract_document(zip_bytes, "bomb.docx")

    def test_zip_compression_ratio_limit(self, make_zip_bytes, monkeypatch):
        monkeypatch.setattr(settings, "max_unzipped_mb", 50)
        monkeypatch.setattr(settings, "max_zip_compression_ratio", 50)
        compressible_xml = b"A" * (2 * 1024 * 1024)
        zip_bytes = make_zip_bytes({
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": compressible_xml,
        })
        with pytest.raises(DocumentLimitError, match="compression"):
            extract_document(zip_bytes, "ratio_bomb.docx")

    def test_rejects_spoofed_corrupt_zip(self):
        buf = BytesIO()
        with zipfile.ZipFile(buf, mode="w") as zf:
            zf.writestr("[Content_Types].xml", b"<Types/>")
            zf.writestr("word/document.xml", b"<document/>")
        corrupted = buf.getvalue()[:-12]
        with pytest.raises(InvalidDocumentError):
            extract_document(corrupted, "corrupt.docx")


class TestDocumentExtraction:
    def test_extracts_multipage_pdf(self, make_pdf_bytes):
        pdf_bytes = make_pdf_bytes(["First page content.", "Second page content."])
        result = extract_document(pdf_bytes, "notes.pdf")
        assert len(result) == 2
        assert result[0]["location"] == "Page 1"
        assert "First page content." in result[0]["text"]
        assert result[1]["location"] == "Page 2"
        assert "Second page content." in result[1]["text"]

    def test_extracts_docx_headings_paragraphs_and_tables_in_order(self, make_docx_bytes):
        docx_bytes = make_docx_bytes()
        result = extract_document(docx_bytes, "spec.docx")

        assert len(result) == 2
        assert result[0]["location"] == "Section 1: Introduction"
        assert result[1]["location"] == "Section 2: Details"

        sec1 = result[0]["text"]
        pos_heading = sec1.index("# Introduction")
        pos_before = sec1.index("First paragraph before table.")
        pos_table = sec1.index("Header A | Header B")
        pos_multiline = sec1.index("Cell 1 Line 2 | Value 1")
        pos_merged = sec1.index("Merged row note")
        pos_after = sec1.index("Paragraph after table.")

        assert pos_heading < pos_before < pos_table < pos_multiline < pos_merged < pos_after
        # Merged cell text should appear only once in that row
        assert sec1.count("Merged row note") == 1
        assert "## Details" in result[1]["text"]
        assert "Second section body text." in result[1]["text"]

    def test_extracts_pptx_text_tables_groups_and_speaker_notes(self, make_pptx_bytes):
        pptx_bytes = make_pptx_bytes(slide_count=2, include_notes=True, include_group=True)
        result = extract_document(pptx_bytes, "deck.pptx")

        assert len(result) == 2
        slide1 = result[0]["text"]
        assert result[0]["location"] == "Slide 1"
        assert "Slide 1 Title" in slide1
        assert "Metric | Score" in slide1
        assert "Accuracy Top-1 | 95%" in slide1
        assert "Grouped shape text" in slide1
        assert "[Speaker Notes]" in slide1
        assert "Presenter speaker note content" in slide1

        assert result[1]["location"] == "Slide 2"
        assert "Slide 2 Title" in result[1]["text"]


class TestScannedPdfOCR:
    def test_scanned_pdf_raises_clear_error_when_tesseract_missing(
        self, make_scanned_pdf_bytes, monkeypatch
    ):
        monkeypatch.setattr(document_parser, "_find_tesseract_executable", lambda: None)
        pdf_bytes = make_scanned_pdf_bytes("HELLO SCAN")
        with pytest.raises(OCRUnavailableError, match="Tesseract OCR is not installed"):
            extract_document(pdf_bytes, "scan.pdf")

    def test_scanned_pdf_runs_tesseract_in_memory_via_stdin_stdout(
        self, make_scanned_pdf_bytes, monkeypatch
    ):
        captured = {}

        def fake_run(args, input, capture_output, timeout, check):
            captured["args"] = args
            captured["input_len"] = len(input)
            captured["is_png"] = input.startswith(b"\x89PNG\r\n\x1a\n")
            return subprocess.CompletedProcess(
                args=args,
                returncode=0,
                stdout=b"Extracted scanned invoice text\n",
                stderr=b"",
            )

        monkeypatch.setattr(document_parser, "_find_tesseract_executable", lambda: "tesseract")
        monkeypatch.setattr(document_parser.subprocess, "run", fake_run)

        pdf_bytes = make_scanned_pdf_bytes(include_digital_page=True)
        result = extract_document(pdf_bytes, "mixed_scan.pdf")

        assert captured["args"][:3] == ["tesseract", "stdin", "stdout"]
        assert captured["is_png"] is True
        assert captured["input_len"] > 0
        assert len(result) == 2
        assert "native digital PDF text" in result[0]["text"]
        assert result[1]["location"] == "Page 2"
        assert result[1]["text"] == "Extracted scanned invoice text"

    def test_ocr_failure_does_not_leak_stderr(self, make_scanned_pdf_bytes, monkeypatch):
        def fake_run(args, input, capture_output, timeout, check):
            return subprocess.CompletedProcess(
                args=args,
                returncode=1,
                stdout=b"",
                stderr=b"SECRET_INTERNAL_PATH_AND_DOC_TEXT",
            )

        monkeypatch.setattr(document_parser, "_find_tesseract_executable", lambda: "tesseract")
        monkeypatch.setattr(document_parser.subprocess, "run", fake_run)

        pdf_bytes = make_scanned_pdf_bytes()
        with pytest.raises(DocumentProcessingError) as exc_info:
            extract_document(pdf_bytes, "scan.pdf")

        assert "SECRET_INTERNAL_PATH_AND_DOC_TEXT" not in str(exc_info.value)

    def test_ocr_timeout_returns_safe_error(self, make_scanned_pdf_bytes, monkeypatch):
        def fake_run(args, input, capture_output, timeout, check):
            raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)

        monkeypatch.setattr(document_parser, "_find_tesseract_executable", lambda: "tesseract")
        monkeypatch.setattr(document_parser.subprocess, "run", fake_run)

        pdf_bytes = make_scanned_pdf_bytes()
        with pytest.raises(DocumentProcessingError, match="timed out"):
            extract_document(pdf_bytes, "scan.pdf")
