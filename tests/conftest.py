from io import BytesIO
import zipfile

from docx import Document
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches
import pymupdf
import pytest


@pytest.fixture
def make_pdf_bytes():
    def _build(pages: list[str], password: str | None = None) -> bytes:
        pdf = pymupdf.open()
        try:
            for page_text in pages:
                page = pdf.new_page()
                if page_text:
                    page.insert_text((72, 72), page_text)

            save_kwargs = {}
            if password:
                save_kwargs = {
                    "encryption": pymupdf.PDF_ENCRYPT_AES_256,
                    "user_pw": password,
                    "owner_pw": password,
                }
            return pdf.tobytes(**save_kwargs)
        finally:
            pdf.close()

    return _build


@pytest.fixture
def make_scanned_pdf_bytes():
    def _build(text_to_draw: str = "SCANNED OCR TEXT", include_digital_page: bool = False) -> bytes:
        pdf = pymupdf.open()
        try:
            if include_digital_page:
                digital_page = pdf.new_page()
                digital_page.insert_text((72, 72), "This is native digital PDF text on page one.")

            image = Image.new("RGB", (600, 160), color="white")
            draw = ImageDraw.Draw(image)
            draw.text((20, 60), text_to_draw, fill="black")

            img_buf = BytesIO()
            image.save(img_buf, format="PNG")

            scan_page = pdf.new_page(width=600, height=200)
            scan_page.insert_image(scan_page.rect, stream=img_buf.getvalue())
            return pdf.tobytes()
        finally:
            pdf.close()

    return _build


@pytest.fixture
def make_docx_bytes():
    def _build() -> bytes:
        doc = Document()
        doc.add_heading("Introduction", level=1)
        doc.add_paragraph("First paragraph before table.")

        table = doc.add_table(rows=3, cols=2)
        table.cell(0, 0).text = "Header A"
        table.cell(0, 1).text = "Header B"
        table.cell(1, 0).text = "Cell 1\nLine 2"
        table.cell(1, 1).text = "Value 1"
        merged = table.cell(2, 0).merge(table.cell(2, 1))
        merged.text = "Merged row note"

        doc.add_paragraph("Paragraph after table.")
        doc.add_heading("Details", level=2)
        doc.add_paragraph("Second section body text.")

        buf = BytesIO()
        doc.save(buf)
        return buf.getvalue()

    return _build


@pytest.fixture
def make_pptx_bytes():
    def _build(slide_count: int = 1, include_notes: bool = True, include_group: bool = True) -> bytes:
        prs = Presentation()
        blank_layout = prs.slide_layouts[6]

        for idx in range(1, slide_count + 1):
            slide = prs.slides.add_slide(blank_layout)

            textbox = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(6), Inches(1))
            textbox.text_frame.text = f"Slide {idx} Title"

            if idx == 1:
                table_shape = slide.shapes.add_table(2, 2, Inches(0.5), Inches(1.5), Inches(5), Inches(1.5))
                table = table_shape.table
                table.cell(0, 0).text = "Metric"
                table.cell(0, 1).text = "Score"
                table.cell(1, 0).text = "Accuracy\nTop-1"
                table.cell(1, 1).text = "95%"

                if include_group:
                    group = slide.shapes.add_group_shape()
                    grouped_box = group.shapes.add_textbox(
                        Inches(0.5), Inches(3.5), Inches(4), Inches(1)
                    )
                    grouped_box.text_frame.text = "Grouped shape text"

                if include_notes:
                    notes_slide = slide.notes_slide
                    notes_slide.notes_text_frame.text = "Presenter speaker note content"

        buf = BytesIO()
        prs.save(buf)
        return buf.getvalue()

    return _build


@pytest.fixture
def make_zip_bytes():
    def _build(entries: dict[str, bytes]) -> bytes:
        buf = BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, content in entries.items():
                zf.writestr(name, content)
        return buf.getvalue()

    return _build
