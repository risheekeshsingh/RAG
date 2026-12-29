import pymupdf
import pytest

from app.services.chunker import chunk_document
from app.services.document_parser import extract_document
from app.services.embedding_service import embed_query, embed_texts
from app.services.session_store import ChunkRecord, DocumentRecord, SessionStore
from app.services.text_normalization import (
    clean_extracted_text,
    expand_query_tokens,
    score_bm25_hybrid,
    tokenize_for_bm25,
)
from app.services.vector_store import add_document_to_session, search_session


def _build_synthetic_medical_pdf() -> bytes:
    pdf = pymupdf.open()

    p1 = pdf.new_page()
    p1.insert_text((60, 60), "CITY  GENERAL   HOSPITAL  -  INPATIENT  SUMMARY")
    p1.insert_text((60, 95), "Patient   Name:    Aarav   Deshmukh")
    p1.insert_text((60, 118), "Age / Sex:   42   Years  /  Male")
    p1.insert_text((60, 141), "DOB:   14-03-1984       MRN:  MRN-4082")
    p1.insert_text((60, 164), "Admission   Date:  08/11/2026")
    p1.insert_text((60, 195), "Residential   Address:")
    p1.insert_text((60, 214), "42  MG  Road,  Indiranagar,")
    p1.insert_text((60, 232), "Bengaluru  560038,  Karnataka")
    p1.insert_text((60, 265), "Attending  Physician:   Dr.  Priya  Nair")
    p1.insert_text((60, 295), "Primary  medi-")
    p1.insert_text((60, 312), "cal  complaint:  persistent  fever  and  fatigue.")

    p2 = pdf.new_page()
    p2.insert_text((60, 60), "LABORATORY AND CLINICAL RECORD")
    rows = [
        ("Parameter", "Value", "Reference"),
        ("Blood Group", "O+", "N/A"),
        ("Allergies", "Penicillin", "None"),
        ("Hemoglobin", "13.8 g/dL", "13.5 - 17.5"),
        ("Diagnosis", "Acute viral fever", "Resolved"),
    ]
    x_cols = [60, 220, 390, 520]
    for r_idx, row in enumerate(rows):
        y = 85 + r_idx * 28
        for c_idx, val in enumerate(row):
            rect = pymupdf.Rect(x_cols[c_idx], y, x_cols[c_idx + 1], y + 28)
            p2.draw_rect(rect)
            p2.insert_text((rect.x0 + 6, rect.y0 + 18), val)

    p3 = pdf.new_page()
    p3.insert_text((60, 60), "HOSPITAL VISITING HOURS AND BILLING POLICY")
    p3.insert_text((60, 95), "Visiting hours are 10:00 AM to 6:00 PM daily for all general wards.")
    p3.insert_text((60, 120), "Parking fees apply after the first two hours in the basement garage.")

    raw = pdf.tobytes()
    pdf.close()
    return raw


class TestTextNormalizationAndSafety:
    def test_clean_extracted_text_fixes_artifacts_without_corrupting_names_or_ids(self):
        raw = (
            "Patient\u00a0\u00a0 Name:\t  Aarav   Deshmukh\n"
            "DOB: 14-03-1984   MRN:\u200b MRN-\n4082\n"
            "Primary medi-\ncal \ufb01nding: persistent\nfever in ward."
        )
        cleaned = clean_extracted_text(raw)
        assert "Patient Name: Aarav Deshmukh" in cleaned
        assert "14-03-1984" in cleaned
        assert "MRN-\n4082" in cleaned  # Code hyphenation is NOT blindly stripped
        assert "medical finding: persistent fever in ward." in cleaned

    def test_tokenization_preserves_ids_dates_and_handles_plurals(self):
        tokens = tokenize_for_bm25("Patients MRN-4082 DOB 14-03-1984 Allergies Diagnoses", remove_stopwords=True)
        assert "patient" in tokens
        assert "mrn-4082" in tokens
        assert "4082" in tokens
        assert "14-03-1984" in tokens
        assert "allergy" in tokens
        assert "diagnosis" in tokens

    def test_expand_query_tokens_adds_safe_synonyms(self):
        primary, synonyms = expand_query_tokens(tokenize_for_bm25("patient dob", remove_stopwords=True))
        assert "patient" in primary
        assert "dob" in primary
        assert "birth" in synonyms
        assert "name" in synonyms

    def test_bm25_fuzzy_handles_typos_without_matching_wrong_ids(self):
        docs = [
            "Patient Name: Aarav Deshmukh. Allergies: Penicillin. ID: MRN-4082.",
            "Patient Name: Rohan Mehta. Allergies: None. ID: MRN-4083.",
        ]
        # Typo query matches correct doc
        scores_typo, _, _ = score_bm25_hybrid("patnt nmae penicillin", docs)
        assert scores_typo[0] > scores_typo[1]
        assert scores_typo[0] > 0

        # Exact ID query must NOT fuzzy-match MRN-4083
        scores_id, _, boosts_id = score_bm25_hybrid("MRN-4082", docs)
        assert scores_id[0] > 0
        assert boosts_id[0] > boosts_id[1]
        assert boosts_id[1] == 0.0


class TestHybridRetrievalAndLosslessPdfExtraction:
    def test_pdf_extraction_cleans_spacing_rejoins_hyphenation_and_extracts_tables(self):
        extracted = extract_document(_build_synthetic_medical_pdf(), "medical.pdf")
        assert len(extracted) == 3
        p1 = extracted[0]["text"]
        p2 = extracted[1]["text"]

        assert "Patient Name: Aarav Deshmukh" in p1
        assert "DOB: 14-03-1984" in p1
        assert "MRN-4082" in p1
        assert "medical complaint:" in p1
        # Drawn table extracted as structured pipe rows
        assert "Blood Group | O+" in p2
        assert "Allergies | Penicillin" in p2

    def test_lossless_chunking_and_hybrid_query_variations_rank_page_1_first(self):
        extracted = extract_document(_build_synthetic_medical_pdf(), "medical.pdf")
        chunks = chunk_document(extracted, document_id="med-1", filename="medical.pdf")

        # Verify exact original casing, IDs, and dates were NOT destroyed by WordPiece decode
        assert any("Aarav Deshmukh" in c.text for c in chunks)
        assert any("MRN-4082" in c.text for c in chunks)
        assert any("14-03-1984" in c.text for c in chunks)
        assert any("medical complaint" in c.text for c in chunks)

        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()
        embs = embed_texts([c.text for c in chunks])
        add_document_to_session(
            sess,
            DocumentRecord("med-1", "medical.pdf", len(extracted), len(chunks)),
            chunks,
            embs,
        )

        queries = [
            ("Name of patients", "Page 1"),
            ("Name of patient", "Page 1"),
            ("What is the patient's name?", "Page 1"),
            ("Who is the patient?", "Page 1"),
            ("Identify the patient.", "Page 1"),
            ("Patient full name", "Page 1"),
            ("patnt nmae", "Page 1"),
            ("age and sex", "Page 1"),
            ("admission date", "Page 1"),
            ("attending physician", "Page 1"),
            ("medical complaint", "Page 1"),
            ("DOB", "Page 1"),
            ("MRN-4082", "Page 1"),
            ("blood group", "Page 2"),
            ("alergies", "Page 2"),
            ("diagnoses", "Page 2"),
        ]

        for query, expected_loc in queries:
            q_emb = embed_query(query)
            hits = search_session(sess, q_emb, top_k=3, query_text=query)
            assert hits, f"No hits returned for {query!r}"
            assert hits[0]["location"] == expected_loc, (
                f"Query {query!r} expected {expected_loc}, got {hits[0]['location']} (score={hits[0]['score']})"
            )

    def test_hybrid_search_keeps_unrelated_query_low_score(self):
        import numpy as np

        store = SessionStore(ttl_seconds=1800)
        sess = store.create_session()
        c = ChunkRecord("c1", "d1", "py.pdf", "Page 1", 0, 6, "Python FastAPI backend guide.")
        add_document_to_session(
            sess,
            DocumentRecord("d1", "py.pdf", 1, 1),
            [c],
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
        hits = search_session(
            sess,
            np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
            top_k=3,
            query_text="orbit of Mars planet",
        )
        assert hits[0]["score"] == 0.0
