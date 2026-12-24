from pathlib import Path

import pymupdf
import pytest

import change_order_pipeline.document as document_module
from change_order_pipeline.document import DocumentReadError, read_document


def _save_pdf(path: Path, pages: list[str]) -> None:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


def test_reads_utf8_text(tmp_path: Path):
    source = tmp_path / "change.txt"
    source.write_text("Change Order No.: CO-1", encoding="utf-8")
    assert "CO-1" in read_document(source)


def test_reads_markdown(tmp_path: Path):
    source = tmp_path / "change.md"
    source.write_text("# Change Order\nCO-42", encoding="utf-8")
    assert "CO-42" in read_document(source)


def test_rejects_unsupported_file_type(tmp_path: Path):
    source = tmp_path / "change.docx"
    source.write_bytes(b"not a docx")
    with pytest.raises(DocumentReadError, match="Unsupported file type"):
        read_document(source)


def test_rejects_empty_text(tmp_path: Path):
    source = tmp_path / "empty.txt"
    source.write_text("  ", encoding="utf-8")
    with pytest.raises(DocumentReadError, match="empty"):
        read_document(source)


def test_missing_pdf_path(tmp_path: Path):
    source = tmp_path / "missing.pdf"
    with pytest.raises(DocumentReadError, match="does not exist"):
        read_document(source)


def test_invalid_pdf(tmp_path: Path):
    source = tmp_path / "invalid.pdf"
    source.write_text("not a PDF", encoding="utf-8")
    with pytest.raises(DocumentReadError, match="Could not read PDF"):
        read_document(source)


def test_reads_normal_text_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "normal.pdf"
    _save_pdf(source, ["Change Order CO-100\nAmount: $25,000"])

    def unexpected_ocr(*args, **kwargs):
        raise AssertionError("OCR should not run for a text-based PDF")

    monkeypatch.setattr(document_module, "_ocr_page", unexpected_ocr)

    text = read_document(source)
    assert "CO-100" in text
    assert "$25,000" in text


def test_reads_scanned_pdf_with_mocked_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "scanned.pdf"
    _save_pdf(source, [""])
    ocr_calls: list[int] = []

    def mock_ocr(page, page_number: int) -> str:
        ocr_calls.append(page_number)
        return "Change Order CO-SCAN\nAmount: $12,500"

    monkeypatch.setattr(document_module, "_ocr_page", mock_ocr)

    text = read_document(source)
    assert "CO-SCAN" in text
    assert ocr_calls == [1]


def test_reads_mixed_pdf_ocr_only_for_scanned_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "mixed.pdf"
    _save_pdf(source, ["Project: Riverside Plaza", ""])
    ocr_calls: list[int] = []

    def mock_ocr(page, page_number: int) -> str:
        ocr_calls.append(page_number)
        return "Change Order CO-MIXED"

    monkeypatch.setattr(document_module, "_ocr_page", mock_ocr)

    text = read_document(source)
    assert "Riverside Plaza" in text
    assert "CO-MIXED" in text
    assert ocr_calls == [2]


def test_rejects_empty_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "empty.pdf"
    source.write_bytes(b"placeholder")

    class EmptyPdf:
        page_count = 0

        def close(self):
            pass

    monkeypatch.setattr(pymupdf, "open", lambda path: EmptyPdf())

    with pytest.raises(DocumentReadError, match="no pages"):
        read_document(source)


def test_rejects_encrypted_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "encrypted.pdf"
    source.write_bytes(b"placeholder")

    class EncryptedPdf:
        is_encrypted = True

        def close(self):
            pass

    monkeypatch.setattr(pymupdf, "open", lambda path: EncryptedPdf())

    with pytest.raises(DocumentReadError, match="encrypted"):
        read_document(source)


def test_rejects_when_tesseract_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "scanned.pdf"
    _save_pdf(source, [""])
    monkeypatch.setattr(document_module, "_find_tesseract_executable", lambda: None)

    with pytest.raises(DocumentReadError, match="Tesseract OCR is unavailable"):
        read_document(source)


def test_rejects_ocr_returning_empty_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "blank_scan.pdf"
    _save_pdf(source, [""])
    monkeypatch.setattr(document_module, "_ocr_page", lambda page, page_number: "  ")

    with pytest.raises(DocumentReadError, match="OCR returned no usable text"):
        read_document(source)


def test_reports_ocr_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "broken_scan.pdf"
    _save_pdf(source, [""])

    def failing_ocr(page, page_number: int) -> str:
        raise document_module.DocumentReadError(
            f"OCR failed while reading PDF page {page_number}: test failure"
        )

    monkeypatch.setattr(document_module, "_ocr_page", failing_ocr)

    with pytest.raises(DocumentReadError, match="OCR failed"):
        read_document(source)
