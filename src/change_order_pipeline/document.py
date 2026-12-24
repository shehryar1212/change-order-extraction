from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import TesseractNotFoundError


class DocumentReadError(ValueError):
    """Raised when the source document cannot be read safely."""


def _find_tesseract_executable() -> str | None:
    configured = os.environ.get("TESSERACT_CMD", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        return str(candidate) if candidate.is_file() else None

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    candidates: list[Path] = []
    program_files = os.environ.get("PROGRAMFILES")
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)")
    local_app_data = os.environ.get("LOCALAPPDATA")

    if program_files:
        candidates.append(Path(program_files) / "Tesseract-OCR" / "tesseract.exe")
    if program_files_x86:
        candidates.append(Path(program_files_x86) / "Tesseract-OCR" / "tesseract.exe")
    if local_app_data:
        candidates.append(
            Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe"
        )

    candidates.extend(
        [
            Path("/usr/bin/tesseract"),
            Path("/usr/local/bin/tesseract"),
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _configure_tesseract() -> None:
    executable = _find_tesseract_executable()
    if executable is None:
        raise DocumentReadError(
            "Tesseract OCR is unavailable. Install Tesseract and add it to PATH, "
            "or set TESSERACT_CMD to the full tesseract executable path."
        )
    pytesseract.pytesseract.tesseract_cmd = executable


def _ocr_page(page: object, page_number: int) -> str:
    _configure_tesseract()

    try:
        matrix = pymupdf.Matrix(300 / 72, 300 / 72)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pixmap.tobytes("png")
        with io.BytesIO(png_bytes) as stream, Image.open(stream) as image:
            image.load()
            text = pytesseract.image_to_string(image)
        return text
    except TesseractNotFoundError as exc:
        raise DocumentReadError(
            "Tesseract OCR is unavailable or could not be started. "
            "Verify the Tesseract installation and TESSERACT_CMD setting."
        ) from exc
    except DocumentReadError:
        raise
    except Exception as exc:
        raise DocumentReadError(
            f"OCR failed while reading PDF page {page_number}: {exc}"
        ) from exc


def _read_pdf(file_path: Path) -> str:
    try:
        pdf = pymupdf.open(file_path)
    except Exception as exc:
        raise DocumentReadError(f"Could not read PDF '{file_path}': {exc}") from exc

    try:
        if getattr(pdf, "is_encrypted", False):
            raise DocumentReadError(
                f"PDF '{file_path}' is encrypted and requires a password."
            )

        page_count = getattr(pdf, "page_count", None)
        if page_count is None:
            page_count = len(pdf)
        if page_count == 0:
            raise DocumentReadError(f"PDF '{file_path}' contains no pages.")

        extracted_pages: list[str] = []
        ocr_attempted = False

        for index in range(page_count):
            try:
                page = pdf.load_page(index)
                selectable_text = page.get_text("text", sort=True)
            except Exception as exc:
                raise DocumentReadError(
                    f"Could not read PDF page {index + 1}: {exc}"
                ) from exc

            if selectable_text and selectable_text.strip():
                extracted_pages.append(selectable_text.strip())
                continue

            ocr_attempted = True
            ocr_text = _ocr_page(page, index + 1)
            if ocr_text and ocr_text.strip():
                extracted_pages.append(ocr_text.strip())

        text = "\n".join(part for part in extracted_pages if part.strip()).strip()
        if not text:
            if ocr_attempted:
                raise DocumentReadError(
                    "OCR returned no usable text from the PDF. "
                    "The document may be blank, unreadable, or require a different OCR language."
                )
            raise DocumentReadError(
                f"PDF '{file_path}' contains no usable text or readable pages."
            )
        return text
    finally:
        pdf.close()


def read_document(path: str | Path) -> str:
    """Read UTF-8 text or extract text from a PDF with automatic OCR fallback."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise DocumentReadError(f"Input file does not exist or is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(file_path)

    if suffix in {".txt", ".md"}:
        try:
            text = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentReadError("Text input must be UTF-8 encoded.") from exc
        except OSError as exc:
            raise DocumentReadError(f"Could not read text input '{file_path}': {exc}") from exc
        if not text.strip():
            raise DocumentReadError("Input document is empty.")
        return text

    raise DocumentReadError(
        f"Unsupported file type '{suffix}'. Supported extensions: .pdf, .txt, .md"
    )
