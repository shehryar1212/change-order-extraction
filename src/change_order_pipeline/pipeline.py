from __future__ import annotations

from typing import Any

from .document import read_document
from .llm import extract_candidates
from .models import ChangeOrderResult
from .validation import build_result, build_result_with_trace


def _read_candidates(path: str) -> tuple[dict[str, Any], str]:
    text = read_document(path)
    candidates = extract_candidates(text)
    return candidates, text


def extract_file(path: str) -> tuple[ChangeOrderResult, list[str]]:
    candidates, text = _read_candidates(path)
    return build_result(candidates, text)


def extract_file_with_trace(
    path: str,
) -> tuple[ChangeOrderResult, list[str], dict[str, Any]]:
    candidates, text = _read_candidates(path)
    return build_result_with_trace(candidates, text)
