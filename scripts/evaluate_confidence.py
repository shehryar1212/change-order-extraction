from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH_PATH = Path("samples") / "evaluation" / "ground_truth.json"
OUTPUT_DIRECTORY = Path("samples") / "output"

FIELDS = (
    "project_name",
    "contract_number",
    "change_order_number",
    "date",
    "requested_by",
    "description",
    "amount",
    "schedule_impact_days",
    "approval_status",
)
NUMERIC_FIELDS = {"amount", "schedule_impact_days"}
_NUMERIC_TEXT = re.compile(
    r"^(?P<sign>[+-])?\s*\$?\s*"
    r"(?P<number>(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)$"
)
_DATE_FORMATS = (
    "%B %d, %Y",
    "%b %d, %Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%Y-%m-%d",
    "%d %B %Y",
    "%d %b %Y",
)
BUCKETS = (
    ("<0.50", 0.0, 0.50),
    ("0.50-0.59", 0.50, 0.60),
    ("0.60-0.69", 0.60, 0.70),
    ("0.70-0.79", 0.70, 0.80),
    ("0.80-0.89", 0.80, 0.90),
    ("0.90-1.00", 0.90, 1.01),
)


@dataclass(frozen=True)
class FieldEvaluation:
    document_id: str
    field: str
    confidence: float
    correct: bool


def _collapse_whitespace(value: str) -> str:
    return " ".join(value.split())


def _normalized_date(value: str) -> str | None:
    normalized = _collapse_whitespace(value)
    try:
        return date.fromisoformat(normalized).isoformat()
    except ValueError:
        pass

    try:
        return datetime.fromisoformat(normalized.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        pass

    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(normalized, date_format).date().isoformat()
        except ValueError:
            continue
    return None


def _normalized_number(value: Any) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        match = _NUMERIC_TEXT.fullmatch(value.strip())
        if not match:
            return None
        sign = "-" if match.group("sign") == "-" else ""
        text = sign + match.group("number").replace(",", "")
    elif isinstance(value, (int, float, Decimal)):
        text = str(value)
    else:
        return None

    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def values_match(field: str, predicted: Any, expected: Any) -> bool:
    if field not in FIELDS:
        raise ValueError(f"Unknown evaluation field: {field}")
    if predicted is None or expected is None:
        return predicted is None and expected is None

    if field in NUMERIC_FIELDS:
        predicted_number = _normalized_number(predicted)
        expected_number = _normalized_number(expected)
        return (
            predicted_number is not None
            and expected_number is not None
            and predicted_number == expected_number
        )

    if not isinstance(predicted, str) or not isinstance(expected, str):
        return False
    if field == "date":
        predicted_date = _normalized_date(predicted)
        expected_date = _normalized_date(expected)
        if predicted_date is not None and expected_date is not None:
            return predicted_date == expected_date
    return _collapse_whitespace(predicted) == _collapse_whitespace(expected)


def validate_confidence(value: Any, context: str = "confidence") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{context} must be a number between 0 and 1")
    try:
        score = float(value)
    except OverflowError as exc:
        raise ValueError(f"{context} must be between 0 and 1") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"{context} must be between 0 and 1")
    return score


def confidence_bucket(confidence: Any) -> str:
    score = validate_confidence(confidence)
    for label, lower, upper in BUCKETS:
        if lower <= score < upper:
            return label
    raise ValueError(f"Confidence {score} does not fit an evaluation bucket")


def brier_score(confidences: Sequence[float], outcomes: Sequence[bool | int]) -> float | None:
    if len(confidences) != len(outcomes):
        raise ValueError("Confidences and outcomes must have the same length")
    if not confidences:
        return None

    squared_errors = []
    for index, (confidence, outcome) in enumerate(zip(confidences, outcomes)):
        score = validate_confidence(confidence, f"confidence at index {index}")
        if outcome not in (False, True, 0, 1):
            raise ValueError(f"Outcome at index {index} must be binary")
        squared_errors.append((score - int(outcome)) ** 2)
    return sum(squared_errors) / len(squared_errors)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _load_ground_truth(path: Path) -> list[dict[str, Any]]:
    dataset = _read_json(path)
    if not isinstance(dataset, dict) or not isinstance(dataset.get("documents"), list):
        raise TypeError(f"{path} must contain a documents array")

    documents = dataset["documents"]
    seen_ids: set[str] = set()
    seen_outputs: set[str] = set()
    for index, document in enumerate(documents):
        context = f"ground-truth document at index {index}"
        if not isinstance(document, dict):
            raise TypeError(f"{context} must be an object")
        document_id = document.get("id")
        output_file = document.get("output_file")
        expected = document.get("expected")
        if not isinstance(document_id, str):
            raise TypeError(f"{context} id must be a string")
        if not document_id:
            raise ValueError(f"{context} needs a non-empty id")
        if document_id in seen_ids:
            raise ValueError(f"Duplicate ground-truth document id: {document_id}")
        if not isinstance(output_file, str):
            raise TypeError(f"{context} output_file must be a string")
        if not output_file.endswith(".json") or "/" in output_file or "\\" in output_file:
            raise ValueError(f"{context} needs an output_file basename ending in .json")
        if output_file in seen_outputs:
            raise ValueError(f"Duplicate ground-truth output file: {output_file}")
        if not isinstance(expected, dict):
            raise TypeError(f"{context} expected values must be an object")
        if set(expected) != set(FIELDS):
            raise ValueError(f"{context} expected values must contain exactly the nine fields")
        seen_ids.add(document_id)
        seen_outputs.add(output_file)
    return documents


def _validate_output(output: Any, path: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(output, dict):
        raise TypeError(f"{path} must contain a JSON object")
    fields: dict[str, dict[str, Any]] = {}
    for field in FIELDS:
        result = output.get(field)
        if not isinstance(result, dict) or "value" not in result or "confidence" not in result:
            raise ValueError(f"{path}: {field} must contain value and confidence")
        validate_confidence(result["confidence"], f"{path}: {field}.confidence")
        fields[field] = result
    return fields


def evaluate_document(
    document: dict[str, Any], output: Any, output_path: Path
) -> list[FieldEvaluation]:
    fields = _validate_output(output, output_path)
    expected = document["expected"]
    return [
        FieldEvaluation(
            document_id=document["id"],
            field=field,
            confidence=float(fields[field]["confidence"]),
            correct=values_match(field, fields[field]["value"], expected[field]),
        )
        for field in FIELDS
    ]


def _accuracy(records: Sequence[FieldEvaluation]) -> str:
    if not records:
        return "n/a"
    correct = sum(record.correct for record in records)
    return f"{correct / len(records):.3f} ({correct}/{len(records)})"


def _print_report(records: list[FieldEvaluation], evaluated_documents: int) -> None:
    print(
        "SMALL-SAMPLE DIAGNOSTIC ONLY: three documents do not establish reliable "
        "confidence calibration."
    )
    print(f"Documents evaluated: {evaluated_documents}")
    print(f"Total evaluated field predictions: {len(records)}")
    print(f"Exact-match accuracy: {_accuracy(records)}")

    score = brier_score(
        [record.confidence for record in records],
        [record.correct for record in records],
    )
    print(f"Brier score: {score:.4f}" if score is not None else "Brier score: n/a")

    print("Confidence buckets:")
    for label, _, _ in BUCKETS:
        bucket_records = [
            record for record in records if confidence_bucket(record.confidence) == label
        ]
        count = len(bucket_records)
        if count:
            mean_confidence = sum(item.confidence for item in bucket_records) / count
            observed_accuracy = sum(item.correct for item in bucket_records) / count
            print(
                f"  {label}: n={count}, mean confidence={mean_confidence:.3f}, "
                f"observed accuracy={observed_accuracy:.3f}"
            )
        else:
            print(f"  {label}: n=0, mean confidence=n/a, observed accuracy=n/a")

    print("Per-field accuracy:")
    for field in FIELDS:
        field_records = [record for record in records if record.field == field]
        print(f"  {field}: {_accuracy(field_records)}")


def main() -> int:
    ground_truth_path = REPO_ROOT / GROUND_TRUTH_PATH
    output_directory = REPO_ROOT / OUTPUT_DIRECTORY
    try:
        documents = _load_ground_truth(ground_truth_path)
        evaluations: list[FieldEvaluation] = []
        evaluated_documents = 0
        for document in documents:
            output_path = output_directory / document["output_file"]
            if not output_path.is_file():
                print(
                    f"Warning: missing output for {document['id']}: {output_path}; skipping.",
                    file=sys.stderr,
                )
                continue
            output = _read_json(output_path)
            evaluations.extend(evaluate_document(document, output, output_path))
            evaluated_documents += 1
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2

    _print_report(evaluations, evaluated_documents)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
