import json

import pytest

from scripts import evaluate_confidence as evaluation


def test_matches_exact_text_after_whitespace_normalization():
    assert evaluation.values_match(
        "project_name",
        "  Riverside\tCommercial Office\nRenovation ",
        "Riverside Commercial Office Renovation",
    )
    assert not evaluation.values_match("project_name", "Riverside Office", "Riverside office")


def test_matches_dates_in_different_formats():
    assert evaluation.values_match("date", "December 22, 2026", "2026-12-22")
    assert evaluation.values_match("date", "12/22/2026", "2026-12-22")


def test_null_is_correct_only_when_both_values_are_null():
    assert evaluation.values_match("amount", None, None)
    assert not evaluation.values_match("amount", None, 0)
    assert not evaluation.values_match("amount", 0, None)


def test_numeric_fields_normalize_numeric_representations():
    assert evaluation.values_match("amount", 5000, 5000.0)
    assert evaluation.values_match("amount", "5,000.00", 5000)
    assert evaluation.values_match("schedule_impact_days", 4.0, 4)
    assert not evaluation.values_match("amount", -5000, 5000)


@pytest.mark.parametrize(
    ("confidence", "expected_bucket"),
    [
        (0.49, "<0.50"),
        (0.50, "0.50-0.59"),
        (0.59, "0.50-0.59"),
        (0.60, "0.60-0.69"),
        (0.70, "0.70-0.79"),
        (0.80, "0.80-0.89"),
        (0.90, "0.90-1.00"),
        (1.0, "0.90-1.00"),
    ],
)
def test_confidence_buckets(confidence, expected_bucket):
    assert evaluation.confidence_bucket(confidence) == expected_bucket


def test_brier_score_and_empty_input():
    assert evaluation.brier_score([0.9, 0.2], [True, False]) == pytest.approx(0.025)
    assert evaluation.brier_score([], []) is None


@pytest.mark.parametrize(
    "confidence",
    [-0.01, 1.01, float("nan"), float("inf"), 10**400],
)
def test_confidence_must_be_a_finite_number_between_zero_and_one(confidence):
    with pytest.raises(ValueError):
        evaluation.validate_confidence(confidence)


def test_confidence_rejects_boolean_values():
    with pytest.raises(TypeError):
        evaluation.validate_confidence(True)


def test_missing_output_is_reported_and_skipped(tmp_path, monkeypatch, capsys):
    document = {
        "id": "missing_output",
        "output_file": "missing_output.json",
        "expected": {field: None for field in evaluation.FIELDS},
    }
    evaluation_dir = tmp_path / "samples" / "evaluation"
    evaluation_dir.mkdir(parents=True)
    (evaluation_dir / "ground_truth.json").write_text(
        json.dumps({"documents": [document]}),
        encoding="utf-8",
    )
    (tmp_path / "samples" / "output").mkdir()
    monkeypatch.setattr(evaluation, "REPO_ROOT", tmp_path)

    assert evaluation.main() == 0
    captured = capsys.readouterr()
    assert "missing output" in captured.err
    assert "Total evaluated field predictions: 0" in captured.out
    assert "Exact-match accuracy: n/a" in captured.out
