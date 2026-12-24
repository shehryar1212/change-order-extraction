from pathlib import Path

from change_order_pipeline.document import read_document
from change_order_pipeline.validation import build_result


def candidate(value, evidence, confidence=0.96):
    return {"value": value, "evidence": evidence, "model_confidence": confidence}


def base_candidates():
    return {
        "project_name": candidate("North Ridge Hospital", "Project: North Ridge Hospital"),
        "contract_number": candidate("CN-104", "Contract No.: CN-104"),
        "change_order_number": candidate("CO-09", "Change Order No.: CO-09"),
        "date": candidate("2026-12-01", "Date: December 1, 2026"),
        "requested_by": candidate("A. Smith", "Requested By: A. Smith"),
        "description": candidate("Add electrical outlets", "Description: Add electrical outlets"),
        "amount": candidate(1250.0, "Increase of $1,250.00"),
        "schedule_impact_days": candidate(2, "Add 2 calendar days"),
        "approval_status": candidate("Pending", "Approval Status: Pending"),
    }


def test_non_null_values_require_source_evidence():
    candidates = base_candidates()
    candidates["contract_number"] = candidate("MADE-UP", "Contract No.: CN-104")
    result, _ = build_result(candidates, "Contract No.: CN-104")
    assert result.contract_number.value is None
    assert result.needs_review is True


def test_missing_field_is_null_not_guessed():
    candidates = base_candidates()
    candidates["requested_by"] = {"value": None, "evidence": None, "model_confidence": 0.99}
    result, _ = build_result(candidates, "Project: North Ridge Hospital")
    assert result.requested_by.value is None


def test_conflicting_amount_direction_requires_review():
    candidates = base_candidates()
    candidates["amount"] = candidate(1250.0, "Increase of $1,250.00")
    result, issues = build_result(
        candidates,
        "Description: Credit for deleted scope. Contract price adjustment: Increase of $1,250.00",
    )
    assert result.needs_review is True
    assert any("conflicts" in issue for issue in issues)


def test_low_confidence_requires_review():
    candidates = base_candidates()
    candidates["project_name"] = candidate("North Ridge Hospital", "Project: North Ridge Hospital", 0.3)
    result, _ = build_result(candidates, "Project: North Ridge Hospital")
    assert result.project_name.confidence == 0.3
    assert result.needs_review is True


def test_invalid_calendar_date_requires_review():
    candidates = base_candidates()
    candidates["date"] = candidate("2026-02-31", "Date: February 31, 2026")
    result, issues = build_result(candidates, "Date: February 31, 2026")
    assert result.needs_review is True
    assert any("calendar date" in issue for issue in issues)


def test_amount_decrease_is_normalized_negative():
    candidates = base_candidates()
    candidates["amount"] = candidate(-1250.0, "Credit for deleted scope: $1,250.00")
    result, _ = build_result(candidates, "Credit for deleted scope: $1,250.00")
    assert result.amount.value == -1250.0


def test_amount_value_must_match_its_own_evidence():
    candidates = base_candidates()
    candidates["amount"] = candidate(9900.0, "Increase of $1,250.00")
    result, _ = build_result(candidates, "Increase of $1,250.00")
    assert result.amount.value is None
    assert result.needs_review is True


def test_missing_value_is_always_null_even_if_model_suggests_guess():
    candidates = base_candidates()
    candidates["requested_by"] = candidate("John Doe", "")
    result, _ = build_result(candidates, "Project: North Ridge Hospital")
    assert result.requested_by.value is None


def test_credit_sample_normalizes_number_amount_and_schedule():
    sample = (
        Path(__file__).resolve().parents[1]
        / "samples"
        / "input"
        / "normal_change_order_02_credit.pdf"
    )
    source = read_document(sample)
    candidates = {
        "change_order_number": candidate(
            "CO-0 08",
            "Change Order #: CO-0 08",
        ),
        "amount": candidate(-5000.0, "- $5,000.00"),
        "schedule_impact_days": candidate(
            -3,
            "Schedule Reduction: 3 calendar days",
        ),
    }

    result, issues = build_result(candidates, source)

    assert result.change_order_number.value == "CO-008"
    assert result.amount.value == -5000.0
    assert result.schedule_impact_days.value == -3
    assert not any("amount" in issue or "schedule" in issue for issue in issues)


def test_credit_sample_still_rejects_unquoted_identifier_evidence():
    sample = (
        Path(__file__).resolve().parents[1]
        / "samples"
        / "input"
        / "normal_change_order_02_credit.pdf"
    )
    source = read_document(sample)
    candidates = {
        "change_order_number": candidate("CO-008", "Change Order Number: CO-008"),
    }

    result, _ = build_result(candidates, source)

    assert result.change_order_number.value is None


def test_credit_sample_date_description_and_amount_review_threshold(
    monkeypatch,
):
    sample = (
        Path(__file__).resolve().parents[1]
        / "samples"
        / "input"
        / "normal_change_order_02_credit.pdf"
    )
    source = read_document(sample)
    monkeypatch.setenv("CONFIDENCE_REVIEW_THRESHOLD", "0.80")
    candidates = {
        "project_name": candidate(
            "Riverside Commercial Office Renovation",
            "Project Name: Riverside Commercial Office Renovation",
        ),
        "contract_number": candidate("RC-2026-014", "Contract Number: RC-2026-014"),
        "change_order_number": candidate("CO-0 08", "Change Order #: CO-0 08"),
        "date": candidate("2026-12-22", "Date: December 22, 20 26"),
        "requested_by": candidate(
            "Michael Anderson",
            "Requested By: Michael Anderson, Project Manager",
        ),
        "description": candidate(
            "Delete the decorative wood ceiling feature in the reception area.",
            "The client has elected to delete the decorative wood ceiling feature "
            "in the reception area.",
        ),
        "amount": candidate(-5000.0, "- $5,000.00"),
        "schedule_impact_days": candidate(
            -3,
            "Schedule Reduction: 3 calendar days",
        ),
        "approval_status": candidate("Pending Approval", "Status: Pending Approval"),
    }

    result, issues = build_result(candidates, source)

    assert result.date.value == "2026-12-22"
    assert result.description.value == (
        "Delete the decorative wood ceiling feature in the reception area."
    )
    assert result.amount.value == -5000.0
    assert result.amount.confidence == 0.72
    assert result.needs_review is True
    assert issues == []


def test_ambiguous_pdf_reports_cross_field_conflicts():
    sample = (
        Path(__file__).resolve().parents[1]
        / "samples"
        / "input"
        / "normal_change_order_03_ambiguous.pdf"
    )
    source = read_document(sample)
    candidates = {
        "schedule_impact_days": candidate(
            4,
            "Additional Duration: 4 calendar days",
        ),
    }

    result, issues = build_result(candidates, source)

    assert result.schedule_impact_days.value == 4
    assert any("schedule duration conflicts with completion dates" in issue for issue in issues)
    assert any("summary item amount total" in issue for issue in issues)
    assert any("contract total arithmetic is inconsistent" in issue for issue in issues)
    assert any("approval status is contradictory" in issue for issue in issues)
    assert result.needs_review is True


def test_normal_pdf_cross_field_values_are_consistent():
    sample = (
        Path(__file__).resolve().parents[1]
        / "samples"
        / "input"
        / "normal_change_order_01.pdf"
    )
    source = read_document(sample)

    _, issues = build_result({}, source)

    assert not any(
        phrase in issue
        for issue in issues
        for phrase in (
            "schedule duration conflicts",
            "summary item amount total",
            "contract total arithmetic is inconsistent",
            "approval status is contradictory",
        )
    )
