import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from change_order_pipeline import cli
from change_order_pipeline.document import read_document
from change_order_pipeline.validation import build_result, build_result_with_trace

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schema" / "output.schema.json"


def candidate(value, evidence, confidence=0.96):
    return {"value": value, "evidence": evidence, "model_confidence": confidence}


def test_trace_captures_missing_rejected_and_low_confidence_fields(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_REVIEW_THRESHOLD", "0.80")
    source = (
        "Project Name: Alpha\n"
        "Contract Number: CN-104\n"
        "Description: Pipe repair\n"
        "Amount: $10"
    )
    candidates = {
        "project_name": candidate("Alpha", "Project Name: Alpha", 0.4),
        "contract_number": candidate("CN-999", "Contract Number: CN-104"),
        "description": candidate(None, None),
        "amount": candidate(10, "$10"),
    }

    result, _, trace = build_result_with_trace(candidates, source)
    fields = trace["fields"]

    assert result.project_name.confidence == 0.4
    assert fields["project_name"]["rejected"] is False
    assert "below threshold 0.80" in " ".join(fields["project_name"]["reasons"])

    assert fields["contract_number"]["evidence_quote_found_in_source"] is True
    assert fields["contract_number"]["evidence_supports_candidate_value"] is False
    assert fields["contract_number"]["rejected"] is True
    assert fields["contract_number"]["final_retained_value"] is None
    assert "does not support" in " ".join(fields["contract_number"]["reasons"])

    assert fields["description"]["raw_candidate_value"] is None
    assert fields["description"]["rejected"] is False
    assert "model returned no value" in " ".join(fields["description"]["reasons"])

    assert fields["amount"]["evidence_quote_found_in_source"] is True
    assert fields["amount"]["evidence_supports_candidate_value"] is True
    assert fields["amount"]["final_retained_value"] == 10.0
    assert fields["amount"]["normalized"] is True
    assert fields["amount"]["final_confidence"] == 0.72
    assert "short evidence quote" in " ".join(fields["amount"]["reasons"])

    document_validation = trace["document_validation"]
    assert document_validation["confidence_threshold"] == 0.8
    assert document_validation["needs_review"] is True
    assert any("below threshold" in reason for reason in document_validation["needs_review_reasons"])


def test_long_source_grounded_evidence_caps_confidence_at_090(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_REVIEW_THRESHOLD", "0.80")
    description_evidence = "Scope description: Pipe replacement."
    amount_evidence = "Change amount is $12,750.00."
    source = f"{description_evidence}\n{amount_evidence}"
    candidates = {
        "description": candidate(
            "Pipe replacement.",
            description_evidence,
            confidence=1.0,
        ),
        "amount": candidate(12750.0, amount_evidence, confidence=1.0),
    }

    result, _, trace = build_result_with_trace(candidates, source)

    assert result.description.confidence == 0.90
    assert result.amount.confidence == 0.90
    for field in ("description", "amount"):
        field_trace = trace["fields"][field]
        assert field_trace["model_reported_confidence"] == 1.0
        assert field_trace["evidence_quote_found_in_source"] is True
        assert field_trace["evidence_supports_candidate_value"] is True
        assert field_trace["final_confidence"] == 0.90
        assert (
            "Confidence was limited to 0.90 by the evidence heuristic."
            in field_trace["reasons"]
        )


def test_trace_evidence_excerpts_are_bounded():
    relevant = "The valve replacement is required."
    evidence = "irrelevant " * 100 + relevant + " unrelated " * 100
    source = f"Description: {evidence}"
    candidates = {
        "description": candidate(relevant, evidence),
    }

    _, _, trace = build_result_with_trace(candidates, source)

    excerpt = trace["fields"]["description"]["evidence_quote"]
    assert trace["fields"]["description"]["evidence_quote_truncated"] is True
    assert len(excerpt) <= 502
    assert relevant in excerpt
    assert source not in excerpt


def test_trace_redacts_token_like_credentials():
    credential_like_value = "sk-12345678901234567890"
    evidence = f"Project Name: {credential_like_value}"
    _, _, trace = build_result_with_trace(
        {"project_name": candidate(credential_like_value, evidence)},
        evidence,
    )

    serialized_trace = json.dumps(trace)

    assert credential_like_value not in serialized_trace
    assert "[REDACTED]" in serialized_trace


def test_trace_includes_document_cross_field_diagnostics(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_REVIEW_THRESHOLD", "0.80")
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

    _, _, trace = build_result_with_trace(candidates, source)
    validation = trace["document_validation"]

    assert validation["business_rule_diagnostics"] == []
    assert len(validation["cross_field_validation_diagnostics"]) == 4
    assert any(
        "schedule duration conflicts" in reason
        for reason in validation["needs_review_reasons"]
    )


def test_trace_does_not_change_result_or_public_schema():
    candidates = {
        "project_name": candidate("Alpha", "Project Name: Alpha"),
        "amount": candidate(10, "Amount: $10"),
    }
    source = "Project Name: Alpha\nAmount: $10"

    normal_result, normal_issues = build_result(candidates, source)
    traced_result, traced_issues, _ = build_result_with_trace(candidates, source)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    assert normal_result.model_dump() == traced_result.model_dump()
    assert normal_issues == traced_issues
    assert set(traced_result.model_dump()) == set(schema["required"])
    Draft202012Validator(schema).validate(traced_result.model_dump())


def test_cli_trace_is_opt_in_and_stdout_remains_schema_json(
    tmp_path, monkeypatch, capsys
):
    result, _ = build_result({}, "")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    trace = {"trace_version": 1, "fields": {}, "document_validation": {}}

    disabled_dir = tmp_path / "disabled"
    disabled_dir.mkdir()
    monkeypatch.chdir(disabled_dir)
    monkeypatch.setattr(sys, "argv", ["extract", "FILE=normal_change_order_01.pdf"])
    monkeypatch.setattr(cli, "extract_file", lambda path: (result, []))
    monkeypatch.setattr(
        cli,
        "extract_file_with_trace",
        lambda path: (_ for _ in ()).throw(AssertionError("trace must be opt-in")),
    )
    assert cli.main() == 0
    disabled_capture = capsys.readouterr()
    disabled_output = json.loads(disabled_capture.out)
    Draft202012Validator(schema).validate(disabled_output)
    assert not (disabled_dir / "samples" / "output" / "traces").exists()

    enabled_dir = tmp_path / "enabled"
    enabled_dir.mkdir()
    monkeypatch.chdir(enabled_dir)
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract", "--trace", "FILE=normal_change_order_01.pdf"],
    )
    monkeypatch.setattr(
        cli,
        "extract_file_with_trace",
        lambda path: (result, [], trace),
    )
    assert cli.main() == 0
    enabled_capture = capsys.readouterr()
    enabled_output = json.loads(enabled_capture.out)
    Draft202012Validator(schema).validate(enabled_output)
    trace_path = (
        enabled_dir
        / "samples"
        / "output"
        / "traces"
        / "normal_change_order_01.trace.json"
    )
    assert json.loads(trace_path.read_text(encoding="utf-8")) == trace
    assert enabled_output == disabled_output
    assert enabled_capture.err == ""


def test_trace_write_failure_preserves_cli_result_and_reports_warning(
    tmp_path, monkeypatch, capsys
):
    result, _ = build_result({}, "")
    root = tmp_path / "samples" / "output"
    root.mkdir(parents=True)
    (root / "traces").write_text("not a directory", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["extract", "--trace", "FILE=change.pdf"])
    monkeypatch.setattr(
        cli,
        "extract_file_with_trace",
        lambda path: (result, [], {"trace_version": 1}),
    )

    assert cli.main() == 0
    captured = capsys.readouterr()
    output = json.loads(captured.out)
    Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))).validate(output)
    assert output == result.model_dump()
    assert "trace could not be written" in captured.err
