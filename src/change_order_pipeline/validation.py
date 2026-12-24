from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .models import ChangeOrderResult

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
_MONEY_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_CURRENCY_AMOUNT_PATTERN = re.compile(
    rf"(?<![\w.])(?P<sign>[+-])?\s*(?P<open_paren>\()?\s*\$\s*"
    rf"(?P<number>{_MONEY_NUMBER})\s*(?P<close_paren>\))?"
)
_AMOUNT_EVIDENCE_PATTERN = re.compile(
    rf"(?<![\w.])(?:(?P<open_paren>\()\s*(?:[$€£]\s*)?"
    rf"(?P<paren_number>{_MONEY_NUMBER})\s*\)|"
    rf"(?P<sign>-)?\s*(?:[$€£]\s*)?(?P<number>{_MONEY_NUMBER}))"
)
_EXPLICIT_CHANGE_AMOUNT_PATTERN = re.compile(
    rf"\b(?:amount\s+of\s+(?:this\s+)?change(?:\s+order)?|"
    rf"change(?:\s+order)?\s+amount)\s*[:=]?\s*"
    rf"(?P<sign>[+-])?\s*(?P<open_paren>\()?\s*\$?\s*"
    rf"(?P<number>{_MONEY_NUMBER})\s*(?P<close_paren>\))?",
    re.IGNORECASE,
)
_CONTRACT_TOTAL_PATTERN = re.compile(
    r"\b(?:(?:new|revised|original|prior|previous)\s+contract\s+(?:amount|total)|"
    r"contract\s+amount\s+prior\s+to)\b",
    re.IGNORECASE,
)
_DATE_EXPRESSION = re.compile(
    r"\b(?:[A-Za-z]+\s+\d{1,2},?\s+\d{2,4}|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2}-\d{1,2}-\d{2,4}|"
    r"\d{4}-\d{1,2}-\d{1,2})\b"
)
_NO_CHANGE_DURATION_PATTERN = re.compile(
    r"\bno\s+change\s+to\s+(?:the\s+)?(?:contract\s+)?duration\b",
    re.IGNORECASE,
)
_SCHEDULE_DURATION_PATTERN = re.compile(
    r"\b(?P<prefix>additional\s+duration|schedule\s+(?:extension|reduction|acceleration)|"
    r"add(?:ed)?|extend(?:ed)?|delay(?:ed)?|reduce(?:d)?|"
    r"accelerat(?:e|ion|ed)|shorten(?:ed)?)(?:\s+by)?\s*:?\s*"
    r"(?P<number>\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve)\s+(?P<unit>calendar\s+days?|days?|weeks?)\b",
    re.IGNORECASE,
)
_SCHEDULE_BARE_DURATION_PATTERN = re.compile(
    r"\b(?P<number>\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve)\s+(?P<unit>calendar\s+days?|days?|weeks?)\b",
    re.IGNORECASE,
)
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_DESCRIPTION_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "the", "this", "to", "was",
    "were", "will", "with",
}
_TRACE_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(
        r"(?i)(\b(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token)"
        r"\b\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
    ),
)


def _normalize_for_match(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _date_from_text(text: str) -> date | None:
    normalized = re.sub(r"(?<=\d)\s+(?=\d)", "", text)
    match = _DATE_EXPRESSION.search(normalized)
    if not match:
        return None
    date_text = match.group()
    for date_format in (
        "%B %d, %Y",
        "%B %d %Y",
        "%b %d, %Y",
        "%b %d %Y",
        "%m/%d/%Y",
        "%m/%d/%y",
        "%m-%d-%Y",
        "%m-%d-%y",
        "%Y-%m-%d",
        "%d %B %Y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(date_text, date_format).date()
        except ValueError:
            continue
    return None


def _schedule_evidence_values(
    text: str, allow_bare_duration: bool = False
) -> list[tuple[int, int, str]]:
    matches: list[tuple[int, int, str]] = []
    occupied_spans: list[tuple[int, int]] = []

    for match in _NO_CHANGE_DURATION_PATTERN.finditer(text):
        matches.append((0, 0, match.group()))
        occupied_spans.append(match.span())

    duration_matches = list(_SCHEDULE_DURATION_PATTERN.finditer(text))
    for match in duration_matches:
        quantity_text = match.group("number").casefold()
        quantity = int(quantity_text) if quantity_text.isdigit() else _NUMBER_WORDS[quantity_text]
        prefix = match.group("prefix").casefold()
        unit = match.group("unit").casefold()
        sign = -1 if re.search(r"reduction|acceleration|reduce|accelerat|shorten", prefix) else 1
        signed_quantity = sign * quantity
        days = signed_quantity * (7 if "week" in unit else 1)
        matches.append((days, signed_quantity, match.group()))
        occupied_spans.append(match.span())

    if allow_bare_duration:
        for match in _SCHEDULE_BARE_DURATION_PATTERN.finditer(text):
            if any(
                match.start() >= start and match.end() <= end
                for start, end in occupied_spans
            ):
                continue
            quantity_text = match.group("number").casefold()
            quantity = int(quantity_text) if quantity_text.isdigit() else _NUMBER_WORDS[quantity_text]
            unit = match.group("unit").casefold()
            days = quantity * (7 if "week" in unit else 1)
            matches.append((days, quantity, match.group()))

    return matches


def _description_tokens(text: str) -> set[str]:
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if token not in _DESCRIPTION_STOP_WORDS
    }
    return {
        token[:-1] if token.endswith("s") and not token.endswith("ss") else token
        for token in tokens
    }


def _description_is_supported(value: str, evidence: str) -> bool:
    if _normalize_for_match(value) in _normalize_for_match(evidence):
        return True
    value_tokens = _description_tokens(value)
    return bool(value_tokens) and any(value_tokens <= _description_tokens(x) for x in re.split(r"[.!?;]\s+|\n{2}", evidence,))


def _evidence_is_present(evidence: Any, source: str) -> bool:
    if not isinstance(evidence, str) or not evidence.strip():
        return False
    return _normalize_for_match(evidence) in _normalize_for_match(source)


def _normalized_model_confidence(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(score):
        return 0.0
    return min(1.0, max(0.0, score))


def _redact_trace_text(value: str) -> str:
    redacted = value
    for pattern in _TRACE_SECRET_PATTERNS:
        redacted = pattern.sub(
            lambda match: f"{match.group(1)}[REDACTED]" if match.lastindex else "[REDACTED]",
            redacted,
        )
    return redacted


def _score_confidence(
    value: Any, evidence: Any, model_confidence: Any, source: str
) -> float:
    """Conservative heuristic score, not a statistically calibrated probability.

    A non-null value without source-grounded evidence is rejected. Exact evidence is
    required; model self-reported confidence can only reduce the score, never raise it.
    """
    model_score = _normalized_model_confidence(model_confidence)

    if value is None:
        # Absence is uncertain unless the model explicitly reports high confidence.
        return round(min(0.75, model_score), 2)
    if not _evidence_is_present(evidence, source):
        return 0.0

    quote = str(evidence).strip()
    # Evidence quality caps confidence at 0.90 for longer quotes and 0.72 for short quotes.
    evidence_quality = 0.90 if len(quote) >= 12 else 0.72
    # Model confidence is a ceiling modifier; it cannot inflate the evidence score.
    score = min(evidence_quality, model_score)
    return round(max(0.0, min(1.0, score)), 2)


def _value_supported(value: Any, evidence: Any, expected_type: type, field_name: str) -> bool:
    """Check that the quoted source evidence supports the normalized candidate value.

    This is deliberately conservative. It prevents an unrelated quote elsewhere in the
    document from being used to justify a fabricated field value.
    """
    if not isinstance(evidence, str) or not evidence.strip() or value is None:
        return False
    quote = evidence.strip()
    normalized_quote = _normalize_for_match(quote)

    if expected_type is str:
        if field_name == "date":
            target = _date_from_text(value)
            return target is not None and _date_from_text(quote) == target
        if field_name in {"contract_number", "change_order_number"}:
            compact_value = re.sub(r"\s+", "", _normalize_for_match(value))
            compact_quote = re.sub(r"\s+", "", normalized_quote)
            return compact_value in compact_quote
        if (
            field_name == "approval_status"
            and _normalize_for_match(value) == "approved"
            and re.search(
                r"\b(?:not(?:\s+yet)?|never)\s+(?:been\s+)?approved\b|\bunapproved\b",
                quote,
                re.IGNORECASE,
            )
        ):
            return False
        if field_name == "description":
            return _description_is_supported(value, quote)
        return _normalize_for_match(value) in normalized_quote

    if expected_type in (int, float):
        if field_name == "schedule_impact_days":
            schedule_values = _schedule_evidence_values(quote, allow_bare_duration=True)
            if schedule_values:
                distinct_values = {days for days, _, _ in schedule_values}
                return len(distinct_values) == 1 and float(value) in distinct_values

        if field_name == "amount" and _CONTRACT_TOTAL_PATTERN.search(quote):
            explicit_change_amounts = [
                _amount_from_match(match)
                for match in _EXPLICIT_CHANGE_AMOUNT_PATTERN.finditer(quote)
            ]
            if not any(
                math.isclose(float(value), amount, rel_tol=1e-9, abs_tol=1e-9)
                for amount in explicit_change_amounts
            ):
                return False

        # Compare numeric tokens after removing common thousands separators. Currency
        # symbols are ignored, while sign/direction is checked by business rules.
        for token in _AMOUNT_EVIDENCE_PATTERN.finditer(quote):
            number_text = token.group("paren_number") or token.group("number")
            try:
                number = float(number_text.replace(",", ""))
            except ValueError:
                continue
            if token.group("sign") == "-" or token.group("open_paren"):
                number = -number
            if not math.isclose(abs(number), abs(float(value)), rel_tol=1e-9, abs_tol=1e-9):
                continue
            if float(value) >= 0:
                return number >= 0
            # Negative normalized values are valid when the source explicitly describes
            # a reduction/credit (amount) or acceleration/duration reduction (schedule).
            direction_text = quote.casefold()
            if number < 0:
                return True
            if field_name == "amount" and re.search(
                r"\b(decrease|deduction|credit|reduction|backcharge|deduct)\b", direction_text
            ):
                return True
            if field_name == "schedule_impact_days" and re.search(
                r"\b(accelerat(?:e|ion|ed)|reduc(?:e|ed|es|ing|tion|tions)|"
                r"shorten(?:ed|s|ing)?)\b",
                direction_text,
            ):
                return True
        return False
    return False


def _amount_from_match(match: re.Match[str]) -> float:
    amount = float(match.group("number").replace(",", ""))
    accounting_negative = bool(match.group("open_paren") and match.group("close_paren"))
    return -amount if match.group("sign") == "-" or accounting_negative else amount


def _normalize_amount_from_evidence(value: float, evidence: Any) -> float:
    if not isinstance(evidence, str):
        return value
    for match in _CURRENCY_AMOUNT_PATTERN.finditer(evidence):
        amount = _amount_from_match(match)
        if math.isclose(abs(amount), abs(value), rel_tol=1e-9, abs_tol=1e-9) and (
            match.group("sign") == "-"
            or (
                match.group("open_paren") and match.group("close_paren")
            )
        ):
            return -abs(value)
    return value


def _schedule_candidate_number(value: Any) -> tuple[int | None, bool]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value, True
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized.isdigit():
            return int(normalized), True
        if normalized in _NUMBER_WORDS:
            return _NUMBER_WORDS[normalized], True
    return None, False


def _normalize_schedule_from_evidence(
    raw_value: Any, evidence: Any, source: str
) -> tuple[int | None, Any, bool, bool]:
    source_matches = _schedule_evidence_values(source)
    quote_is_present = _evidence_is_present(evidence, source)
    evidence_matches = (
        _schedule_evidence_values(evidence, allow_bare_duration=True)
        if quote_is_present
        else []
    )
    matches = source_matches + evidence_matches
    if not matches:
        return None, evidence, False, isinstance(raw_value, int) and not isinstance(raw_value, bool)

    distinct_days = {days for days, _, _ in matches}
    if len(distinct_days) != 1:
        return None, evidence, True, True
    days = next(iter(distinct_days))
    source_quantities = {quantity for _, quantity, _ in matches}
    raw_quantity, type_valid = _schedule_candidate_number(raw_value)
    if raw_value is None:
        type_valid = True
    accepted_quantities = source_quantities | {days}
    accepted_quantities.update(abs(quantity) for quantity in source_quantities)
    accepted_quantities.add(abs(days))
    if raw_value is not None and (
        not type_valid or raw_quantity not in accepted_quantities
    ):
        return None, evidence, True, type_valid

    matching_evidence = next(
        (match_text for match_days, _, match_text in evidence_matches if match_days == days),
        None,
    )
    if matching_evidence is None:
        matching_evidence = next(
            match_text for match_days, _, match_text in source_matches if match_days == days
        )
    return days, matching_evidence, True, type_valid


def _labeled_amount(source: str, label: str) -> float | None:
    match = re.search(
        rf"\b{re.escape(label)}\s*:\s*(?P<sign>[+-])?\s*"
        rf"(?P<open_paren>\()?\s*\$?\s*(?P<number>{_MONEY_NUMBER})\s*"
        r"(?P<close_paren>\))?",
        source,
        re.IGNORECASE,
    )
    return _amount_from_match(match) if match else None


def _labeled_date(source: str, label: str) -> date | None:
    match = re.search(
        rf"\b{re.escape(label)}\s*:\s*",
        source,
        re.IGNORECASE,
    )
    if not match:
        return None
    return _date_from_text(source[match.end() :])


def _trace_value(value: Any, limit: int = 1000) -> tuple[Any, bool]:
    if value is None or isinstance(value, (bool, int)):
        return value, False
    if isinstance(value, float):
        return (value, False) if math.isfinite(value) else (str(value), False)
    if isinstance(value, str):
        value = _redact_trace_text(value)
        return (value[:limit] + "…", True) if len(value) > limit else (value, False)

    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        encoded = str(value)
    encoded = _redact_trace_text(encoded)
    if len(encoded) > limit:
        return encoded[:limit] + "…", True
    return encoded, False


def _evidence_excerpt(
    evidence: Any, field_name: str, raw_value: Any, limit: int = 500
) -> tuple[str | None, bool]:
    if not isinstance(evidence, str):
        return None, False
    quote = evidence.strip()
    if len(quote) <= limit:
        return _redact_trace_text(quote), False

    position = -1
    if isinstance(raw_value, str) and raw_value.strip():
        position = quote.casefold().find(raw_value.strip().casefold())
    if position < 0:
        labels = {
            "project_name": "project name",
            "contract_number": "contract number",
            "change_order_number": "change order",
            "date": "date",
            "requested_by": "requested by",
            "description": "description",
            "amount": "amount",
            "schedule_impact_days": "duration",
            "approval_status": "status",
        }
        label = labels.get(field_name)
        if label:
            position = quote.casefold().find(label)
    position = max(position, 0)

    start = max(0, position - limit // 3)
    end = min(len(quote), start + limit)
    start = max(0, end - limit)
    excerpt = quote[start:end]
    if start:
        excerpt = "…" + excerpt
    if end < len(quote):
        excerpt += "…"
    return _redact_trace_text(excerpt), True


def _same_value(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


def _evaluate_field(
    candidate: Any,
    expected_type: type,
    source: str,
    field_name: str,
    confidence_threshold: float,
    include_trace: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(candidate, dict):
        candidate = {}
    raw_value = candidate.get("value")
    evidence = candidate.get("evidence")
    model_confidence = candidate.get("model_confidence", 0.0)
    type_valid = True

    if field_name == "schedule_impact_days":
        normalized, evidence, schedule_was_parsed, type_valid = (
            _normalize_schedule_from_evidence(raw_value, evidence, source)
        )
        if not schedule_was_parsed:
            type_valid = isinstance(raw_value, int) and not isinstance(raw_value, bool)
            normalized = raw_value if type_valid else None
    elif raw_value is None:
        normalized = None
    elif expected_type is str:
        type_valid = isinstance(raw_value, str)
        normalized = raw_value.strip() if type_valid and raw_value.strip() else None
        if normalized is not None and field_name == "date":
            parsed_date = _date_from_text(normalized)
            if parsed_date is not None:
                normalized = parsed_date.isoformat()
        if normalized is not None and field_name in {"contract_number", "change_order_number"}:
            normalized = re.sub(r"(?<=-)\s+|(?<=\d)\s+(?=\d)", "", normalized)
    elif expected_type is int:
        # bool is a subclass of int in Python; explicitly reject it.
        type_valid = isinstance(raw_value, int) and not isinstance(raw_value, bool)
        normalized = raw_value if type_valid else None
    elif expected_type is float:
        type_valid = (
            isinstance(raw_value, (int, float))
            and not isinstance(raw_value, bool)
            and math.isfinite(raw_value)
        )
        if type_valid:
            normalized = float(raw_value)
            if field_name == "amount":
                normalized = _normalize_amount_from_evidence(normalized, evidence)
        else:
            normalized = None
    else:
        type_valid = False
        normalized = None

    evidence_found = _evidence_is_present(evidence, source)
    evidence_supports_candidate = (
        normalized is not None
        and evidence_found
        and _value_supported(normalized, evidence, expected_type, field_name)
    )
    retained_value = normalized if evidence_supports_candidate else None
    confidence = _score_confidence(retained_value, evidence, model_confidence, source)
    field_result = {"value": retained_value, "confidence": confidence}
    if not include_trace:
        return field_result, {}

    rejected = raw_value is not None and retained_value is None
    normalized_value = retained_value is not None and not _same_value(raw_value, retained_value)
    reasons: list[str] = []
    if raw_value is None and retained_value is None:
        reasons.append("The model returned no value.")
    elif raw_value is None:
        reasons.append("Value was derived from explicit source evidence.")
    elif rejected:
        if not type_valid:
            reasons.append(f"Candidate type does not match expected {expected_type.__name__}.")
        elif not evidence_found:
            reasons.append("Evidence quote is missing or not found in the source.")
        else:
            reasons.append("Evidence quote does not support the candidate value.")
    elif normalized_value:
        reasons.append("Candidate value was normalized before retention.")

    model_score = _normalized_model_confidence(model_confidence)
    if confidence < model_score:
        if retained_value is None:
            reasons.append(f"Confidence was capped at {confidence:.2f} because no value was retained.")
        elif isinstance(evidence, str) and len(evidence.strip()) < 12:
            reasons.append(
                f"Confidence was capped at {confidence:.2f} by the short evidence quote."
            )
        else:
            reasons.append(
                f"Confidence was limited to {confidence:.2f} by the evidence heuristic."
            )
    elif retained_value is not None and model_score < 1.0:
        reasons.append(
            f"Model-reported confidence limited the final score to {confidence:.2f}."
        )
    if confidence < confidence_threshold:
        reasons.append(
            f"Final confidence {confidence:.2f} is below threshold "
            f"{confidence_threshold:.2f}."
        )
    if not reasons:
        reasons.append("Candidate retained with source-grounded evidence.")

    raw_trace_value, raw_truncated = _trace_value(raw_value)
    final_trace_value, final_truncated = _trace_value(retained_value)
    evidence_excerpt, evidence_truncated = _evidence_excerpt(
        evidence, field_name, raw_value
    )
    confidence_trace, _ = _trace_value(model_confidence, limit=100)
    field_trace = {
        "raw_candidate_value": raw_trace_value,
        "raw_candidate_value_truncated": raw_truncated,
        "model_reported_confidence": confidence_trace,
        "evidence_quote": evidence_excerpt,
        "evidence_quote_truncated": evidence_truncated,
        "evidence_quote_found_in_source": evidence_found,
        "evidence_supports_candidate_value": evidence_supports_candidate,
        "final_retained_value": final_trace_value,
        "final_value_truncated": final_truncated,
        "final_confidence": confidence,
        "rejected": rejected,
        "normalized": normalized_value,
        "reasons": reasons,
    }
    return field_result, field_trace



def _validate_business_rule_diagnostics(
    data: dict[str, Any], source: str
) -> list[str]:
    issues: list[str] = []
    values = {name: data[name]["value"] for name in FIELDS}

    raw_date = values["date"]
    if raw_date is not None:
        try:
            parsed_date = date.fromisoformat(raw_date)
            if parsed_date.isoformat() != raw_date:
                issues.append("date must use YYYY-MM-DD format")
        except (TypeError, ValueError):
            issues.append("date is not a valid calendar date")

    amount = values["amount"]
    if amount is not None and abs(amount) > 1_000_000_000_000:
        issues.append("amount exceeds the supported sanity bound")

    days = values["schedule_impact_days"]
    if days is not None and abs(days) > 3650:
        issues.append("schedule_impact_days exceeds 10 years; verify the source")

    # Common document identifiers should not be blank or implausibly long.
    for key in ("contract_number", "change_order_number"):
        value = values[key]
        if value is not None and (not value.strip() or len(value) > 100):
            issues.append(f"{key} is blank or implausibly long")

    # If the document says decrease/credit/reduction, a positive amount is suspicious.
    # The sign is not silently flipped because direction must be grounded in the source.
    description = (source + " " + " ".join(
        str(values[key] or "") for key in ("description", "approval_status")
    )).casefold()
    if amount is not None and amount > 0 and re.search(
        r"\b(decrease|deduction|credit|reduction|backcharge)\b", description
    ):
        issues.append("positive amount conflicts with decrease/credit wording")

    if amount is not None and amount < 0 and re.search(
        r"\b(increase|addition|added scope|additional work)\b", description
    ):
        issues.append("negative amount conflicts with increase/addition wording")

    if days is not None and days > 0 and re.search(
        r"\b(accelerat(?:e|ion)|early completion|reduce(?:d)? duration)\b", description
    ):
        issues.append("positive schedule impact conflicts with acceleration wording")

    return issues


def _validate_cross_field_rules(source: str) -> list[str]:
    issues: list[str] = []
    original_completion = _labeled_date(source, "Original Completion Date")
    revised_completion = _labeled_date(source, "Revised Project Completion Date")
    schedule_values = _schedule_evidence_values(source)
    distinct_schedule_values = {days for days, _, _ in schedule_values}
    if original_completion and revised_completion and schedule_values:
        if len(distinct_schedule_values) > 1:
            issues.append("schedule impact is contradictory across the document")
        else:
            duration = next(iter(distinct_schedule_values))
            stated_duration = schedule_values[0][2]
            expected_completion = original_completion + timedelta(days=duration)
            if revised_completion != expected_completion:
                issues.append(
                    "schedule duration conflicts with completion dates: "
                    f"{stated_duration} implies {expected_completion.isoformat()}, "
                    f"but the revised date is {revised_completion.isoformat()}"
                )

    summary_section = re.search(
        r"Summary Description\s*:.*?Original Contract Amount\s*:",
        source,
        re.IGNORECASE | re.DOTALL,
    )
    summary_amounts = (
        [_amount_from_match(match) for match in _CURRENCY_AMOUNT_PATTERN.finditer(summary_section.group())]
        if summary_section
        else []
    )
    change_amount = _labeled_amount(source, "Amount of this Change Order")
    if summary_amounts and change_amount is not None:
        summary_total = sum(summary_amounts)
        if not math.isclose(summary_total, change_amount, abs_tol=0.01):
            issues.append(
                "summary item amount total "
                f"${summary_total:,.2f} conflicts with change-order amount "
                f"${change_amount:,.2f}"
            )

    prior_total = _labeled_amount(source, "Contract Amount Prior to this Change Order")
    revised_total = _labeled_amount(
        source, "New Contract Amount Including this Change Order"
    )
    if prior_total is not None and change_amount is not None and revised_total is not None:
        expected_total = prior_total + change_amount
        if not math.isclose(expected_total, revised_total, abs_tol=0.01):
            issues.append(
                "contract total arithmetic is inconsistent: prior total plus "
                f"change-order amount is ${expected_total:,.2f}, but revised total is "
                f"${revised_total:,.2f}"
            )

    statuses = re.findall(
        r"\b(?:Approval\s+)?Status\s*:\s*"
        r"(pending\s+approval|approved|pending|rejected|submitted|draft)\b",
        source,
        re.IGNORECASE,
    )
    distinct_statuses = list(dict.fromkeys(status.casefold() for status in statuses))
    if len(distinct_statuses) > 1:
        issues.append(
            "approval status is contradictory across the document: "
            + " and ".join(distinct_statuses)
        )

    return issues


def _validate_business_rules(data: dict[str, Any], source: str) -> list[str]:
    return _validate_business_rule_diagnostics(data, source) + _validate_cross_field_rules(
        source
    )


def _build_result(
    candidates: dict[str, Any], source: str, include_trace: bool
) -> tuple[ChangeOrderResult, list[str], dict[str, Any]]:
    specs: dict[str, type] = {
        "project_name": str,
        "contract_number": str,
        "change_order_number": str,
        "date": str,
        "requested_by": str,
        "description": str,
        "amount": float,
        "schedule_impact_days": int,
        "approval_status": str,
    }
    threshold = float(os.getenv("CONFIDENCE_REVIEW_THRESHOLD", "0.80"))
    result: dict[str, Any] = {}
    field_traces: dict[str, Any] = {}
    for name, expected_type in specs.items():
        field_result, field_trace = _evaluate_field(
            candidates.get(name),
            expected_type,
            source,
            name,
            threshold,
            include_trace,
        )
        result[name] = field_result
        if include_trace:
            field_traces[name] = field_trace

    business_diagnostics = _validate_business_rule_diagnostics(result, source)
    cross_field_diagnostics = _validate_cross_field_rules(source)
    # Preserve an explicit diagnostic when the model proposes an impossible ISO date,
    # even though evidence verification correctly discards that unsupported value.
    proposed_date = candidates.get("date", {})
    if isinstance(proposed_date, dict) and proposed_date.get("value") is not None:
        try:
            date.fromisoformat(str(proposed_date["value"]))
        except (TypeError, ValueError):
            if not any("date" in issue.lower() for issue in business_diagnostics):
                business_diagnostics.append(
                    "date is not a valid calendar date or is unsupported by its evidence"
                )
    issues = business_diagnostics + cross_field_diagnostics
    low_confidence_fields = [
        name for name in FIELDS if result[name]["confidence"] < threshold
    ]
    needs_review = bool(issues) or bool(low_confidence_fields)
    result["needs_review"] = needs_review

    model = ChangeOrderResult.model_validate(result)
    schema_path = Path(__file__).resolve().parent / "schema" / "output.schema.json"
    if schema_path.exists():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(model.model_dump())

    trace: dict[str, Any] = {}
    if include_trace:
        needs_review_reasons = [
            f"Business rule: {issue}" for issue in business_diagnostics
        ]
        needs_review_reasons.extend(
            f"Cross-field validation: {issue}" for issue in cross_field_diagnostics
        )
        needs_review_reasons.extend(
            f"{name} confidence {result[name]['confidence']:.2f} is below threshold "
            f"{threshold:.2f}"
            for name in low_confidence_fields
        )
        trace = {
            "trace_version": 1,
            "fields": field_traces,
            "document_validation": {
                "business_rule_diagnostics": business_diagnostics,
                "cross_field_validation_diagnostics": cross_field_diagnostics,
                "confidence_threshold": threshold,
                "needs_review": needs_review,
                "needs_review_reasons": needs_review_reasons,
            },
        }
    return model, issues, trace


def build_result(candidates: dict[str, Any], source: str) -> tuple[ChangeOrderResult, list[str]]:
    result, issues, _ = _build_result(candidates, source, include_trace=False)
    return result, issues


def build_result_with_trace(
    candidates: dict[str, Any], source: str
) -> tuple[ChangeOrderResult, list[str], dict[str, Any]]:
    return _build_result(candidates, source, include_trace=True)
