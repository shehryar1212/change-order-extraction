from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ExtractedField(BaseModel, Generic[T]):
    """A normalized field value and its estimated extraction confidence."""

    model_config = ConfigDict(extra="forbid")

    value: T | None
    confidence: float = Field(ge=0.0, le=1.0)


class ChangeOrderResult(BaseModel):
    """Public output contract. Keep this shape in sync with schema/output.schema.json."""

    model_config = ConfigDict(extra="forbid")

    project_name: ExtractedField[str]
    contract_number: ExtractedField[str]
    change_order_number: ExtractedField[str]
    date: ExtractedField[str]
    requested_by: ExtractedField[str]
    description: ExtractedField[str]
    amount: ExtractedField[float]
    schedule_impact_days: ExtractedField[int]
    approval_status: ExtractedField[str]
    needs_review: bool
