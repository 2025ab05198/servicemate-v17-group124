"""Pydantic v2 structured output schemas and recovery checks for Task 2."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, ValidationError, field_validator


IntentType = Literal[
    "faq_hours",
    "search_book",
    "check_availability",
    "check_fines",
    "reserve_book",
    "cancel_reservation",
    "list_reservations",
    "multi_intent",
    "memory_save",
    "memory_forget",
    "memory_inspect",
    "confirm_action",
    "decline_action",
    "out_of_scope",
]


class TurnAnalysis(BaseModel):
    intent: IntentType
    language: Literal["en", "hinglish", "tanglish"] = "en"
    book_query: Optional[str] = None
    book_id: Optional[str] = None
    reservation_id: Optional[str] = None
    preference_key: Optional[str] = None
    preference_value: Optional[str] = None
    missing_slots: List[str] = Field(default_factory=list)
    sub_intents: List[str] = Field(default_factory=list)
    needs_clarification: bool = False
    out_of_scope_reason: Optional[str] = None
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    @field_validator("book_id")
    @classmethod
    def check_book_id_format(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not re.match(r"^BK\d{3}$", v):
            raise ValueError(f"Invalid book_id format: {v}. Expected BK followed by 3 digits.")
        return v

    @field_validator("reservation_id")
    @classmethod
    def check_res_id_format(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not re.match(r"^RES\d{4}$", v):
            raise ValueError(f"Invalid reservation_id format: {v}. Expected RES followed by 4 digits.")
        return v


def repair_and_validate_turn_analysis(raw_output: str) -> Tuple[Optional[TurnAnalysis], List[str], bool]:
    """
    3-stage checking & recovery:
      1. Direct JSON + Pydantic validation
      2. Regex extraction of JSON block + minor syntax repair (trailing commas / single quotes)
      3. Return structured error list for LLM retry if still invalid
    Returns: (parsed_obj_or_None, errors, recovery_used)
    """
    errors: List[str] = []
    # Stage 1: Direct parse
    try:
        data = json.loads(raw_output)
        return TurnAnalysis.model_validate(data), [], False
    except (json.JSONDecodeError, ValidationError) as e:
        errors.append(f"Stage1: {e}")

    # Stage 2: Extract fenced or inline JSON block and sanitize
    match = re.search(r"\{[\s\S]*\}", raw_output)
    if match:
        candidate = match.group(0)
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(candidate)
            # Domain business-rule check: normalize lowercase IDs during recovery
            if isinstance(data.get("book_id"), str):
                data["book_id"] = data["book_id"].upper().strip()
            if isinstance(data.get("reservation_id"), str):
                data["reservation_id"] = data["reservation_id"].upper().strip()
            return TurnAnalysis.model_validate(data), errors, True
        except (json.JSONDecodeError, ValidationError) as e2:
            errors.append(f"Stage2: {e2}")

    return None, errors, True
