"""Simpler Single-Shot Tool Router baseline for Task 3(c) comparison against ReAct."""
from __future__ import annotations

import uuid
from typing import Dict, Any, Optional

from src.schemas import TurnAnalysis
from src.state import ConversationState
from src.tools import LibraryTools


class SingleShotBaselineRouter:
    """
    Baseline orchestration: maps each turn to at most ONE tool call without looping,
    multi-intent chaining, or error-adaptive retries.
    Used in Task 3(c) to quantify where ReAct excels vs where a simple router is faster/cheaper.
    """

    def __init__(self, tools: LibraryTools):
        self.tools = tools

    def run(self, analysis: TurnAnalysis, state: ConversationState, *, test_case_id: Optional[str] = None) -> Dict[str, Any]:
        intent = analysis.intent
        if intent == "check_fines":
            res = self.tools.check_fines(
                {"member_id": state.member_id}, current_member_id=state.member_id,
                session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id
            )
            return {"ok": res.get("ok", False), "tool_calls": 1, "reply": f"Fines: Rs {res.get('unpaid_fines_inr', 0):.0f}"}

        if intent == "search_book" and analysis.book_query:
            res = self.tools.search_books(
                {"query": analysis.book_query}, session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id
            )
            return {"ok": res.get("ok", False), "tool_calls": 1, "reply": f"Found {res.get('count', 0)} matching books."}

        if intent == "reserve_book":
            # Single-shot router fails when given a book title instead of book_id because it cannot chain search -> reserve
            if not analysis.book_id:
                return {"ok": False, "tool_calls": 0, "reply": "Baseline router requires an exact Book ID (BKxxx) to reserve."}
            res = self.tools.reserve_book(
                {
                    "member_id": state.member_id,
                    "book_id": analysis.book_id,
                    "session_date": state.session_date,
                    "idempotency_key": f"base-{uuid.uuid4().hex[:8]}",
                },
                current_member_id=state.member_id, session_id=state.session_id,
                turn_id=state.turn_count, test_case_id=test_case_id,
            )
            return {"ok": res.get("ok", False), "tool_calls": 1, "reply": res.get("message", "Reserved.")}

        if intent == "multi_intent":
            # Single-shot cannot chain multiple intents
            return {"ok": False, "tool_calls": 0, "reply": "Baseline router supports only one action per turn."}

        return {"ok": False, "tool_calls": 0, "reply": "Unsupported by single-shot router."}
