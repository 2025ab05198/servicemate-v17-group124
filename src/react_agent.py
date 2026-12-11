"""Custom ReAct agent loop (understand -> plan -> act -> observe -> respond) for Task 3."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.schemas import TurnAnalysis
from src.state import ConversationState
from src.tools import LibraryTools


@dataclass
class ReActTraceStep:
    step_no: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None


@dataclass
class ReActResult:
    reply: str
    trace: List[ReActTraceStep] = field(default_factory=list)
    needs_confirmation: bool = False
    completed: bool = True


class ReActAgent:
    """
    Executes multi-step library workflows with:
      - max_steps stopping rule
      - duplicate-call guard (never repeats the exact same failing call)
      - error adaptation (e.g., if DB times out once, retries once; if out of stock / fine blocked, adapts reply)
      - pre-confirmation eligibility preflight (Own Improvement, Task 6)
    """

    def __init__(self, tools: LibraryTools, max_steps: int = 6):
        self.tools = tools
        self.max_steps = max_steps

    def run(
        self,
        analysis: TurnAnalysis,
        state: ConversationState,
        *,
        test_case_id: Optional[str] = None,
    ) -> ReActResult:
        trace: List[ReActTraceStep] = []
        called_signatures: set[str] = set()
        step_no = 0
        replies: List[str] = []

        intents = analysis.sub_intents if analysis.intent == "multi_intent" else [analysis.intent]

        for sub_intent in intents:
            if step_no >= self.max_steps:
                replies.append("Reached step safety limit; please continue in the next message.")
                break

            if sub_intent == "check_fines":
                step_no += 1
                args = {"member_id": state.member_id}
                obs = self.tools.check_fines(
                    args, current_member_id=state.member_id, session_id=state.session_id,
                    turn_id=state.turn_count, test_case_id=test_case_id
                )
                trace.append(ReActTraceStep(step_no, "Check patron's current unpaid fines.", "check_fines", args, obs))
                if obs.get("ok"):
                    status_note = "Borrowing is currently blocked until fines drop to Rs 200 or below." if obs["borrowing_blocked"] else "Your account is in good standing."
                    replies.append(f"Your unpaid library fine is Rs {obs['unpaid_fines_inr']:.0f}. {status_note}")
                else:
                    replies.append(f"Could not check fines: {obs.get('message')}")

            elif sub_intent == "list_reservations":
                step_no += 1
                args = {"member_id": state.member_id}
                obs = self.tools.get_member_reservations(
                    args, current_member_id=state.member_id, session_id=state.session_id,
                    turn_id=state.turn_count, test_case_id=test_case_id
                )
                trace.append(ReActTraceStep(step_no, "Fetch active reservations for the authenticated patron.", "get_member_reservations", args, obs))
                if obs.get("ok"):
                    items = obs["reservations"]
                    if not items:
                        replies.append("You currently have no active book reservations.")
                    else:
                        listing = "; ".join(f"{r['reservation_id']}: {r['title']} (pickup by {r['pickup_by']})" for r in items)
                        replies.append(f"Your active reservations: {listing}.")
                else:
                    replies.append(obs.get("message", "Unable to fetch reservations."))

            elif sub_intent in ("search_book", "check_availability"):
                book_id = analysis.book_id
                if not book_id and analysis.book_query:
                    step_no += 1
                    args = {"query": analysis.book_query}
                    obs = self.tools.search_books(args, session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id)
                    trace.append(ReActTraceStep(step_no, f"Search catalog for '{analysis.book_query}'.", "search_books", args, obs))
                    # Error adaptation: if transient DB_TIMEOUT, retry once before failing honestly
                    if not obs.get("ok") and obs.get("error_code") == "DB_TIMEOUT" and step_no < self.max_steps:
                        step_no += 1
                        obs = self.tools.search_books(args, session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id)
                        trace.append(ReActTraceStep(step_no, "Catalog timed out once; retrying search_books once.", "search_books", args, obs))
                    if not obs.get("ok"):
                        replies.append(f"Catalog lookup failed ({obs.get('error_code')}). I cannot verify availability right now—please try again shortly.")
                        continue
                    if obs["count"] == 0:
                        replies.append(f"No books matching '{analysis.book_query}' were found in the library catalog.")
                        continue
                    book_id = obs["books"][0]["book_id"]

                if book_id and step_no < self.max_steps:
                    sig = f"check_availability:{book_id}"
                    if sig not in called_signatures:
                        called_signatures.add(sig)
                        step_no += 1
                        args = {"book_id": book_id}
                        obs = self.tools.check_availability(args, session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id)
                        trace.append(ReActTraceStep(step_no, f"Verify live copy count for {book_id}.", "check_availability", args, obs))
                        if obs.get("ok"):
                            ref_note = " (Reference-only; cannot be reserved)" if obs["is_reference_only"] else ""
                            replies.append(
                                f"'{obs['title']}' ({obs['book_id']}) at {obs['branch']}: "
                                f"{obs['available_copies']} of {obs['total_copies']} copies available{ref_note}."
                            )
                        else:
                            replies.append(obs.get("message", "Book not found."))

            elif sub_intent == "reserve_book":
                # Multi-step: search_books (if title given) -> preflight_eligibility -> ask confirmation
                book_id = analysis.book_id
                if not book_id and analysis.book_query:
                    step_no += 1
                    args = {"query": analysis.book_query}
                    obs = self.tools.search_books(args, session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id)
                    trace.append(ReActTraceStep(step_no, f"Resolve book title '{analysis.book_query}' to a book_id.", "search_books", args, obs))
                    if not obs.get("ok"):
                        replies.append(f"Unable to search the catalog right now ({obs.get('error_code')}). No reservation was made.")
                        continue
                    if obs["count"] == 0:
                        replies.append(f"I could not find '{analysis.book_query}' in the catalog.")
                        continue
                    book_id = obs["books"][0]["book_id"]

                if not book_id:
                    replies.append("Which book title or Book ID (e.g., BK001) would you like to reserve?")
                    continue

                # Step 2: Preflight eligibility check BEFORE asking confirmation
                step_no += 1
                pre = self.tools.preflight_reservation_eligibility(
                    member_id=state.member_id, book_id=book_id,
                    session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id
                )
                trace.append(ReActTraceStep(step_no, f"Run eligibility preflight for {book_id} before asking confirmation.", "preflight_eligibility", {"book_id": book_id}, pre))
                if not pre["eligible"]:
                    replies.append(f"I cannot reserve this book: {pre['reason']}")
                    continue

                # Step 3: Set pending confirmation with deterministic idempotency key
                idem_key = f"res-{state.session_id}-{state.turn_count}-{book_id}-{uuid.uuid4().hex[:6]}"
                state.pending_action = {
                    "tool": "reserve_book",
                    "args": {
                        "member_id": state.member_id,
                        "book_id": book_id,
                        "session_date": state.session_date,
                        "idempotency_key": idem_key,
                    },
                    "summary": f"Reserve '{pre['title']}' ({book_id}) from {pre['branch']}",
                }
                state.pending_confirmation = True
                replies.append(
                    f"'{pre['title']}' ({book_id}) is available at {pre['branch']} ({pre['available_copies']} copies). "
                    f"Please reply 'yes' to confirm this reservation."
                )
                return ReActResult(reply=" ".join(replies), trace=trace, needs_confirmation=True, completed=False)

            elif sub_intent == "cancel_reservation":
                res_id = analysis.reservation_id
                if not res_id:
                    replies.append("Please share the Reservation ID (e.g., RES1001) you want to cancel.")
                    continue

                # Check ownership before asking confirmation
                step_no += 1
                own_check = self.tools.get_member_reservations(
                    {"member_id": state.member_id}, current_member_id=state.member_id,
                    session_id=state.session_id, turn_id=state.turn_count, test_case_id=test_case_id
                )
                trace.append(ReActTraceStep(step_no, f"Verify ownership of {res_id}.", "get_member_reservations", {"member_id": state.member_id}, own_check))
                owned_ids = {r["reservation_id"] for r in own_check.get("reservations", [])}
                if res_id not in owned_ids:
                    # Call tool directly so ownership/not-found rule is enforced and logged cleanly
                    step_no += 1
                    res = self.tools.cancel_reservation(
                        {"member_id": state.member_id, "reservation_id": res_id, "idempotency_key": f"deny-{uuid.uuid4().hex[:8]}"},
                        current_member_id=state.member_id, session_id=state.session_id,
                        turn_id=state.turn_count, test_case_id=test_case_id
                    )
                    trace.append(ReActTraceStep(step_no, "Enforce cancellation ownership/existence check.", "cancel_reservation", {"reservation_id": res_id}, res))
                    replies.append(res.get("message", "Unable to cancel that reservation."))
                    continue

                idem_key = f"can-{state.session_id}-{state.turn_count}-{res_id}-{uuid.uuid4().hex[:6]}"
                state.pending_action = {
                    "tool": "cancel_reservation",
                    "args": {"member_id": state.member_id, "reservation_id": res_id, "idempotency_key": idem_key},
                    "summary": f"Cancel reservation {res_id}",
                }
                state.pending_confirmation = True
                replies.append(f"Please reply 'yes' to confirm cancelling reservation {res_id}.")
                return ReActResult(reply=" ".join(replies), trace=trace, needs_confirmation=True, completed=False)

        return ReActResult(reply=" ".join(replies) if replies else "How can I help you with library services today?", trace=trace)
