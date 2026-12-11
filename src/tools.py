"""Domain tools, Pydantic validation, idempotency, ownership checks, and preflight cache."""
from __future__ import annotations

import json
import time
import uuid
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, ValidationError

from src.db import get_connection
from src.logger import EventLogger


class SearchBooksInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=120)
    branch: Optional[str] = None


class BookIdInput(BaseModel):
    book_id: str = Field(..., pattern=r"^BK\d{3}$")


class MemberOnlyInput(BaseModel):
    member_id: str = Field(..., pattern=r"^MEM\d{3}$")


class ReserveBookInput(BaseModel):
    member_id: str = Field(..., pattern=r"^MEM\d{3}$")
    book_id: str = Field(..., pattern=r"^BK\d{3}$")
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    idempotency_key: str = Field(..., min_length=6)


class CancelReservationInput(BaseModel):
    member_id: str = Field(..., pattern=r"^MEM\d{3}$")
    reservation_id: str = Field(..., pattern=r"^RES\d{4}$")
    idempotency_key: str = Field(..., min_length=6)


class LibraryTools:
    """Executes validated library tools against SQLite with TTL catalog cache and preflight checks."""

    FINE_BLOCK_THRESHOLD_INR = 200.0
    CACHE_TTL_SECONDS = 120.0

    def __init__(self, db_path: str, logger: EventLogger, enable_cache: bool = True):
        self.db_path = db_path
        self.logger = logger
        self.enable_cache = enable_cache
        self._search_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.simulate_db_error_once: bool = False

    def _log(
        self,
        session_id: str,
        turn_id: int,
        tool_name: str,
        args: Dict[str, Any],
        status: str,
        t0: float,
        error_code: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        cache_hit: bool = False,
        test_case_id: Optional[str] = None,
    ) -> None:
        self.logger.log_tool_call(
            session_id=session_id,
            turn_id=turn_id,
            tool_name=tool_name,
            args=args,
            status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_code=error_code,
            idempotency_key=idempotency_key,
            cache_hit=cache_hit,
            test_case_id=test_case_id,
        )

    def search_books(
        self,
        args: Dict[str, Any],
        *,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            inp = SearchBooksInput.model_validate(args)
        except ValidationError as e:
            self._log(session_id, turn_id, "search_books", args, "validation_error", t0, "INVALID_ARGS", test_case_id=test_case_id)
            return {"ok": False, "error_code": "INVALID_ARGS", "message": str(e)}

        cache_key = f"{inp.query.lower().strip()}|{(inp.branch or '').lower().strip()}"
        if self.enable_cache and cache_key in self._search_cache:
            ts, cached_res = self._search_cache[cache_key]
            if (time.perf_counter() - ts) < self.CACHE_TTL_SECONDS:
                self._log(session_id, turn_id, "search_books", args, "ok", t0, cache_hit=True, test_case_id=test_case_id)
                return cached_res

        if self.simulate_db_error_once:
            self.simulate_db_error_once = False
            self._log(session_id, turn_id, "search_books", args, "error", t0, "DB_TIMEOUT", test_case_id=test_case_id)
            return {"ok": False, "error_code": "DB_TIMEOUT", "message": "Catalog database temporarily timed out."}

        conn = get_connection(self.db_path)
        like = f"%{inp.query.strip()}%"
        sql = "SELECT * FROM books WHERE (LOWER(title) LIKE LOWER(?) OR LOWER(author) LIKE LOWER(?) OR LOWER(genre) LIKE LOWER(?) OR isbn = ?)"
        params: List[Any] = [like, like, like, inp.query.strip()]
        if inp.branch:
            sql += " AND LOWER(branch) = LOWER(?)"
            params.append(inp.branch)
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        conn.close()

        res = {"ok": True, "count": len(rows), "books": rows}
        if self.enable_cache:
            self._search_cache[cache_key] = (time.perf_counter(), res)
        self._log(session_id, turn_id, "search_books", args, "ok", t0, cache_hit=False, test_case_id=test_case_id)
        return res

    def check_availability(
        self,
        args: Dict[str, Any],
        *,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            inp = BookIdInput.model_validate(args)
        except ValidationError as e:
            self._log(session_id, turn_id, "check_availability", args, "validation_error", t0, "INVALID_BOOK_ID", test_case_id=test_case_id)
            return {"ok": False, "error_code": "INVALID_BOOK_ID", "message": str(e)}

        conn = get_connection(self.db_path)
        row = conn.execute("SELECT * FROM books WHERE book_id = ?", (inp.book_id,)).fetchone()
        conn.close()
        if not row:
            self._log(session_id, turn_id, "check_availability", args, "not_found", t0, "BOOK_NOT_FOUND", test_case_id=test_case_id)
            return {"ok": False, "error_code": "BOOK_NOT_FOUND", "message": f"Book {inp.book_id} was not found."}

        b = dict(row)
        self._log(session_id, turn_id, "check_availability", args, "ok", t0, test_case_id=test_case_id)
        return {
            "ok": True,
            "book_id": b["book_id"],
            "title": b["title"],
            "branch": b["branch"],
            "available_copies": b["available_copies"],
            "total_copies": b["total_copies"],
            "is_reference_only": bool(b["is_reference_only"]),
        }

    def check_fines(
        self,
        args: Dict[str, Any],
        *,
        current_member_id: str,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            inp = MemberOnlyInput.model_validate(args)
        except ValidationError as e:
            self._log(session_id, turn_id, "check_fines", args, "validation_error", t0, "INVALID_MEMBER_ID", test_case_id=test_case_id)
            return {"ok": False, "error_code": "INVALID_MEMBER_ID", "message": str(e)}

        if inp.member_id != current_member_id:
            self._log(session_id, turn_id, "check_fines", args, "forbidden", t0, "OWNERSHIP_VIOLATION", test_case_id=test_case_id)
            return {"ok": False, "error_code": "OWNERSHIP_VIOLATION", "message": "You can only view your own library fines."}

        conn = get_connection(self.db_path)
        row = conn.execute("SELECT member_id, tier, unpaid_fines_inr, max_reservations FROM members WHERE member_id = ?", (inp.member_id,)).fetchone()
        conn.close()
        if not row:
            self._log(session_id, turn_id, "check_fines", args, "not_found", t0, "MEMBER_NOT_FOUND", test_case_id=test_case_id)
            return {"ok": False, "error_code": "MEMBER_NOT_FOUND", "message": "Member account not found."}

        m = dict(row)
        blocked = m["unpaid_fines_inr"] > self.FINE_BLOCK_THRESHOLD_INR
        self._log(session_id, turn_id, "check_fines", args, "ok", t0, test_case_id=test_case_id)
        return {
            "ok": True,
            "member_id": m["member_id"],
            "unpaid_fines_inr": m["unpaid_fines_inr"],
            "borrowing_blocked": blocked,
            "block_threshold_inr": self.FINE_BLOCK_THRESHOLD_INR,
        }

    def get_member_reservations(
        self,
        args: Dict[str, Any],
        *,
        current_member_id: str,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            inp = MemberOnlyInput.model_validate(args)
        except ValidationError as e:
            self._log(session_id, turn_id, "get_member_reservations", args, "validation_error", t0, "INVALID_MEMBER_ID", test_case_id=test_case_id)
            return {"ok": False, "error_code": "INVALID_MEMBER_ID", "message": str(e)}

        if inp.member_id != current_member_id:
            self._log(session_id, turn_id, "get_member_reservations", args, "forbidden", t0, "OWNERSHIP_VIOLATION", test_case_id=test_case_id)
            return {"ok": False, "error_code": "OWNERSHIP_VIOLATION", "message": "You can only view your own reservations."}

        conn = get_connection(self.db_path)
        rows = conn.execute(
            """SELECT r.reservation_id, r.book_id, b.title, r.status, r.reserved_on, r.pickup_by
               FROM reservations r JOIN books b ON r.book_id = b.book_id
               WHERE r.member_id = ? AND r.status = 'ACTIVE'""",
            (inp.member_id,),
        ).fetchall()
        conn.close()
        res = {"ok": True, "reservations": [dict(r) for r in rows]}
        self._log(session_id, turn_id, "get_member_reservations", args, "ok", t0, test_case_id=test_case_id)
        return res

    def preflight_reservation_eligibility(
        self,
        *,
        member_id: str,
        book_id: str,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Own Improvement (Task 6): Pre-confirmation eligibility preflight check.
        Validates fine limits, max active reservations, reference-only rule, and stock
        BEFORE asking the patron for confirmation, preventing frustrating dead-end confirmations.
        """
        t0 = time.perf_counter()
        conn = get_connection(self.db_path)
        member = conn.execute("SELECT * FROM members WHERE member_id = ?", (member_id,)).fetchone()
        book = conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
        active_count = conn.execute(
            "SELECT COUNT(*) AS c FROM reservations WHERE member_id = ? AND status = 'ACTIVE'",
            (member_id,),
        ).fetchone()["c"]
        conn.close()

        if not member:
            self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "refused", t0, "MEMBER_NOT_FOUND", test_case_id=test_case_id)
            return {"eligible": False, "error_code": "MEMBER_NOT_FOUND", "reason": "Member account not found."}
        if not book:
            self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "refused", t0, "BOOK_NOT_FOUND", test_case_id=test_case_id)
            return {"eligible": False, "error_code": "BOOK_NOT_FOUND", "reason": f"Book {book_id} does not exist."}
        if member["unpaid_fines_inr"] > self.FINE_BLOCK_THRESHOLD_INR:
            self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "refused", t0, "FINE_LIMIT_EXCEEDED", test_case_id=test_case_id)
            return {
                "eligible": False,
                "error_code": "FINE_LIMIT_EXCEEDED",
                "reason": f"Unpaid fines of Rs {member['unpaid_fines_inr']:.0f} exceed the Rs {self.FINE_BLOCK_THRESHOLD_INR:.0f} limit. Please clear fines before reserving.",
            }
        if active_count >= member["max_reservations"]:
            self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "refused", t0, "MAX_RESERVATIONS_REACHED", test_case_id=test_case_id)
            return {
                "eligible": False,
                "error_code": "MAX_RESERVATIONS_REACHED",
                "reason": f"You already have {active_count} active reservations (limit: {member['max_reservations']}). Cancel one before reserving another.",
            }
        if book["is_reference_only"]:
            self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "refused", t0, "REFERENCE_ONLY", test_case_id=test_case_id)
            return {
                "eligible": False,
                "error_code": "REFERENCE_ONLY",
                "reason": f"'{book['title']}' is a reference-only volume and cannot be reserved for checkout.",
            }
        if book["available_copies"] <= 0:
            self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "refused", t0, "OUT_OF_STOCK", test_case_id=test_case_id)
            return {
                "eligible": False,
                "error_code": "OUT_OF_STOCK",
                "reason": f"'{book['title']}' currently has 0 available copies.",
            }

        self._log(session_id, turn_id, "preflight_eligibility", {"book_id": book_id}, "ok", t0, test_case_id=test_case_id)
        return {"eligible": True, "title": book["title"], "branch": book["branch"], "available_copies": book["available_copies"]}

    def reserve_book(
        self,
        args: Dict[str, Any],
        *,
        current_member_id: str,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            inp = ReserveBookInput.model_validate(args)
        except ValidationError as e:
            self._log(session_id, turn_id, "reserve_book", args, "validation_error", t0, "INVALID_ARGS", test_case_id=test_case_id)
            return {"ok": False, "error_code": "INVALID_ARGS", "message": str(e)}

        if inp.member_id != current_member_id:
            self._log(session_id, turn_id, "reserve_book", args, "forbidden", t0, "OWNERSHIP_VIOLATION", idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return {"ok": False, "error_code": "OWNERSHIP_VIOLATION", "message": "Cannot reserve a book on another member's account."}

        conn = get_connection(self.db_path)
        # Idempotency check: prevent duplicate reservation on retry/double-submit
        existing = conn.execute(
            "SELECT response_json FROM idempotency_keys WHERE idempotency_key = ?",
            (inp.idempotency_key,),
        ).fetchone()
        if existing:
            conn.close()
            cached = json.loads(existing["response_json"])
            cached["idempotent_replay"] = True
            self._log(session_id, turn_id, "reserve_book", args, "idempotent_replay", t0, idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return cached

        # Re-verify business rules atomically inside DB transaction
        preflight = self.preflight_reservation_eligibility(
            member_id=inp.member_id, book_id=inp.book_id, session_id=session_id, turn_id=turn_id, test_case_id=test_case_id
        )
        if not preflight["eligible"]:
            conn.close()
            self._log(session_id, turn_id, "reserve_book", args, "refused", t0, preflight["error_code"], idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return {"ok": False, "error_code": preflight["error_code"], "message": preflight["reason"]}

        res_id = f"RES{uuid.uuid4().int % 9000 + 1000}"
        pickup_by = (date.fromisoformat(inp.session_date) + timedelta(days=7)).isoformat()
        conn.execute("UPDATE books SET available_copies = available_copies - 1 WHERE book_id = ?", (inp.book_id,))
        conn.execute(
            "INSERT INTO reservations (reservation_id, member_id, book_id, status, reserved_on, pickup_by) VALUES (?, ?, ?, 'ACTIVE', ?, ?)",
            (res_id, inp.member_id, inp.book_id, inp.session_date, pickup_by),
        )
        result = {
            "ok": True,
            "reservation_id": res_id,
            "book_id": inp.book_id,
            "title": preflight["title"],
            "branch": preflight["branch"],
            "pickup_by": pickup_by,
            "idempotent_replay": False,
        }
        conn.execute(
            "INSERT INTO idempotency_keys (idempotency_key, member_id, tool_name, response_json, created_at) VALUES (?, ?, 'reserve_book', ?, ?)",
            (inp.idempotency_key, inp.member_id, json.dumps(result), inp.session_date),
        )
        conn.commit()
        conn.close()
        self._search_cache.clear()
        self._log(session_id, turn_id, "reserve_book", args, "ok", t0, idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
        return result

    def cancel_reservation(
        self,
        args: Dict[str, Any],
        *,
        current_member_id: str,
        session_id: str,
        turn_id: int,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            inp = CancelReservationInput.model_validate(args)
        except ValidationError as e:
            self._log(session_id, turn_id, "cancel_reservation", args, "validation_error", t0, "INVALID_ARGS", test_case_id=test_case_id)
            return {"ok": False, "error_code": "INVALID_ARGS", "message": str(e)}

        conn = get_connection(self.db_path)
        existing = conn.execute(
            "SELECT response_json FROM idempotency_keys WHERE idempotency_key = ?",
            (inp.idempotency_key,),
        ).fetchone()
        if existing:
            conn.close()
            cached = json.loads(existing["response_json"])
            cached["idempotent_replay"] = True
            self._log(session_id, turn_id, "cancel_reservation", args, "idempotent_replay", t0, idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return cached

        row = conn.execute("SELECT * FROM reservations WHERE reservation_id = ?", (inp.reservation_id,)).fetchone()
        if not row:
            conn.close()
            self._log(session_id, turn_id, "cancel_reservation", args, "not_found", t0, "RESERVATION_NOT_FOUND", idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return {"ok": False, "error_code": "RESERVATION_NOT_FOUND", "message": f"Reservation {inp.reservation_id} not found."}

        if row["member_id"] != current_member_id:
            conn.close()
            self._log(session_id, turn_id, "cancel_reservation", args, "forbidden", t0, "OWNERSHIP_VIOLATION", idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return {"ok": False, "error_code": "OWNERSHIP_VIOLATION", "message": f"Reservation {inp.reservation_id} belongs to another member and cannot be cancelled."}

        if row["status"] != "ACTIVE":
            conn.close()
            self._log(session_id, turn_id, "cancel_reservation", args, "refused", t0, "ALREADY_CANCELLED", idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
            return {"ok": False, "error_code": "ALREADY_CANCELLED", "message": f"Reservation {inp.reservation_id} is already {row['status']}."}

        conn.execute("UPDATE reservations SET status = 'CANCELLED' WHERE reservation_id = ?", (inp.reservation_id,))
        conn.execute("UPDATE books SET available_copies = available_copies + 1 WHERE book_id = ?", (row["book_id"],))
        result = {"ok": True, "reservation_id": inp.reservation_id, "book_id": row["book_id"], "status": "CANCELLED", "idempotent_replay": False}
        conn.execute(
            "INSERT INTO idempotency_keys (idempotency_key, member_id, tool_name, response_json, created_at) VALUES (?, ?, 'cancel_reservation', ?, datetime('now'))",
            (inp.idempotency_key, current_member_id, json.dumps(result)),
        )
        conn.commit()
        conn.close()
        self._search_cache.clear()
        self._log(session_id, turn_id, "cancel_reservation", args, "ok", t0, idempotency_key=inp.idempotency_key, test_case_id=test_case_id)
        return result
