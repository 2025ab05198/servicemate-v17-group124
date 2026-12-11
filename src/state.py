"""External conversation state persisted in SQLite for crash/restart resumability (Task 3d & 4a)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.db import get_connection


@dataclass
class ConversationState:
    session_id: str
    member_id: str
    session_date: str
    turn_count: int = 0
    active_intent: Optional[str] = None
    preferred_language: str = "en"
    collected_slots: Dict[str, Any] = field(default_factory=dict)
    pending_action: Optional[Dict[str, Any]] = None
    pending_confirmation: bool = False
    pending_memory_consent: Optional[Dict[str, str]] = None
    history: List[Dict[str, str]] = field(default_factory=list)
    rolling_summary: str = ""

    def save(self, db_path: str) -> None:
        conn = get_connection(db_path)
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """INSERT INTO session_state (session_id, member_id, session_date, state_json, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE SET
                 state_json = excluded.state_json,
                 updated_at = excluded.updated_at""",
            (self.session_id, self.member_id, self.session_date, json.dumps(asdict(self)), now),
        )
        conn.commit()
        conn.close()

    @classmethod
    def load(cls, db_path: str, session_id: str) -> Optional["ConversationState"]:
        conn = get_connection(db_path)
        row = conn.execute("SELECT state_json FROM session_state WHERE session_id = ?", (session_id,)).fetchone()
        conn.close()
        if not row:
            return None
        return cls(**json.loads(row["state_json"]))
