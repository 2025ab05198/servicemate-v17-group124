"""Short-term and Long-term memory (Semantic + Episodic) with privacy & forget cascade (Task 4)."""
from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Dict, List, Tuple

from src.db import get_connection


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~0.75 words/token + mixed-language subword factor)."""
    if not text:
        return 0
    words = text.split()
    return max(1, int(math.ceil(len(words) * 1.35)))


class ShortTermMemory:
    """Supports three comparable strategies: full_buffer, sliding_window, summary_plus_recent."""

    @staticmethod
    def build_history(
        history: List[Dict[str, str]],
        strategy: str = "sliding_window",
        window_turns: int = 4,
        rolling_summary: str = "",
    ) -> Tuple[List[Dict[str, str]], int]:
        if strategy == "full_buffer":
            msgs = list(history)
        elif strategy == "sliding_window":
            # Each turn = 2 messages (user + assistant)
            msgs = list(history[-(window_turns * 2):])
        elif strategy == "summary_plus_recent":
            recent = list(history[-4:])  # Last 2 turns
            msgs = []
            if rolling_summary:
                msgs.append({"role": "system", "content": f"Conversation summary so far: {rolling_summary}"})
            msgs.extend(recent)
        else:
            raise ValueError(f"Unknown STM strategy: {strategy}")

        tokens = sum(estimate_tokens(m["content"]) + 4 for m in msgs)
        return msgs, tokens

    @staticmethod
    def update_summary(existing_summary: str, user_msg: str, assistant_msg: str) -> str:
        snippet = f"Patron asked: '{user_msg[:75]}' -> Desk replied: '{assistant_msg[:85]}'."
        combined = f"{existing_summary} {snippet}".strip()
        # Keep summary concise (<= 450 chars)
        return combined[-450:]


class LongTermMemory:
    """SQLite-backed Semantic + Episodic memory with hybrid relevance+recency retrieval and full forget cascade."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def save_semantic_fact(self, member_id: str, fact_key: str, fact_value: str, session_date: str, consented: bool = True) -> None:
        if not consented:
            return
        conn = get_connection(self.db_path)
        conn.execute(
            """INSERT INTO semantic_memory (member_id, fact_key, fact_value, consented, updated_on)
               VALUES (?, ?, ?, 1, ?)
               ON CONFLICT(member_id, fact_key) DO UPDATE SET
                 fact_value = excluded.fact_value,
                 updated_on = excluded.updated_on""",
            (member_id, fact_key.lower().strip(), fact_value.strip(), session_date),
        )
        conn.commit()
        conn.close()

    def add_episode(self, member_id: str, event_date: str, event_type: str, summary: str, keywords: str) -> None:
        conn = get_connection(self.db_path)
        conn.execute(
            "INSERT INTO episodic_memory (member_id, event_date, event_type, summary, keywords) VALUES (?, ?, ?, ?, ?)",
            (member_id, event_date, event_type, summary, keywords.lower()),
        )
        conn.commit()
        conn.close()

    def forget_fact(self, member_id: str, target: str) -> Dict[str, int]:
        """Hard-deletes matching facts from semantic_memory, episodic_memory, and active session_state."""
        t = target.lower().strip()
        conn = get_connection(self.db_path)
        sem_cur = conn.execute(
            "DELETE FROM semantic_memory WHERE member_id = ? AND (LOWER(fact_key) LIKE ? OR LOWER(fact_value) LIKE ?)",
            (member_id, f"%{t}%", f"%{t}%"),
        )
        epi_cur = conn.execute(
            "DELETE FROM episodic_memory WHERE member_id = ? AND (LOWER(summary) LIKE ? OR LOWER(keywords) LIKE ? OR LOWER(event_type) LIKE ?)",
            (member_id, f"%{t}%", f"%{t}%", f"%{t}%"),
        )
        # Also scrub from any persisted session state summaries for this member
        states = conn.execute("SELECT session_id, state_json FROM session_state WHERE member_id = ?", (member_id,)).fetchall()
        scrubbed_sessions = 0
        for row in states:
            if t in row["state_json"].lower():
                new_json = re.sub(re.escape(target), "[FORGOTTEN]", row["state_json"], flags=re.IGNORECASE)
                conn.execute("UPDATE session_state SET state_json = ? WHERE session_id = ?", (new_json, row["session_id"]))
                scrubbed_sessions += 1
        conn.commit()
        conn.close()
        return {
            "semantic_deleted": sem_cur.rowcount,
            "episodic_deleted": epi_cur.rowcount,
            "sessions_scrubbed": scrubbed_sessions,
        }

    def inspect_all(self, member_id: str) -> Dict[str, Any]:
        """Truthful response payload for 'What do you remember about me?' (Task 4d)."""
        conn = get_connection(self.db_path)
        sem = [dict(r) for r in conn.execute("SELECT fact_key, fact_value, updated_on FROM semantic_memory WHERE member_id = ? ORDER BY fact_key", (member_id,)).fetchall()]
        epi = [dict(r) for r in conn.execute("SELECT event_date, event_type, summary FROM episodic_memory WHERE member_id = ? ORDER BY event_date DESC", (member_id,)).fetchall()]
        conn.close()
        return {"semantic_facts": sem, "episodic_events": epi}

    def retrieve(
        self,
        member_id: str,
        query: str,
        current_date: str,
        top_k: int = 3,
        ranking: str = "hybrid",  # "hybrid" (relevance + recency) vs "recency_only"
    ) -> Dict[str, Any]:
        conn = get_connection(self.db_path)
        sem = [dict(r) for r in conn.execute("SELECT fact_key, fact_value, updated_on FROM semantic_memory WHERE member_id = ?", (member_id,)).fetchall()]
        episodes = [dict(r) for r in conn.execute("SELECT * FROM episodic_memory WHERE member_id = ?", (member_id,)).fetchall()]
        conn.close()

        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        today = date.fromisoformat(current_date)

        scored = []
        for ep in episodes:
            ep_date = date.fromisoformat(ep["event_date"])
            days_old = max(0, (today - ep_date).days)
            recency_score = 1.0 / (1.0 + 0.08 * days_old)

            ep_tokens = set(re.findall(r"[a-z0-9]+", f"{ep['summary']} {ep['keywords']} {ep['event_type']}".lower()))
            overlap = len(q_tokens.intersection(ep_tokens))
            relevance_score = overlap / max(1, len(q_tokens))

            score = recency_score if ranking == "recency_only" else (0.65 * relevance_score + 0.35 * recency_score)
            scored.append((round(score, 4), ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_episodes = [{"score": s, **e} for s, e in scored[:top_k]]
        return {"semantic_facts": sem, "episodic_events": top_episodes}
