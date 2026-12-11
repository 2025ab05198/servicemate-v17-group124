"""Structured JSONL logger with PII scrubbing for ServiceMate V17."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
SENSITIVE_KEYS = {"email", "phone", "address", "personal_note", "patron_name"}


def scrub_text(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


def scrub_payload(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            if k.lower() in SENSITIVE_KEYS:
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = scrub_payload(v)
        return cleaned
    if isinstance(obj, list):
        return [scrub_payload(x) for x in obj]
    if isinstance(obj, str):
        return scrub_text(obj)
    return obj


class EventLogger:
    def __init__(self, log_path: str | Path = "logs/servicemate_run.jsonl"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: Dict[str, Any]) -> None:
        record["ts_utc"] = datetime.now(timezone.utc).isoformat()
        sanitized = scrub_payload(record)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sanitized, ensure_ascii=False) + "\n")

    def log_llm_call(
        self,
        *,
        session_id: str,
        turn_id: int,
        phase: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        temperature: float,
        language: str = "en",
        prompt_version: str = "v2",
        strategy: str = "few_shot_cot",
        cache_hit: bool = False,
        validation_ok: bool = True,
        recovery_used: bool = False,
        test_case_id: Optional[str] = None,
    ) -> None:
        self._write(
            {
                "event_type": "llm_call",
                "session_id": session_id,
                "turn_id": turn_id,
                "test_case_id": test_case_id,
                "phase": phase,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "latency_ms": round(latency_ms, 2),
                "temperature": temperature,
                "language": language,
                "prompt_version": prompt_version,
                "strategy": strategy,
                "cache_hit": cache_hit,
                "validation_ok": validation_ok,
                "recovery_used": recovery_used,
            }
        )

    def log_tool_call(
        self,
        *,
        session_id: str,
        turn_id: int,
        tool_name: str,
        args: Dict[str, Any],
        status: str,
        latency_ms: float,
        error_code: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        cache_hit: bool = False,
        test_case_id: Optional[str] = None,
    ) -> None:
        self._write(
            {
                "event_type": "tool_call",
                "session_id": session_id,
                "turn_id": turn_id,
                "test_case_id": test_case_id,
                "tool_name": tool_name,
                "args": args,
                "status": status,
                "error_code": error_code,
                "latency_ms": round(latency_ms, 2),
                "idempotency_key": idempotency_key,
                "cache_hit": cache_hit,
            }
        )

    def log_eval_result(
        self,
        *,
        test_case_id: str,
        category: str,
        language: str,
        model: str,
        passed: bool,
        pattern: str,
        details: Dict[str, Any],
    ) -> None:
        self._write(
            {
                "event_type": "eval_result",
                "test_case_id": test_case_id,
                "category": category,
                "language": language,
                "model": model,
                "passed": passed,
                "pattern": pattern,
                "details": details,
            }
        )
