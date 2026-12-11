"""Pytest unit and integration tests for ServiceMate V17."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.db import init_and_seed_db
from src.lang_handler import detect_and_normalize
from src.manager import ConversationManager
from src.memory import LongTermMemory


def test_mixed_language_detection_and_normalization():
    hi = detect_and_normalize("Mera fine kitna hai aur Clean Code kal reserve kar do", "2026-11-15")
    assert hi.detected_lang == "hinglish"
    assert hi.resolved_date_hint == "2026-11-16"
    assert "reserve book" in hi.normalized_text

    ta = detect_and_normalize("Enaku Clean Code book naalai reserve pannunga", "2026-11-15")
    assert ta.detected_lang == "tanglish"
    assert ta.resolved_date_hint == "2026-11-16"


def test_confirmation_gate_and_restart_resume(tmp_path):
    db = str(tmp_path / "test.db")
    log = str(tmp_path / "test.jsonl")
    init_and_seed_db(db, reset=True)

    mgr1 = ConversationManager(db_path=db, log_path=log)
    st1 = mgr1.start_or_resume_session("SES-T1", "MEM101", "2026-11-15")
    r1 = mgr1.handle_turn(st1, "Reserve Clean Code for me.")
    assert st1.pending_confirmation is True
    assert "confirm" in r1["reply"].lower()

    # Simulate crash & restart
    mgr2 = ConversationManager(db_path=db, log_path=log)
    st2 = mgr2.start_or_resume_session("SES-T1", "MEM101", "2026-11-15")
    assert st2.pending_confirmation is True
    r2 = mgr2.handle_turn(st2, "Yes, confirm")
    assert "confirmed" in r2["reply"].lower()
    assert st2.pending_confirmation is False


def test_forget_cascade_removes_everywhere(tmp_path):
    db = str(tmp_path / "ltm.db")
    init_and_seed_db(db, reset=True)
    ltm = LongTermMemory(db)
    ltm.save_semantic_fact("MEM101", "preferred_branch", "South Wing", "2026-11-15")
    ltm.add_episode("MEM101", "2026-11-15", "preference", "Patron selected South Wing branch.", "branch south wing")
    res = ltm.forget_fact("MEM101", "branch")
    assert res["semantic_deleted"] == 1
    assert res["episodic_deleted"] == 1
    assert ltm.inspect_all("MEM101")["semantic_facts"] == []
