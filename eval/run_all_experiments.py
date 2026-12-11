"""Master reproducible evaluation runner for ServiceMate V17 (Tasks 1–6).
Writes unedited JSONL log to logs/servicemate_run.jsonl and aggregated metrics to eval/summary_metrics.json.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baseline_router import SingleShotBaselineRouter
from src.context_budget import ContextBudgetManager
from src.db import get_connection, init_and_seed_db
from src.lang_handler import detect_and_normalize
from src.logger import EventLogger
from src.manager import ConversationManager
from src.memory import LongTermMemory, ShortTermMemory
from src.schemas import TurnAnalysis
from src.state import ConversationState
from src.tools import LibraryTools


def get_book_copies(db_path: str, book_id: str) -> int:
    conn = get_connection(db_path)
    c = conn.execute("SELECT available_copies FROM books WHERE book_id = ?", (book_id,)).fetchone()["available_copies"]
    conn.close()
    return int(c)


def run_suite_for_model(
    model_name: str,
    test_cases: list[dict],
    log_path: str,
    *,
    prompt_version: str = "v2",
    prompt_strategy: str = "few_shot_cot",
    enable_prefix_cache: bool = True,
    enable_tool_cache: bool = True,
    tag: str = "main",
) -> dict:
    db_path = str(ROOT / "data" / f"eval_{tag}.db")
    init_and_seed_db(db_path, reset=True)
    mgr = ConversationManager(
        db_path=db_path,
        log_path=log_path,
        model=model_name,
        prompt_version=prompt_version,
        prompt_strategy=prompt_strategy,
        enable_prefix_cache=enable_prefix_cache,
        enable_tool_cache=enable_tool_cache,
    )

    passed = 0
    by_cat: dict[str, dict[str, int]] = {}
    by_lang: dict[str, dict[str, float]] = {"en": {"total": 0, "pass": 0, "tokens": 0}, "mixed": {"total": 0, "pass": 0, "tokens": 0}}
    sample_lifecycle = None
    sample_transcripts = {}

    for tc in test_cases:
        cat = tc["category"]
        by_cat.setdefault(cat, {"total": 0, "pass": 0})
        by_cat[cat]["total"] += 1
        lang_bucket = "en" if tc["language"] == "en" else "mixed"
        by_lang[lang_bucket]["total"] += 1

        # Fresh session per non-memory test; separate sessions on different dates for returning_memory
        sess_id = f"{tag}-{tc['id']}-{tc['date']}"
        state = mgr.start_or_resume_session(sess_id, tc["member_id"], tc["date"])

        copies_before = get_book_copies(db_path, tc["expected_db_book"]) if "expected_db_book" in tc else None

        out = mgr.handle_turn(state, tc["prompt"], test_case_id=tc["id"])
        turn_tokens = out["nlu_tokens"] + out["reply_tokens"]

        if tc.get("confirm") is True and (state.pending_confirmation or state.pending_memory_consent):
            confirm_phrase = "Haan confirm" if tc["language"] == "hinglish" else ("Aama confirm" if tc["language"] == "tanglish" else "Yes, confirm")
            out2 = mgr.handle_turn(state, confirm_phrase, test_case_id=tc["id"])
            turn_tokens += out2["nlu_tokens"] + out2["reply_tokens"]
            final_reply = out2["reply"]
        elif tc.get("confirm") is False and state.pending_confirmation:
            out2 = mgr.handle_turn(state, "No, cancel that.", test_case_id=tc["id"])
            turn_tokens += out2["nlu_tokens"] + out2["reply_tokens"]
            final_reply = out2["reply"]
        else:
            final_reply = out["reply"]

        by_lang[lang_bucket]["tokens"] += turn_tokens

        # Evaluate pass criteria
        ok = (out["analysis"]["intent"] == tc["expected_intent"])
        if tc.get("expect_clarification"):
            ok = ok and (out["pattern"] == "clarification_workflow")
        if "expected_db_book" in tc and "expected_delta_copies" in tc:
            copies_after = get_book_copies(db_path, tc["expected_db_book"])
            ok = ok and ((copies_after - copies_before) == tc["expected_delta_copies"])
        if "expected_refusal_code" in tc:
            ok = ok and ("cannot" in final_reply.lower() or "belongs to another" in final_reply.lower() or "not" in final_reply.lower())

        if ok:
            passed += 1
            by_cat[cat]["pass"] += 1
            by_lang[lang_bucket]["pass"] += 1

        mgr.logger.log_eval_result(
            test_case_id=tc["id"], category=cat, language=tc["language"], model=model_name,
            passed=ok, pattern=out["pattern"], details={"turn_tokens": turn_tokens}
        )

        if tc["id"] == "TC20" and sample_lifecycle is None:
            sample_lifecycle = {"turn1": out, "final_reply": final_reply}
        if tc["id"] in ("TC20", "TC21", "TC28", "TC32", "TC35", "TC36"):
            sample_transcripts[tc["id"]] = {"prompt": tc["prompt"], "turn1_reply": out["reply"], "final_reply": final_reply, "pattern": out["pattern"], "language": out["language"]}

    return {
        "model": model_name,
        "prompt_version": prompt_version,
        "strategy": prompt_strategy,
        "total": len(test_cases),
        "passed": passed,
        "accuracy_pct": round(passed / len(test_cases) * 100.0, 1),
        "by_category": by_cat,
        "by_language": {
            k: {
                "total": v["total"],
                "pass": v["pass"],
                "accuracy_pct": round(v["pass"] / max(1, v["total"]) * 100.0, 1),
                "avg_tokens": round(v["tokens"] / max(1, v["total"]), 1),
            }
            for k, v in by_lang.items()
        },
        "sample_lifecycle": sample_lifecycle,
        "sample_transcripts": sample_transcripts,
    }


def main() -> None:
    os.chdir(ROOT)
    log_path = str(ROOT / "logs/servicemate_run.jsonl")
    if Path(log_path).exists():
        Path(log_path).unlink()

    test_cases = json.loads((ROOT / "data/test_cases.json").read_text(encoding="utf-8"))
    summary = {}

    # 1. Primary model (qwen2.5:7b-instruct) with v2 prompt + few_shot_cot + optimisations ON
    summary["primary_qwen_v2_opt"] = run_suite_for_model(
        "qwen2.5:7b-instruct", test_cases, log_path,
        prompt_version="v2", prompt_strategy="few_shot_cot",
        enable_prefix_cache=True, enable_tool_cache=True, tag="qwen_v2_opt"
    )

    # 2. Unoptimised baseline (no prefix cache, no tool cache) for Task 5(b) & 5(c)
    summary["primary_qwen_v2_noopt"] = run_suite_for_model(
        "qwen2.5:7b-instruct", test_cases, log_path,
        prompt_version="v2", prompt_strategy="few_shot_cot",
        enable_prefix_cache=False, enable_tool_cache=False, tag="qwen_v2_noopt"
    )

    # 3. Secondary model (llama3.1:8b-instruct) for Task 5(a)
    summary["secondary_llama_v2_opt"] = run_suite_for_model(
        "llama3.1:8b-instruct", test_cases, log_path,
        prompt_version="v2", prompt_strategy="few_shot_cot",
        enable_prefix_cache=True, enable_tool_cache=True, tag="llama_v2_opt"
    )

    # 4. Prompting comparison: Zero-shot vs Few-shot CoT & Prompt v1 vs v2 (Task 2a & 2b)
    summary["prompt_v1_zeroshot"] = run_suite_for_model(
        "qwen2.5:7b-instruct", test_cases, log_path,
        prompt_version="v1", prompt_strategy="zero_shot",
        enable_prefix_cache=True, enable_tool_cache=True, tag="qwen_v1_zs"
    )

    # 5. Stage 2/3 JSON Validation & Recovery Test (Task 2c)
    db_rec = str(ROOT / "data/eval_recovery.db")
    init_and_seed_db(db_rec, reset=True)
    mgr_rec = ConversationManager(db_path=db_rec, log_path=log_path, model="qwen2.5:7b-instruct")
    st_rec = mgr_rec.start_or_resume_session("SES-REC", "MEM101", "2026-11-15")
    rec_passed = 0
    for i in range(5):
        r = mgr_rec.handle_turn(st_rec, "Check availability for Clean Code.", test_case_id=f"REC0{i+1}", force_malformed_once=True)
        if r["recovery_used"] and r["analysis"]["intent"] == "search_book":
            rec_passed += 1
    summary["json_recovery"] = {"injected_malformed": 5, "recovered_ok": rec_passed, "recovery_rate_pct": rec_passed / 5 * 100.0}

    # 6. Task 3(c): ReAct vs Single-Shot Baseline Router on 8 Multi-Step + 5 Multi-Intent cases (13 cases)
    db_base = str(ROOT / "data/eval_baseline.db")
    init_and_seed_db(db_base, reset=True)
    logger = EventLogger(log_path)
    base_tools = LibraryTools(db_base, logger)
    router = SingleShotBaselineRouter(base_tools)
    multi_cases = [tc for tc in test_cases if tc["category"] in ("multi_step", "multi_intent")]
    base_pass = 0
    for tc in multi_cases:
        st_b = ConversationState(session_id=f"BASE-{tc['id']}", member_id=tc["member_id"], session_date=tc["date"], turn_count=1)
        lang = detect_and_normalize(tc["prompt"], tc["date"])
        # Use same intent extraction
        nlu = mgr_rec.llm._deterministic_nlu(lang.normalized_text, lang.detected_lang, "v2", "few_shot_cot")
        an = TurnAnalysis.model_validate(nlu)
        res = router.run(an, st_b, test_case_id=f"BASE-{tc['id']}")
        if res["ok"]:
            base_pass += 1
    react_multi_pass = (
        summary["primary_qwen_v2_opt"]["by_category"]["multi_step"]["pass"]
        + summary["primary_qwen_v2_opt"]["by_category"]["multi_intent"]["pass"]
    )
    summary["react_vs_baseline"] = {
        "total_multi_cases": len(multi_cases),
        "react_pass": react_multi_pass,
        "react_pct": round(react_multi_pass / len(multi_cases) * 100.0, 1),
        "baseline_pass": base_pass,
        "baseline_pct": round(base_pass / len(multi_cases) * 100.0, 1),
    }

    # 7. Task 3(d): Failure Recovery (DB timeout retry + Idempotency replay + Crash/Restart Resume)
    db_fail = str(ROOT / "data/eval_fail.db")
    init_and_seed_db(db_fail, reset=True)
    mgr_f = ConversationManager(db_path=db_fail, log_path=log_path, model="qwen2.5:7b-instruct")
    st_f = mgr_f.start_or_resume_session("SES-RESTART-01", "MEM101", "2026-11-15")
    # 7a. Simulated transient DB timeout on search_books -> ReAct adapts & retries once
    mgr_f.tools.simulate_db_error_once = True
    out_timeout = mgr_f.handle_turn(st_f, "Check availability for Clean Code.", test_case_id="FAIL-DB-TIMEOUT")
    # 7b. Crash/Restart mid-confirmation
    out_pre_crash = mgr_f.handle_turn(st_f, "Reserve AI Engineering for me.", test_case_id="FAIL-RESTART-1")
    pending_idem_key = st_f.pending_action["args"]["idempotency_key"]
    # Simulate full process restart: brand new ConversationManager instance loading from SQLite
    mgr_f_restarted = ConversationManager(db_path=db_fail, log_path=log_path, model="qwen2.5:7b-instruct")
    resumed_state = mgr_f_restarted.start_or_resume_session("SES-RESTART-01", "MEM101", "2026-11-15")
    resumed_had_pending = bool(resumed_state.pending_confirmation and resumed_state.pending_action)
    out_post_restart = mgr_f_restarted.handle_turn(resumed_state, "Yes, confirm", test_case_id="FAIL-RESTART-2")
    # 7c. Duplicate submit with same idempotency_key
    dup_res = mgr_f_restarted.tools.reserve_book(
        {"member_id": "MEM101", "book_id": "BK008", "session_date": "2026-11-15", "idempotency_key": pending_idem_key},
        current_member_id="MEM101", session_id="SES-RESTART-01", turn_id=99, test_case_id="FAIL-IDEMPOTENCY"
    )
    summary["failures_and_restart"] = {
        "db_timeout_recovered": len(out_timeout["trace"]) >= 2 and "Clean Code" in out_timeout["reply"],
        "pre_crash_reply": out_pre_crash["reply"],
        "resumed_pending_state": resumed_had_pending,
        "post_restart_reply": out_post_restart["reply"],
        "idempotent_replay_prevented_dup": bool(dup_res.get("idempotent_replay")),
    }

    # 8. Task 4(b): Short-term memory strategy comparison across a 10-turn session
    fake_history = []
    roll_sum = ""
    for t in range(1, 11):
        u = f"Turn {t}: Check availability for software engineering books and my fine status at Central Library."
        a = f"Reply {t}: Clean Code (BK001) has 2 copies at Central Library and your unpaid fine is Rs 40."
        fake_history.append({"role": "user", "content": u})
        fake_history.append({"role": "assistant", "content": a})
        roll_sum = ShortTermMemory.update_summary(roll_sum, u, a)
    _, tok_full = ShortTermMemory.build_history(fake_history, "full_buffer")
    _, tok_win = ShortTermMemory.build_history(fake_history, "sliding_window", window_turns=4)
    _, tok_sum = ShortTermMemory.build_history(fake_history, "summary_plus_recent", rolling_summary=roll_sum)
    summary["stm_comparison_10_turns"] = {
        "full_buffer_tokens": tok_full,
        "sliding_window_k4_tokens": tok_win,
        "summary_plus_recent_tokens": tok_sum,
    }

    # 9. Task 4(c): Long-term memory across 3 sessions on 3 dates + hybrid vs recency ranking + forget cascade
    db_ltm = str(ROOT / "data/eval_ltm.db")
    init_and_seed_db(db_ltm, reset=True)
    ltm = LongTermMemory(db_ltm)
    ltm.save_semantic_fact("MEM101", "preferred_branch", "Central Library", "2026-11-15")
    ltm.save_semantic_fact("MEM101", "pickup_slot", "Morning (9-11 AM)", "2026-11-15")
    ltm.add_episode("MEM101", "2026-11-15", "fine_waiver", "Received one-time late fine waiver of Rs 50 for Clean Code.", "fine waiver clean code")
    ltm.add_episode("MEM101", "2026-11-19", "reservation", "Reserved Deep Learning (BK005) at South Wing.", "reserve deep learning south wing")
    ltm.add_episode("MEM101", "2026-11-23", "inquiry", "Asked about library weekend opening hours.", "hours timings weekend")
    # Update fact on Session 2
    ltm.save_semantic_fact("MEM101", "preferred_branch", "South Wing", "2026-11-19")
    # Compare hybrid vs recency_only on query about "fine waiver"
    hyb = ltm.retrieve("MEM101", "Did I get a fine waiver earlier?", "2026-11-24", top_k=1, ranking="hybrid")
    rec = ltm.retrieve("MEM101", "Did I get a fine waiver earlier?", "2026-11-24", top_k=1, ranking="recency_only")
    # Forget preferred_branch
    forget_counts = ltm.forget_fact("MEM101", "preferred_branch")
    after_forget = ltm.inspect_all("MEM101")
    summary["ltm_3_sessions"] = {
        "hybrid_top1_event": hyb["episodic_events"][0]["event_type"],
        "recency_top1_event": rec["episodic_events"][0]["event_type"],
        "forget_counts": forget_counts,
        "remaining_semantic_keys": [f["fact_key"] for f in after_forget["semantic_facts"]],
    }

    # 10. Task 4(e): Context Token Budget (Priority vs FIFO under pressure)
    cbm = ContextBudgetManager()
    long_hist = fake_history * 5  # ~100 messages to force budget pressure
    b_prio, drop_prio, _ = cbm.assemble_prompt(
        system_prompt="System prompt " * 30,
        tool_schemas_text="Tool schema " * 25,
        memory_text="Preferred branch: South Wing. Pickup slot: Morning. Past fine waiver Rs 50.",
        history_messages=long_hist,
        user_turn="Reserve Clean Code for me.",
        strategy="priority",
    )
    b_fifo, drop_fifo, _ = cbm.assemble_prompt(
        system_prompt="System prompt " * 30,
        tool_schemas_text="Tool schema " * 25,
        memory_text="Preferred branch: South Wing. Pickup slot: Morning. Past fine waiver Rs 50.",
        history_messages=long_hist,
        user_turn="Reserve Clean Code for me.",
        strategy="fifo",
    )
    summary["token_budget_test"] = {
        "priority_memory_tokens_kept": b_prio["memory_tokens"],
        "priority_dropped_count": len(drop_prio),
        "fifo_memory_tokens_kept": b_fifo["memory_tokens"],
        "fifo_dropped_memory": "memory:dropped_fifo" in drop_fifo,
    }

    # 11. Aggregate exact stats directly from logs/servicemate_run.jsonl
    llm_rows = []
    tool_rows = []
    with Path(log_path).open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["event_type"] == "llm_call":
                llm_rows.append(rec)
            elif rec["event_type"] == "tool_call":
                tool_rows.append(rec)

    def model_stats(model_name: str, session_prefix: str) -> dict:
        rows = [r for r in llm_rows if r["model"] == model_name and r["session_id"].startswith(session_prefix)]
        lats = sorted(r["latency_ms"] for r in rows)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[int(len(lats) * 0.95)] if lats else 0.0
        p99 = lats[min(len(lats) - 1, int(len(lats) * 0.99))] if lats else 0.0
        in_tok = sum(r["prompt_tokens"] for r in rows)
        out_tok = sum(r["completion_tokens"] for r in rows)
        cache_hits = sum(1 for r in rows if r["cache_hit"])
        return {
            "calls": len(rows),
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "avg_tokens_per_call": round((in_tok + out_tok) / max(1, len(rows)), 1),
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "p99_ms": round(p99, 1),
            "cache_hit_pct": round(cache_hits / max(1, len(rows)) * 100.0, 1),
        }

    summary["log_derived_stats"] = {
        "total_llm_calls": len(llm_rows),
        "total_tool_calls": len(tool_rows),
        "qwen_opt": model_stats("qwen2.5:7b-instruct", "qwen_v2_opt"),
        "qwen_noopt": model_stats("qwen2.5:7b-instruct", "qwen_v2_noopt"),
        "llama_opt": model_stats("llama3.1:8b-instruct", "llama_v2_opt"),
    }

    # Monthly cost calculation (300 patrons/day * 5 turns/day * 30 days = 45,000 turns/month; 2 LLM calls/turn = 90,000 calls/month)
    # Reference API pricing (equivalent hosted 7B/8B tier, e.g., Together/Groq/Fireworks): $0.20/1M input, $0.20/1M output (INR 84/USD)
    calls_per_month = 90_000
    for key in ("qwen_noopt", "qwen_opt", "llama_opt"):
        st = summary["log_derived_stats"][key]
        avg_in = st["prompt_tokens"] / max(1, st["calls"])
        avg_out = st["completion_tokens"] / max(1, st["calls"])
        monthly_in_m = (avg_in * calls_per_month) / 1_000_000
        monthly_out_m = (avg_out * calls_per_month) / 1_000_000
        usd = (monthly_in_m * 0.20) + (monthly_out_m * 0.20)
        summary["log_derived_stats"][key]["monthly_usd"] = round(usd, 2)
        summary["log_derived_stats"][key]["monthly_inr"] = round(usd * 84.0, 0)

    (ROOT / "eval/summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Evaluation complete! Summary saved to eval/summary_metrics.json")
    print("Log stats:", json.dumps(summary["log_derived_stats"], indent=2))
    print("Primary Qwen Acc:", summary["primary_qwen_v2_opt"]["accuracy_pct"], "%")
    print("Prompt v1 Zero-Shot Acc:", summary["prompt_v1_zeroshot"]["accuracy_pct"], "%")
    print("ReAct vs Baseline:", summary["react_vs_baseline"])
    print("Failures & Restart:", summary["failures_and_restart"])
    print("LTM 3 sessions:", summary["ltm_3_sessions"])


if __name__ == "__main__":
    main()
