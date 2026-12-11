"""Conversation Manager orchestrating patterns, language handling, memory, budget, and ReAct."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.context_budget import ContextBudgetManager
from src.lang_handler import detect_and_normalize
from src.llm_client import LLMClient
from src.logger import EventLogger
from src.memory import LongTermMemory, ShortTermMemory
from src.react_agent import ReActAgent
from src.schemas import TurnAnalysis, repair_and_validate_turn_analysis
from src.state import ConversationState
from src.tools import LibraryTools


FAQ_HOURS_REPLY = (
    "Campus Library Hours: Monday–Saturday 8:00 AM to 10:00 PM; Sunday 10:00 AM to 6:00 PM. "
    "Book return drop-box is open 24/7 at the Central Library entrance."
)


class ConversationManager:
    def __init__(
        self,
        *,
        db_path: str = "data/library.db",
        log_path: str = "logs/servicemate_run.jsonl",
        model: str = "qwen2.5:7b-instruct",
        provider: Optional[str] = None,
        prompt_version: str = "v2",
        prompt_strategy: str = "few_shot_cot",
        stm_strategy: str = "sliding_window",
        enable_prefix_cache: bool = True,
        enable_tool_cache: bool = True,
        temperature_nlu: float = 0.0,
        temperature_reply: float = 0.2,
    ):
        self.db_path = db_path
        self.logger = EventLogger(log_path)
        self.llm = LLMClient(self.logger, model=model, provider=provider, enable_prefix_cache=enable_prefix_cache)
        self.tools = LibraryTools(db_path, self.logger, enable_cache=enable_tool_cache)
        self.agent = ReActAgent(self.tools)
        self.ltm = LongTermMemory(db_path)
        self.budget = ContextBudgetManager()
        self.prompt_version = prompt_version
        self.prompt_strategy = prompt_strategy
        self.stm_strategy = stm_strategy
        self.temperature_nlu = temperature_nlu
        self.temperature_reply = temperature_reply

        prompt_file = Path("prompts") / f"system_{prompt_version}.txt"
        self.system_prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else "You are ServiceMate."

    def start_or_resume_session(self, session_id: str, member_id: str, session_date: str) -> ConversationState:
        existing = ConversationState.load(self.db_path, session_id)
        if existing and existing.member_id == member_id:
            return existing
        state = ConversationState(session_id=session_id, member_id=member_id, session_date=session_date)
        state.save(self.db_path)
        return state

    def handle_turn(
        self,
        state: ConversationState,
        user_message: str,
        *,
        test_case_id: Optional[str] = None,
        force_malformed_once: bool = False,
    ) -> Dict[str, Any]:
        state.turn_count += 1
        lang_info = detect_and_normalize(user_message, session_date=state.session_date)
        state.preferred_language = lang_info.detected_lang

        # Retrieve long-term memory for context
        ltm_bundle = self.ltm.retrieve(state.member_id, lang_info.normalized_text, current_date=state.session_date)
        mem_lines = [f"- {f['fact_key']}: {f['fact_value']}" for f in ltm_bundle["semantic_facts"]]
        mem_lines += [f"- [{e['event_date']}] {e['summary']}" for e in ltm_bundle["episodic_events"]]
        memory_text = "\n".join(mem_lines)

        # Build short-term history & apply token budget
        stm_msgs, _ = ShortTermMemory.build_history(
            state.history, strategy=self.stm_strategy, window_turns=4, rolling_summary=state.rolling_summary
        )
        tool_schemas_text = (
            "Tools: search_books(query, branch?), check_availability(book_id), check_fines(member_id), "
            "get_member_reservations(member_id), reserve_book(member_id, book_id, idempotency_key), "
            "cancel_reservation(member_id, reservation_id, idempotency_key)."
        )
        breakdown, dropped, assembled_msgs = self.budget.assemble_prompt(
            system_prompt=self.system_prompt,
            tool_schemas_text=tool_schemas_text,
            memory_text=memory_text,
            history_messages=stm_msgs,
            user_turn=lang_info.normalized_text,
            strategy="priority",
        )

        nlu_system = (
            "Return ONLY a valid JSON object (no markdown, no explanation) matching this schema:\n"
            "{\"intent\": one of [faq_hours, search_book, check_availability, check_fines, reserve_book, "
            "cancel_reservation, list_reservations, multi_intent, memory_save, memory_forget, memory_inspect, "
            "confirm_action, decline_action, out_of_scope], "
            "\"language\": \"en\"|\"hinglish\"|\"tanglish\", "
            "\"book_query\": string or null, \"book_id\": \"BK001\" or null, "
            "\"reservation_id\": \"RES1001\" or null, \"preference_key\": string or null, "
            "\"preference_value\": string or null, \"missing_slots\": [], \"sub_intents\": [], "
            "\"needs_clarification\": false, \"confidence\": 0.95}.\n"
            "Examples:\n"
            "User: Find Clean Code and reserve it -> {\"intent\":\"reserve_book\",\"language\":\"en\",\"book_query\":\"Clean Code\",\"needs_clarification\":false}\n"
            "User: Yes confirm -> {\"intent\":\"confirm_action\",\"language\":\"en\",\"needs_clarification\":false}\n"
            "User: Check my fines and search Clean Code -> {\"intent\":\"multi_intent\",\"language\":\"en\",\"sub_intents\":[\"check_fines\",\"search_book\"],\"book_query\":\"Clean Code\",\"needs_clarification\":false}"
        )
        nlu_msgs = [assembled_msgs[0], {"role": "system", "content": nlu_system}] + assembled_msgs[1:]

        # Step 1: Understand (Structured JSON NLU + 3-stage validation/recovery)
        raw_nlu, nlu_meta = self.llm.chat(
            nlu_msgs,
            session_id=state.session_id,
            turn_id=state.turn_count,
            phase="understand",
            temperature=self.temperature_nlu,
            language=lang_info.detected_lang,
            prompt_version=self.prompt_version,
            strategy=self.prompt_strategy,
            test_case_id=test_case_id,
            force_malformed_once=force_malformed_once,
        )
        analysis, val_errors, recovery_used = repair_and_validate_turn_analysis(raw_nlu)
        if analysis is None:
            # Stage 3 recovery: retry once with explicit validation feedback
            retry_msgs = assembled_msgs + [{"role": "user", "content": f"Fix JSON schema errors: {val_errors}. Original: {lang_info.normalized_text}"}]
            raw_nlu2, _ = self.llm.chat(
                retry_msgs,
                session_id=state.session_id,
                turn_id=state.turn_count,
                phase="understand_retry",
                temperature=0.0,
                language=lang_info.detected_lang,
                prompt_version=self.prompt_version,
                strategy=self.prompt_strategy,
                test_case_id=test_case_id,
            )
            analysis, _, _ = repair_and_validate_turn_analysis(raw_nlu2)
            recovery_used = True
        if analysis is None:
            analysis = TurnAnalysis(intent="search_book", language=lang_info.detected_lang, needs_clarification=True, missing_slots=["request"])

        # Deterministic guard: if awaiting confirmation/consent, treat short yes/no directly as confirm/decline
        norm_words = lang_info.normalized_text.strip().split()
        if (state.pending_confirmation or state.pending_memory_consent) and len(norm_words) <= 5:
            if any(w in ("yes", "confirm", "haan", "aama", "ok", "proceed", "sure") for w in norm_words):
                analysis.intent = "confirm_action"
            elif any(w in ("no", "cancel", "nahi", "vendaam", "stop") for w in norm_words):
                analysis.intent = "decline_action"

        state.active_intent = analysis.intent
        pattern_used = "react_agent"
        trace_steps: List[Dict[str, Any]] = []

        # Pattern 0: Pending memory consent response (Task 4d)
        if state.pending_memory_consent and analysis.intent in ("confirm_action", "decline_action"):
            pattern_used = "memory_consent_workflow"
            if analysis.intent == "confirm_action":
                k = state.pending_memory_consent["key"]
                v = state.pending_memory_consent["value"]
                self.ltm.save_semantic_fact(state.member_id, k, v, state.session_date, consented=True)
                reply = f"Saved your preference ({k} = {v}) for future visits."
            else:
                reply = "Understood—I will not save that preference."
            state.pending_memory_consent = None

        # Pattern 1: Pending mutating tool confirmation gate (Task 3a & 3d)
        elif state.pending_confirmation and state.pending_action and analysis.intent in ("confirm_action", "decline_action"):
            pattern_used = "confirmation_workflow"
            if analysis.intent == "confirm_action":
                tool_name = state.pending_action["tool"]
                tool_args = state.pending_action["args"]
                if tool_name == "reserve_book":
                    res = self.tools.reserve_book(
                        tool_args, current_member_id=state.member_id, session_id=state.session_id,
                        turn_id=state.turn_count, test_case_id=test_case_id
                    )
                    if res.get("ok"):
                        self.ltm.add_episode(
                            state.member_id, state.session_date, "reservation",
                            f"Reserved '{res['title']}' ({res['book_id']}) under {res['reservation_id']}.",
                            f"reserve {res['title']} {res['book_id']} {res['branch']}"
                        )
                        reply = (
                            f"Confirmed! Reserved '{res['title']}' ({res['book_id']}) at {res['branch']}. "
                            f"Reservation ID: {res['reservation_id']}. Please pick up by {res['pickup_by']}."
                        )
                    else:
                        reply = f"Reservation could not be completed: {res.get('message')}"
                elif tool_name == "cancel_reservation":
                    res = self.tools.cancel_reservation(
                        tool_args, current_member_id=state.member_id, session_id=state.session_id,
                        turn_id=state.turn_count, test_case_id=test_case_id
                    )
                    if res.get("ok"):
                        self.ltm.add_episode(
                            state.member_id, state.session_date, "cancellation",
                            f"Cancelled reservation {res['reservation_id']} for book {res['book_id']}.",
                            f"cancel {res['reservation_id']} {res['book_id']}"
                        )
                        reply = f"Confirmed! Reservation {res['reservation_id']} has been cancelled."
                    else:
                        reply = f"Cancellation failed: {res.get('message')}"
                else:
                    reply = "Unknown pending action."
            else:
                reply = "No problem—I have cancelled that request and made no changes to your account."
            state.pending_confirmation = False
            state.pending_action = None

        # Pattern 2: Out-of-scope guardrail (No agent needed)
        elif analysis.intent == "out_of_scope":
            pattern_used = "guardrail_refusal"
            reply = self._localize(
                "I can only help with Campus Library Services (searching books, reservations, and library fines).",
                lang_info.detected_lang,
            )

        # Pattern 3: Fixed FAQ Workflow (No agent needed, Task 1c)
        elif analysis.intent == "faq_hours":
            pattern_used = "fixed_faq_workflow"
            reply = FAQ_HOURS_REPLY

        # Pattern 4: Memory operations (Inspect / Consent-gated Save / Hard Forget)
        elif analysis.intent == "memory_inspect":
            pattern_used = "memory_workflow"
            data = self.ltm.inspect_all(state.member_id)
            if not data["semantic_facts"] and not data["episodic_events"]:
                reply = "I do not currently have any saved personal preferences or past events stored for your account."
            else:
                sem_str = ", ".join(f"{f['fact_key']}={f['fact_value']}" for f in data["semantic_facts"]) or "none"
                epi_str = "; ".join(f"[{e['event_date']}] {e['summary']}" for e in data["episodic_events"]) or "none"
                reply = f"Here is everything I remember for your account — Preferences: {sem_str}. Past events: {epi_str}."

        elif analysis.intent == "memory_save" and analysis.preference_key and analysis.preference_value:
            pattern_used = "memory_consent_workflow"
            state.pending_memory_consent = {"key": analysis.preference_key, "value": analysis.preference_value}
            reply = f"Would you like me to remember your preference ({analysis.preference_key} = {analysis.preference_value}) for future visits? Reply 'yes' to confirm."

        elif analysis.intent == "memory_forget" and analysis.preference_key:
            pattern_used = "memory_workflow"
            deleted = self.ltm.forget_fact(state.member_id, analysis.preference_key)
            reply = (
                f"Done. I have permanently deleted '{analysis.preference_key}' from your stored profile and history "
                f"(semantic={deleted['semantic_deleted']}, episodic={deleted['episodic_deleted']})."
            )

        # Pattern 5: Clarification needed for missing details
        elif analysis.needs_clarification:
            pattern_used = "clarification_workflow"
            missing = ", ".join(analysis.missing_slots) or "more details"
            reply = self._localize(
                f"Could you please share the {missing} so I can complete your library request?",
                lang_info.detected_lang,
            )

        # Pattern 6: ReAct Agent Loop for single/multi-step tool execution
        else:
            pattern_used = "single_tool_router" if analysis.intent in ("check_fines", "list_reservations") else "react_agent"
            react_res = self.agent.run(analysis, state, test_case_id=test_case_id)
            reply = self._localize(react_res.reply, lang_info.detected_lang)
            trace_steps = [
                {
                    "step": s.step_no,
                    "thought": s.thought,
                    "action": s.action,
                    "action_input": s.action_input,
                    "observation_ok": (s.observation or {}).get("ok", (s.observation or {}).get("eligible")),
                }
                for s in react_res.trace
            ]

        # Final LLM response phrasing / logging step
        final_text, reply_meta = self.llm.chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Reply directly to the patron in {lang_info.detected_lang} (1-2 sentences, no preamble, no meta-commentary, no alternative translations). Keep all IDs, dates, and numbers exact: {reply}"},
            ],
            session_id=state.session_id,
            turn_id=state.turn_count,
            phase="respond",
            temperature=self.temperature_reply,
            language=lang_info.detected_lang,
            prompt_version=self.prompt_version,
            strategy=self.prompt_strategy,
            test_case_id=test_case_id,
        )

        # Update external state and persist to SQLite immediately
        state.history.append({"role": "user", "content": user_message})
        state.history.append({"role": "assistant", "content": final_text})
        state.rolling_summary = ShortTermMemory.update_summary(state.rolling_summary, user_message, final_text)
        state.save(self.db_path)

        return {
            "reply": final_text,
            "analysis": analysis.model_dump(),
            "language": lang_info.detected_lang,
            "pattern": pattern_used,
            "trace": trace_steps,
            "token_breakdown": breakdown,
            "dropped_context": dropped,
            "recovery_used": recovery_used,
            "nlu_tokens": nlu_meta["total_tokens"],
            "reply_tokens": reply_meta["total_tokens"],
        }

    @staticmethod
    def _localize(text: str, lang: str) -> str:
        if lang == "hinglish":
            return f"Ji bilkul! {text}"
        if lang == "tanglish":
            return f"Kandippa! {text}"
        return text
