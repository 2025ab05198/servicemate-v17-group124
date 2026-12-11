"""Interactive CLI for ServiceMate V17 (Campus Library Services Desk)."""
from __future__ import annotations

import argparse
from dotenv import load_dotenv

from src.db import init_and_seed_db
from src.manager import ConversationManager


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ServiceMate V17 - Campus Library Services Assistant")
    parser.add_argument("--member", default="MEM101", help="Synthetic Member ID (MEM101-MEM104)")
    parser.add_argument("--session", default="SES-DEMO-01", help="Session ID (reuse to test crash/restart resume)")
    parser.add_argument("--date", default="2026-11-15", help="Session date (YYYY-MM-DD)")
    parser.add_argument("--reset-db", action="store_true", help="Reset and re-seed SQLite database")
    parser.add_argument("--model", default="qwen2.5:7b-instruct", help="LLM model name")
    args = parser.parse_args()

    if args.reset_db:
        init_and_seed_db(reset=True)
        print("[Info] Database re-seeded with synthetic library records.")

    mgr = ConversationManager(model=args.model)
    state = mgr.start_or_resume_session(args.session, args.member, args.date)
    print(f"=== ServiceMate V17 | Member: {args.member} | Session: {args.session} | Date: {args.date} ===")
    if state.pending_confirmation and state.pending_action:
        print(f"[Resumed State] Pending confirmation: {state.pending_action['summary']}")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_msg = input("Patron > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg or user_msg.lower() in ("exit", "quit"):
            print("Session saved to SQLite. Goodbye!")
            break
        out = mgr.handle_turn(state, user_msg)
        print(f"ServiceMate ({out['pattern']} | {out['language']}) > {out['reply']}\n")


if __name__ == "__main__":
    main()
