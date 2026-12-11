"""Context token budget manager with Priority-based pruning vs FIFO truncation (Task 4e)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.memory import estimate_tokens


@dataclass
class BudgetAllocation:
    total_budget: int = 4096
    reply_reserve: int = 600
    system_prompt_cap: int = 700
    tool_schema_cap: int = 500
    memory_cap: int = 600
    # Remaining 1,696 tokens available for conversation history + current user turn


class ContextBudgetManager:
    def __init__(self, alloc: BudgetAllocation | None = None):
        self.alloc = alloc or BudgetAllocation()

    def assemble_prompt(
        self,
        *,
        system_prompt: str,
        tool_schemas_text: str,
        memory_text: str,
        history_messages: List[Dict[str, str]],
        user_turn: str,
        strategy: str = "priority",  # "priority" vs "fifo"
    ) -> Tuple[Dict[str, int], List[str], List[Dict[str, str]]]:
        """
        Returns (token_breakdown, dropped_items, final_messages).
        Priority order (highest -> lowest):
          1. System prompt + Current user turn (never dropped)
          2. Tool schemas
          3. Long-term memory facts
          4. Recent conversation history (oldest trimmed first)
        FIFO strategy drops oldest chunks blindly across memory + history when input exceeds cap.
        """
        input_cap = self.alloc.total_budget - self.alloc.reply_reserve
        dropped: List[str] = []

        sys_tok = estimate_tokens(system_prompt)
        tool_tok = estimate_tokens(tool_schemas_text)
        mem_tok = estimate_tokens(memory_text)
        usr_tok = estimate_tokens(user_turn)

        kept_history = list(history_messages)
        hist_tok = sum(estimate_tokens(m["content"]) + 4 for m in kept_history)

        if strategy == "priority":
            # Trim oldest history turns first
            while (sys_tok + tool_tok + mem_tok + hist_tok + usr_tok) > input_cap and kept_history:
                removed = kept_history.pop(0)
                hist_tok -= (estimate_tokens(removed["content"]) + 4)
                dropped.append(f"history:{removed['role']}")
            # If still over cap, trim memory text
            if (sys_tok + tool_tok + mem_tok + hist_tok + usr_tok) > input_cap and memory_text:
                allowed_mem = max(0, input_cap - (sys_tok + tool_tok + hist_tok + usr_tok))
                words = memory_text.split()
                memory_text = " ".join(words[: int(allowed_mem / 1.35)])
                mem_tok = estimate_tokens(memory_text)
                dropped.append("memory:trimmed")
        else:
            # Naive FIFO: treats memory as oldest context block and drops it before recent history
            if (sys_tok + tool_tok + mem_tok + hist_tok + usr_tok) > input_cap and memory_text:
                memory_text = ""
                mem_tok = 0
                dropped.append("memory:dropped_fifo")
            while (sys_tok + tool_tok + mem_tok + hist_tok + usr_tok) > input_cap and kept_history:
                removed = kept_history.pop(0)
                hist_tok -= (estimate_tokens(removed["content"]) + 4)
                dropped.append(f"history:{removed['role']}")

        messages = [{"role": "system", "content": system_prompt + "\n" + tool_schemas_text}]
        if memory_text:
            messages.append({"role": "system", "content": f"Patron Memory:\n{memory_text}"})
        messages.extend(kept_history)
        messages.append({"role": "user", "content": user_turn})

        breakdown = {
            "system_tokens": sys_tok,
            "tool_schema_tokens": tool_tok,
            "memory_tokens": mem_tok,
            "history_tokens": hist_tok,
            "user_turn_tokens": usr_tok,
            "input_total": sys_tok + tool_tok + mem_tok + hist_tok + usr_tok,
            "reply_reserve": self.alloc.reply_reserve,
            "total_budget": self.alloc.total_budget,
        }
        return breakdown, dropped, messages
