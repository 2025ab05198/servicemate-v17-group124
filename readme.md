# ServiceMate V17 — Campus Library Services Conversational Agent

**Course:** AIMLCZG521 — Conversational AI (BITS Pilani WILP)  
**Assessment:** EC-1 Group Assignment 1 (`assignment-1` tag)  
**Group:** 124 | **Variant:** V17  
**Domain:** Library Services (Catalog search, live availability, reservation, cancellation, fines)  
**Special Challenge:** Challenge 2 — Mixed-Language Customers (Hinglish & Tanglish, 33.3% of test suite)

---

## 1. Team & Ownership

| Team Member | BITS ID | Role & Owned Components |
|---|---|---|
| **Praveen Kumar Mishra** *(Team Leader)* | `2025ab05198` | Architecture, Orchestrator (`src/manager.py`), Prompting v1/v2 (`prompts/`), Structured Output & 3-Stage JSON Recovery (`src/schemas.py`), Repo Coordination |
| **Birender Singh** | `2025ab05253` | Validated Library Tools, SQLite DB, Ownership & Idempotency Guards, Preflight Eligibility & TTL Cache (`src/tools.py`, `src/db.py`), ReAct Loop & Baseline Router (`src/react_agent.py`, `src/baseline_router.py`) |
| **Praveen Raj T** | `2025aa05687` | External SQLite Conversation State & Crash/Restart Resume (`src/state.py`), Short-Term & Long-Term Memory + Cascading Forget (`src/memory.py`), Privacy & Token Budget (`src/context_budget.py`) |
| **Selvarajan T** | `2025ab05201` | Mixed-Language Preprocessor (`src/lang_handler.py`), Unified LLM Client (`src/llm_client.py`), PII-Scrubbed JSONL Logger (`src/logger.py`), 36-Case Evaluation Harness (`eval/run_all_experiments.py`) |

---

## 2. Repository Structure

```text
servicemate_v17/
├── cli.py                       # Interactive CLI (supports crash/restart resume)
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template (no real keys)
├── prompts/
│   ├── system_v1.txt            # Baseline system prompt (v1)
│   └── system_v2.txt            # Improved system prompt (v2)
├── src/
│   ├── manager.py               # Conversation Manager & hybrid pattern router
│   ├── react_agent.py           # Custom ReAct loop (think -> act -> observe)
│   ├── baseline_router.py       # Single-shot tool router baseline (Task 3c)
│   ├── tools.py                 # 6 SQLite tools + Pydantic checks + idempotency + preflight
│   ├── db.py                    # SQLite schema & synthetic seed data (zero real PII)
│   ├── state.py                 # External persistent conversation state
│   ├── memory.py                # STM (Full/Window/Summary) & LTM (Semantic + Episodic)
│   ├── context_budget.py        # 4,096-token Priority vs. FIFO context budget manager
│   ├── lang_handler.py          # Challenge 2: Hinglish & Tanglish detector/normalizer
│   ├── schemas.py               # Pydantic v2 TurnAnalysis schema & 3-stage JSON recovery
│   ├── llm_client.py            # Ollama / OpenAI-compatible / local_sim client + prefix cache
│   └── logger.py                # PII-scrubbed JSONL event logger
├── data/
│   └── test_cases.json          # Fixed 36-case synthetic test suite (12 mixed-language)
├── eval/
│   ├── run_all_experiments.py   # Master reproducible benchmark runner (Tasks 1–6)
│   └── summary_metrics.json     # Aggregated metrics derived from logs/servicemate_run.jsonl
├── logs/
│   └── servicemate_run.jsonl    # Unedited JSONL execution log (LLM calls + tool calls)
├── tests/
│   └── test_servicemate.py      # Pytest unit & integration test suite
└── docs/
    └── demo_video_script.md     # 16-minute Microsoft Stream demo script
```

---

## 3. Environment Setup (BITS Prayogshala / Local)

**Tested Environment:** Python 3.11+, SQLite3, Ollama (`qwen2.5:7b-instruct` and `llama3.1:8b-instruct`).

```bash
# 1. Clone or unzip the repository and enter the project directory
cd servicemate_v17

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create environment configuration
cp .env.example .env
```

### Configuring the LLM Backend (`.env`)
ServiceMate supports three runtime modes via `LLM_PROVIDER` in `.env`:

1. **BITS Prayogshala / Local Ollama (Default for Live Evaluation):**
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   ```
   Pull both benchmark models:
   ```bash
   ollama pull qwen2.5:7b-instruct
   ollama pull llama3.1:8b-instruct
   ```
   *(If `ollama` is not pre-installed on a Prayogshala container, install it user-locally without `sudo` into `~/ollama`, export `PATH="$HOME/ollama/bin:$PATH"`, and start `ollama serve > ollama.log 2>&1 &`.)*

2. **OpenAI-Compatible Hosted API (Optional):**
   ```env
   LLM_PROVIDER=openai_compat
   OPENAI_API_BASE=https://api.groq.com/openai/v1
   OPENAI_API_KEY=<your_key>
   ```

3. **Deterministic Offline Mode (CI / Fast Verification):**
   ```env
   LLM_PROVIDER=local_sim
   ```

---

## 4. Reproducing All Evaluation Results

### Step 1: Run Automated Unit & Integration Tests
Verifies mixed-language normalization + relative date parsing, confirmation gate + SQLite crash/restart resume, and cascading forget across semantic/episodic/session stores:
```bash
pytest -v tests/test_servicemate.py
```
**Expected output:** `3 passed`.

### Step 2: Run the Full 36-Case Benchmark Suite
Executes all experiments for Tasks 1–6 (Prompt v1 vs. v2, Zero-Shot vs. Few-Shot CoT, JSON recovery, ReAct vs. Single-Shot Baseline, DB timeout retry, crash/restart resume, idempotency replay, STM/LTM comparisons, token budget pressure, and `qwen2.5:7b-instruct` vs. `llama3.1:8b-instruct` with/without caching):
```bash
python eval/run_all_experiments.py
```
**Generated Artifacts:**
* `logs/servicemate_run.jsonl` — Unedited, PII-scrubbed JSONL log of every LLM call, tool call, and evaluation result.
* `eval/summary_metrics.json` — Exact accuracy, P50/P95/P99 latency, token counts, and monthly cost projections computed directly from `logs/servicemate_run.jsonl`.

---

## 5. Interactive Verification Scenarios (CLI)

Use `cli.py` to interactively test ServiceMate's core capabilities with synthetic patrons (`MEM101`–`MEM104`):

### Scenario A: Confirmation Before a Change (English & Hinglish)
```bash
python cli.py --reset-db --member MEM101 --session SES-DEMO-01 --date 2026-11-15
```
* Enter: `Find Clean Code and reserve it for me.` → Agent searches catalog, runs preflight eligibility, and asks for confirmation.
* Enter: `Yes, confirm` → Agent executes `reserve_book`, decrements available copies in SQLite, and returns the Reservation ID (`RESxxxx`).
* Enter: `Deep Learning kitab kal ke liye reserve kar do.` → Hinglish detection + confirmation prompt → Enter `Haan confirm`.

### Scenario B: Business-Rule Refusals & Ownership Protection
```bash
# Unpaid fine limit refusal (MEM103 has Rs 280 unpaid fines > Rs 200 threshold)
python cli.py --member MEM103 --session SES-REFUSE-01 --date 2026-11-15
# Prompt: "Reserve Clean Code for me." -> Preflight refuses immediately.

# Cross-account ownership check (MEM101 attempting to cancel MEM102's RES1002)
python cli.py --member MEM101 --session SES-REFUSE-02 --date 2026-11-15
# Prompt: "Reservation RES1002 cancel kar do." -> Refused with OWNERSHIP_VIOLATION.
```

### Scenario C: Crash/Restart Resume & 3-Date Memory + Forget Cascade
```bash
# 1. Start reservation, press Ctrl+C at confirmation prompt, then relaunch same session:
python cli.py --member MEM101 --session SES-RESTART-01 --date 2026-11-15
# Relaunching prints: [Resumed State] Pending confirmation: Reserve 'AI Engineering'...

# 2. Returning patron across 3 separate dates:
python cli.py --member MEM101 --session SES-M1 --date 2026-11-15   # "Remember that my preferred branch is Central Library." -> "Yes"
python cli.py --member MEM101 --session SES-M2 --date 2026-11-19   # "Update my preferred branch to South Wing." -> "Yes"
python cli.py --member MEM101 --session SES-M3 --date 2026-11-24   # "Enna nyabagam irukku? What do you remember about me?"
                                                                   # "Please forget my preferred branch."
                                                                   # "What do you remember about me?" (verifies complete deletion)
```

---

## 6. Key Libraries & Rationale

| Library | Purpose in ServiceMate V17 |
|---|---|
| `pydantic>=2.7.0` | Strict schema validation for structured NLU (`TurnAnalysis`) and tool arguments (`BKxxx`, `RESxxxx`, `MEMxxx`) before DB access. |
| `sqlite3` *(stdlib)* | Atomic transactions for book copy updates, idempotency keys, persistent session state, and semantic/episodic memory. |
| `requests>=2.31.0` | Lightweight HTTP client for Ollama (`/api/chat` with native `format: "json"`) and OpenAI-compatible APIs without heavy framework overhead. |
| `python-dotenv>=1.0.1` | Loads runtime configuration from `.env` while keeping credentials out of version control. |
| `pytest>=8.2.0` | Automated unit and integration test execution. |
| `matplotlib`, `pandas`, `tabulate` | Generating evaluation charts and summary tables from `logs/servicemate_run.jsonl`. |