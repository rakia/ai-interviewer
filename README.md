# Building a Stateful AI Agent with LangGraph: AI Job Interviewer

**The hands-on workshop sessions are available here:**

- Video 1: [**How to Build an AI Agent Job Interviewer with LangGraph**](https://youtu.be/V8I46A3IWlk)
- Video 2: [**The LangGraph AI Agent Cheat Sheet: 9 Packages, 6 Jobs**](https://youtu.be/aDLhOd6vbtY)
- Video 3: [**How to Turn a LangGraph AI Agent into a Real CLI Tool**](https://youtu.be/pqg4TVD3FSY)
- Video 4: [**LangGraph Memory: Moving from SQLite to PostgreSQL**](https://youtu.be/bznVXI8CaGE)

- [**The AI Architecture Cheat Sheet: Models, Tools & MCP**](https://youtu.be/RJbOTFCX_u8)
- [**DeepSeek Harness Explained**](https://youtu.be/pYcPKlbJCFo) Why "Everything Is a Plugin" Changes EVERYTHING

## 🎁 Get the Agentic Engineering Bootcamp with a discount - available for a limited time:
- **Coupon**: AI_ASSISTED_ENG_17_N
- **Enroll here** 👉 https://www.udemy.com/course/agentic-ai-software-engineering/?couponCode=AI_ASSISTED_ENG_17_N

### The Project Layout

```
workshop/          ← 9 step-by-step files for the live workshop
  step0_hello_llm.py
  step1_graph.py
  ...
  step8_production.py   ← imports from src/, this is the final runnable app

src/ai_interviewer/    ← production package (used by step8 and the CLI)
  config.py            ← loads settings from .env
  state.py             ← InterviewState TypedDict
  tools.py             ← ScoreResult schema + evaluate_answer tool
  nodes.py             ← interviewer_node, score_collector_node
  graph.py             ← build_graph() factory
  cli.py               ← `ai-interviewer` CLI command

tests/
  unit/                ← no LLM calls, runs offline
  integration/         ← mocked LLM, runs offline
```

**For the workshop:** open `workshop/` and follow `step0` → `step8` in order.  
**To run the final agent:** use `step8_production.py` or the `ai-interviewer` CLI — both use the `src/` package.

---

## Step 1 — Redeem your GCP credit

1. Go to <https://console.cloud.google.com/billing/redeem>
2. Enter your code and link it to a GCP project
3. Note your **Project ID** (visible in the GCP console header)

---

## Step 2 — Enable Vertex AI and authenticate

```bash
gcloud services enable aiplatform.googleapis.com
gcloud auth application-default login
```

`gcloud auth application-default login` opens a browser and writes a credential file.  
`ChatGoogleGenerativeAI` picks it up automatically — no key string in code.

---

## Step 3 — Configure the project

```bash
cp .env.example .env
```

Open `.env` and set your project ID:

```
VERTEXAI_PROJECT=your-actual-project-id   # ← change this
VERTEXAI_LOCATION=us-central1
MODEL_NAME=gemini-2.5-flash
MAX_QUESTIONS=5
DB_PATH=interviews.db
```

---

## Step 4 — Install dependencies

```bash
cd /Users/rbensassi/Documents/git/ai-interviewer
.venv/bin/pip install -e ".[dev]"
```

If you don't have a `.venv` yet:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Step 5 — Verify the LLM connection works

```bash
.venv/bin/python workshop/step0_hello_llm.py
```

Expected: the LLM prints one technical interview question. If you see a `PERMISSION_DENIED` error, re-run `gcloud auth application-default login` and check that `VERTEXAI_PROJECT` in `.env` matches your actual project.

---

## Step 6 — Run the final agent

```bash
.venv/bin/python workshop/step8_production.py
```

Or use the installed CLI:

```bash
.venv/bin/ai-interviewer interview
```

The CLI accepts options directly:

```bash
.venv/bin/ai-interviewer interview --name Alice --role "Backend Engineer" --difficulty senior
```

To **resume a paused session**, copy the `thread_id` printed when you quit and pass it:

```bash
.venv/bin/ai-interviewer interview --thread-id <thread_id>
```

---

## Step 7 — Run the tests

```bash
.venv/bin/pytest tests/ -v
```

All 22 tests run offline (no LLM calls, no network).

---

## Workshop guide (step-by-step)

Each file in `workshop/` is self-contained and teaches one concept.  
Run each one and read the docstring at the top before moving to the next.

| File | What it adds | New concept |
|---|---|---|
| `step0_hello_llm.py` | LLM responds | ADC auth, Vertex AI vs API key |
| `step1_graph.py` | First graph | StateGraph, node, MessagesState |
| `step2_loop.py` | Cycles | Conditional edge, `should_continue` |
| `step3_typed_state.py` | Richer state | TypedDict, `Annotated` reducer |
| `step4_scoring_tool.py` | Scoring | `with_structured_output`, Pydantic |
| `step5_three_node_graph.py` | Full 3-node graph | ToolNode, score_collector_node |
| `step6_persistence.py` | Resume across restarts | SqliteSaver, thread_id |
| `step7_adaptive_prompting.py` | Adaptive questions | Prompt conditioned on scores |
| `step8_production.py` | Production runner | Imports from `src/`, Rich output |

---

## Common errors

| Error | Fix |
|---|---|
| `PERMISSION_DENIED: Agent Platform API has not been used` | Run `gcloud services enable aiplatform.googleapis.com` |
| `google.auth.exceptions.DefaultCredentialsError` | Run `gcloud auth application-default login` |
| `ValidationError: VERTEXAI_PROJECT field required` | Check `.env` exists and has `VERTEXAI_PROJECT` set |
| `ModuleNotFoundError: ai_interviewer` | Run `pip install -e .` from the repo root |
| `UserWarning: quota project` | Run `gcloud auth application-default set-quota-project <your-project-id>` — app still works, warning is cosmetic |
