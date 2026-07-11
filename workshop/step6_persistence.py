"""
STEP 6 — Persistence (SQLite checkpointer)
============================================
Goal: Resume across sessions. Kill and restart mid-interview.

Teaching moment:
  - SqliteSaver snapshots the entire state graph after every node execution.
  - Same thread_id on next run = LangGraph loads the snapshot and resumes
    at the exact node where it left off.
  - thread_id is your multi-tenancy primitive: one per candidate session.
  - In production, swap SqliteSaver for PostgresSaver — same API,
    horizontally scalable, multi-pod safe.
  - Import path matters: AsyncSqliteSaver lives in .aio submodule.
    SqliteSaver stub async methods raise NotImplementedError — use sync here.
"""

import os
import uuid
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

load_dotenv()
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")
DB_PATH = os.environ.get("DB_PATH", "interviews.db")
MAX_QUESTIONS = 3

interviewer_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", project=PROJECT_ID)
evaluator_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", project=PROJECT_ID, temperature=0)


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return content or ""


class ScoreResult(BaseModel):
    score: int = Field(ge=1, le=10)
    feedback: str
    probe_deeper: bool
    missing_concept: str | None = None


@tool
def evaluate_answer(question: str, answer: str) -> str:
    """Evaluate a candidate's answer and return a structured JSON score."""
    structured = evaluator_llm.with_structured_output(ScoreResult, method="json_schema")
    result: ScoreResult = structured.invoke(
        f"Question: {question}\nAnswer: {answer}\nScore 1-10."
    )
    return result.model_dump_json()


tools = [evaluate_answer]


class InterviewState(TypedDict):
    messages: Annotated[list, add_messages]
    job_role: str
    difficulty: str
    question_count: int
    scores: list[int]


def interviewer_node(state: InterviewState) -> dict:
    llm_with_tools = interviewer_llm.bind_tools(tools)
    system = SystemMessage(
        content=(
            f"You are interviewing for a {state['job_role']} role "
            f"at {state['difficulty']} level. "
            f"Questions asked: {state['question_count']}. "
            "Call evaluate_answer after each candidate response, then ask the next question."
        )
    )
    response = llm_with_tools.invoke([system] + state["messages"])
    has_text = bool(_extract_text(response.content)) and not response.tool_calls
    return {"messages": [response], "question_count": state["question_count"] + (1 if has_text else 0)}


tool_node = ToolNode(tools, handle_tool_errors=True)


def score_collector_node(state: InterviewState) -> dict:
    last_tool_msg = next(
        (m for m in reversed(state["messages"]) if m.type == "tool"), None
    )
    if not last_tool_msg:
        return {}
    try:
        result = ScoreResult.model_validate_json(last_tool_msg.content)
        return {"scores": state["scores"] + [result.score]}
    except Exception:
        return {}


def after_score_collector(state: InterviewState) -> str:
    return END if state["question_count"] >= MAX_QUESTIONS else "interviewer"


def build_graph(checkpointer: SqliteSaver):
    graph = StateGraph(InterviewState)
    graph.add_node("interviewer", interviewer_node)
    graph.add_node("tools", tool_node)
    graph.add_node("score_collector", score_collector_node)
    graph.add_edge(START, "interviewer")
    graph.add_conditional_edges("interviewer", tools_condition)
    graph.add_edge("tools", "score_collector")
    graph.add_conditional_edges("score_collector", after_score_collector)
    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print("Persistent interview — restart the script with the same thread_id to resume.\n")
    thread_id = input("Enter thread_id (leave blank for new session): ").strip()
    if not thread_id:
        thread_id = str(uuid.uuid4())
        print(f"New session: {thread_id}")
        is_new = True
    else:
        print(f"Resuming session: {thread_id}")
        is_new = False

    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        app = build_graph(checkpointer)

        # Check if a checkpoint exists for this thread_id
        checkpoint = checkpointer.get(config)
        if checkpoint is not None:
            print("Checkpoint found — resuming.")
            result = app.invoke(None, config=config)  # type: ignore[arg-type]
        else:
            if not is_new:
                print("No checkpoint found for that thread_id — starting fresh.")
            initial: InterviewState = {
                "messages": [HumanMessage(content="I'm ready for my interview.")],
                "job_role": "Backend Engineer",
                "difficulty": "senior",
                "question_count": 0,
                "scores": [],
            }
            result = app.invoke(initial, config=config)

        while True:
            ai_msg = result["messages"][-1]
            text = _extract_text(ai_msg.content)
            if text and not getattr(ai_msg, "tool_calls", None):
                print(f"\nAI: {text}")

            if result["question_count"] >= MAX_QUESTIONS:
                scores = result["scores"]
                avg = sum(scores) / len(scores) if scores else 0
                print(f"\n[Interview complete — scores: {scores} — avg: {avg:.1f}/10]")
                break

            user_input = input("\nYou: ").strip()
            if not user_input:
                break
            result = app.invoke(
                {"messages": [HumanMessage(content=user_input)]}, config=config
            )
