"""
STEP 7 — Adaptive prompting
=============================
Goal: System prompt changes based on score history.

Teaching moment:
  - The LLM does NOT decide to probe harder or escalate difficulty.
    Your Python if-else decides, then injects that decision as a
    hard constraint in the system prompt.
  - This is the "you are the architect" principle: the model is powerful,
    but the control flow belongs to your code.
  - probe_deeper from ScoreResult drives the probe branch. avg(scores)
    drives difficulty escalation. Two separate signals, cleanly separated.
"""

import os
import uuid
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")
DB_PATH = os.environ.get("DB_PATH", "interviews.db")
MAX_QUESTIONS = 5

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
    last_probe_deeper: bool


def build_system_prompt(state: InterviewState) -> str:
    base = (
        f"You are interviewing a candidate for a {state['job_role']} role "
        f"at {state['difficulty']} level. "
        f"Questions asked so far: {state['question_count']}. "
        "After each candidate answer, call evaluate_answer. "
    )
    scores = state["scores"]
    if not scores:
        return base + "Start with a warm-up conceptual question."
    last = scores[-1]
    avg = sum(scores) / len(scores)
    if state.get("last_probe_deeper", False):
        return base + (
            "The last answer was vague. Do NOT move to a new topic. "
            "Ask a targeted follow-up that forces specificity on the same concept."
        )
    if last <= 4:
        return base + f"Score was {last}/10 — weak answer. Probe the gap but stay encouraging."
    if last >= 8 and avg >= 7:
        return base + "Strong performance. Escalate to a harder system design or edge-case question."
    return base + "Continue with the next topic in a logical progression."


def interviewer_node(state: InterviewState) -> dict:
    llm_with_tools = interviewer_llm.bind_tools(tools)
    system = SystemMessage(content=build_system_prompt(state))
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
        return {
            "scores": state["scores"] + [result.score],
            "last_probe_deeper": result.probe_deeper,
        }
    except Exception:
        return {}


def after_score_collector(state: InterviewState) -> str:
    return END if state["question_count"] >= MAX_QUESTIONS else "interviewer"


def build_graph(checkpointer: SqliteSaver):
    g = StateGraph(InterviewState)
    g.add_node("interviewer", interviewer_node)
    g.add_node("tools", tool_node)
    g.add_node("score_collector", score_collector_node)
    g.add_edge(START, "interviewer")
    g.add_conditional_edges("interviewer", tools_condition)
    g.add_edge("tools", "score_collector")
    g.add_conditional_edges("score_collector", after_score_collector)
    return g.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        app = build_graph(checkpointer)

        result = app.invoke(
            {
                "messages": [HumanMessage(content="I'm ready.")],
                "job_role": "Backend Engineer",
                "difficulty": "senior",
                "question_count": 0,
                "scores": [],
                "last_probe_deeper": False,
            },
            config=config,
        )

        while True:
            ai_msg = result["messages"][-1]
            text = _extract_text(ai_msg.content)
            if text and not getattr(ai_msg, "tool_calls", None):
                print(f"\nAI: {text}")

            if result["question_count"] >= MAX_QUESTIONS:
                scores = result["scores"]
                avg = sum(scores) / len(scores) if scores else 0
                print(f"\nScores: {scores}  Average: {avg:.1f}/10")
                print(" ".join(f"Q{i+1}:{'█'*s}{'░'*(10-s)} {s}" for i, s in enumerate(scores)))
                break

            user_input = input("\nYou: ").strip()
            if not user_input:
                break
            result = app.invoke(
                {"messages": [HumanMessage(content=user_input)]}, config=config
            )
