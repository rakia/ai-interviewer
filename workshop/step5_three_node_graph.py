"""
STEP 5 — ToolNode + score_collector_node (full 3-node graph)
=============================================================
Goal: Wire ToolNode into the graph. Add score_collector_node.

Teaching moment:
  - ToolNode(handle_tool_errors=True) is required since LangGraph 1.0.1
    which disabled silent error catching by default.
  - tools_condition is a prebuilt router: routes to "tools" if the last
    message has tool_calls, otherwise routes to END.
  - score_collector_node is the ONLY node that writes to state["scores"].
    The LLM never touches it. This discipline is what makes the
    scorecard reliable — one writer, zero races.
  - Graph flow:
      interviewer → (tools_condition) → tool_node → score_collector → (should_continue)
                                      → END
"""

import json
import os
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")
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
        f"Question: {question}\nAnswer: {answer}\nScore 1-10 on technical depth."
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
            "When a candidate answers, call evaluate_answer. Then ask the next question."
        )
    )
    response = llm_with_tools.invoke([system] + state["messages"])
    has_text = bool(_extract_text(response.content)) and not response.tool_calls
    return {"messages": [response], "question_count": state["question_count"] + (1 if has_text else 0)}


tool_node = ToolNode(tools, handle_tool_errors=True)


def score_collector_node(state: InterviewState) -> dict:
    """Only node allowed to write to state['scores']."""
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


graph = StateGraph(InterviewState)
graph.add_node("interviewer", interviewer_node)
graph.add_node("tools", tool_node)
graph.add_node("score_collector", score_collector_node)
graph.add_edge(START, "interviewer")
graph.add_conditional_edges("interviewer", tools_condition)
graph.add_edge("tools", "score_collector")
graph.add_conditional_edges("score_collector", after_score_collector)
app = graph.compile()

if __name__ == "__main__":
    state: InterviewState = {
        "messages": [HumanMessage(content="I'm ready for my interview.")],
        "job_role": "Backend Engineer",
        "difficulty": "senior",
        "question_count": 0,
        "scores": [],
    }

    while True:
        result = app.invoke(state)
        ai_msg = result["messages"][-1]
        text = _extract_text(ai_msg.content)
        if text and not getattr(ai_msg, "tool_calls", None):
            print(f"\nAI: {text}")

        if result["question_count"] >= MAX_QUESTIONS:
            avg = sum(result["scores"]) / len(result["scores"]) if result["scores"] else 0
            print(f"\n[Interview complete — scores: {result['scores']} — avg: {avg:.1f}/10]")
            break

        user_input = input("\nYou: ").strip()
        if not user_input:
            break
        state = {**result, "messages": result["messages"] + [HumanMessage(content=user_input)]}
