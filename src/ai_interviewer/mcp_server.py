"""MCP server - exposes the interview agent as tools any MCP client can call."""

import uuid

from langchain_core.messages import HumanMessage
from mcp.server import MCPServer

from ai_interviewer.checkpointer import make_checkpointer
from ai_interviewer.config import get_config
from ai_interviewer.graph import build_graph
from ai_interviewer.state import InterviewState

mcp = MCPServer("ai-interviewer")

def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return content or ""

@mcp.tool()
def start_interview(candidate_name: str, job_role: str, difficulty: str = "senior") -> dict:
    """Start a new technical interview and return its thread_id and first question."""
    config = get_config()
    thread_id = str(uuid.uuid4())
    run_config = {"configurable": {"thread_id": thread_id}}

    with make_checkpointer(config) as checkpointer:
        app = build_graph(config, checkpointer)
        initial: InterviewState = {
            "messages": [HumanMessage(content="I am ready for my interview.")],
            "candidate_name": candidate_name,
            "job_role": job_role,
            "difficulty": difficulty,
            "question_count": 0,
            "scores": [],
            "last_probe_deeper": False,
        }
        result = app.invoke(initial, config=run_config)

    return {"thread_id": thread_id, "question": _extract_text(result["messages"][-1].content)}

@mcp.tool()
def answer_question(thread_id: str, answer: str) -> dict:
    """Submit an answer for an in-progress interview; returns the next question or final scores."""
    config = get_config()
    run_config = {"configurable": {"thread_id": thread_id}}

    with make_checkpointer(config) as checkpointer:
        app = build_graph(config, checkpointer)
        result = app.invoke({"messages": [HumanMessage(content=answer)]}, config=run_config)

    if result["question_count"] >= config.max_questions:
        scores = result["scores"]
        avg = round(sum(scores) / len(scores), 1) if scores else None
        return {"done": True, "average_score": avg, "scores": scores}

    return {"done": False, "question": _extract_text(result["messages"][-1].content)}
