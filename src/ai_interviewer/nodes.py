"""Graph nodes — each reads state and returns a partial update dict."""

from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from .state import InterviewState
from .tools import ScoreResult


def build_system_prompt(state: InterviewState) -> str:
    """Adaptive system prompt — Python logic drives LLM behavior, not the LLM itself."""
    base = (
        f"You are interviewing {state['candidate_name']} for a {state['job_role']} role "
        f"at {state['difficulty']} level. "
        f"Questions asked so far: {state['question_count']}. "
        "After each candidate answer, call evaluate_answer. "
    )

    scores = state["scores"]
    if not scores:
        return base + "Start with a warm-up conceptual question relevant to the role."

    last = scores[-1]
    avg = sum(scores) / len(scores)

    if state.get("last_probe_deeper", False):
        return base + (
            "The last answer was vague. Do NOT move to a new topic. "
            "Ask a targeted follow-up that forces specificity on the same concept."
        )
    if last <= 4:
        return base + f"Score was {last}/10. Probe the weakness but remain encouraging."
    if last >= 8 and avg >= 7:
        return base + (
            "Strong performance. Escalate to a harder system design or edge-case question."
        )
    return base + "Continue with the next logical topic."


def make_interviewer_node(llm: ChatGoogleGenerativeAI, tools: list[BaseTool]):
    """Factory — returns an interviewer_node function bound to the given LLM and tools."""

    llm_with_tools = llm.bind_tools(tools)

    def interviewer_node(state: InterviewState) -> dict:
        system = SystemMessage(content=build_system_prompt(state))
        response = llm_with_tools.invoke([system] + state["messages"])
        content = response.content
        has_text = bool(
            (isinstance(content, str) and content)
            or (isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "text" and b.get("text")
                for b in content
            ))
        )
        new_count = state["question_count"] + (1 if has_text and not response.tool_calls else 0)
        return {"messages": [response], "question_count": new_count}

    return interviewer_node


def score_collector_node(state: InterviewState) -> dict:
    """Only node allowed to write to state['scores'] and state['last_probe_deeper']."""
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
