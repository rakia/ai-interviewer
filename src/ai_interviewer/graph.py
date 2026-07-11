"""Graph factory — build_graph() is the single entry point for the compiled agent."""

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_google_genai import ChatGoogleGenerativeAI

from .config import InterviewConfig
from .nodes import make_interviewer_node, score_collector_node
from .state import InterviewState
from .tools import make_evaluate_answer_tool


def build_graph(config: InterviewConfig, checkpointer: SqliteSaver):
    """
    Compile and return the interview graph.

    Keeping graph construction in a factory function makes it:
    - Testable: inject a MemorySaver in tests, SqliteSaver in production.
    - Injectable: FastAPI lifespan or CLI both call build_graph().
    - Configurable: no globals, no module-level side effects.
    """
    interviewer_llm = ChatGoogleGenerativeAI(
        model=config.model_name,
        project=config.vertexai_project,
        location=config.vertexai_location,
    )

    evaluate_answer = make_evaluate_answer_tool(config)
    tools = [evaluate_answer]

    interviewer_node = make_interviewer_node(interviewer_llm, tools)
    tool_node = ToolNode(tools, handle_tool_errors=True)

    def after_score_collector(state: InterviewState) -> str:
        return END if state["question_count"] >= config.max_questions else "interviewer"

    g = StateGraph(InterviewState)
    g.add_node("interviewer", interviewer_node)
    g.add_node("tools", tool_node)
    g.add_node("score_collector", score_collector_node)

    g.add_edge(START, "interviewer")
    g.add_conditional_edges("interviewer", tools_condition)
    g.add_edge("tools", "score_collector")
    g.add_conditional_edges("score_collector", after_score_collector)

    return g.compile(checkpointer=checkpointer)
