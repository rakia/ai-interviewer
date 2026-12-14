"""AgentCore Runtime entrypoint wrapping our existing LangGraph interviewer."""

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver # Or AgentCore Memory / PostgresSaver
from ai_interviewer.config import get_config
from ai_interviewer.graph import build_graph

app = BedrockAgentCoreApp()
# Initialized once during snapshot warm-up (AgentCore Runtime V2)
_config = get_config()
_checkpointer = MemorySaver()
_graph = build_graph(_config, _checkpointer)

@app.entrypoint
def invoke(payload: dict, context) -> dict:
    """Handle one interview turn inside an isolated per-session microVM."""
    session_id = getattr(context, "session_id", None) or payload.get("session_id", "default-session")
    user_message = payload.get("prompt", "Start a backend engineering interview.")
    result = _graph.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={"configurable": {"thread_id": session_id}},
    )
    last_msg = result["messages"][-1]
    return {
        "session_id": session_id,
        "reply": last_msg.content,
        "question_count": result.get("question_count", 0),
        "scores": result.get("scores", []),
    }

if __name__ == "__main__":
    app.run()
