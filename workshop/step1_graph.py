"""
STEP 1 — StateGraph + first node
==================================
Goal: Introduce StateGraph, MessagesState, one node, END.

Teaching moment:
  - State is the single source of truth that flows through all nodes.
  - Nodes receive the full state and return ONLY what changed (a dict diff).
  - MessagesState is a prebuilt TypedDict with an add_messages reducer:
    appends new messages instead of overwriting the list.
  - Edges define execution order. START → node → END is the minimal graph.
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph

load_dotenv()
PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", project=PROJECT_ID)


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return content or ""


def interviewer_node(state: MessagesState) -> dict:
    system = SystemMessage(
        content="You are a technical interviewer. Ask one focused question at a time."
    )
    response = llm.invoke([system] + state["messages"])
    return {"messages": [response]}


graph = StateGraph(MessagesState)
graph.add_node("interviewer", interviewer_node)
graph.add_edge(START, "interviewer")
graph.add_edge("interviewer", END)
app = graph.compile()

if __name__ == "__main__":
    result = app.invoke({"messages": [HumanMessage(content="I'm ready for my interview.")]})
    print(_extract_text(result["messages"][-1].content))
