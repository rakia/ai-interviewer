"""
STEP 2 — Loop + conditional routing
=====================================
Goal: The graph cycles. Audience sees how a real agent loop works.

Teaching moment:
  - A conditional edge is a Python function that returns a node name or END.
  - The LLM does NOT decide when to stop — your if-else does.
  - recursion_limit defaults to 25 supersteps. We add an explicit
    question counter so we terminate gracefully, not by crash.
  - This is the fundamental pattern behind every ReAct agent.
  - Note: we pass messages one at a time and call invoke per turn —
    that's how you drive an interactive loop step-by-step.
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph

load_dotenv()
PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")
MAX_QUESTIONS = 3

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", project=PROJECT_ID)


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return content or ""


def interviewer_node(state: MessagesState) -> dict:
    system = SystemMessage(
        content="You are a technical interviewer. Ask one focused question at a time. Be concise."
    )
    response = llm.invoke([system] + state["messages"])
    return {"messages": [response]}


graph = StateGraph(MessagesState)
graph.add_node("interviewer", interviewer_node)
graph.add_edge(START, "interviewer")
graph.add_edge("interviewer", END)  # always stop after one question
app = graph.compile()

if __name__ == "__main__":
    print("Interactive loop — type your answers, Ctrl+C to quit.\n")

    messages = [HumanMessage(content="I'm ready for my interview.")]
    question_count = 0

    while question_count < MAX_QUESTIONS:
        result = app.invoke({"messages": messages})
        ai_msg = result["messages"][-1]
        print(f"\nAI: {_extract_text(ai_msg.content)}")
        question_count += 1

        if question_count >= MAX_QUESTIONS:
            print("\n[Interview complete]")
            break

        user_input = input("\nYou: ").strip()
        if not user_input:
            break

        messages = result["messages"] + [HumanMessage(content=user_input)]
