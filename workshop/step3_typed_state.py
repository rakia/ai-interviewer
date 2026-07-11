"""
STEP 3 — Typed state + reducers
==================================
Goal: Replace MessagesState with a richer InterviewState TypedDict.

Teaching moment:
  - Annotated[list, add_messages] is the reducer pattern:
    each node appends to the list; no node overwrites it.
  - Plain fields (question_count, job_role) use last-write-wins semantics.
  - scores is a plain list intentionally — only ONE designated node
    will ever write to it (introduced in step 5). TypedDict documents
    this contract for readers.
  - Keeping state lean matters: every field is serialized to the
    checkpoint store on every node transition.
"""

import os
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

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


class InterviewState(TypedDict):
    messages: Annotated[list, add_messages]
    job_role: str
    difficulty: str   # "junior" | "senior" | "principal"
    question_count: int
    scores: list[int]


def interviewer_node(state: InterviewState) -> dict:
    system = SystemMessage(
        content=(
            f"You are interviewing for a {state['job_role']} role "
            f"at {state['difficulty']} level. "
            f"Questions asked so far: {state['question_count']}. "
            "Ask one focused technical question."
        )
    )
    response = llm.invoke([system] + state["messages"])
    return {
        "messages": [response],
        "question_count": state["question_count"] + 1,
    }


graph = StateGraph(InterviewState)
graph.add_node("interviewer", interviewer_node)
graph.add_edge(START, "interviewer")
graph.add_edge("interviewer", END)  # always stop after one question
app = graph.compile()

if __name__ == "__main__":
    state: InterviewState = {
        "messages": [HumanMessage(content="I'm ready.")],
        "job_role": "Backend Engineer",
        "difficulty": "senior",
        "question_count": 0,
        "scores": [],
    }

    while state["question_count"] < MAX_QUESTIONS:
        state = app.invoke(state)
        ai_msg = state["messages"][-1]
        print(f"\nAI: {_extract_text(ai_msg.content)}")

        if state["question_count"] >= MAX_QUESTIONS:
            print("\n[Interview complete]")
            break

        user_input = input("\nYou: ").strip()
        if not user_input:
            break
        state = {**state, "messages": state["messages"] + [HumanMessage(content=user_input)]}
