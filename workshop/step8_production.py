"""
STEP 8 — Production structure
================================
Goal: Show how the production package hangs together.
      This file is a thin demo runner that uses the src/ package.

Teaching moment:
  - build_graph(config) is a factory: testable, injectable, no globals.
  - InterviewConfig loads from .env via pydantic-settings.
    Change behavior by changing environment — no code edits.
  - SqliteSaver for dev → PostgresSaver for production: same API.
  - The CLI (`ai-interviewer` command) wraps this same logic with
    Rich terminal output and typer argument parsing.

Production extension path:
  This app  →  FastAPI wrapper  →  multi-tenant thread_id  →  PostgresSaver
            →  Auth middleware  →  rate limiting           →  Vertex AI audit logs
            →  Admin dashboard  →  scorecard export        →  monetization

Run from the repo root:
  pip install -e ".[dev]"
  cp .env.example .env  # fill in GCP_PROJECT_ID
  python workshop/step8_production.py

Or use the installed CLI:
  ai-interviewer interview
"""

import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console

from ai_interviewer.config import get_config
from ai_interviewer.graph import build_graph
from ai_interviewer.checkpointer import make_checkpointer

console = Console()

def render_scorecard(scores: list[int]) -> None:
    if not scores:
        return
    avg = sum(scores) / len(scores)
    console.print(f"\n[bold]Final Score: {avg:.1f}/10[/bold]")
    for i, s in enumerate(scores):
        bar = "█" * s + "░" * (10 - s)
        console.print(f"  Q{i+1}: {bar} {s}/10")

def main() -> None:
    config = get_config()
    thread_id = str(uuid.uuid4())
    run_config = {"configurable": {"thread_id": thread_id}}

    candidate = console.input("[bold]Candidate name:[/bold] ") or "Alice"
    role = console.input("[bold]Job role:[/bold] ") or "Backend Engineer"
    difficulty = console.input("[bold]Difficulty (junior/senior/principal):[/bold] ") or "senior"

    with make_checkpointer(config) as checkpointer:
        app = build_graph(config, checkpointer)

        result = app.invoke(
            {
                "messages": [HumanMessage(content="I am ready for my interview.")],
                "candidate_name": candidate,
                "job_role": role,
                "difficulty": difficulty,
                "question_count": 0,
                "scores": [],
                "last_probe_deeper": False,
            },
            config=run_config,
        )

        while True:
            ai_msg = result["messages"][-1]
            content = ai_msg.content
            if isinstance(content, list):
                content = " ".join(
                    block["text"] for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            if content and not getattr(ai_msg, "tool_calls", None):
                console.print(f"\n[bold cyan]Interviewer:[/bold cyan] {content}")

            if result["question_count"] >= config.max_questions:
                render_scorecard(result["scores"])
                break

            user_input = console.input("\n[bold green]You:[/bold green] ").strip()
            if user_input.lower() in {"quit", "exit"}:
                console.print(f"[dim]Resume with thread_id: {thread_id}[/dim]")
                break

            result = app.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=run_config,
            )


if __name__ == "__main__":
    main()
