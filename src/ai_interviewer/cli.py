"""CLI entry point — `ai-interviewer` command."""

import uuid
from contextlib import contextmanager
from typing import Iterator

import typer
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn

from .config import get_config
from .graph import build_graph
from .state import InterviewState
from.checkpointer import make_checkpointer

app = typer.Typer(help="AI Job Interviewer powered by LangGraph + Vertex AI Gemini")
console = Console()


def _print_scorecard(scores: list[int]) -> None:
    if not scores:
        console.print("[yellow]No scores recorded.[/yellow]")
        return

    avg = sum(scores) / len(scores)
    console.print(Panel.fit(f"[bold]Interview Complete[/bold] — Average: [cyan]{avg:.1f}[/cyan]/10"))

    with Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(bar_width=20, complete_style="green", finished_style="green"),
        TextColumn("{task.completed}/10"),
        console=console,
    ) as progress:
        for i, score in enumerate(scores):
            task = progress.add_task(f"Q{i + 1}", total=10)
            progress.update(task, completed=score)


@app.command()
def interview(
    name: str = typer.Option(..., prompt="Candidate name"),
    role: str = typer.Option(..., prompt="Job role (e.g. Backend Engineer)"),
    difficulty: str = typer.Option(
        "senior",
        prompt="Difficulty level (junior/senior/principal)",
        show_choices=True,
    ),
    thread_id: str = typer.Option(
        "",
        help="Resume an existing session by thread ID. Leave blank for a new session.",
    ),
) -> None:
    """Conduct a technical interview for a given role and difficulty level."""
    config = get_config()

    is_new = not thread_id
    if is_new:
        thread_id = str(uuid.uuid4())
        console.print(f"\n[dim]New session: {thread_id}[/dim]\n")
    else:
        console.print(f"\n[dim]Resuming session: {thread_id}[/dim]\n")

    run_config = {"configurable": {"thread_id": thread_id}}

    with make_checkpointer(config) as checkpointer:
        interview_app = build_graph(config, checkpointer)

        if is_new:
            initial: InterviewState = {
                "messages": [HumanMessage(content="I am ready for my interview.")],
                "candidate_name": name,
                "job_role": role,
                "difficulty": difficulty,
                "question_count": 0,
                "scores": [],
                "last_probe_deeper": False,
            }
            result = interview_app.invoke(initial, config=run_config)
        else:
            result = interview_app.invoke(None, config=run_config)  # type: ignore[arg-type]

        while True:
            ai_msg = result["messages"][-1]
            content = ai_msg.content
            if isinstance(content, list):
                content = " ".join(
                    block["text"]
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            if content and not getattr(ai_msg, "tool_calls", None):
                console.print(f"\n[bold cyan]Interviewer:[/bold cyan] {content}")

            if result["question_count"] >= config.max_questions:
                _print_scorecard(result["scores"])
                break

            user_input = typer.prompt("\nYou").strip()
            if user_input.lower() in {"quit", "exit", "q"}:
                console.print("[dim]Session paused. Use the same thread_id to resume.[/dim]")
                console.print(f"[dim]thread_id: {thread_id}[/dim]")
                break

            result = interview_app.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=run_config,
            )
