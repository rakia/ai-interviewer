"""InterviewState — the single source of truth for the graph."""

from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class InterviewState(TypedDict):
    # add_messages reducer: appends, never overwrites.
    messages: Annotated[list, add_messages]

    # Candidate metadata — set once at session start, never mutated.
    candidate_name: str
    job_role: str
    difficulty: str  # "junior" | "senior" | "principal"

    # Bookkeeping — only interviewer_node increments question_count;
    # only score_collector_node writes to scores and last_probe_deeper.
    question_count: int
    scores: list[int]
    last_probe_deeper: bool
