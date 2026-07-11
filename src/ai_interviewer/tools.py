"""Scoring tool — uses with_structured_output for schema-valid responses."""

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from .config import InterviewConfig


class ScoreResult(BaseModel):
    score: int = Field(ge=1, le=10, description="Technical depth score from 1 to 10")
    feedback: str = Field(description="One sentence of specific, actionable feedback")
    probe_deeper: bool = Field(
        description="True if the answer was vague and warrants a follow-up"
    )
    # Explicit default — avoids ValidationError when Gemini omits the field.
    missing_concept: str | None = Field(
        default=None,
        description="Key concept the candidate failed to mention, if any",
    )


def make_evaluate_answer_tool(config: InterviewConfig):
    """Factory — returns a bound tool using the provided config."""

    evaluator_llm = ChatGoogleGenerativeAI(
        model=config.model_name,
        project=config.vertexai_project,
        location=config.vertexai_location,
        temperature=0,
    )

    @tool
    def evaluate_answer(question: str, answer: str) -> str:
        """Evaluate a candidate's interview answer. Returns a JSON-encoded ScoreResult."""
        structured = evaluator_llm.with_structured_output(ScoreResult, method="json_schema")
        result: ScoreResult = structured.invoke(
            f"Interview question: {question}\n\n"
            f"Candidate answer: {answer}\n\n"
            "Score the answer 1-10 based on technical depth and accuracy."
        )
        return result.model_dump_json()

    return evaluate_answer
