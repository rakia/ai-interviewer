"""
STEP 4 — Structured scoring tool
==================================
Goal: Replace regex parsing with with_structured_output.
      Introduce a Pydantic output schema and a separate evaluator LLM call.

Teaching moment:
  - with_structured_output(method="json_schema") uses Gemini's native
    response_schema — ~100% schema-valid output vs ~50-70% for regex.
  - Always use method="json_schema", NOT "function_calling" (less reliable).
  - Optional fields must have explicit defaults: `field: int | None = None`
    to avoid a ValidationError when Gemini omits the field.
  - The evaluator is a SEPARATE LLM call with its own prompt. This is
    intentional: the interviewer LLM asks questions; the evaluator LLM
    scores answers. Separation of concerns at the LLM layer.
  - temperature non-determinism: even at temperature=0, Gemini 2.5-flash
    has a measured background temperature of ~0.065. Document this in
    production — scoring is "highly consistent", not "perfectly deterministic".
"""

import os

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()
PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")

evaluator_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    project=PROJECT_ID,
    temperature=0,
)

class ScoreResult(BaseModel):
    score: int = Field(ge=1, le=10, description="Score from 1 to 10")
    feedback: str = Field(description="One sentence of specific, actionable feedback")
    probe_deeper: bool = Field(
        description="True if the answer was vague and warrants a follow-up question"
    )
    missing_concept: str | None = Field(
        default=None,
        description="Key concept the candidate failed to mention, if any",
    )


@tool
def evaluate_answer(question: str, answer: str) -> str:
    """Evaluate a candidate's answer to a technical interview question.

    Returns a JSON-encoded ScoreResult with score, feedback, and whether
    to probe deeper on the same topic.
    """
    structured_evaluator = evaluator_llm.with_structured_output(
        ScoreResult, method="json_schema"
    )
    result: ScoreResult = structured_evaluator.invoke(
        f"Interview question: {question}\n\n"
        f"Candidate answer: {answer}\n\n"
        "Score this answer objectively on technical depth and accuracy."
    )
    return result.model_dump_json()


if __name__ == "__main__":
    import json

    output = evaluate_answer.invoke({
        "question": "How would you design a rate limiter for a distributed API?",
        "answer": "I'd use Redis with a sliding window algorithm and Lua scripts for atomicity.",
    })
    parsed = json.loads(output)
    print(f"Score:        {parsed['score']}/10")
    print(f"Feedback:     {parsed['feedback']}")
    print(f"Probe deeper: {parsed['probe_deeper']}")
    print(f"Missing:      {parsed['missing_concept']}")
