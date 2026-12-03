"""Integration tests — full graph with MemorySaver and mocked LLM calls."""

import json
import uuid
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from ai_interviewer.config import InterviewConfig
from ai_interviewer.graph import build_graph
from ai_interviewer.nodes import score_collector_node
from ai_interviewer.state import InterviewState

TEST_CONFIG = InterviewConfig.model_validate({
    "vertexai_project": "test-project",
    "vertexai_location": "us-central1",
    "model_name": "gemini-2.5-flash",
    "max_questions": 2,
    "db_path": ":memory:",
})


def _score_payload(score: int = 7, probe: bool = False) -> str:
    return json.dumps({
        "score": score,
        "feedback": "Good answer.",
        "probe_deeper": probe,
        "missing_concept": None,
    })


def _base_state(**overrides) -> InterviewState:
    defaults: InterviewState = {
        "messages": [],
        "candidate_name": "Alice",
        "job_role": "Backend Engineer",
        "difficulty": "senior",
        "question_count": 0,
        "scores": [],
        "last_probe_deeper": False,
    }
    return {**defaults, **overrides}  # type: ignore[return-value]


class TestScoreCollectorIntegration:
    def test_score_accumulates_across_turns(self):
        """score_collector_node appends to existing scores — never overwrites."""
        tool_msg = ToolMessage(content=_score_payload(score=8), tool_call_id="call-1")
        state = _base_state(messages=[tool_msg], scores=[6])
        result = score_collector_node(state)
        assert result["scores"] == [6, 8]
        assert result["last_probe_deeper"] is False

    def test_probe_deeper_propagates(self):
        tool_msg = ToolMessage(content=_score_payload(score=3, probe=True), tool_call_id="call-1")
        state = _base_state(messages=[tool_msg])
        result = score_collector_node(state)
        assert result["last_probe_deeper"] is True


class TestGraphWithMockedLLM:
    """
    Graph integration tests using mock LLM objects.

    Patch target: 'ai_interviewer.graph.ChatGoogleGenerativeAI' — where graph.py
    instantiates the LLM. Patching the source module (langchain_google_genai)
    would not intercept the already-imported reference in graph.py.
    """

    def _make_mock_llm(self, ai_response: str = "Tell me about distributed systems."):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content=ai_response)
        return mock_llm

    @patch("ai_interviewer.graph.ChatGoogleGenerativeAI")
    @patch("ai_interviewer.tools.ChatGoogleGenerativeAI")
    def test_graph_terminates_at_max_questions(self, mock_eval_cls, mock_int_cls):
        """Graph routes to END once question_count reaches max_questions."""
        mock_int_cls.return_value = self._make_mock_llm()
        mock_eval_cls.return_value = MagicMock()

        checkpointer = MemorySaver()
        app = build_graph(TEST_CONFIG, checkpointer)

        # Start at max_questions - 1 so the interviewer_node pushes it over.
        initial = _base_state(
            messages=[HumanMessage(content="I'm ready.")],
            question_count=TEST_CONFIG.max_questions - 1,
            scores=[7],
        )

        thread_id = str(uuid.uuid4())
        result = app.invoke(initial, config={"configurable": {"thread_id": thread_id}})
        assert result["question_count"] >= TEST_CONFIG.max_questions

    @patch("ai_interviewer.graph.ChatGoogleGenerativeAI")
    @patch("ai_interviewer.tools.ChatGoogleGenerativeAI")
    def test_graph_resumes_from_checkpoint(self, mock_eval_cls, mock_int_cls):
        """Same thread_id on second invoke picks up where it left off."""
        mock_int_cls.return_value = self._make_mock_llm("Next question: CAP theorem?")
        mock_eval_cls.return_value = MagicMock()

        checkpointer = MemorySaver()
        app = build_graph(TEST_CONFIG, checkpointer)
        thread_id = str(uuid.uuid4())
        run_config = {"configurable": {"thread_id": thread_id}}

        # First invoke
        initial = _base_state(messages=[HumanMessage(content="Ready.")])
        result1 = app.invoke(initial, config=run_config)
        q_after_first = result1["question_count"]

        # Second invoke — only new message; MemorySaver loads prior state.
        result2 = app.invoke(
            {"messages": [HumanMessage(content="I use Redis for caching.")]},
            config=run_config,
        )
        assert result2["question_count"] >= q_after_first

    @patch("ai_interviewer.graph.ChatGoogleGenerativeAI")
    @patch("ai_interviewer.tools.ChatGoogleGenerativeAI")
    def test_initial_state_question_count_starts_at_zero(self, mock_eval_cls, mock_int_cls):
        mock_int_cls.return_value = self._make_mock_llm()
        mock_eval_cls.return_value = MagicMock()

        checkpointer = MemorySaver()
        app = build_graph(TEST_CONFIG, checkpointer)

        initial = _base_state(messages=[HumanMessage(content="Hi.")])
        result = app.invoke(
            initial, config={"configurable": {"thread_id": str(uuid.uuid4())}}
        )
        assert result["question_count"] == 1
        assert result["candidate_name"] == "Alice"
        assert result["scores"] == []
