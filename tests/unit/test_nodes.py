"""Unit tests for graph nodes — no LLM calls, no network."""

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ai_interviewer.nodes import build_system_prompt, score_collector_node
from ai_interviewer.state import InterviewState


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


class TestBuildSystemPrompt:
    def test_no_scores_returns_warmup_instruction(self):
        state = _base_state()
        prompt = build_system_prompt(state)
        assert "warm-up" in prompt.lower()

    def test_probe_deeper_overrides_score(self):
        state = _base_state(scores=[8], last_probe_deeper=True)
        prompt = build_system_prompt(state)
        assert "follow-up" in prompt.lower()
        assert "new topic" in prompt.lower()

    def test_low_score_triggers_probe(self):
        state = _base_state(scores=[3], last_probe_deeper=False)
        prompt = build_system_prompt(state)
        assert "4" in prompt or "probe" in prompt.lower() or "weakness" in prompt.lower()

    def test_high_score_triggers_escalation(self):
        state = _base_state(scores=[9, 8, 9], last_probe_deeper=False)
        prompt = build_system_prompt(state)
        assert "escalate" in prompt.lower() or "harder" in prompt.lower()

    def test_includes_candidate_context(self):
        state = _base_state(job_role="Frontend Engineer", difficulty="junior", question_count=2)
        prompt = build_system_prompt(state)
        assert "Frontend Engineer" in prompt
        assert "junior" in prompt
        assert "2" in prompt


class TestScoreCollectorNode:
    def _tool_message(self, score: int, probe: bool = False) -> ToolMessage:
        payload = json.dumps({
            "score": score,
            "feedback": "Good answer.",
            "probe_deeper": probe,
            "missing_concept": None,
        })
        return ToolMessage(content=payload, tool_call_id="call-1")

    def test_appends_score_to_list(self):
        state = _base_state(
            messages=[self._tool_message(7)],
            scores=[5],
        )
        result = score_collector_node(state)
        assert result["scores"] == [5, 7]

    def test_sets_probe_deeper_true(self):
        state = _base_state(messages=[self._tool_message(3, probe=True)])
        result = score_collector_node(state)
        assert result["last_probe_deeper"] is True

    def test_no_tool_message_returns_empty(self):
        state = _base_state(messages=[HumanMessage(content="hello")])
        result = score_collector_node(state)
        assert result == {}

    def test_malformed_tool_message_returns_empty(self):
        bad_msg = ToolMessage(content="not valid json {{{", tool_call_id="x")
        state = _base_state(messages=[bad_msg])
        result = score_collector_node(state)
        assert result == {}

    def test_ignores_non_tool_messages(self):
        state = _base_state(
            messages=[
                HumanMessage(content="hello"),
                AIMessage(content="question"),
                self._tool_message(6),
            ]
        )
        result = score_collector_node(state)
        assert result["scores"] == [6]
