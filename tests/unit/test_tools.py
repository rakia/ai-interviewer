"""Unit tests for ScoreResult schema validation."""

import json

import pytest
from pydantic import ValidationError

from ai_interviewer.tools import ScoreResult


class TestScoreResult:
    def test_valid_full_result(self):
        data = {
            "score": 7,
            "feedback": "Good answer with specific examples.",
            "probe_deeper": False,
            "missing_concept": "CAP theorem",
        }
        result = ScoreResult(**data)
        assert result.score == 7
        assert result.missing_concept == "CAP theorem"

    def test_missing_concept_defaults_to_none(self):
        data = {"score": 5, "feedback": "Average answer.", "probe_deeper": True}
        result = ScoreResult(**data)
        assert result.missing_concept is None

    def test_score_below_minimum_raises(self):
        with pytest.raises(ValidationError):
            ScoreResult(score=0, feedback="x", probe_deeper=False)

    def test_score_above_maximum_raises(self):
        with pytest.raises(ValidationError):
            ScoreResult(score=11, feedback="x", probe_deeper=False)

    def test_score_boundary_values(self):
        ScoreResult(score=1, feedback="x", probe_deeper=False)
        ScoreResult(score=10, feedback="x", probe_deeper=False)

    def test_model_dump_json_round_trips(self):
        original = ScoreResult(score=8, feedback="Strong.", probe_deeper=False)
        dumped = original.model_dump_json()
        restored = ScoreResult.model_validate_json(dumped)
        assert restored == original

    def test_json_with_null_missing_concept(self):
        raw = json.dumps({
            "score": 6,
            "feedback": "Decent.",
            "probe_deeper": False,
            "missing_concept": None,
        })
        result = ScoreResult.model_validate_json(raw)
        assert result.missing_concept is None
