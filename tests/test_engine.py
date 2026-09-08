"""Engine orchestration tests.

Exercises all four branches of Engine.handle() against the real trained
pipeline, with every LLM response mocked. No API key, no network.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from engine import Engine, Predictor
from schema import Status
from test_interface import AMBIGUOUS, COMPLETE, OUT_OF_SCOPE

EXPLANATION = "The model estimates a high probability of income above $50,000."
CLARIFICATION = "Could you tell me your age?"


class FakePredictor:
    """Stands in for the MLflow-backed Predictor.

    Avoids depending on a promoted model version, so the suite runs on a clean
    checkout before anything has been registered.
    """

    def __init__(self, pipeline, cfg):
        self.pipeline = pipeline
        self.cfg = cfg
        self.model_uri = "test://fitted"
        self.expected_columns = list(pipeline.named_steps["prep"].feature_names_in_)

    @property
    def drop_sensitive(self) -> bool:
        sensitive = set(self.cfg["features"]["sensitive"])
        return not (sensitive & set(self.expected_columns))

    def predict(self, frame) -> float:
        return float(self.pipeline.predict_proba(frame[self.expected_columns])[0, 1])

    def contributions(self, frame, top_n: int = 4):
        return [("hours worked per week", 0.31), ("education level", -0.12)][:top_n]


def make_client(extraction: str, second: str = EXPLANATION) -> MagicMock:
    """First complete() call returns extraction JSON; later calls return prose."""
    client = MagicMock()
    responses = iter([extraction, second, second])
    client.complete.side_effect = lambda *a, **k: next(responses)
    return client


@pytest.fixture
def engine(cfg, fitted_pipeline):
    def _build(extraction: str, second: str = EXPLANATION) -> Engine:
        return Engine(make_client(extraction, second),
                      FakePredictor(fitted_pipeline, cfg), cfg)
    return _build


# --- the four branches -----------------------------------------------------

def test_complete_query_produces_a_prediction(engine):
    reply = engine(COMPLETE).handle("I'm 42, married, 50 hours in sales...")

    assert reply.status is Status.READY
    assert reply.probability is not None
    assert 0.0 <= reply.probability <= 1.0
    assert reply.text == EXPLANATION
    assert reply.contributions


def test_ambiguous_query_asks_for_clarification(engine):
    reply = engine(AMBIGUOUS, CLARIFICATION).handle("I'm middle-aged...")

    assert reply.status is Status.INCOMPLETE
    assert reply.probability is None
    assert reply.text == CLARIFICATION
    assert "age" in reply.outcome.ambiguous


def test_out_of_scope_query_is_refused_without_predicting(engine):
    eng = engine(OUT_OF_SCOPE)
    reply = eng.handle("Will I get promoted next year?")

    assert reply.status is Status.OUT_OF_SCOPE
    assert reply.probability is None
    assert "promotion" in reply.text
    # only the extraction call was made - no explanation call for a refusal
    assert eng.client.complete.call_count == 1


def test_invalid_value_is_reported_not_predicted(engine):
    payload = json.loads(COMPLETE)
    payload["features"]["age"] = 250
    reply = engine(json.dumps(payload)).handle("I'm 250 years old...")

    assert reply.status is Status.INVALID
    assert reply.probability is None
    assert "age" in reply.text.lower()


# --- failure handling ------------------------------------------------------

def test_malformed_extraction_does_not_crash(engine):
    reply = engine("not json at all").handle("something")

    assert reply.status is Status.INVALID
    assert reply.probability is None


def test_explanation_failure_falls_back_to_deterministic_text(cfg, fitted_pipeline):
    """If the explanation call dies, still return the prediction."""
    client = MagicMock()
    responses = iter([COMPLETE, TimeoutError("upstream down")])

    def side_effect(*a, **k):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    client.complete.side_effect = side_effect
    eng = Engine(client, FakePredictor(fitted_pipeline, cfg), cfg)
    reply = eng.handle("I'm 42, married, 50 hours in sales, bachelor's, private")

    assert reply.status is Status.READY
    assert reply.probability is not None
    assert "1994" in reply.text, "fallback must still carry the caveat"


def test_clarification_failure_falls_back(cfg, fitted_pipeline):
    client = MagicMock()
    responses = iter([AMBIGUOUS, TimeoutError("upstream down")])

    def side_effect(*a, **k):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    client.complete.side_effect = side_effect
    eng = Engine(client, FakePredictor(fitted_pipeline, cfg), cfg)
    reply = eng.handle("I'm middle-aged...")

    assert reply.status is Status.INCOMPLETE
    assert "age" in reply.text.lower()


# --- served-model coupling -------------------------------------------------

def test_engine_follows_the_served_models_feature_set(cfg, fitted_pipeline):
    """drop_sensitive is read off the model, not hardcoded."""
    predictor = FakePredictor(fitted_pipeline, cfg)
    expected = not (set(cfg["features"]["sensitive"]) & set(predictor.expected_columns))
    assert predictor.drop_sensitive is expected


def test_extraction_called_with_json_mode(engine):
    eng = engine(COMPLETE)
    eng.handle("I'm 42, married, 50 hours in sales, bachelor's, private")

    first_call = eng.client.complete.call_args_list[0]
    assert first_call.kwargs["json_mode"] is True
    assert first_call.kwargs["temperature"] == 0.0, "extraction must be deterministic"
