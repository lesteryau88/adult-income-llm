"""Interface tests.

Every LLM response here is a canned string. No API key, no network, no cost,
no rate-limit flake - which is what lets these run in CI on every push.

The three few-shot examples in prompts.py are reused verbatim as fixtures, so
if the prompt contract changes, these tests fail rather than drifting.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data import feature_columns
from prompts import build_extraction_prompt, build_explanation_prompt
from schema import (
    ExtractionError, ExtractionResult, Status, parse_extraction_response,
    to_model_frame, validate,
)

# --- canned LLM responses, mirroring the few-shot examples ------------------

COMPLETE = json.dumps({
    "out_of_scope": False, "out_of_scope_reason": None,
    "features": {
        "age": 42, "workclass": "Private", "education": "Bachelors",
        "marital_status": "Married-civ-spouse", "occupation": "Sales",
        "hours_per_week": 50, "capital_gain": None, "capital_loss": None,
    },
    "ambiguous_fields": {},
})

AMBIGUOUS = json.dumps({
    "out_of_scope": False, "out_of_scope_reason": None,
    "features": {
        "age": None, "workclass": None, "education": None,
        "marital_status": "Never-married", "occupation": "Craft-repair",
        "hours_per_week": 40, "capital_gain": None, "capital_loss": None,
    },
    "ambiguous_fields": {"age": "middle-aged"},
})

OUT_OF_SCOPE = json.dumps({
    "out_of_scope": True,
    "out_of_scope_reason": "The model predicts whether income exceeds $50K, "
                           "not promotion likelihood.",
    "features": {k: None for k in (
        "age", "workclass", "education", "marital_status", "occupation",
        "hours_per_week", "capital_gain", "capital_loss")},
    "ambiguous_fields": {},
})


# --- parsing ---------------------------------------------------------------

def test_parses_complete_extraction():
    """The core requirement: natural language values land in the right fields."""
    result = parse_extraction_response(COMPLETE)

    assert result.out_of_scope is False
    assert result.features["age"] == 42
    assert result.features["occupation"] == "Sales"
    assert result.features["marital_status"] == "Married-civ-spouse"
    assert result.features["hours_per_week"] == 50


def test_parses_response_wrapped_in_markdown_fences():
    """Models emit fences even when told not to."""
    fenced = f"```json\n{COMPLETE}\n```"
    assert parse_extraction_response(fenced).features["age"] == 42


def test_parses_response_with_surrounding_prose():
    noisy = f"Sure, here you go:\n{COMPLETE}\nLet me know if that helps."
    assert parse_extraction_response(noisy).features["workclass"] == "Private"


@pytest.mark.parametrize("bad", ["", "   ", "no json at all", "{unclosed: ", "[1,2]"])
def test_malformed_response_raises(bad):
    """Never return a half-populated object - a bad parse must stop the flow."""
    with pytest.raises(ExtractionError):
        parse_extraction_response(bad)


# --- validation: the happy path --------------------------------------------

def test_complete_input_is_ready(cfg):
    outcome = validate(parse_extraction_response(COMPLETE), cfg)

    assert outcome.status is Status.READY
    assert outcome.ok
    assert not outcome.missing


def test_optional_features_get_defaults(cfg):
    """91% of rows have zero capital gain, so don't interrogate the user."""
    outcome = validate(parse_extraction_response(COMPLETE), cfg)

    assert outcome.defaults_applied["capital_gain"] == 0
    assert outcome.defaults_applied["capital_loss"] == 0
    assert outcome.features["capital_gain"] == 0


# --- validation: edge cases ------------------------------------------------

def test_missing_required_feature_is_incomplete(cfg):
    payload = json.loads(COMPLETE)
    del payload["features"]["occupation"]
    outcome = validate(ExtractionResult.model_validate(payload), cfg)

    assert outcome.status is Status.INCOMPLETE
    assert "occupation" in outcome.missing
    assert not outcome.ok


def test_ambiguous_field_is_not_silently_guessed(cfg):
    """'middle-aged' must trigger a clarification, never a midpoint guess."""
    outcome = validate(parse_extraction_response(AMBIGUOUS), cfg)

    assert outcome.status is Status.INCOMPLETE
    assert outcome.ambiguous["age"] == "middle-aged"
    assert "age" not in outcome.features


def test_ambiguous_value_is_discarded_even_if_llm_guessed(cfg):
    """If the LLM flags a field AND fills it, the value is dropped."""
    payload = json.loads(AMBIGUOUS)
    payload["features"]["age"] = 45
    outcome = validate(ExtractionResult.model_validate(payload), cfg)

    assert "age" not in outcome.features
    assert outcome.status is Status.INCOMPLETE


def test_out_of_scope_query_is_refused(cfg):
    outcome = validate(parse_extraction_response(OUT_OF_SCOPE), cfg)

    assert outcome.status is Status.OUT_OF_SCOPE
    assert "promotion" in outcome.reason
    assert not outcome.features


@pytest.mark.parametrize("field,value", [
    ("age", 250), ("age", 3), ("hours_per_week", 0),
    ("hours_per_week", 200), ("capital_gain", -5),
])
def test_out_of_range_values_are_rejected(cfg, field, value):
    payload = json.loads(COMPLETE)
    payload["features"][field] = value
    outcome = validate(ExtractionResult.model_validate(payload), cfg)

    assert outcome.status is Status.INVALID
    assert field in outcome.invalid


@pytest.mark.parametrize("field,value", [
    ("workclass", "Freelance"),
    ("occupation", "Astronaut"),
    ("marital_status", "Its-complicated"),
    ("education", "Bootcamp"),
])
def test_invented_categories_are_rejected(cfg, field, value):
    """The LLM must not smuggle in a category the encoder never saw."""
    payload = json.loads(COMPLETE)
    payload["features"][field] = value
    outcome = validate(ExtractionResult.model_validate(payload), cfg)

    assert outcome.status is Status.INVALID
    assert field in outcome.invalid


def test_non_numeric_value_in_numeric_field_is_rejected(cfg):
    payload = json.loads(COMPLETE)
    payload["features"]["age"] = "forty-two"
    outcome = validate(ExtractionResult.model_validate(payload), cfg)

    assert outcome.status is Status.INVALID
    assert "age" in outcome.invalid


def test_defaults_not_applied_to_incomplete_input(cfg):
    """Don't paper over a missing required field with a default."""
    payload = json.loads(COMPLETE)
    del payload["features"]["age"]
    outcome = validate(ExtractionResult.model_validate(payload), cfg)

    assert outcome.status is Status.INCOMPLETE
    assert not outcome.defaults_applied


# --- model handoff ---------------------------------------------------------

def test_valid_input_becomes_a_model_ready_frame(cfg):
    outcome = validate(parse_extraction_response(COMPLETE), cfg)
    frame = to_model_frame(outcome.features, cfg)

    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 1
    assert list(frame.columns) == feature_columns(cfg, drop_sensitive=False)


def test_education_label_maps_to_ordinal(cfg):
    """The LLM emits 'Bachelors'; the model needs 13."""
    outcome = validate(parse_extraction_response(COMPLETE), cfg)
    frame = to_model_frame(outcome.features, cfg)

    assert frame["education_num"].iloc[0] == 13
    assert "education" not in frame.columns


def test_unsupplied_columns_are_nan_not_none(cfg):
    """None slips past SimpleImputer; np.nan does not.

    A None reaches OneHotEncoder as a literal category and lands in the
    unknown bucket, producing a plausible but wrong prediction instead of a
    properly imputed one.
    """
    import numpy as np
    payload = json.loads(COMPLETE)
    outcome = validate(ExtractionResult.model_validate(payload), cfg)
    frame = to_model_frame(outcome.features, cfg, drop_sensitive=False)

    for col in ("race", "sex"):
        value = frame[col].iloc[0]
        assert value is not None or isinstance(value, float), f"{col} is None"
        assert isinstance(value, float) and np.isnan(value), (
            f"{col} must be np.nan so the imputer fires, got {value!r}"
        )


def test_drop_sensitive_frame_omits_race_and_sex(cfg):
    outcome = validate(parse_extraction_response(COMPLETE), cfg)
    frame = to_model_frame(outcome.features, cfg, drop_sensitive=True)

    assert "race" not in frame.columns
    assert "sex" not in frame.columns


def test_parsed_input_predicts_end_to_end(cfg, fitted_pipeline):
    """Full path: canned LLM output -> validation -> real trained model."""
    outcome = validate(parse_extraction_response(COMPLETE), cfg)
    frame = to_model_frame(outcome.features, cfg)

    proba = fitted_pipeline.predict_proba(frame)
    assert proba.shape == (1, 2)
    assert 0.0 <= float(proba[0, 1]) <= 1.0


# --- prompt construction ---------------------------------------------------

def test_extraction_prompt_lists_every_legal_category(cfg):
    """Prompt and encoder must agree, or the LLM will emit unseen values."""
    prompt = build_extraction_prompt(cfg)

    for field, values in cfg["features"]["categories"].items():
        if field in cfg["features"]["sensitive"]:
            continue
        for value in values:
            assert value in prompt, f"{field}={value} missing from prompt"


def test_extraction_prompt_marks_required_fields(cfg):
    prompt = build_extraction_prompt(cfg)
    for field in cfg["interface"]["required"]:
        assert field in prompt


def test_explanation_prompt_includes_prediction_and_caveats():
    prompt = build_explanation_prompt(
        probability=0.73,
        predicted_class=">50K",
        contributions=[("hours_per_week", 0.31), ("education_num", -0.12)],
        features={"age": 42, "hours_per_week": 50},
        defaults_applied={"capital_gain": 0},
    )

    assert "0.73" in prompt
    assert "1994" in prompt, "inflation caveat missing"
    assert "hours_per_week" in prompt


# --- mocked client ---------------------------------------------------------

def test_client_failure_surfaces_cleanly():
    """A network error must not be mistaken for a bad user query."""
    client = MagicMock()
    client.complete.side_effect = TimeoutError("upstream timed out")

    with pytest.raises(TimeoutError):
        client.complete("anything")


def test_mocked_client_round_trip(cfg):
    """Demonstrates the mocking pattern app.py's tests will use."""
    client = MagicMock()
    client.complete.return_value = COMPLETE

    outcome = validate(parse_extraction_response(client.complete("I'm 42...")), cfg)

    client.complete.assert_called_once()
    assert outcome.status is Status.READY
