"""Validation layer between the LLM and the model.

Deliberately free of network calls. Everything here is a pure function of
(extracted JSON, config), which is what makes the interface tests fast,
deterministic, and runnable in CI with no API key.

The flow:

    raw LLM text
      -> parse_extraction_response()   strip fences, load JSON, shape-check
      -> validate()                    required / range / category checks
      -> to_model_frame()              label mapping, column order

validate() returns a Status telling app.py which branch to take: answer,
ask a clarifying question, or refuse as out of scope.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


class Status(str, Enum):
    READY = "ready"                # all required present and valid
    INCOMPLETE = "incomplete"      # missing or ambiguous required features
    INVALID = "invalid"            # present but out of range / bad category
    OUT_OF_SCOPE = "out_of_scope"  # not an income question at all


class ExtractionResult(BaseModel):
    """Shape the LLM is contracted to return."""
    model_config = ConfigDict(extra="ignore")

    out_of_scope: bool = False
    out_of_scope_reason: str | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    ambiguous_fields: dict[str, str] = Field(default_factory=dict)


class ValidationOutcome(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Status
    features: dict[str, Any] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)
    ambiguous: dict[str, str] = Field(default_factory=dict)
    invalid: dict[str, str] = Field(default_factory=dict)
    defaults_applied: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is Status.READY


class ExtractionError(ValueError):
    """The LLM returned something that is not usable JSON."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_extraction_response(text: str) -> ExtractionResult:
    """Turn raw LLM output into a validated ExtractionResult.

    Tolerates markdown fences and surrounding prose, because models emit them
    even when told not to. Raises ExtractionError rather than returning a
    half-populated object, so a malformed response can never reach the model.
    """
    if not text or not text.strip():
        raise ExtractionError("empty response from LLM")

    cleaned = FENCE_RE.sub("", text).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fall back to the outermost brace-balanced span.
        start, depth = cleaned.find("{"), 0
        if start == -1:
            raise ExtractionError(f"no JSON object found in: {text[:120]!r}")
        for i, ch in enumerate(cleaned[start:], start):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                try:
                    payload = json.loads(cleaned[start:i + 1])
                except json.JSONDecodeError as exc:
                    raise ExtractionError(f"malformed JSON: {exc}") from exc
                break
        else:
            raise ExtractionError("unbalanced braces in LLM response")

    if not isinstance(payload, dict):
        raise ExtractionError(f"expected a JSON object, got {type(payload).__name__}")

    return ExtractionResult.model_validate(payload)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(result: ExtractionResult, cfg: dict[str, Any]) -> ValidationOutcome:
    """Decide whether the extracted features can reach the model."""
    icfg = cfg["interface"]
    fcfg = cfg["features"]
    required = list(icfg["required"])
    defaults = dict(icfg["optional_defaults"])
    ranges = fcfg["ranges"]
    categories = fcfg["categories"]
    education_labels = fcfg["ordinal_maps"]["education"]

    if result.out_of_scope:
        return ValidationOutcome(
            status=Status.OUT_OF_SCOPE,
            reason=result.out_of_scope_reason or "Outside the model's scope.",
        )

    features = {k: v for k, v in result.features.items() if v is not None}
    ambiguous = dict(result.ambiguous_fields)
    invalid: dict[str, str] = {}

    # A field the LLM flagged as vague is not usable even if it guessed a value.
    for field in ambiguous:
        features.pop(field, None)

    # --- type and range checks on numerics ---------------------------------
    for field, (lo, hi) in ranges.items():
        if field not in features:
            continue
        value = features[field]
        try:
            number = int(value) if float(value).is_integer() else float(value)
        except (TypeError, ValueError):
            invalid[field] = f"expected a number, got {value!r}"
            continue
        if not lo <= number <= hi:
            invalid[field] = f"{number} is outside the valid range {lo}-{hi}"
        else:
            features[field] = number

    # --- category membership -----------------------------------------------
    for field, allowed in categories.items():
        if field in features and features[field] not in allowed:
            invalid[field] = f"{features[field]!r} is not one of {allowed}"

    if "education" in features and features["education"] not in education_labels:
        invalid["education"] = (
            f"{features['education']!r} is not a recognized education level"
        )

    for field in invalid:
        features.pop(field, None)

    # --- required coverage --------------------------------------------------
    missing = [f for f in required if f not in features]

    if invalid:
        return ValidationOutcome(
            status=Status.INVALID, features=features, invalid=invalid,
            missing=missing, ambiguous=ambiguous,
        )

    if missing or any(f in required for f in ambiguous):
        return ValidationOutcome(
            status=Status.INCOMPLETE, features=features,
            missing=missing, ambiguous=ambiguous,
        )

    # --- defaults, applied only after the required set is satisfied ---------
    applied = {k: v for k, v in defaults.items() if k not in features}
    features |= applied

    return ValidationOutcome(
        status=Status.READY, features=features, defaults_applied=applied,
    )


# ---------------------------------------------------------------------------
# Model input
# ---------------------------------------------------------------------------

def to_model_frame(
    features: dict[str, Any], cfg: dict[str, Any], drop_sensitive: bool = False
) -> pd.DataFrame:
    """Build the single-row frame the pipeline expects.

    Maps the education label to education_num here rather than asking the LLM
    to know the ordinal scale, and fills unsupplied categoricals with None so
    the pipeline's imputer handles them exactly as it did during training.
    """
    from data import feature_columns

    row = dict(features)
    education = row.pop("education", None)
    if education is not None:
        row["education_num"] = cfg["features"]["ordinal_maps"]["education"][education]

    row.setdefault("native_country_us", cfg["interface"]["optional_defaults"]
                   .get("native_country_us", 1))

    cols = feature_columns(cfg, drop_sensitive=drop_sensitive)
    # np.nan, not None: SimpleImputer's default missing_values=np.nan does NOT
    # match None in an object array, so a None would slip past the imputer and
    # reach OneHotEncoder as a literal category, landing in the unknown bucket
    # and producing a plausible-looking but wrong prediction. pd.NA raises.
    for col in cols:
        row.setdefault(col, np.nan)

    return pd.DataFrame([{c: row[c] for c in cols}], columns=cols)


def describe_missing(outcome: ValidationOutcome) -> str:
    """Human-readable field names for the clarification prompt."""
    pretty = {
        "age": "age",
        "workclass": "type of employer",
        "education": "highest level of education",
        "marital_status": "marital status",
        "occupation": "occupation",
        "hours_per_week": "hours worked per week",
        "capital_gain": "investment gains",
        "capital_loss": "investment losses",
    }
    names = [pretty.get(f, f) for f in outcome.missing]
    names += [pretty.get(f, f) for f in outcome.ambiguous if f not in outcome.missing]
    return ", ".join(names)
