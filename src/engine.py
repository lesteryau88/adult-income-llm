"""Orchestration layer.

Predictor  - loads the served pipeline and computes SHAP contributions.
Engine     - runs extraction -> validation -> prediction -> explanation.

Engine takes an LLMClient by injection, so the whole flow is testable with a
MagicMock and never needs an API key in CI.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from data import load_config
from prompts import (
    build_clarification_prompt, build_explanation_prompt, build_extraction_prompt,
)
from schema import (
    ExtractionError, Status, ValidationOutcome, describe_missing,
    parse_extraction_response, to_model_frame, validate,
)

PRETTY = {
    "age": "age",
    "education_num": "education level",
    "hours_per_week": "hours worked per week",
    "capital_gain": "investment gains",
    "capital_loss": "investment losses",
    "workclass": "type of employer",
    "marital_status": "marital status",
    "occupation": "occupation",
    "native_country_us": "country",
    "race": "race",
    "sex": "sex",
}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

class Predictor:
    """Wraps the served MLflow pipeline and its SHAP explainer."""

    def __init__(self, cfg: dict[str, Any], model_uri: str | None = None):
        self.cfg = cfg
        self.model_uri = model_uri or cfg["interface"]["model_uri"]
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        self.pipeline = mlflow.sklearn.load_model(self.model_uri)

    @cached_property
    def expected_columns(self) -> list[str]:
        """Read the columns off the fitted pipeline itself.

        The served model decides its own feature set, so promoting a different
        run cannot desynchronise the interface from the model.
        """
        return list(self.pipeline.named_steps["prep"].feature_names_in_)

    @cached_property
    def drop_sensitive(self) -> bool:
        sensitive = set(self.cfg["features"]["sensitive"])
        return not (sensitive & set(self.expected_columns))

    @cached_property
    def _explainer(self):
        import shap
        return shap.TreeExplainer(self.pipeline.named_steps["model"])

    def _encoded_names(self) -> list[str]:
        return list(self.pipeline.named_steps["prep"].get_feature_names_out())

    def predict(self, frame: pd.DataFrame) -> float:
        frame = frame[self.expected_columns]
        return float(self.pipeline.predict_proba(frame)[0, 1])

    def contributions(
        self, frame: pd.DataFrame, top_n: int = 4
    ) -> list[tuple[str, float]]:
        """SHAP values, rolled up from one-hot columns to source features.

        Without the rollup you get 'occupation_Sales' and 'occupation_Tech-support'
        as separate rows, which is meaningless to a user and to the explanation
        prompt.
        """
        frame = frame[self.expected_columns]
        prep = self.pipeline.named_steps["prep"]
        encoded = prep.transform(frame)

        try:
            values = self._explainer.shap_values(encoded)
        except Exception:  # noqa: BLE001 - explainer is best-effort
            return []

        values = np.asarray(values)
        if values.ndim == 3:            # (n, features, classes)
            values = values[..., -1]
        row = values[0]

        rolled: dict[str, float] = defaultdict(float)
        source = set(self.expected_columns)
        for name, value in zip(self._encoded_names(), row):
            base = name if name in source else name.rsplit("_", 1)[0]
            while base and base not in source and "_" in base:
                base = base.rsplit("_", 1)[0]
            rolled[base if base in source else name] += float(value)

        ranked = sorted(rolled.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return [(PRETTY.get(k, k), v) for k, v in ranked[:top_n]]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

@dataclass
class Reply:
    status: Status
    text: str
    probability: float | None = None
    contributions: list[tuple[str, float]] = field(default_factory=list)
    outcome: ValidationOutcome | None = None
    features: dict[str, Any] = field(default_factory=dict)


class Engine:
    """Extraction -> validation -> prediction -> explanation."""

    def __init__(self, client, predictor: Predictor, cfg: dict[str, Any] | None = None):
        self.client = client
        self.predictor = predictor
        self.cfg = cfg or predictor.cfg
        self._extraction_system = build_extraction_prompt(self.cfg)

    # -- steps --------------------------------------------------------------

    def extract(self, query: str):
        llm = self.cfg["interface"]["llm"]["extraction"]
        raw = self.client.complete(
            self._extraction_system, query,
            json_mode=True,
            temperature=llm["temperature"],
            max_tokens=llm["max_tokens"],
        )
        return parse_extraction_response(raw)

    def _clarify(self, outcome: ValidationOutcome) -> str:
        system = build_clarification_prompt(outcome.missing, outcome.ambiguous)
        try:
            return self.client.complete(
                system, "Write the clarifying question.",
                temperature=0.3, max_tokens=200,
            ).strip()
        except Exception:  # noqa: BLE001 - deterministic fallback
            return (
                f"I need a bit more to run the model. Could you tell me your "
                f"{describe_missing(outcome)}?"
            )

    def _explain(
        self, probability: float, contributions, outcome: ValidationOutcome
    ) -> str:
        icfg = self.cfg["interface"]
        threshold = 0.5
        system = build_explanation_prompt(
            probability=probability,
            predicted_class=">50K" if probability >= threshold else "<=50K",
            contributions=contributions,
            features={PRETTY.get(k, k): v for k, v in outcome.features.items()},
            defaults_applied=outcome.defaults_applied,
            threshold=threshold,
            precision=icfg["explanation"]["probability_precision"],
        )
        llm = icfg["llm"]["explanation"]
        try:
            return self.client.complete(
                system, "Explain this prediction to the user.",
                temperature=llm["temperature"], max_tokens=llm["max_tokens"],
            ).strip()
        except Exception:  # noqa: BLE001
            return (
                f"The model estimates a {probability:.0%} probability of income "
                f"above $50,000. Note this is 1994 census data, so the threshold "
                f"is not inflation-adjusted."
            )

    # -- entry point --------------------------------------------------------

    def handle(self, query: str) -> Reply:
        try:
            extraction = self.extract(query)
        except ExtractionError as exc:
            return Reply(
                status=Status.INVALID,
                text=f"I had trouble parsing that request ({exc}). Could you "
                     "rephrase it, including your age, employer type, education, "
                     "marital status, occupation, and weekly hours?",
            )

        outcome = validate(extraction, self.cfg)

        if outcome.status is Status.OUT_OF_SCOPE:
            return Reply(
                status=outcome.status,
                text=(
                    f"{outcome.reason} I can estimate the probability that "
                    "someone's income exceeds $50,000 based on age, employer "
                    "type, education, marital status, occupation, and weekly "
                    "hours."
                ),
                outcome=outcome,
            )

        if outcome.status is Status.INVALID:
            problems = "; ".join(f"{PRETTY.get(k, k)}: {v}"
                                 for k, v in outcome.invalid.items())
            return Reply(
                status=outcome.status,
                text=f"Some values didn't look right - {problems}. "
                     "Could you double-check those?",
                outcome=outcome,
            )

        if outcome.status is Status.INCOMPLETE:
            return Reply(
                status=outcome.status,
                text=self._clarify(outcome),
                outcome=outcome,
            )

        frame = to_model_frame(
            outcome.features, self.cfg, drop_sensitive=self.predictor.drop_sensitive
        )
        probability = self.predictor.predict(frame)
        contributions = self.predictor.contributions(
            frame, top_n=self.cfg["interface"]["explanation"]["top_n_features"]
        )

        return Reply(
            status=Status.READY,
            text=self._explain(probability, contributions, outcome),
            probability=probability,
            contributions=contributions,
            outcome=outcome,
            features=outcome.features,
        )


def build_engine(cfg: dict[str, Any] | None = None) -> Engine:
    from llm import client_from_config
    cfg = cfg or load_config()
    return Engine(client_from_config(cfg), Predictor(cfg), cfg)
