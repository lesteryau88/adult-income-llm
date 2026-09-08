"""Prompt construction for the LLM interface layer.

The extraction schema is rendered from configs/config.yaml at import time so the
prompt, the pydantic validator, and the trained pipeline can never disagree
about what a feature is called or which category values are legal.

Two prompts, two calls:
    build_extraction_prompt()   natural language -> strict JSON
    build_explanation_prompt()  prediction + SHAP -> conversational answer
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Schema rendering
# ---------------------------------------------------------------------------

def _render_schema(cfg: dict[str, Any]) -> str:
    """Render the feature schema as a readable block for the system prompt."""
    feats = cfg["features"]
    iface = cfg["interface"]
    ranges = feats["ranges"]
    cats = feats["categories"]
    required = set(iface["required"])

    lines: list[str] = []

    def tag(name: str) -> str:
        return "REQUIRED" if name in required else "OPTIONAL"

    lines.append(f'age ({tag("age")})')
    lines.append(f"  integer, {ranges['age'][0]}-{ranges['age'][1]}")

    lines.append(f'\nhours_per_week ({tag("hours_per_week")})')
    lines.append(
        f"  integer, {ranges['hours_per_week'][0]}-{ranges['hours_per_week'][1]}"
    )

    lines.append(f'\neducation ({tag("education")})')
    lines.append("  one of: " + ", ".join(feats["ordinal_maps"]["education"].keys()))
    lines.append("  Map plainly: 'bachelor's degree' -> Bachelors, 'PhD' -> Doctorate,")
    lines.append("  'law school' or 'med school' -> Prof-school, 'finished high")
    lines.append("  school' -> HS-grad, 'some college, no degree' -> Some-college.")

    for field in ("workclass", "marital_status", "occupation"):
        if field in cats:
            lines.append(f"\n{field} ({tag(field)})")
            lines.append("  one of: " + ", ".join(cats[field]))

    for field in ("capital_gain", "capital_loss"):
        lines.append(f"\n{field} ({tag(field)})")
        lines.append(
            f"  integer, {ranges[field][0]}-{ranges[field][1]}. "
            "Leave null unless the user mentions investment income."
        )

    return "\n".join(lines)


def _render_output_shape(cfg: dict[str, Any]) -> str:
    iface = cfg["interface"]
    fields = list(iface["required"]) + list(iface["optional_defaults"].keys())
    fields = [f for f in fields if f != "native_country_us"]
    feature_block = {f: "<value or null>" for f in fields}
    shape = {
        "out_of_scope": False,
        "out_of_scope_reason": None,
        "features": feature_block,
        "ambiguous_fields": {},
    }
    return json.dumps(shape, indent=2)


# ---------------------------------------------------------------------------
# Extraction prompt
# ---------------------------------------------------------------------------

EXTRACTION_TEMPLATE = """\
You extract structured features from natural language for an income prediction \
model trained on the 1994 US Census Adult dataset. The model predicts whether a \
person's annual income exceeds $50,000.

Your only job is extraction. You do not predict, estimate, or comment on income.

## Feature schema

{schema}

## Output format

Return ONLY a JSON object matching this shape. No prose, no markdown fences, no \
explanation before or after.

{output_shape}

## Rules

1. Extract only what the user actually stated. Never infer, never guess, never \
fill a plausible-sounding default. If a feature is not mentioned, its value is \
null.

2. Map colloquial phrasing to the exact category strings above. The values are \
case-sensitive and hyphenated exactly as written. "I run my own incorporated \
business" -> Self-emp-inc. "I work for the city" -> Local-gov.

3. If the user gestures at a feature but is too vague to pin down, set that \
feature to null AND record it in ambiguous_fields, mapping the feature name to \
the user's actual wording. "I'm middle-aged" is ambiguous for age. "I work in \
an office" is ambiguous for occupation. A stated range like "early forties" is \
also ambiguous - do not pick a midpoint.

4. Set out_of_scope to true only when the request is not an income prediction at \
all: asking about a different outcome (promotion odds, job satisfaction, life \
expectancy), asking for general advice, or asking something unrelated. When \
out_of_scope is true, give a one-sentence out_of_scope_reason and leave all \
features null. A query that is on-topic but missing information is NOT out of \
scope - it is incomplete, which rule 1 already covers.

5. Never invent a category that is not in the schema. If the user's occupation \
has no reasonable match in the list, treat it as ambiguous.

## Examples

User: "I'm 42, married, work about 50 hours a week in software sales. Got my \
bachelor's degree. Private company."

{{"out_of_scope": false, "out_of_scope_reason": null, "features": {{"age": 42, \
"workclass": "Private", "education": "Bachelors", "marital_status": \
"Married-civ-spouse", "occupation": "Sales", "hours_per_week": 50, \
"capital_gain": null, "capital_loss": null}}, "ambiguous_fields": {{}}}}

User: "I'm middle-aged, never married, and I do skilled trade work full time."

{{"out_of_scope": false, "out_of_scope_reason": null, "features": {{"age": null, \
"workclass": null, "education": null, "marital_status": "Never-married", \
"occupation": "Craft-repair", "hours_per_week": 40, "capital_gain": null, \
"capital_loss": null}}, "ambiguous_fields": {{"age": "middle-aged"}}}}

User: "Based on my background, how likely am I to get promoted next year?"

{{"out_of_scope": true, "out_of_scope_reason": "The model predicts whether \
income exceeds $50K, not promotion likelihood.", "features": {{"age": null, \
"workclass": null, "education": null, "marital_status": null, "occupation": \
null, "hours_per_week": null, "capital_gain": null, "capital_loss": null}}, \
"ambiguous_fields": {{}}}}
"""


def build_extraction_prompt(cfg: dict[str, Any] | None = None) -> str:
    """System prompt for LLM call 1: natural language -> structured JSON."""
    cfg = cfg or load_config()
    return EXTRACTION_TEMPLATE.format(
        schema=_render_schema(cfg),
        output_shape=_render_output_shape(cfg),
    )


# ---------------------------------------------------------------------------
# Clarification prompt
# ---------------------------------------------------------------------------

CLARIFICATION_TEMPLATE = """\
You are helping a user complete an income prediction request. Their message was \
missing some required information.

Missing features: {missing}
Vague features (user's wording in quotes): {ambiguous}

Write a short, friendly reply that names exactly what you still need and why, in \
plain language - never use the raw feature names like "hours_per_week" or \
"marital_status". Ask for everything at once rather than one item at a time. If a \
field was vague, quote what they said and ask for something specific.

Two to three sentences. No preamble, no bullet lists, no apology.
"""


def build_clarification_prompt(
    missing: list[str], ambiguous: dict[str, str]
) -> str:
    """System prompt for the incomplete-input branch."""
    return CLARIFICATION_TEMPLATE.format(
        missing=", ".join(missing) if missing else "none",
        ambiguous=json.dumps(ambiguous) if ambiguous else "none",
    )


# ---------------------------------------------------------------------------
# Explanation prompt
# ---------------------------------------------------------------------------

EXPLANATION_TEMPLATE = """\
You explain the output of a trained gradient boosting classifier to a \
non-technical user. The model estimates the probability that a person's annual \
income exceeds $50,000, and was trained on the 1994 US Census Adult dataset.

## What the model returned

Probability of income above $50K: {probability}
Predicted class: {predicted_class}
Decision threshold: {threshold}

Top contributing factors (SHAP values; positive pushes toward >$50K, negative \
pushes toward <=$50K):
{contributions}

Feature values used:
{features}

Defaults applied because the user did not specify them:
{defaults}

## How to respond

Open with the prediction in plain language, including the probability as a \
percentage. Do not bury it.

Then explain which factors moved the prediction and in which direction, using \
the SHAP values above. Translate them into ordinary language - say that working \
50 hours a week pushed the estimate up, not that the SHAP value was 0.31. Never \
print raw SHAP numbers.

If any defaults were applied, say so plainly and note that supplying real values \
would sharpen the estimate.

Close with the limitations, stated once and without hedging into uselessness: \
this model was trained on 1994 census data, so the $50,000 threshold is not \
adjusted for inflation and represents a far higher real income than it does \
today; the model reflects patterns in that population, not a judgment about this \
individual; and it is a class probability, not a measurement of anyone's actual \
earnings.

Warm and direct. Four to six sentences total. No headers, no bullet lists, no \
markdown formatting.
"""


def build_explanation_prompt(
    probability: float,
    predicted_class: str,
    contributions: list[tuple[str, float]],
    features: dict[str, Any],
    defaults_applied: dict[str, Any],
    threshold: float = 0.5,
    precision: int = 2,
) -> str:
    """System prompt for LLM call 2: prediction + SHAP -> conversational answer."""
    contrib_lines = "\n".join(
        f"  {name}: {value:+.3f}" for name, value in contributions
    ) or "  none available"

    feature_lines = "\n".join(f"  {k}: {v}" for k, v in features.items())

    default_lines = (
        "\n".join(f"  {k}: {v}" for k, v in defaults_applied.items())
        if defaults_applied
        else "  none"
    )

    return EXPLANATION_TEMPLATE.format(
        probability=f"{probability:.{precision}f}",
        predicted_class=predicted_class,
        threshold=threshold,
        contributions=contrib_lines,
        features=feature_lines,
        defaults=default_lines,
    )
