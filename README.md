# Income Predictor

A natural-language interface over a trained gradient boosting classifier.
You describe your situation in plain English; the system extracts the model's
features, runs inference, and explains the result in context.

```
> I'm 42, married, work about 50 hours a week in software sales.
  Got my bachelor's degree. Private company.

  The model estimates a 90% probability that income exceeds $50,000.
  Marital status and education level pushed the estimate up the most,
  followed by the 50-hour week. Bear in mind this is 1994 census data, so
  the $50,000 line represents a considerably higher real income than it
  does today.
```

**Who it's for:** anyone who wants to interrogate a classifier without knowing
what a feature vector is. The point is that the LLM handles the translation, so
the user never fills in a form.

**[Demo video](https://drive.google.com/file/d/1zRAaP-tk8GFiXoyCkQ_OOTIRE00fgpVR/view?usp=sharing)** — walkthrough of a complete query, a clarifying question, and an out-of-scope refusal.

---

## Table of contents

- [Demo](#demo)
- [Setup](#setup)
- [Usage](#usage)
- [Architecture](#architecture)
- [Results](#results)
- [The deployed model is not the best-scoring model](#the-deployed-model-is-not-the-best-scoring-model)
- [Testing](#testing)
- [Repository structure](#repository-structure)
- [Reflection](#reflection)

---

## Setup

### 1. Install

```bash
git clone https://github.com/lesteryau88/adult-income-llm.git
cd adult-income-llm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data

Download the [UCI Adult archive](https://archive.ics.uci.edu/dataset/2/adult)
and unzip `adult.data`, `adult.test`, and `adult.names` into `data/raw/`. The
zip is served directly from
`https://archive.ics.uci.edu/static/public/2/adult.zip`; it also contains
`Index` and `old.adult.names`, which nothing here reads.

The loader handles the raw archive directly — no manual cleaning needed. It has
four traps that cleaned mirrors have already fixed, all documented in
`src/data.py` and handled at load time:

| Trap                                           | Effect if unhandled                                           |
| ---------------------------------------------- | ------------------------------------------------------------- |
| No header row                                  | Columns load as `0..14`                                       |
| `adult.test` line 1 is `\|1x3 Cross validator` | First test row is garbage                                     |
| Test labels have a trailing period (`<=50K.`)  | Target gets **four** classes; test metrics become meaningless |
| Values carry a leading space                   | `"Private"` never matches `" Private"`                        |
| Missing values are literal `?`                 | Imputer never fires; `?` becomes a category                   |

`load_raw()` asserts the target has exactly two classes, so the trailing-period
trap fails loudly at load rather than silently at evaluation.

### 3. Configure API keys

```bash
cp .env.example .env
# edit .env — set LLM_API_KEY and LLM_MODEL
```

Keys are read from the environment only. Nothing reads a key from
`config.yaml` or from a command-line argument, and `.env` is gitignored.
Works with Nebius, OpenAI, or Anthropic — set `interface.llm.provider` in
`configs/config.yaml`.

`LLM_MODEL` must be a model that the provider in `config.yaml` actually
serves. A mismatch — an OpenAI model name against a Nebius base URL, say — is
the easiest thing to get wrong here, and the error is unhelpful: the 404 is
retried twice by `llm.py` before surfacing as `LLM request failed after 3
attempts`, which never names the model. Verified working combinations:

| `interface.llm.provider` | `LLM_BASE_URL`                    | `LLM_MODEL`                         |
| ------------------------ | --------------------------------- | ----------------------------------- |
| `nebius`                 | `https://api.studio.nebius.ai/v1` | `meta-llama/Llama-3.3-70B-Instruct` |
| `openai`                 | `https://api.openai.com/v1`       | `gpt-4o-mini`                       |
| `anthropic`              | `https://api.anthropic.com/v1`    | `claude-sonnet-4-6`                 |

Hosted catalogues move. Nebius has already retired
`meta-llama/Meta-Llama-3.1-70B-Instruct`; `GET {base_url}/models` with your key
lists what is currently available.

---

## Usage

```bash
# Train all five configurations, register the top-ranked one
python src/train.py --register

# Rank the runs and promote the serving model
python src/compare_runs.py --promote --run 05

# Launch the interface
streamlit run src/app.py
```

`--register` registers the single best run by validation AUC — that is run 03.
Because the served model is deliberately _not_ that run (see
[below](#the-deployed-model-is-not-the-best-scoring-model)),
`--promote --run 05` registers run 05 as a new version itself before aliasing
it `@Production`. Promotion without `--run` aliases the top-ranked run and
registers nothing new.

Other entry points:

```bash
python src/train.py --runs 04 05        # subset by name prefix
python src/compare_runs.py --metric val_f1
python src/compare_runs.py --csv results.csv
pytest tests/ -v
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Docker

```bash
docker build -t income-predictor .
docker run -p 8501:8501 --env-file .env \
  -v "$(pwd)/mlflow.db:/app/mlflow.db" \
  -v "$(pwd)/mlartifacts:/app/mlartifacts" \
  income-predictor
```

---

## Architecture

Two LLM calls with a deterministic validation layer between them, rather than
one call doing everything.

```
user query
    │
    ▼
LLM call 1 — extraction              temperature 0.0, JSON mode
    │  system prompt renders the feature schema from config.yaml
    │  returns { features, ambiguous_fields, out_of_scope }
    ▼
validation layer  (schema.py)        pure functions, no network
    │  required coverage · range checks · category membership
    │  ├─ OUT_OF_SCOPE ──► refuse, explain what the model does answer
    │  ├─ INVALID ───────► name the bad values, ask to re-check
    │  └─ INCOMPLETE ────► clarifying question naming the missing fields
    ▼ READY
sklearn Pipeline  (impute → scale → one-hot → XGBoost)
    │  loaded from models:/adult-income-classifier@Production
    ▼
SHAP TreeExplainer                   one-hot columns rolled up to source features
    │
    ▼
LLM call 2 — explanation             temperature 0.4
```

### Why two calls

Extraction and explanation are different jobs with different failure modes.
Extraction must be deterministic and machine-checkable; explanation should read
like prose. Splitting them means extraction runs at temperature 0.0 in JSON
mode while explanation runs at 0.4, and — more importantly — the validation
logic becomes a pure function of `(extracted JSON, config)`. That is what makes
every edge case testable without an API key.

### Single source of truth

`configs/config.yaml` defines the feature schema once. The extraction prompt
renders its category lists from it, the pydantic validator range-checks against
it, and the training pipeline builds its column transformer from it. A test
(`test_extraction_prompt_lists_every_legal_category`) asserts that every legal
category in the config appears in the rendered prompt, so adding an occupation
and forgetting to regenerate fails CI rather than causing the LLM to emit a
value the encoder has never seen.

### Preprocessing lives inside the pipeline

Imputers, scaler, and encoder are all steps in the `Pipeline` that gets pickled
with the estimator. The serving path calls a single `predict_proba()` on raw,
unscaled, NaN-bearing input. Saving the scaler as a separate artifact is the
usual route to train/serve skew, and
`test_pipeline_carries_its_own_preprocessing` guards against regressing to it.

### Interface follows the model

`Predictor.drop_sensitive` reads the expected feature list off the fitted
pipeline (`prep.feature_names_in_`) rather than from config. Promoting a
different run automatically changes which features the interface collects, so
the two cannot desynchronise.

---

## Results

Five configurations, all logged to MLflow. Metrics on the UCI-designated test
set (16,281 rows), selection by validation AUC.

| #   | Run                                  | Accuracy | Precision | Recall | F1     | **ROC AUC** |
| --- | ------------------------------------ | -------- | --------- | ------ | ------ | ----------- |
| 1   | `03_xgboost_default`                 | 0.8709   | 0.7668    | 0.6516 | 0.7045 | **0.9259**  |
| 2   | `04_xgboost_tuned`                   | 0.8364   | 0.6107    | 0.8487 | 0.7103 | 0.9255      |
| 3   | `05_xgboost_no_sensitive` ← _served_ | 0.8358   | 0.6095    | 0.8484 | 0.7093 | 0.9245      |
| 4   | `02_random_forest`                   | 0.8084   | 0.5609    | 0.8692 | 0.6818 | 0.9151      |
| 5   | `01_baseline_logreg`                 | 0.8066   | 0.5608    | 0.8372 | 0.6717 | 0.9023      |

Majority-class baseline accuracy: **0.7638**.

Every hyperparameter is seeded, but XGBoost is not bit-for-bit reproducible
across different thread counts, so a fresh `train.py` typically lands within
±0.002 of these figures rather than reproducing them exactly. The ranking is
stable.

### Why AUC and not accuracy

Predicting `<=50K` for every row scores 76.4% accuracy on this dataset while
never once identifying a high earner. Accuracy is close to meaningless at a
23.6% positive rate, so model selection uses ROC AUC, with precision and recall
reported to expose the operating point.

### Tuning moved the operating point, not the ranking

Runs 03 and 04 are separated by 0.0001 validation AUC (0.930659 against
0.930561) but are very different models:

- **Run 03** — 77% precision, 65% recall
- **Run 04** — 61% precision, 85% recall

That is `scale_pos_weight: 3.0` doing exactly what it was set to do. AUC is
threshold-independent so it barely moved, but the trade-off shifted hard. Which
model is "best" depends on whether a false positive (telling someone they'll
clear $50K when they won't) is worse than a false negative. For a tool people
use to reason about their own situation, the higher-recall model is the more
honest default.

---

## The deployed model is not the best-scoring model

The top-ranked run by AUC is `03_xgboost_default`. **The deployed model is
`05_xgboost_no_sensitive`.** This is deliberate.

Runs 01–04 include `race` and `sex` as features. The interface never asks users
for them — reasonably, since a tool that demands your race before estimating
your income is not one anyone should want to use. But the columns still have to
be filled, so the pipeline's imputer filled them with the training-set modes:
**White and Male.**

Holding every other feature constant and varying only those two. The profile is
the example from the top of this README, against `03_xgboost_default`:

```python
age=42  education_num=13  hours_per_week=50  workclass="Private"
marital_status="Married-civ-spouse"  occupation="Sales"
capital_gain=0  capital_loss=0  native_country_us=1
```

| race               | sex      | P(>50K)                               |
| ------------------ | -------- | ------------------------------------- |
| White              | Female   | 0.7349                                |
| **White**          | **Male** | **0.7181** ← what the imputer assumes |
| Asian-Pac-Islander | Female   | 0.7094                                |
| Asian-Pac-Islander | Male     | 0.6828                                |
| Black              | Female   | 0.6775                                |
| Black              | Male     | 0.6495                                |
| Amer-Indian-Eskimo | Female   | 0.6262                                |
| Other              | Female   | 0.6262                                |
| Amer-Indian-Eskimo | Male     | 0.5964                                |
| Other              | Male     | 0.5964                                |

**A 13.9-point spread**, driven entirely by demographic attributes the user
never supplied and which the system silently assumed. `Amer-Indian-Eskimo` and
`Other` share a row because `min_frequency: 0.01` collapses both into
`race_infrequent_sklearn` — the encoder cannot tell them apart, which is its own
kind of problem.

That is one profile, held fixed. Sweeping the same ten combinations across all
16,281 test rows gives a mean per-person spread of **0.1093** (median 0.0499,
90th percentile 0.2911, max 0.6838), so the example above is representative
rather than cherry-picked. Averaged over the test set, being recorded as
`Amer-Indian-Eskimo` or `Other` rather than White/Male costs 4.3 points of
predicted probability, and Black/Female costs 2.4.

Neither measurement is a fairness audit — both hold the label fixed and vary
only the input, which is a sensitivity analysis. See the last section for what
a real audit would need.

Run 05 removes both features. **The cost is 0.0005 validation AUC** — five
ten-thousandths, 0.930659 against 0.930112 — and the failure mode disappears
completely. That trade is not close. `compare_runs.py --promote --run 05` makes
the override explicit rather than hiding it.

The broader point: the model learned real correlations from 1994 census data,
where they reflect the labour market of that period. Reproducing them in a
tool that gives people estimates about themselves is a different act from
observing them in a dataset.

---

## Testing

```bash
pytest tests/ -v
```

**66 tests, ~1.1 seconds.** Every LLM response in the suite is a canned string.

| File                 | Tests | Covers                                                           |
| -------------------- | ----- | ---------------------------------------------------------------- |
| `test_preprocess.py` | 13    | Missing values, encoding, scaling, immutability, split integrity |
| `test_model.py`      | 9     | Prediction shape/type, AUC floor, baseline, pipeline integrity   |
| `test_interface.py`  | 34    | Parsing, validation, all edge cases, prompt/config agreement     |
| `test_engine.py`     | 10    | All four orchestration branches, LLM failure fallbacks           |

### The LLM is mocked

Tests that hit a live API cost money, need a secret in CI, and flake on rate
limits — and the suite has to run anywhere, including CI. The suite was verified
to pass with proxies pointed at a dead port and no `LLM_API_KEY` in the
environment.

### The suite was mutation-tested

A green bar proves nothing unless the tests can fail. Six deliberate
regressions were introduced and each was caught by the expected test:

| Mutation                                 | Caught by                                               |
| ---------------------------------------- | ------------------------------------------------------- |
| Disable the trailing-period strip        | 23 errors at load                                       |
| Let ambiguous values through             | `test_ambiguous_value_is_discarded_even_if_llm_guessed` |
| Make `prepare_features` mutate its input | `test_prepare_features_does_not_mutate_input`           |
| Remove `StandardScaler`                  | `test_numeric_features_are_standardized`                |
| Let out-of-scope queries reach the model | `test_out_of_scope_query_is_refused_without_predicting` |
| Raise extraction temperature to 0.7      | `test_extraction_called_with_json_mode`                 |

---

## Repository structure

```
adult-income-llm/
├── README.md
├── requirements.txt            # pinned
├── Dockerfile
├── .env.example                # template; .env is gitignored
├── .gitignore
├── configs/
│   └── config.yaml             # feature schema + all hyperparameters
├── src/
│   ├── data.py                 # loading, format traps, splits
│   ├── evaluate.py             # metrics and plots
│   ├── train.py                # pipeline, estimators, MLflow
│   ├── compare_runs.py         # mlflow.search_runs() ranking + promotion
│   ├── prompts.py              # prompts rendered from config
│   ├── schema.py               # validation layer (pure, no network)
│   ├── llm.py                  # provider-agnostic client
│   ├── engine.py               # orchestration + SHAP
│   └── app.py                  # Streamlit UI
├── tests/
│   ├── conftest.py
│   ├── test_preprocess.py
│   ├── test_model.py
│   ├── test_interface.py
│   └── test_engine.py
└── data/
    └── raw/.gitkeep            # DVC-tracked, not committed
```

No hyperparameter is hardcoded in `train.py`; every one is read from
`configs/config.yaml`.

---

## Reflection

### What I'd tell someone starting this

**Write the tests before the LLM layer.** I built the validation logic first
because `test_interface.py` needed something to test, and that ordering forced
the design: every edge case the interface has to handle turned out to be a pure function of
`(extracted JSON, config)`. The LLM collapsed to `client.complete(prompt) -> str`,
which is trivially mockable. Had I written `app.py` first, the validation would
have ended up tangled inside the API call and I'd have needed a live key to
test any of it.

### Two bugs that a passing test suite would not have caught

**Silent demographic imputation.** Described above. Nothing errored. The model
returned a confident, plausible number for every query — it had just quietly
assumed the user was White and Male. I only found it because I checked what the
served model expected against what the interface actually collects, and the two
didn't match. Worth internalising: a pipeline that never raises is not a
pipeline that is correct.

**`None` does not impute.** Chasing a discrepancy in the table above — the
"unspecified" case returned 0.5964 rather than the 0.7181 of the White/Male
profile it supposedly imputed to — turned up that `SimpleImputer`'s default
`missing_values=np.nan` does not match `None` in an object array. Unsupplied
columns were passing straight through the imputer and reaching `OneHotEncoder`
as a literal `None` category, landing in the unknown bucket. No error, just a
wrong number. `pd.NA` is worse: it raises `TypeError: boolean value of NA is
ambiguous`. `np.nan` is the only value that works, and there is now a
regression test pinning it.

The 0.5964 is not an arbitrary wrong number, which is what made it hard to
spot. `handle_unknown: infrequent_if_exist` routes an unknown category into the
_same_ `race_infrequent_sklearn` column that `min_frequency: 0.01` created for
`Amer-Indian-Eskimo` and `Other`. So the bug did not produce garbage — it
silently predicted every user as a member of the two rarest racial categories,
and returned a perfectly plausible probability while doing it.

### What was harder than expected

**Library churn.** MLflow 3.x refuses the `./mlruns` file store outright and
defaults to skops serialization, which rejects `numpy.dtype` inside a
`ColumnTransformer`. Alias syntax changed from `models:/name/Stage` to
`models:/name@Alias`. Three separate breakages in one library, none of which
appear in most tutorials.

A fourth is cosmetic but alarming on first sight: registering from a
`runs:/<id>/model` URI now prints `WARNING ... has no artifacts at artifact
path 'model', registering model based on models:/m-<id> instead`. MLflow 3
tracks logged models as first-class entities rather than run artifacts, so the
run-relative URI is resolved rather than found. Registration succeeds; the
warning can be ignored.

**Rolling up SHAP values.** `TreeExplainer` returns one value per _encoded_
column, so a raw reading gives `occupation_Sales` and `occupation_Tech-support`
as separate rows — meaningless both to a user and to the explanation prompt.
Aggregating back to source features before ranking took more care than the
model training did.

### What I'd do with more time

- **Calibration.** `scale_pos_weight: 3.0` improves recall but distorts the
  probabilities, and the interface presents them as if they were calibrated.
  Isotonic regression on the validation set, plus a reliability diagram.
- **Conversational memory.** Each query is currently independent, so a user
  answering a clarifying question has to restate everything. Threading prior
  extractions through would fix the most obvious UX gap.
- **Formal fairness metrics.** The race/sex comparison here is a sensitivity
  analysis, not a fairness audit. Demographic parity and equalized odds across
  subgroups would put numbers on what the table above only illustrates.
- **A newer dataset.** The 1994 vintage is the deepest limitation. Every
  prediction needs an inflation caveat, and the correlations reflect a labour
  market three decades gone. The current ACS PUMS data would make this a tool
  rather than an exercise.

**[Demo video](https://drive.google.com/file/d/1zRAaP-tk8GFiXoyCkQ_OOTIRE00fgpVR/view?usp=sharing)** — walkthrough of a complete query, a clarifying question, and an out-of-scope refusal.
