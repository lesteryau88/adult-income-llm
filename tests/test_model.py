"""Model validation tests.

The pipeline is trained on a subsample by the session fixture, so these run in
seconds and do not depend on a prior `train.py` run or a populated registry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from data import feature_columns
from evaluate import baseline_metrics, compute_metrics

# The suite trains on a subsample, so it will not reach the full-data
# threshold in config.yaml. Held slightly below it deliberately.
SUBSAMPLE_AUC_FLOOR = 0.88


# --- shape and type --------------------------------------------------------

def test_predictions_have_correct_shape_and_type(fitted_pipeline, test_matrix):
    X, y = test_matrix
    preds = fitted_pipeline.predict(X)

    assert preds.shape == (len(X),)
    assert set(np.unique(preds)).issubset({0, 1})
    assert np.issubdtype(preds.dtype, np.integer)


def test_probabilities_are_valid(fitted_pipeline, test_matrix):
    X, _ = test_matrix
    proba = fitted_pipeline.predict_proba(X)

    assert proba.shape == (len(X), 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_single_row_prediction_works(fitted_pipeline, test_matrix):
    """The serving path predicts one row at a time, not a batch."""
    X, _ = test_matrix
    proba = fitted_pipeline.predict_proba(X.head(1))

    assert proba.shape == (1, 2)
    assert 0.0 <= float(proba[0, 1]) <= 1.0


# --- performance -----------------------------------------------------------

def test_model_beats_auc_threshold(fitted_pipeline, test_matrix):
    X, y = test_matrix
    score = fitted_pipeline.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, score)

    assert auc >= SUBSAMPLE_AUC_FLOOR, (
        f"test AUC {auc:.4f} below floor {SUBSAMPLE_AUC_FLOOR}"
    )


def test_model_beats_majority_baseline(fitted_pipeline, test_matrix):
    """76% accuracy is free on this dataset - the model must clear it."""
    X, y = test_matrix
    preds = fitted_pipeline.predict(X)
    score = fitted_pipeline.predict_proba(X)[:, 1]

    metrics = compute_metrics(y, preds, score)
    baseline = baseline_metrics(y)

    assert metrics["accuracy"] > baseline["baseline_accuracy"]
    assert metrics["recall"] > 0.3, "model barely predicts the positive class"


def test_predictions_are_deterministic(fitted_pipeline, test_matrix):
    X, _ = test_matrix
    first = fitted_pipeline.predict_proba(X.head(200))[:, 1]
    second = fitted_pipeline.predict_proba(X.head(200))[:, 1]

    assert np.allclose(first, second)


# --- pipeline integrity ----------------------------------------------------

def test_pipeline_carries_its_own_preprocessing(fitted_pipeline, frames, cfg):
    """Raw, unscaled, NaN-bearing input must go straight in.

    This is the train/serve skew guard: if preprocessing lived outside the
    pipeline, this call would fail.
    """
    cols = feature_columns(cfg, drop_sensitive=False)
    raw_row = frames["X_test"][cols].head(1)

    assert raw_row.select_dtypes("object").shape[1] > 0, "expected raw strings"
    proba = fitted_pipeline.predict_proba(raw_row)
    assert proba.shape == (1, 2)


def test_column_order_does_not_change_prediction(fitted_pipeline, test_matrix):
    """ColumnTransformer selects by name, so shuffled columns are harmless."""
    X, _ = test_matrix
    row = X.head(1)
    shuffled = row[list(reversed(row.columns))]

    assert np.allclose(
        fitted_pipeline.predict_proba(row),
        fitted_pipeline.predict_proba(shuffled),
    )


def test_missing_column_raises(fitted_pipeline, test_matrix):
    """A dropped feature must fail loudly, not predict on garbage."""
    X, _ = test_matrix
    broken = X.head(1).drop(columns=["age"])

    with pytest.raises((KeyError, ValueError)):
        fitted_pipeline.predict_proba(broken)
