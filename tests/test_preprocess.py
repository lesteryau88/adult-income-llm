"""Preprocessing tests.

Covers the four areas the rubric names - missing values, categorical encoding,
numeric scaling, and immutability - plus the format traps specific to the raw
UCI archive, which are the failures that would otherwise pass silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import (
    feature_columns, load_raw, make_target, prepare_features, split_train_val,
)


# --- missing values --------------------------------------------------------

def test_missing_values_are_imputed(cfg, frames, preprocessor):
    """No NaN survives the transform, and '?' never becomes a category."""
    cols = feature_columns(cfg, drop_sensitive=False)
    X = frames["X_train"][cols]
    assert X.isna().any().any(), "fixture should contain NaN to be meaningful"

    out = preprocessor.fit_transform(X)
    assert not np.isnan(out).any(), "NaN survived preprocessing"

    encoded = preprocessor.get_feature_names_out()
    assert not any("?" in name for name in encoded), "'?' leaked in as a category"


def test_question_marks_parse_as_na(cfg, raw):
    """The raw archive encodes missing as '?', not as empty cells."""
    train, _ = raw
    for col in cfg["data"]["expected_na_columns"]:
        assert train[col].isna().any(), f"{col} should contain NaN"
        assert not (train[col] == "?").any(), f"'?' left as a literal in {col}"


def test_imputer_uses_training_statistics_only(cfg, frames, preprocessor):
    """Refitting on a different frame must change the learned fill values."""
    cols = feature_columns(cfg, drop_sensitive=False)
    X = frames["X_train"][cols]

    preprocessor.fit(X)
    first = preprocessor.named_transformers_["num"].named_steps["impute"].statistics_

    shifted = X.copy()
    shifted["age"] = shifted["age"] + 20
    preprocessor.fit(shifted)
    second = preprocessor.named_transformers_["num"].named_steps["impute"].statistics_

    assert not np.allclose(first, second), "imputer ignored the training data"


# --- encoding --------------------------------------------------------------

def test_categoricals_are_one_hot_encoded(cfg, frames, preprocessor):
    """Output is fully numeric and wider than the input."""
    cols = feature_columns(cfg, drop_sensitive=False)
    X = frames["X_train"][cols]
    out = preprocessor.fit_transform(X)

    assert out.shape[1] > X.shape[1], "one-hot encoding did not expand the columns"
    assert np.issubdtype(out.dtype, np.number), "non-numeric output"
    assert out.shape[0] == X.shape[0], "row count changed"


def test_unseen_category_does_not_crash(cfg, frames, preprocessor):
    """A category absent from training must not raise at inference."""
    cols = feature_columns(cfg, drop_sensitive=False)
    X = frames["X_train"][cols]
    preprocessor.fit(X)

    novel = X.head(1).copy()
    novel["occupation"] = "Astronaut"
    out = preprocessor.transform(novel)

    assert out.shape[0] == 1
    assert not np.isnan(out).any()


def test_education_is_redundant_with_education_num(raw):
    """Justifies dropping `education`: the mapping is exactly one-to-one."""
    train, _ = raw
    counts = train.groupby("education", observed=True)["education_num"].nunique()
    assert (counts == 1).all(), "education maps to multiple ordinal values"


# --- scaling ---------------------------------------------------------------

def test_numeric_features_are_standardized(cfg, frames, preprocessor):
    """Scaled numeric columns have ~zero mean and ~unit variance."""
    cols = feature_columns(cfg, drop_sensitive=False)
    X = frames["X_train"][cols]
    out = preprocessor.fit_transform(X)

    names = list(preprocessor.get_feature_names_out())
    numeric = cfg["features"]["numeric"]
    idx = [names.index(n) for n in numeric if n in names]
    assert idx, "no numeric columns found in the transformed output"

    block = out[:, idx]
    assert np.allclose(block.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(block.std(axis=0), 1, atol=1e-6)


# --- immutability ----------------------------------------------------------

def test_prepare_features_does_not_mutate_input(cfg, raw):
    """prepare_features must return a new frame, leaving the caller's alone."""
    train, _ = raw
    sample = train.head(500).copy()
    before = sample.copy(deep=True)

    out = prepare_features(sample, cfg)

    pd.testing.assert_frame_equal(sample, before)
    assert out is not sample
    assert "native_country_us" not in sample.columns


def test_transform_does_not_mutate_input(cfg, frames, preprocessor):
    cols = feature_columns(cfg, drop_sensitive=False)
    X = frames["X_train"][cols]
    before = X.copy(deep=True)

    preprocessor.fit_transform(X)

    pd.testing.assert_frame_equal(X, before)


# --- split integrity -------------------------------------------------------

def test_dropped_columns_are_absent(cfg, frames):
    """fnlwgt and friends must not reach the model."""
    X = frames["X_train"]
    for col in cfg["features"]["drop"]:
        assert col not in X.columns, f"{col} should have been dropped"
    assert cfg["data"]["target"] not in X.columns, "target leaked into features"


def test_target_has_exactly_two_classes(cfg, raw):
    """Guards the trailing-period trap in adult.test."""
    train, test = raw
    for frame in (train, test):
        y = make_target(frame, cfg)
        assert set(y.unique()) == {0, 1}
        assert 0.15 < y.mean() < 0.35, "positive rate is implausible"


def test_train_val_split_is_stratified(cfg, raw):
    train, _ = raw
    tr, val = split_train_val(train, cfg)
    assert len(tr) + len(val) == len(train)
    assert abs(make_target(tr, cfg).mean() - make_target(val, cfg).mean()) < 0.02


def test_no_row_overlap_between_train_and_val(cfg, raw):
    """A shared row would leak validation data into training."""
    train, _ = raw
    tr, val = split_train_val(train, cfg)
    overlap = pd.merge(tr, val, how="inner")
    assert len(overlap) == 0, f"{len(overlap)} rows appear in both splits"
