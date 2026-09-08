"""Shared fixtures.

The trained-pipeline fixture is session-scoped and fits on a stratified
subsample, so the whole suite runs in seconds without an MLflow server, a
registered model, or a prior training run. Tests stay independent of whatever
happens to be in the registry.

Nothing here touches the network or reads an API key.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import (  # noqa: E402
    feature_columns, load_config, load_raw, make_target, prepare_features,
    split_train_val,
)
from train import build_pipeline, build_preprocessor  # noqa: E402

SUBSAMPLE = 8000


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config(ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def raw(cfg):
    """(train, test) straight off disk, before any feature preparation."""
    return load_raw(cfg)


@pytest.fixture(scope="session")
def frames(cfg, raw):
    """Prepared feature frames and targets, subsampled for speed."""
    train_raw, test_raw = raw
    tr_raw, _ = split_train_val(train_raw, cfg)
    tr_raw = tr_raw.sample(
        n=min(SUBSAMPLE, len(tr_raw)), random_state=cfg["project"]["seed"]
    )
    return {
        "X_train": prepare_features(tr_raw, cfg),
        "y_train": make_target(tr_raw, cfg).to_numpy(),
        "X_test": prepare_features(test_raw, cfg),
        "y_test": make_target(test_raw, cfg).to_numpy(),
        "raw_train": tr_raw,
    }


@pytest.fixture(scope="session")
def preprocessor(cfg):
    return build_preprocessor(cfg)


@pytest.fixture(scope="session")
def fitted_pipeline(cfg, frames):
    """A real pipeline, trained on the subsample.

    Uses the tuned XGBoost config from config.yaml so the test exercises the
    same code path as production, not a stand-in estimator.
    """
    run_cfg = next(r for r in cfg["runs"] if r["name"].startswith("04"))
    cols = feature_columns(cfg, drop_sensitive=run_cfg.get("drop_sensitive", False))
    pipe = build_pipeline(run_cfg, cfg)
    pipe.fit(frames["X_train"][cols], frames["y_train"])
    return pipe


@pytest.fixture(scope="session")
def test_matrix(cfg, frames):
    cols = feature_columns(cfg, drop_sensitive=False)
    return frames["X_test"][cols], frames["y_test"]


@pytest.fixture
def complete_features() -> dict:
    """A fully specified, valid user profile."""
    return {
        "age": 42,
        "workclass": "Private",
        "education": "Bachelors",
        "marital_status": "Married-civ-spouse",
        "occupation": "Sales",
        "hours_per_week": 50,
        "capital_gain": None,
        "capital_loss": None,
    }


@pytest.fixture
def rng():
    return np.random.default_rng(0)
