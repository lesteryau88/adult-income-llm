"""Model training with MLflow experiment tracking.

Runs every configuration listed under `runs:` in configs/config.yaml. No
hyperparameter is hardcoded here - the config is the only place they live.

Usage:
    python src/train.py                    # all runs
    python src/train.py --runs 04 05       # subset, matched by name prefix
    python src/train.py --register         # register the best run's model

Design note: preprocessing lives INSIDE the sklearn Pipeline, so the fitted
imputers, scaler, and encoder are pickled together with the estimator. The
serving path then calls a single .predict_proba() and cannot drift from
training. Saving the scaler as a separate artifact is the usual source of
train/serve skew.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data import (
    feature_columns,
    load_config,
    load_raw,
    make_target,
    prepare_features,
    split_train_val,
)
from evaluate import (
    baseline_metrics,
    compute_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    summarize,
    write_classification_report,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------

def build_preprocessor(
    cfg: dict[str, Any], drop_sensitive: bool = False
) -> ColumnTransformer:
    """Impute -> scale numeric, impute -> one-hot categorical.

    Scaling is unnecessary for the tree models but harmless, and keeping one
    code path means the logistic baseline and the boosted trees are compared
    on identically prepared data.
    """
    pcfg = cfg["preprocessing"]
    fcfg = cfg["features"]

    numeric = list(fcfg["numeric"]) + list(fcfg.get("engineered", {}).keys())
    categorical = list(fcfg["categorical"])
    if drop_sensitive:
        categorical = [c for c in categorical if c not in fcfg["sensitive"]]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy=pcfg["numeric_imputer"])),
        ("scale", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy=pcfg["categorical_imputer"])),
        ("encode", OneHotEncoder(
            handle_unknown=pcfg["handle_unknown"],
            min_frequency=pcfg["min_frequency"],
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_estimator(name: str, params: dict[str, Any], seed: int):
    """Estimator factory. Adding an algorithm means adding a branch here."""
    params = dict(params)
    if name == "logistic_regression":
        return LogisticRegression(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if name == "xgboost":
        return XGBClassifier(random_state=seed, n_jobs=-1, **params)
    raise ValueError(
        f"unknown estimator {name!r}; expected one of "
        "logistic_regression, random_forest, xgboost"
    )


def build_pipeline(
    run_cfg: dict[str, Any], cfg: dict[str, Any]
) -> Pipeline:
    drop_sensitive = run_cfg.get("drop_sensitive", False)
    return Pipeline([
        ("prep", build_preprocessor(cfg, drop_sensitive)),
        ("model", build_estimator(
            run_cfg["estimator"], run_cfg["params"], cfg["project"]["seed"]
        )),
    ])


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_experiment(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    data: dict[str, Any],
) -> dict[str, Any]:
    """Train, evaluate, and log one configuration to MLflow."""
    ecfg = cfg["evaluation"]
    metric_names = ecfg["metrics"]
    drop_sensitive = run_cfg.get("drop_sensitive", False)
    cols = feature_columns(cfg, drop_sensitive=drop_sensitive)

    X_tr = data["X_train"][cols]
    X_val = data["X_val"][cols]
    X_te = data["X_test"][cols]

    with mlflow.start_run(run_name=run_cfg["name"]) as active:
        pipe = build_pipeline(run_cfg, cfg)
        pipe.fit(X_tr, data["y_train"])

        # --- parameters -----------------------------------------------------
        mlflow.log_params({f"model__{k}": v for k, v in run_cfg["params"].items()})
        mlflow.log_params({
            "estimator": run_cfg["estimator"],
            "drop_sensitive": drop_sensitive,
            "n_features_in": len(cols),
            "n_features_encoded": pipe.named_steps["prep"]
                .transform(X_tr.head(1)).shape[1],
            "numeric_imputer": cfg["preprocessing"]["numeric_imputer"],
            "categorical_imputer": cfg["preprocessing"]["categorical_imputer"],
            "encoder_min_frequency": cfg["preprocessing"]["min_frequency"],
            "seed": cfg["project"]["seed"],
        })

        # --- data version ---------------------------------------------------
        mlflow.set_tags({
            "data_source": cfg["data"]["source_url"],
            "data_split": "UCI provided adult.data / adult.test",
            "n_train": len(X_tr),
            "n_val": len(X_val),
            "n_test": len(X_te),
            "features": ",".join(cols),
        })

        # --- metrics --------------------------------------------------------
        metrics: dict[str, float] = {}
        for split, X, y in (
            ("val_", X_val, data["y_val"]),
            ("test_", X_te, data["y_test"]),
        ):
            score = pipe.predict_proba(X)[:, 1]
            pred = (score >= 0.5).astype(int)
            metrics |= compute_metrics(y, pred, score, metric_names, prefix=split)

        metrics |= baseline_metrics(data["y_test"])
        mlflow.log_metrics(metrics)

        # --- artifacts ------------------------------------------------------
        test_score = pipe.predict_proba(X_te)[:, 1]
        test_pred = (test_score >= 0.5).astype(int)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            if ecfg.get("log_confusion_matrix", True):
                mlflow.log_artifact(str(plot_confusion_matrix(
                    data["y_test"], test_pred, tmp / "confusion_matrix.png",
                    title=run_cfg["name"])), artifact_path="plots")
            if ecfg.get("log_roc_curve", True):
                mlflow.log_artifact(str(plot_roc_curve(
                    data["y_test"], test_score, tmp / "roc_curve.png",
                    title=run_cfg["name"])), artifact_path="plots")
            mlflow.log_artifact(str(write_classification_report(
                data["y_test"], test_pred, tmp / "classification_report.txt")),
                artifact_path="reports")
            (tmp / "feature_columns.json").write_text(json.dumps(cols, indent=2))
            mlflow.log_artifact(str(tmp / "feature_columns.json"))

        # --- model ----------------------------------------------------------
        example = X_tr.head(5)
        signature = infer_signature(example, pipe.predict_proba(example)[:, 1])
        # MLflow 3.x defaults to skops, which rejects numpy.dtype inside a
        # ColumnTransformer. Cloudpickle handles the mixed sklearn/XGBoost
        # pipeline without an allowlist.
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            input_example=example,
            serialization_format="cloudpickle",
        )

        primary = ecfg["primary_metric"]
        print(f"  {run_cfg['name']:<28} "
              f"val_{primary}={metrics[f'val_{primary}']:.4f}  "
              f"test_{primary}={metrics[f'test_{primary}']:.4f}")

        return {
            "run_id": active.info.run_id,
            "name": run_cfg["name"],
            **metrics,
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def load_data(cfg: dict[str, Any]) -> dict[str, Any]:
    train_raw, test_raw = load_raw(cfg)
    tr_raw, val_raw = split_train_val(train_raw, cfg)
    return {
        "X_train": prepare_features(tr_raw, cfg),
        "y_train": make_target(tr_raw, cfg).to_numpy(),
        "X_val": prepare_features(val_raw, cfg),
        "y_val": make_target(val_raw, cfg).to_numpy(),
        "X_test": prepare_features(test_raw, cfg),
        "y_test": make_target(test_raw, cfg).to_numpy(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--runs", nargs="*", default=None,
                        help="name prefixes to run; default is all")
    parser.add_argument("--register", action="store_true",
                        help="register the best run's model")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    data = load_data(cfg)
    print(f"train {len(data['y_train']):,}  val {len(data['y_val']):,}  "
          f"test {len(data['y_test']):,}\n")

    selected = cfg["runs"]
    if args.runs:
        selected = [r for r in selected
                    if any(r["name"].startswith(p) for p in args.runs)]
        if not selected:
            raise SystemExit(f"no runs matched {args.runs}")

    results = [run_experiment(r, cfg, data) for r in selected]

    primary = cfg["evaluation"]["primary_metric"]
    results.sort(key=lambda r: r[f"val_{primary}"], reverse=True)
    best = results[0]
    print(f"\nbest by val_{primary}: {best['name']} "
          f"({best[f'val_{primary}']:.4f})")

    if args.register:
        uri = f"runs:/{best['run_id']}/model"
        mlflow.register_model(uri, cfg["mlflow"]["registered_model_name"])
        print(f"registered {uri} as {cfg['mlflow']['registered_model_name']}")


if __name__ == "__main__":
    main()
