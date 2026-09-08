"""Programmatic experiment comparison via mlflow.search_runs().

Queries the tracking store, ranks every logged run by the configured primary
metric, and prints the winner. Also reports the fairness delta between the
tuned model and its sensitive-feature-free twin.

Usage:
    python src/compare_runs.py
    python src/compare_runs.py --metric val_f1
    python src/compare_runs.py --promote          # move best to Production
    python src/compare_runs.py --csv results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from data import load_config

ROOT = Path(__file__).resolve().parents[1]

DISPLAY = [
    "run_name", "estimator", "drop_sensitive",
    "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc",
]


def fetch_runs(cfg: dict, metric: str) -> pd.DataFrame:
    """Pull all finished runs for the experiment, ranked by `metric`."""
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
    if experiment is None:
        raise SystemExit(
            f"experiment {cfg['mlflow']['experiment_name']!r} not found - "
            "run `python src/train.py` first"
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} DESC"],
    )
    if runs.empty:
        raise SystemExit("no finished runs found")

    runs = runs.rename(columns=lambda c: c.split(".")[-1] if "." in c else c)
    runs["run_name"] = runs.get("runName", runs.get("run_name"))
    return runs


def rank_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in DISPLAY if c in runs.columns]
    table = runs[cols].copy()
    numeric = table.select_dtypes("number").columns
    table[numeric] = table[numeric].astype(float).round(4)
    table.index = range(1, len(table) + 1)
    return table


def fairness_delta(runs: pd.DataFrame, metric: str) -> str | None:
    """Cost of dropping race and sex, in primary-metric points."""
    if "drop_sensitive" not in runs.columns:
        return None
    flag = runs["drop_sensitive"].astype(str).str.lower()
    with_s = runs.loc[flag == "false", metric].astype(float)
    without_s = runs.loc[flag == "true", metric].astype(float)
    if with_s.empty or without_s.empty:
        return None
    delta = with_s.max() - without_s.max()
    return (
        f"best with race/sex:    {with_s.max():.4f}\n"
        f"best without race/sex: {without_s.max():.4f}\n"
        f"cost of dropping them: {delta:+.4f} {metric}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--metric", default=None,
                        help="override the config primary metric")
    parser.add_argument("--promote", action="store_true",
                        help="alias a model version as Production")
    parser.add_argument("--run", default=None,
                        help="name prefix of the run to promote; defaults to "
                             "the top-ranked run. Use this when the best model "
                             "by metric is not the right model to serve.")
    parser.add_argument("--csv", default=None, help="write the table to CSV")
    args = parser.parse_args()

    cfg = load_config(args.config)
    metric = args.metric or f"val_{cfg['evaluation']['primary_metric']}"

    runs = fetch_runs(cfg, metric)
    table = rank_table(runs)

    print(f"\n{len(runs)} runs ranked by {metric}\n")
    print(table.to_string())

    best = runs.iloc[0]
    print(f"\nbest run: {best['run_name']}  ({metric} = {float(best[metric]):.4f})")
    print(f"run_id:   {best['run_id']}")

    threshold = cfg["evaluation"].get("min_auc_threshold")
    if threshold and "test_roc_auc" in best:
        ok = float(best["test_roc_auc"]) >= threshold
        print(f"test_roc_auc {float(best['test_roc_auc']):.4f} "
              f"{'meets' if ok else 'BELOW'} threshold {threshold}")

    delta = fairness_delta(runs, metric)
    if delta:
        print(f"\nfairness comparison\n{delta}")

    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")

    if args.promote:
        client = MlflowClient(tracking_uri=cfg["mlflow"]["tracking_uri"])
        name = cfg["mlflow"]["registered_model_name"]

        target = best
        if args.run:
            matches = runs[runs["run_name"].str.startswith(args.run)]
            if matches.empty:
                raise SystemExit(f"no run matched prefix {args.run!r}")
            target = matches.iloc[0]
            print(f"\npromoting {target['run_name']} (not the top-ranked run)")

        versions = client.search_model_versions(f"name = '{name}'")
        match = [v for v in versions if v.run_id == target["run_id"]]
        if not match:
            # train.py --register only registers the top-ranked run, so an
            # override target (the whole point of --run) has no version yet.
            # Register it here rather than making the documented sequence fail.
            if not versions:
                raise SystemExit(
                    f"no versions of {name!r} are registered - "
                    "run `python src/train.py --register` first"
                )
            version = mlflow.register_model(
                f"runs:/{target['run_id']}/model", name
            )
            print(f"registered {target['run_name']} as {name} v{version.version}")
            match = [version]
        client.set_registered_model_alias(name, "Production", match[0].version)
        print(f"aliased {name} v{match[0].version} as @Production")


if __name__ == "__main__":
    main()
