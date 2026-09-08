"""Data loading for the raw UCI Adult archive.

The archive (adult.zip) ships four format traps that a cleaned Kaggle mirror
would have already handled. Each is dealt with here, once, so nothing
downstream has to know about them:

  1. No header row in either file.
  2. adult.test line 1 is a stray "|1x3 Cross validator" string.
  3. Test labels carry a trailing period ("<=50K." not "<=50K"). Unstripped,
     train + test yields four target classes instead of two.
  4. Values have a leading space, so " Private" != "Private".
  5. Missing values are the literal string "?", not empty cells.

Verified row counts after loading: 32,561 train / 16,281 test = 48,842.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    """Resolve a config path against the repo root, not the CWD.

    Without this, `python src/train.py` works but `cd src && python train.py`
    fails, and so does anything launched from a notebook subdirectory.
    """
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


def _read_raw(path: Path | str, cfg: dict[str, Any], skiprows: int = 0) -> pd.DataFrame:
    """Read one raw UCI file, applying the format fixes."""
    dcfg = cfg["data"]
    df = pd.read_csv(
        resolve(path),
        header=None,
        names=dcfg["columns"],
        skiprows=skiprows,
        na_values=dcfg["na_values"],
        skipinitialspace=dcfg["skipinitialspace"],
    )

    if dcfg.get("strip_target_period", False):
        target = dcfg["target"]
        df[target] = df[target].astype("string").str.strip().str.rstrip(".")

    return df


def load_raw(cfg: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the provided train and test files as-is (no feature engineering)."""
    cfg = cfg or load_config()
    dcfg = cfg["data"]

    train = _read_raw(dcfg["train_path"], cfg, skiprows=0)
    test = _read_raw(dcfg["test_path"], cfg, skiprows=dcfg["test_skiprows"])

    if dcfg.get("drop_exact_duplicates", False):
        train = train.drop_duplicates().reset_index(drop=True)

    _assert_sane(train, test, cfg)
    return train, test


def _assert_sane(train: pd.DataFrame, test: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Fail loudly at load time rather than silently at evaluation time."""
    target = cfg["data"]["target"]
    positive = cfg["data"]["positive_class"]

    for name, df in (("train", train), ("test", test)):
        classes = set(df[target].dropna().unique())
        if len(classes) != 2:
            raise ValueError(
                f"{name} target has {len(classes)} classes {sorted(classes)}, "
                "expected 2. The trailing-period strip on adult.test most "
                "likely did not run."
            )
        if positive not in classes:
            raise ValueError(
                f"{name} target is missing the positive class {positive!r}; "
                f"found {sorted(classes)}."
            )

    unexpected = set(test.columns) ^ set(train.columns)
    if unexpected:
        raise ValueError(f"train/test column mismatch: {sorted(unexpected)}")


def make_target(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Binary 0/1 target from the income column."""
    dcfg = cfg["data"]
    return (df[dcfg["target"]] == dcfg["positive_class"]).astype(int)


def split_train_val(
    train: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a validation set out of the training file only.

    The test file is never touched here: it is the designated holdout and is
    read exactly once, at final evaluation.
    """
    dcfg = cfg["data"]
    y = make_target(train, cfg)
    tr, val = train_test_split(
        train,
        test_size=dcfg["val_size"],
        random_state=cfg["project"]["seed"],
        stratify=y if dcfg.get("stratify", True) else None,
    )
    return tr.reset_index(drop=True), val.reset_index(drop=True)


def prepare_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Apply the config's drop list and engineered columns.

    Deliberately does NOT impute, encode, or scale - those belong in the
    sklearn Pipeline so they are fit on train only and travel with the model.
    """
    fcfg = cfg["features"]
    out = df.copy()

    # native_country (41 levels, 89.6% United-States) -> binary flag
    for name, spec in fcfg.get("engineered", {}).items():
        if spec["rule"] == "binary_equals":
            out[name] = (out[spec["source"]] == spec["value"]).astype(int)

    drop = [c for c in fcfg["drop"] if c in out.columns]
    out = out.drop(columns=drop + [cfg["data"]["target"]], errors="ignore")
    return out


def feature_columns(cfg: dict[str, Any], drop_sensitive: bool = False) -> list[str]:
    """Column names the model expects, in a stable order."""
    fcfg = cfg["features"]
    numeric = list(fcfg["numeric"])
    categorical = list(fcfg["categorical"])
    engineered = list(fcfg.get("engineered", {}).keys())

    if drop_sensitive:
        categorical = [c for c in categorical if c not in fcfg["sensitive"]]

    return numeric + categorical + engineered


if __name__ == "__main__":
    cfg = load_config()
    train, test = load_raw(cfg)
    print(f"train {train.shape}  test {test.shape}")
    print(f"positive rate  train {make_target(train, cfg).mean():.4f}  "
          f"test {make_target(test, cfg).mean():.4f}")
    print("\nmissing by column:")
    print(train.isna().sum()[lambda s: s > 0].to_string())
