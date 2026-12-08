"""Shared model helpers: preprocessing, persistence, optional libraries."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

try:  # XGBoost is optional; the pipeline falls back to scikit-learn models
    import xgboost  # noqa: F401
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


def make_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    """Median-impute numerics (with missing-value indicators), one-hot categoricals.

    Lives inside the model pipeline, so imputation statistics are learned on
    the training fold only — no test-set leakage.
    """
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
             categorical),
        ],
        verbose_feature_names_out=False,
    )


def save_artifact(obj: dict, name: str) -> Path:
    path = config.MODELS_DIR / f"{name}.joblib"
    obj = dict(obj)
    obj.setdefault("trained_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    joblib.dump(obj, path)
    return path


def load_artifact(name: str) -> dict:
    path = config.MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Run `python -m src.pipeline` first.")
    return joblib.load(path)


def save_json(obj, name: str) -> Path:
    path = config.MODELS_DIR / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return str(o)
