"""Model 3 — customer lifetime value (regression).

Target: customer_lifetime_value = sum of successful payments to date.

Payment-derived features (failed counts/rates, last payment method) are
excluded from the inputs: they are computed from the same payment rows as the
target, so including them would leak it. The model therefore has to estimate
value from plan, tenure, engagement, support and demographic signals — the
information available for a new or prospective customer.

Dataset caveat: billing history covers at most 15 billing cycles per customer,
so "lifetime" value saturates for long-tenure customers. The model learns that
saturation too; the README notes it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.features.build_features import feature_columns
from src.models.common import HAS_XGB, make_preprocessor, save_artifact, save_json

PAYMENT_DERIVED = {"failed_payment_count", "failed_payment_rate", "failed_payments_last_90d", "last_payment_method"}


def clv_feature_columns() -> tuple[list[str], list[str]]:
    num, cat = feature_columns()
    return [c for c in num if c not in PAYMENT_DERIVED], [c for c in cat if c not in PAYMENT_DERIVED]


def candidates():
    models = {
        "Linear Regression (Ridge)": (Ridge(alpha=1.0), True),
        "Random Forest": (RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1,
                                                random_state=config.RANDOM_SEED), False),
        "Gradient Boosting": (HistGradientBoostingRegressor(learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                                            min_samples_leaf=30, random_state=config.RANDOM_SEED), False),
    }
    if HAS_XGB:  # pragma: no cover
        from xgboost import XGBRegressor
        models["XGBoost"] = (XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8,
                                          colsample_bytree=0.8, random_state=config.RANDOM_SEED, n_jobs=-1), False)
    return models


def train_clv_model(features: pd.DataFrame, verbose: bool = True) -> dict:
    num, cat = clv_feature_columns()
    X, y = features[num + cat], features["customer_lifetime_value"].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)
    cv = KFold(5, shuffle=True, random_state=config.RANDOM_SEED)
    rows = []
    for name, (est, scale) in candidates().items():
        pipe = Pipeline([("prep", make_preprocessor(num, cat, scale=scale)), ("model", est)])
        res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring={"mae": "neg_mean_absolute_error",
                                                              "rmse": "neg_root_mean_squared_error", "r2": "r2"})
        rows.append({"model": name, "mae": -res["test_mae"].mean(), "rmse": -res["test_rmse"].mean(),
                     "r2": res["test_r2"].mean()})
        if verbose:
            print(f"  {name:26s} CV MAE {rows[-1]['mae']:.2f}  RMSE {rows[-1]['rmse']:.2f}  R² {rows[-1]['r2']:.3f}")
    comp = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    best = comp.iloc[0]["model"]
    est, scale = candidates()[best]
    pipe = Pipeline([("prep", make_preprocessor(num, cat, scale=scale)), ("model", est)]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    test = {"mae": mean_absolute_error(y_te, pred), "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
            "r2": r2_score(y_te, pred), "mean_target": float(y_te.mean())}
    baseline = {"mae": mean_absolute_error(y_te, np.full_like(y_te, y_tr.mean())),
                "rmse": float(np.sqrt(mean_squared_error(y_te, np.full_like(y_te, y_tr.mean()))))}
    artifact = {"model": pipe, "model_name": best, "numeric": num, "categorical": cat, "comparison": comp,
                "test_metrics": test, "baseline": baseline, "test_pred": pred, "test_true": y_te}
    save_artifact(artifact, "clv_model")
    save_json({"model_name": best, "test_metrics": test, "baseline_mean_predictor": baseline,
               "comparison": comp.to_dict(orient="records")}, "clv_metrics")
    if verbose:
        print(f"  -> chosen: {best}; test MAE {test['mae']:.2f}, RMSE {test['rmse']:.2f}, R² {test['r2']:.3f} "
              f"(mean-predictor RMSE {baseline['rmse']:.2f})")
    return artifact


def predict_clv(artifact: dict, features: pd.DataFrame) -> np.ndarray:
    return np.clip(artifact["model"].predict(features[artifact["numeric"] + artifact["categorical"]]), 0, None)
