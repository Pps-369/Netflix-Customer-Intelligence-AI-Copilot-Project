"""Model 1 — churn classification.

Steps
1. Stratified 80/20 train/test split (test set is touched once, at the end).
2. Candidates: Logistic Regression, Random Forest, scikit-learn gradient
   boosting (HistGradientBoosting) and XGBoost when installed. Class imbalance
   (~25% churners) is handled with class weights / scale_pos_weight.
3. 5-fold stratified cross-validation on the training set. Selection uses the
   one-standard-error rule: the simplest model whose mean ROC-AUC is within
   one standard error of the best. Small CV differences are noise, and a
   simpler model is cheaper to run and easier to explain.
4. The winner is wrapped in sigmoid calibration so its probabilities can be
   multiplied by revenue (class weights distort raw probabilities).
5. The decision threshold is chosen on out-of-fold training predictions to
   maximise expected retention profit, not accuracy:
       profit = sum over flagged customers of
                p_saved * revenue_at_stake * is_churner  -  offer_cost
   which makes the precision/recall trade-off an explicit business decision.
6. Every customer is scored by the cross-validation fold model that did not
   see their label (out-of-fold), so risk scores for current customers are
   honest rather than in-sample; explanations use that same fold model.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.features.build_features import feature_columns
from src.models.common import HAS_XGB, make_preprocessor, save_artifact, save_json


def candidate_models(pos_weight: float) -> dict[str, tuple[object, bool]]:
    """name -> (estimator, needs_scaling)."""
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced"), True),
        "Random Forest": (RandomForestClassifier(n_estimators=200, min_samples_leaf=30, max_features="sqrt",
                                                 class_weight="balanced_subsample", n_jobs=-1,
                                                 random_state=config.RANDOM_SEED), False),
        "Gradient Boosting": (HistGradientBoostingClassifier(learning_rate=0.04, max_iter=350, max_leaf_nodes=15,
                                                              min_samples_leaf=40, l2_regularization=1.0,
                                                              class_weight="balanced",
                                                              random_state=config.RANDOM_SEED), False),
    }
    if HAS_XGB:  # pragma: no cover - depends on local install
        from xgboost import XGBClassifier
        models["XGBoost"] = (XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8,
                                           colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
                                           scale_pos_weight=pos_weight, eval_metric="logloss",
                                           random_state=config.RANDOM_SEED, n_jobs=-1), False)
    return models


COMPLEXITY = {"Logistic Regression": 1, "Gradient Boosting": 2, "XGBoost": 2, "Random Forest": 3}


def select_one_se(comp: pd.DataFrame, n_folds: int = 5) -> str:
    """Simplest model within one standard error of the best mean ROC-AUC."""
    best = comp.loc[comp["roc_auc"].idxmax()]
    cutoff = best["roc_auc"] - best["roc_auc_std"] / np.sqrt(n_folds)
    eligible = comp[comp["roc_auc"] >= cutoff].copy()
    eligible["complexity"] = eligible["model"].map(COMPLEXITY).fillna(9)
    return eligible.sort_values(["complexity", "roc_auc"], ascending=[True, False]).iloc[0]["model"]


def build_pipeline(estimator, scale: bool) -> Pipeline:
    num, cat = feature_columns()
    return Pipeline([("prep", make_preprocessor(num, cat, scale=scale)), ("model", estimator)])


def value_at_stake(df: pd.DataFrame) -> np.ndarray:
    """Revenue a retained churner is worth over the retention horizon."""
    return df["monthly_price"].to_numpy() * config.RETENTION_HORIZON_MONTHS


def profit_curve(y: np.ndarray, p: np.ndarray, value: np.ndarray,
                 thresholds: np.ndarray | None = None) -> pd.DataFrame:
    thresholds = np.linspace(0.05, 0.95, 91) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = flag & (y == 1)
        profit = (config.RETENTION_SAVE_RATE * value[tp]).sum() - config.RETENTION_OFFER_COST * flag.sum()
        rows.append({"threshold": round(float(t), 3), "flagged": int(flag.sum()), "true_churners_flagged": int(tp.sum()),
                     "precision": tp.sum() / max(flag.sum(), 1), "recall": tp.sum() / max((y == 1).sum(), 1),
                     "expected_profit": float(profit)})
    return pd.DataFrame(rows)


def classification_metrics(y, p, threshold) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def train_churn_model(features: pd.DataFrame, verbose: bool = True) -> dict:
    num, cat = feature_columns()
    X = features[num + cat]
    y = features["churned"].to_numpy()
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(
        X, y, features, test_size=0.2, stratify=y, random_state=config.RANDOM_SEED)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    # ---- 1) cross-validated comparison
    comparison = []
    for name, (est, scale) in candidate_models(pos_weight).items():
        t0 = time.perf_counter()
        res = cross_validate(build_pipeline(est, scale), X_tr, y_tr, cv=cv, n_jobs=1,
                             scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1",
                                      "recall": "recall", "precision": "precision"})
        row = {"model": name, **{k: float(np.mean(res[f"test_{k}"])) for k in
                                 ("roc_auc", "pr_auc", "f1", "recall", "precision")},
               "roc_auc_std": float(np.std(res["test_roc_auc"])), "seconds": round(time.perf_counter() - t0, 1)}
        comparison.append(row)
        if verbose:
            print(f"  {name:20s} CV ROC-AUC {row['roc_auc']:.3f} ± {row['roc_auc_std']:.3f}  "
                  f"PR-AUC {row['pr_auc']:.3f}  F1 {row['f1']:.3f}")
    comp = pd.DataFrame(comparison).sort_values(["roc_auc", "pr_auc"], ascending=False).reset_index(drop=True)
    best_name = select_one_se(comp)
    comp["selected"] = comp["model"] == best_name
    best_est, best_scale = candidate_models(pos_weight)[best_name]

    # ---- 2) calibrated final model + profit-optimal threshold from OOF predictions
    final = CalibratedClassifierCV(build_pipeline(best_est, best_scale), method="sigmoid", cv=5)
    oof = cross_val_predict(clone(final), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    curve = profit_curve(y_tr, oof, value_at_stake(df_tr))
    best_row = curve.loc[curve["expected_profit"].idxmax()]
    threshold = float(best_row["threshold"])
    final.fit(X_tr, y_tr)

    # ---- 3) one-time test evaluation
    p_te = final.predict_proba(X_te)[:, 1]
    test_at_threshold = classification_metrics(y_te, p_te, threshold)
    test_at_050 = classification_metrics(y_te, p_te, 0.5)
    test_curve = profit_curve(y_te, p_te, value_at_stake(df_te))
    flagged = p_te >= threshold
    lift_top_decile = (y_te[np.argsort(-p_te)[: len(p_te) // 10]].mean()) / y_te.mean()
    fpr, tpr, _ = roc_curve(y_te, p_te)
    prec, rec, _ = precision_recall_curve(y_te, p_te)

    # ---- 4) global importance (permutation on the test set, in ROC-AUC points)
    perm = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=5,
                                  random_state=config.RANDOM_SEED, n_jobs=1)
    importance = (pd.DataFrame({"feature": X.columns, "importance": perm.importances_mean,
                                "std": perm.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    # ---- 5) out-of-fold scores for every customer + deployment model on all data
    fold_models, fold_of = [], {}
    oof_all = np.zeros(len(X))
    for k, (tr_idx, te_idx) in enumerate(cv.split(X, y)):
        m = clone(final).fit(X.iloc[tr_idx], y[tr_idx])
        oof_all[te_idx] = m.predict_proba(X.iloc[te_idx])[:, 1]
        fold_models.append(m)
        for cid in features["customer_id"].iloc[te_idx]:
            fold_of[cid] = k
    deploy = clone(final).fit(X, y)

    # Risk tiers are relative to the base churn rate (High = 1.5x more likely than
    # average). The profit-optimal `threshold` is kept separately: it decides who is
    # eligible for a paid retention offer, which can be a much wider group when
    # offers are cheap.
    base_rate = float(y_tr.mean())
    artifact = {
        "model": deploy, "eval_model": final, "fold_models": fold_models, "fold_of": fold_of,
        "oof_scores": pd.Series(oof_all, index=features["customer_id"].values), "model_name": best_name, "numeric": num, "categorical": cat,
        "threshold": threshold, "high_threshold": 1.5 * base_rate, "medium_threshold": base_rate,
        "base_rate": base_rate,
        "comparison": comp, "test_metrics": test_at_threshold, "test_metrics_050": test_at_050,
        "profit_curve_train_oof": curve, "profit_curve_test": test_curve,
        "lift_top_decile": float(lift_top_decile), "importance": importance,
        "roc": {"fpr": fpr, "tpr": tpr}, "pr": {"precision": prec, "recall": rec},
        "test_ids": df_te["customer_id"].tolist(),
        "reference_row": _reference_row(X_tr),
        "economics": {"offer_cost": config.RETENTION_OFFER_COST, "save_rate": config.RETENTION_SAVE_RATE,
                      "horizon_months": config.RETENTION_HORIZON_MONTHS},
        "test_flagged": int(flagged.sum()), "test_size": int(len(y_te)),
    }
    save_artifact(artifact, "churn_model")
    save_json({k: v for k, v in artifact.items() if k in
               ("model_name", "threshold", "high_threshold", "medium_threshold", "base_rate", "test_metrics", "test_metrics_050",
                "lift_top_decile", "economics", "test_flagged", "test_size")} |
              {"comparison": comp.to_dict(orient="records"),
               "top_features": importance.head(15).to_dict(orient="records")}, "churn_metrics")
    if verbose:
        m = test_at_threshold
        print(f"  -> chosen: {best_name}; test ROC-AUC {m['roc_auc']:.3f}, PR-AUC {m['pr_auc']:.3f}; "
              f"threshold {threshold:.2f}: precision {m['precision']:.2f}, recall {m['recall']:.2f}, "
              f"F1 {m['f1']:.2f}; top-decile lift {lift_top_decile:.2f}x")
    return artifact


def _reference_row(X: pd.DataFrame) -> dict:
    """Typical customer used as the baseline for per-customer explanations."""
    ref = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            ref[c] = float(X[c].median())
        else:
            ref[c] = X[c].mode().iat[0]
    return ref


def risk_tier(p: np.ndarray | float, artifact: dict):
    hi, mid = artifact["high_threshold"], artifact["medium_threshold"]
    return np.where(np.asarray(p) >= hi, "High", np.where(np.asarray(p) >= mid, "Medium", "Low"))


def model_for(artifact: dict, customer_id: str | None):
    """The fold model that never saw this customer's label (deployment model for new ids)."""
    k = artifact.get("fold_of", {}).get(customer_id) if customer_id else None
    return artifact["fold_models"][k] if k is not None else artifact["model"]


def predict_proba(artifact: dict, features: pd.DataFrame) -> np.ndarray:
    """Out-of-fold probability for known customers; deployment model for anyone new."""
    cols = artifact["numeric"] + artifact["categorical"]
    out = np.empty(len(features))
    ids = features["customer_id"].tolist() if "customer_id" in features else [None] * len(features)
    groups: dict[int, list[int]] = {}
    for i, cid in enumerate(ids):
        groups.setdefault(artifact.get("fold_of", {}).get(cid, -1), []).append(i)
    for k, idx in groups.items():
        model = artifact["fold_models"][k] if k >= 0 else artifact["model"]
        out[idx] = model.predict_proba(features.iloc[idx][cols])[:, 1]
    return out
