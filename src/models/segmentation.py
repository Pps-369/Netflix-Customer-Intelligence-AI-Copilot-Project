"""Model 2 — customer segmentation (K-Means).

Inputs cover the four areas the PRD asks for — engagement, billing, tenure and
satisfaction — log-transformed where skewed, then standardised. K is chosen
with the elbow (kneedle) method checked against the silhouette score, within a
business-usable 3-6 segments. Segments are named from their standardised
centroids, so a name always reflects what makes the group different.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.models.common import save_artifact, save_json

SEGMENT_FEATURES = {
    # engagement
    "total_watch_minutes": True, "days_since_last_activity": True, "watch_minutes_last_90d": True,
    # billing
    "monthly_price": False, "failed_payment_rate": False,
    # tenure
    "customer_tenure_days": False,
    # satisfaction / support (CSAT itself is missing for 56% of customers, so the
    # count of poorly rated tickets is used instead of an imputed average)
    "support_ticket_count": True, "low_csat_tickets": True,
}  # value = apply log1p

PLAIN = {
    "total_watch_minutes": ("watch a lot", "watch little"),
    "days_since_last_activity": ("have been inactive for a long time", "watched very recently"),
    "watch_minutes_last_90d": ("watched heavily in the last 90 days", "barely watched in the last 90 days"),
    "monthly_price": ("are on higher-priced plans", "are mostly on the Basic plan"),
    "failed_payment_rate": ("have frequent failed payments", "rarely have failed payments"),
    "customer_tenure_days": ("have long tenure", "joined recently"),
    "support_ticket_count": ("contact support often", "rarely contact support"),
    "low_csat_tickets": ("rated support poorly", "had no poorly rated tickets"),
}


def log_columns(a, cols):
    """log1p on the skewed columns (module-level so the model can be pickled)."""
    a = np.array(a, dtype=float, copy=True)
    a[:, cols] = np.log1p(np.clip(a[:, cols], 0, None))
    return a


def _prep() -> Pipeline:
    logs = [i for i, (k, v) in enumerate(SEGMENT_FEATURES.items()) if v]
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log", FunctionTransformer(log_columns, kw_args={"cols": logs})),
                     ("scale", StandardScaler())])


def choose_k(Xs: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = Xs[rng.choice(len(Xs), size=min(4000, len(Xs)), replace=False)]
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_SEED).fit(Xs)
        rows.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(sample, km.predict(sample)))})
    return pd.DataFrame(rows)


def elbow_k(k_table: pd.DataFrame) -> int:
    """Kneedle: the K whose inertia point lies farthest below the straight line joining the ends."""
    x, y = k_table["k"].to_numpy(float), k_table["inertia"].to_numpy(float)
    xn, yn = (x - x[0]) / (x[-1] - x[0]), (y - y[-1]) / (y[0] - y[-1])
    return int(x[np.argmax((1 - xn) - yn)])


def select_k(k_table: pd.DataFrame, lo: int = 3, hi: int = 6) -> int:
    """Take the elbow (diminishing returns in inertia) within a business-usable 3-6 segments,
    unless its silhouette collapses below half the best silhouette in that range.

    Silhouette alone always prefers very few clusters on behavioural data (scores of
    0.15-0.25 are typical), which would lump two thirds of customers into one segment.
    """
    knee = min(max(elbow_k(k_table), lo), hi)
    usable = k_table[(k_table.k >= lo) & (k_table.k <= hi)].set_index("k")["silhouette"]
    return knee if usable.loc[knee] >= 0.5 * usable.max() else int(usable.idxmax())


def name_segments(centroids: pd.DataFrame, churn: pd.Series) -> dict[int, tuple[str, str]]:
    """Business names from standardised centroids (each value = SDs from the average customer)."""
    names: dict[int, tuple[str, str]] = {}
    used: set[str] = set()
    order = centroids.abs().max(axis=1).sort_values(ascending=False).index
    for seg in order:
        z = centroids.loc[seg]
        opts = []
        if z["low_csat_tickets"] > 1.0 or z["support_ticket_count"] > 0.7:
            opts.append("Support-Frustrated")
        if z["days_since_last_activity"] > 0.7 or z["watch_minutes_last_90d"] < -0.7:
            opts.append("At-Risk Low-Engagement")
        if z["failed_payment_rate"] > 0.8:
            opts.append("Payment-Trouble Subscribers")
        if z["customer_tenure_days"] < -0.6:
            opts.append("Engaged New Signups" if z["watch_minutes_last_90d"] > 0 else "New Signups")
        if z["monthly_price"] > 0.5:
            opts.append("High-Value Loyal" if z["customer_tenure_days"] > 0.3 else "Premium Regulars")
        if z["monthly_price"] < -0.5:
            opts.append("Price-Sensitive Long-Timers" if z["customer_tenure_days"] > 0.2 else "Price-Sensitive Regulars")
        opts += ["Mainstream Subscribers", "Steady Viewers"]
        name = next((o for o in opts if o not in used), f"Segment {seg + 1}")
        used.add(name)
        top = z.abs().sort_values(ascending=False).head(3).index
        traits = [PLAIN[f][0] if z[f] > 0 else PLAIN[f][1] for f in top if abs(z[f]) >= 0.3]
        desc = ("Customers who " + ", ".join(traits[:-1]) + (" and " if len(traits) > 1 else "") + traits[-1] + "."
                if traits else "Close to the average customer on every measure.")
        names[int(seg)] = (name, f"{desc} Churn rate {churn.loc[seg]:.0%}.")
    return names


def train_segmentation(features: pd.DataFrame, k: int | None = None, verbose: bool = True) -> dict:
    cols = list(SEGMENT_FEATURES)
    prep = _prep()
    Xs = prep.fit_transform(features[cols])
    k_table = choose_k(Xs)
    if k is None:
        k = select_k(k_table)
    km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_SEED).fit(Xs)
    labels = km.labels_
    df = features.assign(segment_id=labels)
    profile = df.groupby("segment_id")[cols].mean()
    churn = df.groupby("segment_id")["churned"].mean()
    centroids = pd.DataFrame(km.cluster_centers_, columns=cols)
    names = name_segments(centroids, churn)
    summary = profile.copy()
    summary["customers"] = df.groupby("segment_id").size()
    summary["share"] = summary["customers"] / len(df)
    summary["churn_rate"] = churn
    summary["avg_clv"] = df.groupby("segment_id")["customer_lifetime_value"].mean()
    summary["segment_name"] = [names[i][0] for i in summary.index]
    summary["description"] = [names[i][1] for i in summary.index]
    artifact = {"prep": prep, "kmeans": km, "features": cols, "k": k, "k_table": k_table,
                "centroids_z": centroids.assign(segment_name=[names[i][0] for i in centroids.index]),
                "elbow_k": elbow_k(k_table),
                "names": names, "summary": summary.reset_index(),
                "silhouette": float(k_table.set_index("k").loc[k, "silhouette"])}
    save_artifact(artifact, "segmentation_model")
    save_json({"k": k, "silhouette": artifact["silhouette"], "k_table": k_table.to_dict(orient="records"),
               "segments": summary.reset_index().round(3).to_dict(orient="records")}, "segmentation_metrics")
    if verbose:
        print(f"  K = {k} (silhouette {artifact['silhouette']:.3f})")
        for r in summary.reset_index().itertuples():
            print(f"    {r.segment_id}: {r.segment_name:30s} {r.customers:>5} customers, churn {r.churn_rate:.1%}")
    return artifact


def assign_segments(artifact: dict, features: pd.DataFrame) -> pd.DataFrame:
    Xs = artifact["prep"].transform(features[artifact["features"]])
    ids = artifact["kmeans"].predict(Xs)
    return pd.DataFrame({"customer_id": features["customer_id"].values, "segment_id": ids,
                         "segment_name": [artifact["names"][int(i)][0] for i in ids]})
