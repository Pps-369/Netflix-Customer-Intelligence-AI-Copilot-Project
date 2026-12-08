"""Build and execute the six project notebooks.  python -m tools.build_notebooks [name ...]"""
from __future__ import annotations

import sys

from tools.nbexec import build

SETUP = '''import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
RED, BLACK = "#E50914", "#221F1F"
sns.set_theme(style="whitegrid", palette=[RED, BLACK, "#B81D24", "#F5A623", "#4A90D9", "#7ED321", "#9B59B6"])
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)

def save(fig, name):
    """Also write the figure to reports/figures/ for the README and report."""
    fig._save_as = name
    return fig'''

# ---------------------------------------------------------------- 01 cleaning
NB01 = [
    ("md", """# 01 · Data cleaning

**Goal:** turn the nine raw CSVs into clean, consistent tables that load into the relational database with every
key and constraint enforced, and document each decision.

The dataset dictionary warns that the data is messy on purpose. This notebook (1) shows each problem in the raw data,
(2) runs the cleaning module `src/data_processing/cleaning.py`, and (3) verifies the result. The same module runs in the
production pipeline (`python -m src.pipeline`), so the notebook and the app use identical logic."""),
    ("code", SETUP),
    ("code", '''from src.data_processing import cleaning
raw = cleaning.load_raw()
pd.DataFrame({name: {"rows": len(df), "columns": df.shape[1], "missing_cells_%": round(100 * df.isna().mean().mean(), 2)}
              for name, df in raw.items()}).T'''),
    ("md", "## 1. Problems found in the raw data\n### Duplicate customers"),
    ("code", '''c = raw["customers"]
print("rows:", len(c), "| unique customer_id:", c.customer_id.nunique(), "| exact duplicate rows:", c.duplicated().sum())
c[c.customer_id.duplicated(keep=False)].sort_values("customer_id").head(4)'''),
    ("md", "### Inconsistent country and device spellings"),
    ("code", '''variants = c.country.dropna().map(lambda x: cleaning.canonical_country(x)).to_frame("canonical").assign(raw=c.country.dropna())
(variants[variants.raw != variants.canonical].groupby("canonical").raw.unique().map(lambda v: ", ".join(sorted(v)))
 .rename("raw spellings found").to_frame().head(10))'''),
    ("code", '''raw["viewing_activity"].device_type.value_counts(dropna=False).rename("sessions").to_frame().T'''),
    ("md", "### Missing values, implausible ages, invalid dates and outliers"),
    ("code", '''age = pd.to_numeric(c.age, errors="coerce")
v = raw["viewing_activity"]; w = pd.to_numeric(v.watch_duration_minutes)
t = raw["support_tickets"]; bad_dates = t.ticket_date[pd.to_datetime(t.ticket_date, errors="coerce", format="%Y-%m-%d").isna()]
summary = pd.Series({
    "customers.age missing": age.isna().sum(),
    "customers.age < 13 or > 100": ((age < 13) | (age > 100)).sum(),
    "customers.country missing": c.country.isna().sum(),
    "customers.city missing": c.city.isna().sum(),
    "customers.preferred_language missing": c.preferred_language.isna().sum(),
    "viewing.completion_percentage missing": v.completion_percentage.isna().sum(),
    "viewing.device_type missing": v.device_type.isna().sum(),
    "viewing.watch_duration_minutes > 300": (w > 300).sum(),
    "tickets.ticket_date not a valid date": len(bad_dates),
    "tickets.CSAT missing": t.customer_satisfaction_score.isna().sum(),
    "payments.subscription_id blank": raw["payments"].subscription_id.isna().sum(),
}, name="rows").to_frame()
print("Example invalid ticket dates:", bad_dates.unique()[:3])
summary'''),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
sns.histplot(w, bins=80, ax=ax[0], color=RED); ax[0].set_yscale("log"); ax[0].set_title("Raw watch minutes per session (log scale)")
amt = pd.to_numeric(raw["payments"].amount)
sns.histplot(amt, bins=80, ax=ax[1], color=BLACK); ax[1].set_yscale("log"); ax[1].set_title("Raw payment amounts (log scale)")
plt.tight_layout()'''),
    ("md", """The long right tails are the documented logging errors (500-900 minute "sessions") and data-entry errors in
payment amounts (e.g. 252.89 = 11 x 22.99)."""),
    ("code", '''fb = raw["customer_feedback"]
pd.crosstab(pd.to_numeric(fb.rating), fb.sentiment_label, margins=True)'''),
    ("md", "About 5% of shipped sentiment labels contradict the star rating (e.g. 5 stars labelled Negative)."),
    ("md", """## 2. Cleaning strategy

| Column | Strategy | Why |
|---|---|---|
| `age` | Values < 13 or > 100 set to missing; missing kept as NULL and imputed with the **training-fold** median inside the model pipeline | Avoids inventing ages in the database and avoids test-set leakage |
| `country`, `login_location` | Mapped to 20 canonical names; missing becomes `Unknown` | A missing country is information, not a guess |
| `city`, `preferred_language` | `Unknown` | Same |
| `device_type` | Mapped to 5 canonical devices; missing becomes `Unknown` | Same |
| `completion_percentage` | Median for the content type; `completion_imputed` flag | Completion depends strongly on format |
| `customer_satisfaction_score` | Left NULL | Only Pending/Escalated tickets lack CSAT; they were never surveyed |
| Duplicate customers | Exact duplicates dropped | 48 rows, identical copies |
| `ticket_date` invalid | Set NULL + `ticket_date_invalid` flag | Ticket still counts for volume and text search |
| Watch / session outliers | Capped at 300 / 360 minutes + flag | Keeps the session, removes the logging error |
| Payment amounts > 3x price | Replaced with the billed price; original kept in `amount_raw` | Data-entry errors would distort lifetime value |
| `payments.subscription_id` | Matched by customer + payment date to the subscription segment active on that date | Required to join payments to plans |
| `sentiment_label` | Kept; rating-based `sentiment_validated` added and used for analysis | ~5% of labels are wrong |"""),
    ("code", '''tables, log = cleaning.clean_all(raw)
log.frame()'''),
    ("md", "## 3. Verification"),
    ("code", '''p = tables["payments"]; s = tables["subscriptions"].set_index("subscription_id")
j = p.join(s[["customer_id", "subscription_start_date"]], on="subscription_id", rsuffix="_sub")
checks = pd.Series({
    "customers unique": tables["customers"].customer_id.is_unique,
    "all countries canonical": set(tables["customers"].country) <= set(cleaning.CANONICAL_COUNTRIES) | {"Unknown"},
    "all devices canonical": set(tables["viewing_activity"].device_type) <= set(cleaning.CANONICAL_DEVICES) | {"Unknown"},
    "payments matched to a subscription": p.subscription_id.notna().mean() == 1.0,
    "payment matched to the right customer": (j.customer_id == j.customer_id_sub).all(),
    "payment on/after segment start": (j.payment_date >= j.subscription_start_date).all(),
    "watch minutes <= 300": tables["viewing_activity"].watch_duration_minutes.max() <= 300,
    "ages within 13-100": tables["customers"].age.dropna().between(13, 100).all(),
    "every child row has a known customer": all(tables[n].customer_id.isin(tables["customers"].customer_id).all()
        for n in ["subscriptions", "viewing_activity", "payments", "support_tickets", "customer_feedback", "churn_labels"]),
}, name="passed").to_frame()
checks'''),
    ("code", '''cleaning.save_processed(tables, log)
print("Saved cleaned tables to data/processed/ and reports/data_quality_report.md")
pd.Series({k: len(v) for k, v in tables.items()}, name="rows").to_frame().T'''),
    ("md", """**Result:** 8,000 unique customers and every payment linked to a subscription. All foreign keys hold, so the
schema's constraints are enforced when the tables load into PostgreSQL (`python -m database.load_data`)."""),
]

# ---------------------------------------------------------------- 02 EDA
NB02 = [
    ("md", """# 02 · Exploratory data analysis

Twenty-four charts covering customers, plans and revenue, cancellations, viewing behaviour, churn drivers and support.
Every chart is also saved to `reports/figures/`. All churn rates refer to the snapshot on **2026-06-30**
(24.9% of 8,000 customers have churned)."""),
    ("code", SETUP),
    ("code", '''from src.data_processing.cleaning import load_processed
t = load_processed()
f = pd.read_csv("../data/processed/customer_features.csv")
cust = t["customers"].merge(t["churn_labels"], on="customer_id")
pay = t["payments"].merge(t["subscriptions"][["subscription_id", "plan_id"]], on="subscription_id").merge(
    t["subscription_plans"][["plan_id", "plan_name"]], on="plan_id")
view = t["viewing_activity"].merge(t["content"][["content_id", "genre", "content_type"]], on="content_id")
tix = t["support_tickets"]
def churn_bar(ax, s, title, color=RED, fmt="{:.0%}"):
    s.plot.bar(ax=ax, color=color); ax.set_title(title); ax.set_ylabel("churn rate"); ax.set_xlabel("")
    ax.axhline(cust.churned.mean(), ls="--", c="grey", lw=1); ax.tick_params(axis="x", rotation=0)
    for i, v in enumerate(s.values): ax.text(i, v + 0.005, fmt.format(v), ha="center", fontsize=9)
print(f"{len(cust):,} customers, churn rate {cust.churned.mean():.2%}")'''),
    ("md", "## A. Who the customers are"),
    ("code", '''fig, ax = plt.subplots(figsize=(10, 4))
cust.country.value_counts().plot.bar(ax=ax, color=RED); ax.set_title("1. Customers by country"); ax.set_ylabel("customers")
save(fig, "eda_01_customers_by_country.png");'''),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
sns.histplot(cust.age.dropna(), bins=40, ax=ax[0], color=RED); ax[0].set_title("2. Age distribution (cleaned)")
cust.acquisition_channel.value_counts().sort_values().plot.barh(ax=ax[1], color=BLACK); ax[1].set_title("3. Acquisition channel")
plt.tight_layout(); save(fig, "eda_02_03_age_channel.png");'''),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
cust.customer_segment.value_counts().plot.pie(ax=ax[0], autopct="%1.0f%%", ylabel=""); ax[0].set_title("4. Account type")
pd.crosstab(cust.registration_date.dt.year, cust.acquisition_channel).plot(ax=ax[1], marker="o", legend=False)
ax[1].set_title("5. Sign-ups per year by channel"); ax[1].set_xlabel("")
plt.tight_layout(); save(fig, "eda_04_05_segment_signups.png");'''),
    ("md", """US (1,449) and India (1,251) are the largest markets; 409 customers (5%) have no country recorded. Median age is
32 (IQR 25-40). Organic Search brings the most customers, and sign-ups are spread evenly across years."""),
    ("md", "## B. Plans and revenue"),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
f.current_plan.value_counts().reindex(["Basic", "Standard", "Premium"]).plot.bar(ax=ax[0], color=[BLACK, RED, "#B81D24"])
ax[0].set_title("6. Customers by current plan"); ax[0].tick_params(axis="x", rotation=0)
rev = pay[pay.payment_status == "Success"].groupby("plan_name").amount.sum().reindex(["Basic", "Standard", "Premium"])
rev.plot.pie(ax=ax[1], autopct="%1.0f%%", ylabel="", colors=[BLACK, RED, "#B81D24"]); ax[1].set_title("7. Revenue mix (successful payments)")
plt.tight_layout(); save(fig, "eda_06_07_plans_revenue.png");'''),
    ("code", '''m = pay[pay.payment_status == "Success"].assign(month=lambda d: d.payment_date.dt.to_period("M").dt.to_timestamp())
fig, ax = plt.subplots(figsize=(11, 3.8))
m.groupby(["month", "plan_name"]).amount.sum().unstack()[["Basic", "Standard", "Premium"]].plot.area(
    ax=ax, alpha=0.9, color=["#8E8E93", RED, BLACK])
ax.set_title("8. Monthly billed revenue by plan (billing data ends May 2026)"); ax.set_ylabel("USD"); ax.set_xlabel("")
save(fig, "eda_08_revenue_trend.png");'''),
    ("md", """Basic is the largest plan by customers (42%) but the smallest by revenue (23%); Standard brings 43% of revenue
and Premium 34%. Billed revenue grows with the customer base and then plateaus at about $17k a month. That plateau is a
property of this dataset: billing history covers each customer's first 15 cycles."""),
    ("md", "## C. Cancellations over time"),
    ("code", '''sub = t["subscriptions"]; canc = sub[sub.subscription_status == "Cancelled"].merge(t["subscription_plans"][["plan_id", "plan_name"]])
canc = canc.assign(month=canc.cancellation_date.dt.to_period("M").dt.to_timestamp())
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
canc.groupby("month").size().plot(ax=ax[0], marker="o", color=RED); ax[0].set_title("9. Cancellations per month"); ax[0].set_xlabel("")
canc.groupby(["month", "plan_name"]).size().unstack().plot(ax=ax[1], marker="o"); ax[1].set_title("10. Cancellations per month by plan"); ax[1].set_xlabel("")
plt.tight_layout(); save(fig, "eda_09_10_cancellations.png");'''),
    ("md", """All cancellations fall between October 2025 and June 2026. They rise from 611 in Q4 2025 to 724 in Q2 2026, and
the Basic plan accounts for the largest share each month."""),
    ("md", "## D. Viewing behaviour"),
    ("code", '''fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
sns.histplot(view.watch_duration_minutes, bins=60, ax=ax[0], color=RED); ax[0].set_title("11. Watch minutes per session")
sns.histplot(view.completion_percentage, bins=40, ax=ax[1], color=BLACK); ax[1].set_title("12. Completion %")
view.groupby("device_type").watch_duration_minutes.sum().sort_values().plot.barh(ax=ax[2], color=RED); ax[2].set_title("13. Minutes by device")
plt.tight_layout(); save(fig, "eda_11_12_13_viewing.png");'''),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(13, 4))
view.groupby("genre").watch_duration_minutes.sum().sort_values().plot.barh(ax=ax[0], color=BLACK); ax[0].set_title("14. Minutes by genre")
vm = view.assign(month=view.viewing_date.dt.to_period("M").dt.to_timestamp()).merge(t["churn_labels"][["customer_id", "churned"]])
vm.groupby(["month", "churned"]).customer_id.nunique().unstack().rename(columns={0: "active", 1: "churned"}).plot(ax=ax[1], marker="o")
ax[1].set_title("15. Monthly viewers, by eventual churn status"); ax[1].set_xlabel("")
plt.tight_layout(); save(fig, "eda_14_15_genre_viewers.png");'''),
    ("md", """The median session is 48 minutes with 71% completion. Smart TV (38% of minutes) and Mobile (30%) dominate.
Viewing roughly doubles in May-June 2026, almost entirely among customers who stay. This seasonal surge matters for the
leakage audit in notebook 04."""),
    ("md", "## E. What goes with churn"),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
churn_bar(ax[0], cust.groupby("country").churned.mean().sort_values(ascending=False).head(10), "16. Highest-churn countries")
ax[0].tick_params(axis="x", rotation=45)
churn_bar(ax[1], f.groupby("current_plan").churned.mean().reindex(["Basic", "Standard", "Premium"]), "17. Churn by current plan")
plt.tight_layout(); save(fig, "eda_16_17_churn_country_plan.png");'''),
    ("code", '''f["tenure_bucket"] = pd.cut(f.customer_tenure_days, [0, 365, 730, 1460, 2190, 3000], labels=["<1y", "1-2y", "2-4y", "4-6y", "6y+"])
f["engagement_tier"] = pd.qcut(f.engagement_score, 4, labels=["Low", "Mid-low", "Mid-high", "High"])
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
churn_bar(ax[0], f.groupby("tenure_bucket", observed=True).churned.mean(), "18. Churn by tenure")
churn_bar(ax[1], f.groupby("engagement_tier", observed=True).churned.mean(), "19. Churn by engagement tier")
plt.tight_layout(); save(fig, "eda_18_19_churn_tenure_engagement.png");'''),
    ("code", '''f["failed_bucket"] = pd.cut(f.failed_payment_count, [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
f["ticket_bucket"] = pd.cut(f.support_ticket_count, [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
churn_bar(ax[0], f.groupby("failed_bucket", observed=True).churned.mean(), "20. Churn by failed payments")
churn_bar(ax[1], f.groupby("ticket_bucket", observed=True).churned.mean(), "21. Churn by support tickets")
plt.tight_layout(); save(fig, "eda_20_21_churn_payments_tickets.png");'''),
    ("md", """These are the clearest churn signals in the data:
- **Payment failures:** customers with no failed payment churn at 20%, those with three or more at 41%.
- **Engagement:** the lowest engagement quartile churns at 32%, the highest at 17%. The 18% of customers with no viewing
  in the last 90 days churn at 35%.
- **Tenure:** churn falls from 29% in the first year to 22% after six years.
- **Support:** three or more tickets go with 35% churn.
- **Plan and country** matter less: Basic 26% vs Premium 22%; countries range from 21% to 30%."""),
    ("md", "## F. Support"),
    ("code", '''tk = tix.dropna(subset=["ticket_date"]).assign(quarter=lambda d: d.ticket_date.dt.to_period("Q").astype(str))
tk = tk[tk.quarter >= "2024Q1"]
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
tk.groupby(["quarter", "issue_category"]).size().unstack().plot.bar(stacked=True, ax=ax[0]); ax[0].set_title("22. Tickets per quarter by category")
ax[0].legend(fontsize=7); ax[0].set_xlabel("")
tk.groupby("quarter").resolution_time_hours.median().plot(ax=ax[1], marker="o", color=RED); ax[1].set_title("23. Median resolution time (hours)"); ax[1].set_xlabel("")
plt.tight_layout(); save(fig, "eda_22_23_ticket_trends.png");'''),
    ("code", '''cat = tix.groupby("issue_category").agg(tickets=("ticket_id", "size"), avg_csat=("customer_satisfaction_score", "mean"))
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(cat.tickets, cat.avg_csat, s=cat.tickets / 4, color=RED, alpha=0.7)
for name, r in cat.iterrows(): ax.annotate(name, (r.tickets, r.avg_csat), xytext=(5, 5), textcoords="offset points", fontsize=9)
ax.set_xlabel("tickets"); ax.set_ylabel("average CSAT (1-5)"); ax.set_title("24. Complaint volume vs satisfaction")
save(fig, "eda_24_complaints_vs_csat.png")
cat.round(2)'''),
    ("md", """Ticket volume more than doubles from 354 in Q1 2025 to 853 in Q2 2026. Billing & Payments is both the largest
category (1,709 tickets) and the worst rated (CSAT 2.98), followed by Streaming Quality (3.04). Other categories average
about 3.5. Fixing billing complaints is the clearest support lever, and it ties directly to the payment-failure churn
signal above."""),
    ("code", '''num = f.select_dtypes("number").drop(columns=["churned"])
corr = num.corrwith(f.churned).sort_values()
fig, ax = plt.subplots(figsize=(8, 8))
corr.plot.barh(ax=ax, color=[RED if v > 0 else BLACK for v in corr]); ax.set_title("25. Correlation of each feature with churn")
save(fig, "eda_25_feature_correlation.png");'''),
    ("md", """No single feature correlates with churn above |0.16|. That is consistent with the dictionary's note that churn
is "intentionally noisy", so model performance will be modest whatever algorithm is used."""),
]

# ---------------------------------------------------------------- 03 features
NB03 = [
    ("md", """# 03 · Feature engineering

One row per customer, built by `src/features/build_features.py` as of the snapshot date 2026-06-30.

**Excluded on purpose** (they encode the outcome): `subscription_status`, `subscription_end_date`, `cancellation_date`,
`cancellation_reason`, `churn_date`, `churn_reason` and the cleaning flag `after_cancellation`."""),
    ("code", SETUP),
    ("code", '''from src.data_processing.cleaning import load_processed
from src.features.build_features import build_customer_features, feature_columns, save_features, LEAKY_COLUMNS
t = load_processed()
f = build_customer_features(t)
save_features(f)
num, cat = feature_columns()
print(f.shape, "|", len(num), "numeric +", len(cat), "categorical model inputs")
assert not (set(num) | set(cat)) & LEAKY_COLUMNS
f.head(3)'''),
    ("md", """## Required features (PRD 9.2)

| PRD feature | Column | Definition |
|---|---|---|
| customer_tenure_days | `customer_tenure_days` | days from registration to 2026-06-30 |
| avg_watch_time_per_session | `avg_watch_time_per_session` | mean watch minutes per session |
| monthly_watch_time_trend | `monthly_watch_time_trend` | slope (minutes/month) of the last 6 monthly totals, empty months = 0 |
| days_since_last_activity | `days_since_last_activity` | days since last viewing (365 if none) |
| login_frequency | `login_frequency` | sessions per month with any viewing |
| support_ticket_count | `support_ticket_count` | tickets raised |
| avg_customer_satisfaction | `avg_customer_satisfaction` | mean CSAT of surveyed tickets |
| failed_payment_count / rate | `failed_payment_count`, `failed_payment_rate` | failed payments and share of all payments |
| plan_changes | `plan_changes` | subscription segments - 1 |
| engagement_score | `engagement_score` | 0-100: 40% recency + 30% frequency + 30% depth (percentile ranks) |
| customer_lifetime_value | `customer_lifetime_value` | sum of successful payments (CLV target, not a churn input) |
| churn_risk_score | `customer_scores.churn_probability` | added after training (notebook 04) |

## Additional features found during EDA

| Feature | Why |
|---|---|
| `watch_minutes_last_30d`, `watch_minutes_last_90d` | recent viewing separates churners best (EDA chart 19) |
| `recent_vs_prior_ratio` | last 3 months vs the 3 before: captures a decline even for heavy viewers |
| `consecutive_decline_months` | number of month-over-month drops ending in the latest month |
| `failed_payments_last_90d` | recent billing trouble |
| `open_ticket_count`, `billing_ticket_count`, `low_csat_tickets` | unresolved, billing and badly rated contacts (EDA chart 24) |
| `negative_feedback_count`, `avg_feedback_rating` | voice of the customer, using rating-validated sentiment |
| `distinct_devices`, `mobile_share`, `distinct_genres` | breadth of usage |"""),
    ("code", '''f[num].describe().T.round(2)'''),
    ("code", '''from sklearn.metrics import roc_auc_score
auc = {}
for c in num:
    z = f[c].fillna(f[c].median()); a = roc_auc_score(f.churned, z); auc[c] = (max(a, 1 - a), "+" if a > 0.5 else "-")
auc = pd.DataFrame(auc, index=["single_feature_auc", "direction"]).T.sort_values("single_feature_auc", ascending=False)
fig, ax = plt.subplots(figsize=(8, 8))
auc.single_feature_auc.astype(float).sort_values().plot.barh(ax=ax, color=RED); ax.axvline(0.5, c="grey", ls="--")
ax.set_title("ROC-AUC of each feature on its own (0.5 = no signal)"); ax.set_xlim(0.48, 0.66)
save(fig, "fe_single_feature_auc.png")
auc.head(10)'''),
    ("md", """Recent viewing (last 90 days and the 6-month trend), recency and the payment failure rate carry the most
signal, though each is weak on its own (AUC ≤ 0.62). The model has to combine many weak signals."""),
    ("code", '''key = ["watch_minutes_last_90d", "monthly_watch_time_trend", "days_since_last_activity", "engagement_score",
       "failed_payment_rate", "support_ticket_count", "avg_customer_satisfaction", "customer_tenure_days",
       "monthly_price", "auto_renew", "churned"]
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(f[key].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax); ax.set_title("Correlation of key features")
save(fig, "fe_correlation.png");'''),
    ("md", """Engagement features are correlated with each other (recency, recent minutes, engagement score), so the
explainer groups them into one "viewing engagement" driver instead of crediting each separately."""),
]

# ---------------------------------------------------------------- 04 churn
NB04 = [
    ("md", """# 04 · Churn prediction

Train, compare, calibrate and evaluate the churn classifier (`src/models/churn.py`), choose a business-driven decision
threshold, and check honestly for leakage."""),
    ("code", SETUP),
    ("md", """## 1. Leakage audit: when is each customer observed?

The textbook guard against leakage is to cut each churner's history at their churn date. Here that backfires. Active
customers' windows end on 2026-06-30, so they include the May-June viewing surge, while churners' windows end earlier.
The model can then learn the calendar instead of behaviour. We compare three framings with the same features and model:"""),
    ("code", '''from src.data_processing.cleaning import load_processed
from src.models.leakage_audit import run_audit
t = load_processed()
audit = run_audit(t)
audit.round(3)'''),
    ("md", """- **B (cut at churn date)** scores highest, but in its windows active customers watched 118 minutes in their last
  60 days vs 69 for churners, purely because of *when* they were observed.
- **C (calendar-matched cut-offs)** removes that: in the 60 days before their cut-off, churners and active customers watch
  about the same (69 vs 65 minutes). ROC-AUC drops to **about 0.61**, driven by billing, support and tenure signals.
- **A (snapshot)** is the framing the dataset documents (the label is generated from behaviour over the same window). It
  is what we train on, but part of its engagement signal is churners watching less *after* they churn.

**Decision:** train on the snapshot framing, exclude every column that encodes the outcome, and report **ROC-AUC ≈ 0.61
as the conservative expectation for live use**."""),
    ("md", "## 2. Model comparison (5-fold CV on the training set)"),
    ("code", '''from src.features.build_features import load_features
from src.models.churn import train_churn_model
f = load_features()
art = train_churn_model(f, verbose=True)
art["comparison"].round(3)'''),
    ("md", """**Model choice.** Random Forest has the best mean ROC-AUC by 0.001, well inside one standard error (±0.007).
Under the one-standard-error rule we take the simplest model in that band: **Logistic Regression** (with class weights
for the 25% minority class). It is as accurate here, calibrates well, scores 8,000 customers instantly, and its behaviour
is easy to explain to a retention team. Gradient boosting (and XGBoost, when installed) is compared in the same loop."""),
    ("md", "## 3. Held-out test performance"),
    ("code", '''m, m50 = art["test_metrics"], art["test_metrics_050"]
pd.DataFrame({f"threshold {m['threshold']:.2f} (profit-optimal)": m, "threshold 0.50": m50}).drop("confusion_matrix").astype(float).round(3)'''),
    ("code", '''from sklearn.metrics import ConfusionMatrixDisplay
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].plot(art["roc"]["fpr"], art["roc"]["tpr"], color=RED); ax[0].plot([0, 1], [0, 1], "--", c="grey")
ax[0].set_title(f"ROC curve (AUC {m['roc_auc']:.3f})"); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
ax[1].plot(art["pr"]["recall"], art["pr"]["precision"], color=BLACK); ax[1].axhline(art["base_rate"], ls="--", c="grey")
ax[1].set_title(f"Precision-recall (AP {m['pr_auc']:.3f}; base rate {art['base_rate']:.2f})"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
ConfusionMatrixDisplay(np.array(m["confusion_matrix"]), display_labels=["stayed", "churned"]).plot(ax=ax[2], cmap="Reds", colorbar=False)
ax[2].set_title(f"Confusion matrix at threshold {m['threshold']:.2f}")
plt.tight_layout(); save(fig, "churn_curves.png");'''),
    ("md", """## 4. Choosing the threshold: precision vs recall in a retention context

A retention offer costs money whether or not the customer was really going to leave; a missed churner costs their
future revenue. With the default economics in `src/config.py` (offer cost $5, 30% of contacted churners saved, 6 months
of revenue per save), the expected profit of a threshold is:

`profit = Σ_flagged churners (0.30 × 6 × monthly price) − $5 × flagged customers`"""),
    ("code", '''curve = art["profit_curve_test"]
plot = curve[curve.threshold <= 0.6]   # beyond 0.6 fewer than 10 customers are flagged
fig, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(plot.threshold, plot.expected_profit, color=RED, lw=2, label="expected profit (test set)"); ax1.set_ylabel("USD")
ax1.axvline(art["threshold"], ls="--", c=BLACK); ax1.set_xlabel("decision threshold")
ax2 = ax1.twinx(); ax2.plot(plot.threshold, plot.precision, c="#4A90D9", label="precision"); ax2.plot(plot.threshold, plot.recall, c="#7ED321", label="recall")
ax2.set_ylabel("precision / recall"); fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.88)); ax1.set_title("Profit, precision and recall by threshold")
save(fig, "churn_profit_curve.png")
curve[curve.threshold.isin([0.15, 0.19, 0.25, 0.3, 0.35, 0.4, 0.5])].round(3)'''),
    ("md", """With cheap offers the profit-optimal threshold is low (≈0.19). The team contacts about 7 in 10 test customers,
catches 83% of churners and accepts that only about 30% of contacts would really have left. If offers are expensive (e.g.
a free month for everyone contacted), the optimum moves right towards higher precision. The threshold is a business
lever, so it is set from these numbers rather than fixed at 0.5.

For prioritisation the app uses **risk tiers** that do not depend on offer cost: **High** = at least 1.5x the average
churn probability, **Medium** = above average, **Low** = below."""),
    ("code", '''imp = art["importance"].head(15)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(imp.feature[::-1], imp.importance[::-1], xerr=imp["std"][::-1], color=RED)
ax.set_title("Permutation importance (drop in test ROC-AUC)"); save(fig, "churn_importance.png")
print(f"Top-decile lift: {art['lift_top_decile']:.2f}x the average churn rate")'''),
    ("md", "## 5. Explaining one customer"),
    ("code", '''from src.models.explain import explain_groups
row = f[f.customer_id == "CUST000625"]
explain_groups(art, row)[["group", "impact_pct_points", "direction", "evidence"]]'''),
    ("md", """Each customer is scored by the cross-validation fold model that never saw their outcome, so the scores in the
app are out-of-sample. The explanation substitutes whole behaviour groups with a typical customer's values and measures
how far the probability moves. That avoids the misleading individual effects of correlated viewing metrics. When `shap`
is installed, SHAP values give the feature-level view.

**Summary:** test ROC-AUC 0.65, PR-AUC 0.36 vs a 0.25 base rate, and 1.66x lift in the top decile. That is modest,
as expected from deliberately noisy labels, but useful for ranking who to contact first."""),
]

# ---------------------------------------------------------------- 05 segmentation
NB05 = [
    ("md", "# 05 · Customer segmentation (K-Means)\n\nSegments from engagement, billing, tenure and support signals (`src/models/segmentation.py`)."),
    ("code", SETUP),
    ("code", '''from src.features.build_features import load_features
from src.models.segmentation import train_segmentation, SEGMENT_FEATURES, elbow_k
f = load_features()
seg = train_segmentation(f)
print("inputs:", list(SEGMENT_FEATURES))
seg["k_table"].round(3)'''),
    ("code", '''kt = seg["k_table"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(kt.k, kt.inertia, marker="o", color=RED); ax[0].axvline(seg["elbow_k"], ls="--", c="grey"); ax[0].set_title("Elbow: inertia by K")
ax[1].plot(kt.k, kt.silhouette, marker="o", color=BLACK); ax[1].axvline(seg["k"], ls="--", c="grey"); ax[1].set_title("Silhouette by K")
for a in ax: a.set_xlabel("K")
plt.tight_layout(); save(fig, "seg_elbow_silhouette.png");'''),
    ("md", """**Choosing K.** The elbow (kneedle method) is at **K = 4**. Silhouette is highest at K = 3 (0.26), but there
two-thirds of customers fall into one "mainstream" group, which is useless for targeting. K = 4 keeps a reasonable
silhouette (0.18, typical for behavioural data, which forms gradients rather than separate blobs) and splits that group
by plan price, which is a real business difference."""),
    ("code", '''z = seg["centroids_z"].set_index("segment_name")
fig, ax = plt.subplots(figsize=(11, 3.6))
sns.heatmap(z, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax); ax.set_title("Segment centroids (standard deviations from the average customer)")
save(fig, "seg_profiles.png");'''),
    ("code", '''seg["summary"][["segment_id", "segment_name", "customers", "share", "churn_rate", "avg_clv", "description"]].round(3)'''),
    ("code", '''from sklearn.decomposition import PCA
from src.models.segmentation import assign_segments
Xs = seg["prep"].transform(f[seg["features"]]); xy = PCA(2, random_state=42).fit_transform(Xs)
lab = assign_segments(seg, f).segment_name
fig, ax = plt.subplots(figsize=(8, 6))
for name in lab.unique():
    m = (lab == name).values; ax.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.4, label=name)
ax.legend(markerscale=3); ax.set_title("Segments in 2-D (PCA of the scaled inputs)"); save(fig, "seg_pca.png");'''),
    ("md", """| Segment | What defines it | Business play |
|---|---|---|
| **At-Risk Low-Engagement** | barely watched in the last 90 days, inactive for months | re-engagement series; offers only for High-risk members |
| **Support-Frustrated** | many tickets, several rated 1-2 | service recovery, root-cause fixes for billing and streaming complaints |
| **Premium Regulars** | higher-priced plans, healthy recent viewing, lowest churn | protect and reward; avoid discounting healthy customers |
| **Price-Sensitive Regulars** | mostly Basic plan, healthy viewing, lowest lifetime value | value messaging, annual plans, ad-supported options |

The two problem segments (about 31% of customers) churn at 33%, against 19-23% for the healthy segments."""),
]

# ---------------------------------------------------------------- 06 clv
NB06 = [
    ("md", """# 06 · Customer lifetime value (regression)

Target: `customer_lifetime_value` = sum of successful payments. Payment-derived features are excluded because they come
from the same rows as the target."""),
    ("code", SETUP),
    ("code", '''from src.features.build_features import load_features
from src.models.clv import train_clv_model, clv_feature_columns
f = load_features()
clv = train_clv_model(f)
clv["comparison"].round(3)'''),
    ("code", '''m, b = clv["test_metrics"], clv["baseline"]
pd.DataFrame({"model (test)": m, "predict the mean": b}).T.round(3)'''),
    ("code", '''fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].scatter(clv["test_true"], clv["test_pred"], s=6, alpha=0.4, color=RED); lim = [0, max(clv["test_true"].max(), clv["test_pred"].max())]
ax[0].plot(lim, lim, "--", c="grey"); ax[0].set_xlabel("actual CLV"); ax[0].set_ylabel("predicted CLV"); ax[0].set_title("Predicted vs actual (test set)")
res = clv["test_pred"] - clv["test_true"]
sns.histplot(res, bins=60, ax=ax[1], color=BLACK); ax[1].set_title("Residuals (predicted - actual)")
plt.tight_layout(); save(fig, "clv_fit.png");'''),
    ("code", '''from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
num, cat = clv_feature_columns()
X_tr, X_te, y_tr, y_te = train_test_split(f[num + cat], f.customer_lifetime_value, test_size=0.2, random_state=42)
pi = permutation_importance(clv["model"], X_te, y_te, n_repeats=3, random_state=42, scoring="r2")
imp = pd.Series(pi.importances_mean, index=num + cat).sort_values().tail(10)
fig, ax = plt.subplots(figsize=(8, 4.5)); imp.plot.barh(ax=ax, color=RED); ax.set_title("Permutation importance (drop in R²)")
save(fig, "clv_importance.png");'''),
    ("md", """Lifetime value is almost entirely **plan price x tenure**. The model learns the price of each plan, how long the
customer has been billed, and that billing history in this dataset stops after 15 cycles (value saturates for
long-tenure customers). That is why R² is about 0.98. The result is honest, but it means CLV adds little beyond price and
tenure; the retention matrix therefore combines it with current price when ranking customer value."""),
    ("code", '''scores = pd.read_csv("../data/processed/customer_scores.csv")
scores.groupby("segment_name")[["clv_actual", "clv_predicted", "expected_revenue_12m", "revenue_at_risk_12m"]].mean().round(2)'''),
]

NOTEBOOKS = {
    "01_data_cleaning": NB01, "02_exploratory_analysis": NB02, "03_feature_engineering": NB03,
    "04_churn_prediction": NB04, "05_customer_segmentation": NB05, "06_clv_prediction": NB06,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(NOTEBOOKS)
    for n in names:
        print(f"Building {n} ...")
        print("  ->", build(n, NOTEBOOKS[n]))
