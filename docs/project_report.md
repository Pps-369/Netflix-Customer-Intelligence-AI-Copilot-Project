# Final project report — Netflix Customer Intelligence, Churn Prediction & AI Analytics Copilot

*Snapshot date of the data: 30 June 2026. All figures below come from the code in this repository and can be
reproduced with `python -m src.pipeline`.*

## 1. Summary

The platform answers the PRD's seven business questions as follows.

| Business question | Where it is answered | Short answer |
|---|---|---|
| Who is likely to cancel next? | Churn model → `customer_scores`, Churn Prediction page | 462 active customers are High risk (≥1.5x average churn probability), with $29.7k of the $226k 12-month revenue at risk |
| What signals precede cancellation? | EDA, feature AUCs, explainer | Payment failures (20% churn with none → 41% with 3+), falling or absent viewing (35% churn with no viewing in 90 days vs 23%), short tenure, poorly rated support |
| Which segments create value, which are fragile? | Segmentation + CLV | Premium Regulars: highest value ($237 avg CLV), lowest churn (19%). At-Risk Low-Engagement and Support-Frustrated: 33% churn |
| Which plans and countries churn most? | SQL Q21, Q30; Customer Analytics page | Basic 26.3% vs Premium 22.5%; South Korea 29.7%, Indonesia 27.4%, Germany 27.3% highest |
| Who is worth a retention offer? | Profit-optimal threshold + retention matrix | Contact customers with churn probability ≥ 0.19 under default economics; personal outreach only for high-risk, high-value customers (53) |
| What are customers complaining about? | RAG + Support Intelligence | Billing & Payments is the largest (1,709 tickets) and worst-rated (CSAT 2.98) category; ticket volume more than doubled from Q1 2025 to Q2 2026 |
| Can a manager ask in plain English? | AI Copilot page | Yes: six capabilities, with SQL shown, validated and logged, and AI numbers checked against query results |

## 2. Data cleaning (PRD §9.1)

Full log: [`reports/data_quality_report.md`](../reports/data_quality_report.md).

| Issue | Rows | Treatment |
|---|---:|---|
| Exact duplicate customers | 48 | dropped → 8,000 unique |
| Implausible ages (<13 or >100) | 21 | set missing; median imputed inside each training fold |
| Country spelled inconsistently | 1,035 | mapped to 20 canonical names; 409 missing → `Unknown` |
| Device spelled inconsistently | 10,285 | 5 canonical devices; 664 missing → `Unknown` |
| Session outliers (500-900 min) | 161 | capped at 300 min, flagged |
| Missing completion % | 531 | median for the content type, flagged |
| Invalid ticket dates (`2025-13-45`) | 61 | NULL + flag; ticket kept |
| Blank `payments.subscription_id` | 110,735 | matched by customer + date to the active segment: **100%** linked |
| Amounts > 3x price (data entry) | 430 | replaced by billed price, raw value kept |
| Sentiment labels contradicting rating | 263 | rating-based `sentiment_validated` used |
| CSAT blank (Pending/Escalated) | 1,528 | left NULL on purpose (never surveyed) |

## 3. Database and SQL (PRD §7-8)

`database/schema.sql` defines ten tables: the nine source tables plus `customer_scores` for model outputs. They have
primary and foreign keys and 17 indexes, and every cleaning correction is kept as a flag column. All 37 business
questions run on PostgreSQL 16 ([results](sql_results.md)). Every question uses a `params` CTE with the snapshot
date, so the answers don't depend on the day they are run. Highlights:

- **Q20 (cohorts):** every 2019-2025 cohort shows 100% 1/3/6-month retention, because all churn events happen between
  Oct 2025 and Jun 2026. This is a property of the synthetic data worth stating in an interview.
- **Q24:** monthly churn runs at 2.7-4.0% of the active base since October 2025.
- **Q29:** for the 40 customers with a price change and viewing on both sides, minutes per session moved 48.2 → 50.3
  (+4.5%). That is no measurable negative reaction, but the sample is small.
- **Q34:** downgraders churn at 26.6% and upgraders at 27.7%. Plan direction does not separate churn here.
- **Q37:** the composite health score (recency 30%, payment success 25%, CSAT 20%, tenure 15%, plan 10%) is also computed
  in Python, so the app and the SQL agree.

## 4. Exploratory analysis (PRD §10)

Twenty-five charts in [notebook 02](../notebooks/02_exploratory_analysis.ipynb), saved in `reports/figures/`:
- Basic is 42% of customers but 23% of revenue; Standard brings 43% and Premium 34%.
- Cancellations rose from 611 in Q4 2025 to 724 in Q2 2026.
- Viewing roughly doubled in May-June 2026, almost entirely among customers who stayed.
- The strongest single churn signals: failed payments, engagement quartile (32% vs 17%), tenure (29% in year one vs 22%
  after six years) and three or more support tickets (35%).
- No feature correlates with churn above |0.16|. The label is noisy by design.

## 5. Features (PRD §9.2)

All twelve required features are built, plus more than a dozen found during EDA (see
[notebook 03](../notebooks/03_feature_engineering.ipynb)), for 41 model inputs. Examples of the extras:
- recent watch minutes over 30 and 90 days, and a 3-month vs prior 3-month ratio;
- consecutive monthly declines;
- failed payments in the last 90 days;
- open, billing and poorly rated tickets;
- negative feedback;
- device and genre breadth.

The columns that encode the outcome (status, cancellation and churn fields) are excluded by an assertion in code.

## 6. Machine learning (PRD §11)

### 6.1 Churn classification

| Model (5-fold CV, training set) | ROC-AUC | ± sd | PR-AUC | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.656 | 0.015 | 0.369 | 0.431 |
| **Logistic Regression (selected)** | 0.655 | 0.018 | **0.381** | **0.435** |
| Gradient Boosting (HistGB) | 0.642 | 0.013 | 0.371 | 0.410 |

XGBoost is added to the comparison automatically when installed.

**Why logistic regression.** The difference from Random Forest (0.001) is far inside one standard error (0.007). Under
the one-standard-error rule the simplest model in that band is chosen. Here it also has the best PR-AUC and F1. It is
calibrated (sigmoid), scores 8,000 customers instantly and is easy to explain to a retention team.

**Held-out test set (1,600 customers):** ROC-AUC 0.647, PR-AUC 0.361 against a base rate of 0.25, and 1.66x lift in the
top decile.

**Imbalance and calibration.** Class weights handle the 25% minority class. The probabilities are then re-calibrated so
they can be multiplied by revenue.

**Precision vs recall for retention offers.** An offer costs money for every customer contacted. A missed churner costs
their future revenue. With the default economics (offer $5, 30% of contacted churners saved, 6 months of revenue per
save), expected profit peaks at a **threshold of 0.19**:

| Threshold | Flagged (of 1,600) | Precision | Recall | Expected profit |
|---:|---:|---:|---:|---:|
| 0.15 | 1,358 | 0.27 | 0.94 | $2,110 |
| **0.19** | 1,127 | 0.29 | 0.83 | **$2,257** |
| 0.30 | 468 | 0.38 | 0.44 | $1,495 |
| 0.50 | 25 | 0.44 | 0.03 | $86 |

Cheap offers favour recall: contact widely, accept that most contacts would have stayed. If the offer were a free month
for everyone contacted, the optimum would move towards precision. The economics are configurable in `.env`, and the
profit curve is shown in the app. Risk tiers used for prioritisation are independent of offer cost:
- **High:** churn probability at least 1.5x the base rate (≥ 0.37);
- **Medium:** above the base rate;
- **Low:** below it.

**Leakage audit.** Cutting churners' history at their churn date looks like the safe choice but leaks through the
calendar. Active customers are then observed through the May-June viewing surge.

| Framing (same features and model) | CV ROC-AUC |
|---|---:|
| A. Snapshot to 2026-06-30 (used, the dataset's documented framing) | 0.665 |
| B. Churners cut at churn date | 0.700 |
| C. Calendar-matched cut-offs (strictly point-in-time) | 0.613 |

In the 60 days before their cut-off, churners and active customers watch about the same (69 vs 65 minutes). So
**≈0.61 is the conservative estimate for live deployment**. The remaining signal comes from billing, support and tenure.

**Out-of-fold scoring.** Every stored churn probability comes from the cross-validation fold model that did not see that
customer's label. Scores for current customers are therefore not in-sample, and explanations use the same fold model.

### 6.2 Segmentation

K-Means on engagement, billing, tenure and support features, log-transformed and standardised. Inertia and silhouette
were computed for K = 2-10. The elbow (kneedle) is at K = 4 with silhouette 0.175. K = 3 has a higher silhouette (0.26)
but puts two-thirds of customers in one group.

| Segment | Customers | Churn | Avg CLV | Play |
|---|---:|---:|---:|---|
| Premium Regulars | 3,083 | 19.3% | $237 | protect & reward, no discounts |
| Price-Sensitive Regulars | 2,410 | 23.3% | $89 | value messaging, annual plans |
| At-Risk Low-Engagement | 1,487 | 33.4% | $187 | re-engagement series |
| Support-Frustrated | 1,020 | 33.1% | $170 | service recovery |

### 6.3 Customer lifetime value

| Model (5-fold CV) | MAE | RMSE | R² |
|---|---:|---:|---:|
| **Random Forest (selected)** | 10.42 | 14.51 | 0.976 |
| Gradient Boosting | 10.69 | 14.89 | 0.974 |
| Ridge regression | 25.10 | 36.16 | 0.849 |

The test set gives MAE $10.10, RMSE $13.79 and R² 0.978 (predicting the mean: RMSE $93.07). Payment-derived features
are excluded to avoid target leakage. CLV here is essentially plan price × billed tenure (capped at 15 cycles in the
data), which is why the fit is so strong.

## 7. AI Analytics Copilot (PRD §12)

| # | Capability | How it stays trustworthy |
|---|---|---|
| 1 | **Text-to-SQL** | One SELECT only; 32 write/admin keywords and dangerous functions blocked; every table and column checked against `schema.sql`; 500-row cap; 15 s timeout; one self-correction retry with the validator's or database's error; every question, SQL and status logged to `logs/copilot_audit.jsonl` |
| 2 | **RAG** | 11,166 ticket and review records embedded (sentence-transformers, or TF-IDF offline) in FAISS or a NumPy store; filters for source, country and dates; the summary states how many records it is based on |
| 3 | **Prediction explainer** | Probability and drivers from the customer's own fold model, grouped into six behaviour groups; facts pulled from the database (viewing change, failed payments, last ticket) |
| 4 | **Report generator** | Part 1: calculated facts with previous-period comparison and data-coverage notes. Part 2: AI interpretation; rejected if it contains a number not in Part 1 |
| 5 | **Root-cause agent** | Six fixed query steps (churn delta, engagement, support, payments, plan mix, stated reasons) → evidence table → narrative limited to evidence numbers |
| 6 | **Retention recommender** | Risk × value matrix plus signal-based tactics decide the action; the LLM only writes the rationale and outreach message |

The router uses keyword rules first and the LLM for ambiguous questions. Recent turns are kept so follow-up questions
work. Without an API key, a semantic layer of 26 metrics × 23 dimensions answers common questions and templates write
the text. Every capability works offline.

## 8. Application (PRD §13)

Seven Streamlit pages:
1. **Executive Dashboard:** KPIs, churn trend, MRR mix, risk tiers, top revenue at risk.
2. **Customer Analytics:** demographics, engagement, subscriptions, segments, with filters.
3. **Churn Prediction:** customer view with gauge, grouped drivers, AI explanation and retention plan; high-risk list
   with CSV export; portfolio plan; model performance and leakage audit.
4. **Customer Segmentation:** segment cards and plays, centroid heatmap, elbow/silhouette, CLV model.
5. **AI Copilot:** chat with SQL, tables, charts and an audit log.
6. **Support Intelligence:** RAG search with filters, ticket trends, sentiment.
7. **Automated Reports:** weekly/monthly/quarterly drafts with download, root-cause analysis, saved reports.

## 9. Testing

- 43 unit and integration tests cover cleaning rules, the SQL guard, the semantic layer, model integrity, out-of-fold
  scoring, grounding, all six copilot capabilities, and the LLM paths. A scripted fake LLM covers self-correction,
  blocked deletes, rejected invented numbers and audit logging.
- The 37 business questions run on PostgreSQL 16.
- 26 app-page scenarios execute every Streamlit page (filters, a churned customer, a bad customer id, each copilot
  capability, each report period). They passed on both SQLite and PostgreSQL.

## 10. Limitations and next steps

- **Synthetic, noisy labels.** Live performance should be expected near the conservative 0.61 ROC-AUC. Real deployment
  would retrain monthly on point-in-time snapshots and track calibration drift.
- **Truncated billing history.** It limits CLV realism. With full histories, a BG/NBD + Gamma-Gamma model would be a
  better CLV baseline.
- **Bonus extensions not built:** FastAPI backend, role-based views, anomaly alerts on daily metrics, a model-monitoring
  page. The code is structured so each can call the existing `src/` functions directly.
