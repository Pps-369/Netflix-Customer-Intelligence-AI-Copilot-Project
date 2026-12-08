# Netflix Customer Intelligence & AI Analytics Copilot

An end-to-end data science and analytics-engineering project modelled on a Netflix-style subscription business. It
takes nine messy CSVs through cleaning, a relational database and 37 SQL analyses to three machine-learning models.
On top sits an AI copilot (text-to-SQL, RAG, prediction explanations, reports, root-cause analysis and retention
recommendations), all inside a seven-page Streamlit app.

> Independent portfolio project on synthetic data. Not affiliated with Netflix.

![EDA: churn by failed payments and support tickets](reports/figures/eda_20_21_churn_payments_tickets.png)

## Results at a glance

| Area | Result |
|---|---|
| Data cleaning | 9 raw tables (~214k rows) → 8,000 unique customers; 100% of payments reconciled to a subscription; every rule logged ([data quality report](reports/data_quality_report.md)) |
| SQL | 37 business questions (joins → window functions → multi-CTE root-cause logic), all tested on PostgreSQL 16 ([answers](docs/sql_results.md)) |
| EDA | 25 charts across 6 notebooks ([figures](reports/figures)) |
| Churn model | Logistic Regression chosen by the one-standard-error rule over Random Forest and Gradient Boosting. Test ROC-AUC **0.647**, PR-AUC **0.361** (base rate 0.25), **1.66x** lift in the top decile. Profit-optimal threshold: recall 0.83 at precision 0.29 |
| Leakage audit | History cut at the churn date inflates ROC-AUC to 0.70; with calendar-matched cut-offs it is **0.61**, the conservative live estimate ([notebook 04](notebooks/04_churn_prediction.ipynb)) |
| Segmentation | K-Means, K = 4 by elbow + silhouette: At-Risk Low-Engagement (33% churn), Support-Frustrated (33%), Price-Sensitive Regulars (23%), Premium Regulars (19%) |
| Lifetime value | Random Forest regressor: test MAE **$10.10**, RMSE **$13.79**, R² **0.978** (predicting the mean: RMSE $93) |
| AI copilot | 6 capabilities; SQL guard blocks 16/16 attack queries; numbers in AI text are checked against query results; works fully offline |
| Tests | 43 unit/integration tests + 26 app-page scenarios, run on SQLite and PostgreSQL |

## Architecture

```
 data/raw (9 CSVs)
      │  src/data_processing/cleaning.py   dedupe · canonical countries/devices · outliers · invalid dates
      ▼                                    · payment→subscription reconciliation · sentiment validation
 data/processed  ──►  database/  (schema.sql: 10 tables, PKs/FKs, indexes)  ──►  PostgreSQL  (or SQLite fallback)
      │                                                         │
      ├─► src/features  (41 customer-level features)            ├─► 37 SQL business questions
      │        │                                                │
      │        ▼                                                ▼
      │   src/models: churn · segmentation · CLV ──► customer_scores table (risk, segment, value, action)
      │
      └─► src/llm/rag.py  vector index of 11,166 tickets + reviews
                │
                ▼
      src/llm/copilot.py — router over six capabilities
        1 text-to-SQL (validated, row-capped, timed out, audited)    4 report generator (facts | AI interpretation)
        2 RAG support intelligence (record counts cited)             5 root-cause agent (6 fixed query steps)
        3 prediction explainer (grouped drivers + DB facts)          6 retention recommender (rules + LLM copy)
                │
                ▼
      app/ — Streamlit: Executive Dashboard · Customer Analytics · Churn Prediction · Segmentation ·
                        AI Copilot · Support Intelligence · Automated Reports
```

## Quick start

Requires **Python 3.10+**.

```bash
# 1. get the code and create a virtual environment
cd netflix-customer-intelligence-ai-copilot
python -m venv .venv
# Windows:   .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. run the pipeline once (clean → database → features → models → scores → search index), about 3 minutes
python -m src.pipeline

# 3. open the app
streamlit run app/dashboard.py
```

With no extra setup, the project uses a **SQLite** database file (`data/netflix.db`) and the copilot runs in **offline
mode**. Both are optional upgrades, described next.

### Use PostgreSQL (recommended; required for the 37 SQL answers)

1. Install PostgreSQL and create a database: `createdb netflix` (or in pgAdmin: *Create → Database → netflix*).
2. Copy `.env.example` to `.env` and set
   `DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/netflix`
3. Re-run `python -m src.pipeline`. It creates the schema and loads every table into PostgreSQL.
4. Run the 37 business questions: `python -m database.run_business_questions` (writes `docs/sql_results.md`).
   You can also open `database/sql_business_questions.sql` in pgAdmin or DBeaver and run queries one at a time.

### Turn on the LLM

Put **one** of these in `.env`, then restart Streamlit:

```ini
ANTHROPIC_API_KEY=sk-ant-...          # Claude (default model: claude-sonnet-5-5; change with ANTHROPIC_MODEL)
# or
OPENAI_API_KEY=sk-...                 # OpenAI or any OpenAI-compatible endpoint (OPENAI_BASE_URL, OPENAI_MODEL)
# or, fully local and free
LLM_PROVIDER=ollama                   # needs `ollama pull llama3.1` and Ollama running
```

**Offline mode** (no key) is a real feature, not a placeholder:
- Text-to-SQL uses a built-in semantic layer of 26 metrics × 23 dimensions × filters, for example "churn rate by plan
  in India", "failed payments by month in 2025" or "list high risk customers in Germany".
- Summaries, explanations, reports and root-cause narratives come from templates filled with query results.
- With an LLM you get free-form questions, self-correcting SQL and written analysis.

### Run the tests

```bash
pip install pytest
pytest                      # or: python -m unittest discover -s tests -t .
```

The 37-question test runs when `DATABASE_URL` points at PostgreSQL.

### Rebuild the notebooks

`notebooks/` contains six executed notebooks. Open them in Jupyter, or rebuild them all with
`python -m tools.build_notebooks`, which also refreshes `reports/figures/`.

### Docker (optional)

```bash
docker build -t customer-intelligence .
docker run -p 8501:8501 --env-file .env customer-intelligence     # http://localhost:8501
```

## What's inside

```
├── app/                         Streamlit app: dashboard.py (home) + pages/1-6, ui.py (shared charts & data)
├── data/raw/                    the 9 CSVs as provided
├── data/processed/              cleaned tables, customer_features.csv, customer_scores.csv (generated)
├── database/
│   ├── schema.sql               10 tables with PKs, FKs, indexes (PostgreSQL; also runs on SQLite)
│   ├── sql_business_questions.sql   the 37 answers
│   ├── load_data.py             schema + bulk load
│   └── run_business_questions.py
├── docs/                        project_report.md, sql_results.md, source PRD/schema/dictionary documents
├── notebooks/                   01 cleaning · 02 EDA · 03 features · 04 churn · 05 segmentation · 06 CLV
├── src/
│   ├── config.py                paths, snapshot date, env settings, retention economics
│   ├── pipeline.py              one command, end to end
│   ├── data_processing/         cleaning + quality log
│   ├── database/                connection layer (PostgreSQL / SQLite, timeouts, dialect helpers)
│   ├── features/                customer-level feature table (+ leakage exclusions)
│   ├── analytics/               shared period metrics (dashboard, reports, root cause)
│   ├── models/                  churn, segmentation, CLV, explanations, retention rules, leakage audit
│   └── llm/                     client, SQL guard, semantic layer, text-to-SQL, RAG, explainer,
│                                reports, root cause, retention agent, grounding check, router, audit log
├── tests/                       unit, integration and app-page tests (+ fake Streamlit harness)
├── tools/                       notebook builder/executor
├── models/                      trained models + metrics JSON (generated)
├── reports/                     data quality report, figures, saved business reports
└── logs/copilot_audit.jsonl     every copilot question, generated SQL and status (generated)
```

## Key design decisions

- **Snapshot date, not today's date.** The data ends on 2026-06-30, so "active", "last 90 days" and "this month" are
  all measured from that date (`AS_OF_DATE` in `src/config.py`).
- **No label leakage.** `subscription_status`, cancellation and churn columns encode the outcome and are never features.
  Each customer's churn score comes from the cross-validation fold model that never saw their outcome. The leakage audit
  quantifies the remaining risk.
- **Business-driven threshold.** The churn cut-off maximises expected retention profit (offer cost, save rate, revenue at
  stake; configurable in `.env`). Risk tiers are relative to the base churn rate.
- **Correlated features explained together.** Explanations group the 17 viewing features into one "viewing engagement"
  driver, so explanations never read backwards.
- **AI is never the source of a number.** SQL is validated before it runs, every query is logged, and any AI-written
  sentence containing a number that is not in the query results is replaced by a template answer.

## Known limitations

- The data is synthetic. Churn was generated with deliberate noise, so model accuracy is modest by design.
- Billing history covers at most 15 cycles per customer. "Lifetime" value therefore saturates and is mostly price ×
  tenure, which explains the very high CLV R².
- Billing data ends 2026-05-31 and churn events start 2025-10-01; reports flag periods those sources don't cover.
- Ticket and review texts repeat 45 templates, so retrieval is near-exact; the RAG code is built for real free text.

## Resume bullets

- Built an end-to-end customer intelligence platform modelled on Netflix's subscription business: cleaned ~214k rows
  across 9 tables, designed a 10-table PostgreSQL schema, and answered 37 SQL business questions (CTEs, window
  functions, cohort retention).
- Trained and evaluated churn (logistic regression, top-decile lift 1.66x, profit-optimised threshold), K-Means
  segmentation (4 named segments) and CLV regression (R² 0.98) models. A leakage audit showed that point-in-time cut-offs
  inflate churn ROC-AUC from 0.61 to 0.70.
- Built an LLM analytics copilot (Claude/OpenAI/Ollama) with validated text-to-SQL, RAG over 11k support records,
  grouped model explanations, automated reports and a root-cause agent with numeric grounding checks, served through a
  seven-page Streamlit app with 69 automated tests and scenarios.
