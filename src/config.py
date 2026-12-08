"""Project-wide settings: paths, the analysis date and environment variables.

Everything that other modules need to agree on lives here, so a change (for
example a new snapshot date) is made in exactly one place.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional: read a local .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:  # pragma: no cover - dotenv is optional
    pass

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = ROOT / "logs"
DATABASE_DIR = ROOT / "database"
VECTOR_DIR = DATA_DIR / "vector_store"

for _d in (PROCESSED_DIR, EXTERNAL_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR, VECTOR_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# The dataset is a snapshot. Its last recorded day is 2026-06-30, so "today",
# "last 90 days" and "currently active" are all measured from this date rather
# than from the computer's clock.
AS_OF_DATE = os.getenv("AS_OF_DATE", "2026-06-30")
RANDOM_SEED = 42

# Database: PostgreSQL when DATABASE_URL is set, otherwise a local SQLite file
# so the project runs with zero setup.
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SQLITE_PATH = Path(os.getenv("SQLITE_PATH", str(DATA_DIR / "netflix.db")))

# LLM provider: "anthropic", "openai", "ollama" or "offline".
# "auto" picks the first provider whose key is present, else offline mode.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# Text-to-SQL guard rails
SQL_ROW_LIMIT = int(os.getenv("SQL_ROW_LIMIT", "500"))
SQL_TIMEOUT_SECONDS = int(os.getenv("SQL_TIMEOUT_SECONDS", "15"))
AUDIT_LOG = LOGS_DIR / "copilot_audit.jsonl"

# Retention economics used to pick the churn decision threshold
# (see notebooks/04_churn_prediction.ipynb).
RETENTION_OFFER_COST = float(os.getenv("RETENTION_OFFER_COST", "5.0"))     # USD per offer sent
RETENTION_SAVE_RATE = float(os.getenv("RETENTION_SAVE_RATE", "0.30"))      # share of true churners an offer keeps
RETENTION_HORIZON_MONTHS = int(os.getenv("RETENTION_HORIZON_MONTHS", "6")) # revenue months a save is worth
