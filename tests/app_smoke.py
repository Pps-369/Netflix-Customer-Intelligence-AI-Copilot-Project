"""Execute every Streamlit page with a fake `streamlit` module (see fake_streamlit.py).

    python -m tests.app_smoke            # SQLite
    PSQL_CMD="psql -d netflix" python -m tests.app_smoke --pg

Used by tests/test_app_pages.py as well.
"""
from __future__ import annotations

import runpy
import sys
import time
import traceback
from pathlib import Path

from tests.fake_streamlit import FakeStreamlit, StopPage

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PAGES = {
    "dashboard": APP / "dashboard.py",
    "customer_analytics": APP / "pages" / "1_Customer_Analytics.py",
    "churn_prediction": APP / "pages" / "2_Churn_Prediction.py",
    "segmentation": APP / "pages" / "3_Customer_Segmentation.py",
    "copilot": APP / "pages" / "4_AI_Analytics_Copilot.py",
    "support": APP / "pages" / "5_Support_Intelligence.py",
    "reports": APP / "pages" / "6_Automated_Reports.py",
}

SCENARIOS = [
    ("dashboard", {}),
    ("customer_analytics", {}),
    ("customer_analytics", {"overrides": {"ca_country": ["India"], "ca_plan": ["Basic"], "ca_status": "Active"}}),
    ("customer_analytics", {"overrides": {"ca_country": ["Japan"], "ca_status": "Churned"}}),
    ("churn_prediction", {}),
    ("churn_prediction", {"overrides": {"cp_typed": "CUST000123", "cp_tier": ["High", "Medium"], "cp_country": ["Germany"]}}),
    ("churn_prediction", {"overrides": {"cp_typed": "CUST000003"}}),                 # a churned customer
    ("churn_prediction", {"overrides": {"cp_typed": "CUST999999"}, "expect_stop": True}),
    ("segmentation", {}),
    ("copilot", {}),
    ("copilot", {"chat": "What is the churn rate by plan?"}),
    ("copilot", {"chat": "Monthly revenue trend"}),
    ("copilot", {"chat": "What are customers saying about payment failures?"}),
    ("copilot", {"chat": "Why is CUST000625 at high risk?"}),
    ("copilot", {"chat": "What should we do to retain CUST001982?"}),
    ("copilot", {"chat": "Which retention actions should we prioritise?"}),
    ("copilot", {"chat": "Why did churn increase in Germany in May 2026?"}),
    ("copilot", {"chat": "Generate the weekly business report"}),
    ("copilot", {"chat": "What's the meaning of life?"}),
    ("copilot", {"pressed": ["ex_Top 10 most watched titles"]}),
    ("support", {}),
    ("support", {"overrides": {"si_src": "ticket", "si_country": "India", "si_q": "buffering and streaming quality"}}),
    ("support", {"overrides": {"si_q": "zzzz qqqq"}}),
    ("reports", {}),
    ("reports", {"overrides": {"rep_kind": "weekly"}, "pressed": ["rep_go"]}),
    ("reports", {"overrides": {"rep_kind": "quarterly", "rca_country": "All regions", "rca_month": "2025-12"},
                 "pressed": ["rep_go", "rep_save"]}),
]


def run_page(name: str, overrides=None, pressed=(), chat=None) -> tuple[FakeStreamlit, bool]:
    fake = FakeStreamlit(overrides=overrides, pressed=pressed, chat=chat)
    sys.modules["streamlit"] = fake
    sys.modules.pop("ui", None)
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    stopped = False
    try:
        runpy.run_path(str(PAGES[name]), run_name="__main__")
    except StopPage:
        stopped = True
    return fake, stopped


def main(use_pg: bool = False) -> int:
    import warnings
    warnings.filterwarnings("ignore")
    if use_pg:
        import os
        from src.database.connection import set_db
        from tests.psql_backend import PsqlDatabase
        set_db(PsqlDatabase(os.environ["PSQL_CMD"]))
    failures = 0
    for name, sc in SCENARIOS:
        t0 = time.perf_counter()
        try:
            fake, stopped = run_page(name, sc.get("overrides"), sc.get("pressed", ()), sc.get("chat"))
            ok = stopped == sc.get("expect_stop", False)
            kinds = {}
            for c in fake.calls:
                kinds[c[0]] = kinds.get(c[0], 0) + 1
            outputs = {k: v for k, v in kinds.items() if k in ("metric", "dataframe", "plotly_chart", "bar_chart",
                                                                 "line_chart", "scatter_chart", "markdown", "error")}
            status = "OK " if ok else "BAD"
            failures += not ok
            print(f"{status} {name:20s} {time.perf_counter() - t0:5.1f}s {str(sc)[:70]:72s} {outputs}")
        except Exception:
            failures += 1
            print(f"ERR {name:20s} {sc}")
            traceback.print_exc()
    print(f"\n{len(SCENARIOS) - failures}/{len(SCENARIOS)} page scenarios passed")
    return failures


if __name__ == "__main__":
    sys.exit(main("--pg" in sys.argv))
