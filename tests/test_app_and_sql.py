"""App page smoke tests and (when PostgreSQL is reachable) the 37 business questions."""
from __future__ import annotations

import os
import sys
import unittest
import warnings

warnings.filterwarnings("ignore")


class TestAppPages(unittest.TestCase):
    """Every Streamlit page runs end to end (fake streamlit, real data, offline AI)."""

    @classmethod
    def setUpClass(cls):
        from src.database.connection import Database, set_db
        from src.llm import client
        set_db(Database(url=""))
        client.set_llm(client.LLMClient("offline"))
        cls._saved = sys.modules.get("streamlit")

    @classmethod
    def tearDownClass(cls):
        if cls._saved is not None:
            sys.modules["streamlit"] = cls._saved
        else:
            sys.modules.pop("streamlit", None)

    def test_all_scenarios(self):
        from tests.app_smoke import SCENARIOS, run_page
        for name, sc in SCENARIOS:
            with self.subTest(page=name, scenario=str(sc)[:60]):
                _, stopped = run_page(name, sc.get("overrides"), sc.get("pressed", ()), sc.get("chat"))
                self.assertEqual(stopped, sc.get("expect_stop", False))


@unittest.skipUnless(os.getenv("DATABASE_URL", "").startswith("postgres") or os.getenv("PSQL_CMD"),
                     "PostgreSQL not configured (set DATABASE_URL or PSQL_CMD)")
class TestBusinessQuestions(unittest.TestCase):
    def test_all_37_run(self):
        from database.run_business_questions import run_all
        if os.getenv("PSQL_CMD"):
            from tests.psql_backend import psql_runner
            runner = psql_runner()
        else:
            from src.database.connection import Database
            db = Database()
            runner = lambda sql: db.query(sql, timeout_s=120)  # noqa: E731
        stats, _ = run_all(runner)
        failed = [s for s in stats if not s["ok"]]
        self.assertEqual(failed, [])
        self.assertEqual(len(stats), 37)
        rows = {s["q"]: s["rows"] for s in stats}
        self.assertEqual(rows[3], 1)
        self.assertGreater(rows[28], 0, "Q28 needs customer_scores: run `python -m src.pipeline` first")


if __name__ == "__main__":
    unittest.main()
