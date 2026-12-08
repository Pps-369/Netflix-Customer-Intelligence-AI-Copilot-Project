"""Copilot tests: the six capabilities in offline mode, and the LLM paths with a scripted fake LLM."""
from __future__ import annotations

import json
import unittest
import warnings

warnings.filterwarnings("ignore")

from src.database.connection import Database, set_db  # noqa: E402
from src.llm import client as llm_client  # noqa: E402
from src.llm import copilot, explainer, rag, reports, retention_agent, root_cause, text_to_sql  # noqa: E402
from src.llm.client import LLMResponse  # noqa: E402


class FakeLLM:
    """Returns scripted replies in order; records every prompt it received."""
    provider, model = "fake", "fake-1"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.last_error = None

    @property
    def available(self):
        return True

    def label(self):
        return "fake"

    def complete(self, system, messages, max_tokens=1200, temperature=0.0):
        self.prompts.append((system, messages))
        if not self.replies:
            return None
        return LLMResponse(self.replies.pop(0), "fake", "fake-1", 0.0)

    def complete_json(self, system, messages, max_tokens=1200):
        r = self.complete(system, messages, max_tokens)
        return None if r is None else llm_client.extract_json(r.text)


def offline():
    llm_client.set_llm(llm_client.LLMClient("offline"))


class CopilotOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_db(Database(url=""))
        offline()

    def test_routing(self):
        cases = {
            "What is the churn rate by plan?": "sql",
            "What are customers saying about payment failures?": "rag",
            "Why is CUST000625 at high risk?": "explain",
            "What should we do to retain CUST001982?": "retention",
            "Which retention actions should we prioritise?": "retention",
            "Why did churn increase in Germany in May 2026?": "root_cause",
            "Generate the monthly business report": "report",
        }
        for q, cap in cases.items():
            self.assertEqual(copilot.route(q), cap, q)

    def test_each_capability_answers(self):
        for q in ["What is the churn rate by plan?", "What are customers saying about buffering?",
                  "Why is CUST000625 at high risk?", "What should we do to retain CUST001982?",
                  "Why did churn increase in Germany in May 2026?", "Generate the quarterly business report"]:
            r = copilot.ask(q)
            self.assertEqual(r.status, "ok", q)
            self.assertTrue(r.text)

    def test_rag_counts_and_filters(self):
        s = rag.summarize("payment failed card declined")
        self.assertGreater(s["n_records"], 100)
        self.assertTrue(s["header"].startswith("Based on"))
        only = rag.summarize("payment failed card declined", source="ticket", country="India")
        self.assertTrue((only["retrieval"].records["source"] == "ticket").all())
        self.assertTrue((only["retrieval"].records["country"] == "India").all())

    def test_report_separates_facts_and_ai(self):
        r = reports.generate_report("monthly", "2026-05-31")
        md = r["markdown"]
        self.assertIn("Part 1 — Calculated facts", md)
        self.assertIn("Part 2 — AI interpretation", md)
        self.assertLess(md.index("Part 1"), md.index("Part 2"))

    def test_root_cause_scope(self):
        r = root_cause.analyze("Why did churn rise in Germany in March 2026?")
        self.assertEqual(r.country, "Germany")
        self.assertEqual(r.period.label, "March 2026")
        self.assertEqual(r.previous.label, "February 2026")
        self.assertEqual(set(r.evidence["step"].str[:1]), set("123456"))

    def test_explainer_unknown_customer(self):
        self.assertFalse(explainer.explain("CUST999999").found)

    def test_retention_churned_customer(self):
        p = retention_agent.plan_for_customer("CUST000003")   # churned in the data
        self.assertEqual(p.decision["action"], "Win-back (already churned)")


class CopilotWithLLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_db(Database(url=""))

    def tearDown(self):
        offline()

    def test_self_correction_after_bad_column(self):
        bad = json.dumps({"sql": "SELECT plan, AVG(churn) AS r FROM customers GROUP BY plan", "chart": {"type": "bar"}})
        good = json.dumps({"sql": "SELECT country, COUNT(*) AS customers FROM customers GROUP BY country "
                                  "ORDER BY customers DESC", "chart": {"type": "bar", "x": "country", "y": "customers"}})
        fake = FakeLLM([bad, good, "United States has the most customers (1449)."])
        llm_client.set_llm(fake)
        a = text_to_sql.ask("Which country has the most customers?")
        self.assertEqual(a.status, "ok")
        self.assertEqual(a.attempts, 2)
        self.assertIn("rejected by the validator", json.dumps(fake.prompts[1][1]))
        self.assertIn("1449", a.answer)

    def test_destructive_sql_never_runs(self):
        fake = FakeLLM([json.dumps({"sql": "DELETE FROM customers"}), json.dumps({"sql": "DROP TABLE customers"})])
        llm_client.set_llm(fake)
        a = text_to_sql.ask("Delete all customers")
        self.assertEqual(a.status, "blocked")
        n = Database(url="").scalar("SELECT COUNT(*) FROM customers")
        self.assertEqual(int(n), 8000)

    def test_invented_numbers_rejected(self):
        sql = json.dumps({"sql": "SELECT COUNT(*) AS customers FROM customers"})
        fake = FakeLLM([sql, "There are 9,999 customers."])
        llm_client.set_llm(fake)
        a = text_to_sql.ask("How many customers?")
        self.assertNotIn("9,999", a.answer.split("*(")[0])
        self.assertIn("8,000", a.answer)

    def test_audit_log_written(self):
        from src.llm.audit import read_log
        fake = FakeLLM([json.dumps({"sql": "SELECT COUNT(*) AS n FROM churn_labels"}), "There are 8000 labels."])
        llm_client.set_llm(fake)
        text_to_sql.ask("How many churn labels are there?")
        last = read_log(1).iloc[0]
        self.assertEqual(last["capability"], "text_to_sql")
        self.assertEqual(last["question"], "How many churn labels are there?")
        self.assertIn("churn_labels", last["sql"])

    def test_root_cause_llm_numbers_checked(self):
        fake = FakeLLM(["Churn tripled to 99.9% because of a price rise."])
        llm_client.set_llm(fake)
        r = root_cause.analyze("Why did churn change in Germany in May 2026?")
        self.assertNotIn("99.9", r.narrative)
        self.assertIn("unverified", r.mode)

    def test_router_uses_llm_for_ambiguous(self):
        llm_client.set_llm(FakeLLM(["rag"]))
        self.assertEqual(copilot.route("Tell me about our biggest pain point"), "rag")


if __name__ == "__main__":
    unittest.main()
