"""Copilot router: one chat box, six capabilities.

Routing uses the LLM when available (a one-word classification) and keyword
rules otherwise. Each capability returns a `CopilotReply` the UI can render:
text, optional SQL, tables, chart spec and an audit-friendly `capability` tag.
Conversation memory: recent turns are kept so follow-ups ("now by plan") work.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.llm import explainer, rag, reports, retention_agent, root_cause, text_to_sql
from src.llm.client import get_llm

CAPABILITIES = {
    "sql": "Data question (text-to-SQL)",
    "rag": "What customers are saying (support & feedback search)",
    "explain": "Explain a customer's churn prediction",
    "report": "Business report",
    "root_cause": "Root-cause analysis",
    "retention": "Retention recommendation",
}

CUST_RE = re.compile(r"\bcust\d{6}\b", re.I)


@dataclass
class CopilotReply:
    capability: str
    text: str
    sql: str | None = None
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    chart: dict = field(default_factory=dict)
    mode: str = "offline"
    status: str = "ok"
    extra: dict = field(default_factory=dict)


def route(question: str) -> str:
    q = question.lower()
    has_id = bool(CUST_RE.search(question))
    if has_id and re.search(r"\b(what should|recommend|retain|retention|offer|save|keep|action|outreach|next step)\b", q):
        return "retention"
    if has_id:
        return "explain"
    if re.search(r"\b(retention|retain|win[- ]back|save)\b", q) and \
            re.search(r"\b(action|actions|prioriti[sz]e|plan|strategy|strategies|campaign|offer|offers|should we|recommend)\b", q):
        return "retention"
    if re.search(r"\b(report|summary|summarise|summarize|recap|brief)\b", q) and \
            re.search(r"\b(week|weekly|month|monthly|quarter|quarterly|executive|business)\b", q):
        return "report"
    if re.search(r"\b(why|root cause|what caused|what drove|drivers? of|explain the (rise|increase|drop|spike))\b", q) and \
            re.search(r"\b(churn|cancel|attrition)\w*", q):
        return "root_cause"
    if re.search(r"\b(saying|say about|complain\w*|feedback|reviews?|themes?|pain points|frustrat\w*|tickets? about|"
                 r"what are customers|voice of)\b", q) and not re.search(r"\b(how many|count|number of|rate|average|avg|by)\b", q):
        return "rag"
    llm = get_llm()
    if llm.available:
        resp = llm.complete(
            "Classify the user's request for a customer-analytics copilot. Reply with exactly one word: "
            "sql (a question answered by querying numbers), rag (what customers say in tickets/feedback), "
            "report (periodic business report), root_cause (why a metric changed), "
            "explain (why a specific customer is at risk), retention (what to do to keep customers).",
            question, max_tokens=5)
        if resp:
            word = resp.text.strip().lower().split()[0].strip(".,")
            if word in CAPABILITIES:
                return word
    return "sql"


def ask(question: str, history: list[dict] | None = None, capability: str | None = None) -> CopilotReply:
    cap = capability or route(question)
    if cap == "explain":
        cid = CUST_RE.search(question)
        if not cid:
            return CopilotReply(cap, "Please include a customer id such as CUST000123.", status="error")
        e = explainer.explain(cid.group())
        if not e.found:
            return CopilotReply(cap, e.text, status="error")
        return CopilotReply(cap, e.text, tables={"Drivers by behaviour group": e.drivers[["group", "impact_pct_points", "direction", "evidence"]],
                                                 "Feature detail": e.feature_drivers[["label", "value", "typical", "impact", "direction"]]},
                            chart={"type": "line", "x": "month", "y": "minutes", "data": e.monthly_minutes},
                            mode=e.mode, extra={"facts": e.facts})
    if cap == "retention":
        cid = CUST_RE.search(question)
        if cid:
            p = retention_agent.plan_for_customer(cid.group())
            if not p.found:
                return CopilotReply(cap, p.rationale, status="error")
            tactics = "\n".join(f"- {t}" for t in p.decision.get("tactics", []))
            text = p.rationale + (f"\n\n**Tactics**\n{tactics}" if tactics else "") + f"\n\n**Suggested message**\n> {p.message}"
            return CopilotReply(cap, text, mode=p.mode, extra={"decision": p.decision})
        pf = retention_agent.portfolio()
        top = pf.iloc[0] if len(pf) else None
        text = ("Retention plan for active customers, grouped by recommended action (rules: churn risk x customer value)."
                + (f" Most urgent: **{top['recommended_action']}** for {int(top['customers'])} customers "
                   f"(${top['revenue_at_risk_12m']:,.2f} of 12-month revenue at risk)." if top is not None else ""))
        return CopilotReply(cap, text, tables={"Plan": pf})
    if cap == "rag":
        s = rag.summarize(question)
        tables = {k.replace("_", " ").capitalize(): v for k, v in s["evidence"].items()}
        return CopilotReply(cap, f"*{s['header']}*\n\n{s['summary']}", tables=tables, mode=s["mode"],
                            status="ok" if s["n_records"] else "empty")
    if cap == "report":
        q = question.lower()
        kind = "weekly" if "week" in q else "quarterly" if "quarter" in q else "monthly"
        r = reports.generate_report(kind)
        return CopilotReply(cap, r["markdown"], mode=r["mode"], extra={"report": r})
    if cap == "root_cause":
        r = root_cause.analyze(question)
        return CopilotReply(cap, r.narrative, tables={"Evidence": r.evidence}, mode=r.mode,
                            extra={"period": r.period.label, "previous": r.previous.label, "country": r.country})
    a = text_to_sql.ask(question, history=history)
    text = a.answer if a.status == "ok" else (a.error or "Something went wrong.")
    if a.truncated:
        text += f"\n\n*Showing the first {len(a.data):,} rows.*"
    if a.notes:
        text += "\n\n" + " ".join(f"*{n}*" for n in a.notes)
    return CopilotReply("sql", text, sql=a.sql, tables={"Result": a.data} if a.data is not None else {}, chart=a.chart,
                        mode=a.mode, status=a.status)
