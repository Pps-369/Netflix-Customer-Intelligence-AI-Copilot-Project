"""Capability 5 — root-cause analysis agent.

For a question like "why did churn increase in Germany last month?" the agent
runs a fixed, auditable sequence of queries:

  1. churn delta            (region and company-wide, this period vs previous)
  2. engagement             (active viewers, minutes per viewer)
  3. support signals        (tickets, CSAT, resolution time, top complaints)
  4. payment signals        (failure rate)
  5. plan mix               (churn rate by plan, share of churners by plan)
  6. stated churn reasons   (this period vs previous)

Each step's numbers go into an evidence table. The narrative may only use
numbers from that table (checked by src.llm.grounding); otherwise a rule-based
narrative ranks the signals by how much they moved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src import config
from src.analytics.metrics import Period, coverage_notes, make_period, period_metrics, top_breakdowns
from src.database.connection import Database, get_db
from src.llm.audit import log_event
from src.llm.client import get_llm
from src.llm.grounding import ungrounded_numbers
from src.llm.semantic import _find_country

MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
     "December"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})


@dataclass
class RCAResult:
    question: str
    country: str | None
    period: Period
    previous: Period
    steps: list[dict] = field(default_factory=list)
    evidence: pd.DataFrame | None = None
    narrative: str = ""
    mode: str = "offline"
    notes: list[str] = field(default_factory=list)


def parse_scope(question: str) -> tuple[str | None, Period]:
    """Country and month from the question; defaults: all regions, latest month in the data."""
    q = question.lower()
    country = _find_country(question)
    as_of = pd.Timestamp(config.AS_OF_DATE)
    month_end = as_of
    m = re.search(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b\s*(20\d\d)?", q)
    if m:
        mon = MONTHS[m.group(1)]
        year = int(m.group(2)) if m.group(2) else (as_of.year if mon <= as_of.month else as_of.year - 1)
        month_end = pd.Timestamp(year, mon, 1) + pd.offsets.MonthEnd(0)
    elif "last month" in q or "previous month" in q:
        month_end = as_of  # the last full month in the snapshot is June 2026
    return country, make_period("monthly", month_end.strftime("%Y-%m-%d"))


def _delta(cur, prev):
    if cur is None or prev in (None, 0):
        return None
    return round(100 * (cur - prev) / abs(prev), 1)


def analyze(question: str, country: str | None = None, month_end: str | None = None,
            db: Database | None = None) -> RCAResult:
    db = db or get_db()
    c2, period = parse_scope(question)
    country = country or c2
    if month_end:
        period = make_period("monthly", month_end)
    prev = period.previous("monthly")
    res = RCAResult(question, country, period, prev)
    res.notes = coverage_notes(period) + coverage_notes(prev)
    scope = country or "All regions"

    cur_r, prev_r = period_metrics(period, country, db), period_metrics(prev, country, db)
    cur_all, prev_all = period_metrics(period, None, db), period_metrics(prev, None, db)
    rows = []

    def add(step, metric, cur, prv, unit="", lower_is_better=False):
        d = _delta(cur, prv)
        if d is None:
            direction = None
        elif abs(d) < 1:
            direction = "flat"
        else:
            direction = "worse" if (d > 0) == lower_is_better else "better"
        rows.append({"step": step, "metric": metric, "this_period": cur, "previous_period": prv, "change_pct": d,
                     "unit": unit, "direction": direction})

    # 1 churn delta
    add("1. Churn", f"Churn rate % ({scope})", cur_r.get("churn_rate_pct"), prev_r.get("churn_rate_pct"), "%", True)
    add("1. Churn", f"Churned customers ({scope})", cur_r.get("churned"), prev_r.get("churned"), "", True)
    if country:
        add("1. Churn", "Churn rate % (all regions)", cur_all.get("churn_rate_pct"), prev_all.get("churn_rate_pct"), "%", True)
    # 2 engagement
    add("2. Engagement", "Active viewers", cur_r.get("active_viewers"), prev_r.get("active_viewers"))
    add("2. Engagement", "Minutes per viewer", cur_r.get("minutes_per_viewer"), prev_r.get("minutes_per_viewer"))
    # 3 support
    add("3. Support", "Support tickets", cur_r.get("tickets"), prev_r.get("tickets"), "", True)
    add("3. Support", "Average CSAT", cur_r.get("avg_csat"), prev_r.get("avg_csat"))
    add("3. Support", "Average resolution hours", cur_r.get("avg_resolution_hours"), prev_r.get("avg_resolution_hours"), "", True)
    # 4 payments
    add("4. Payments", "Payment failure rate %", cur_r.get("payment_failure_rate_pct"), prev_r.get("payment_failure_rate_pct"), "%", True)
    ev = pd.DataFrame(rows)
    # 5 plan mix + 6 reasons
    br_c, br_p = top_breakdowns(period, country, db), top_breakdowns(prev, country, db)
    plan = br_c["churn_by_plan"].merge(br_p["churn_by_plan"], on="plan_name", suffixes=("", "_prev"))
    for r in plan.itertuples():
        rows.append({"step": "5. Plan mix", "metric": f"{r.plan_name} churn rate %", "this_period": r.churn_rate_pct,
                     "previous_period": r.churn_rate_pct_prev, "change_pct": _delta(r.churn_rate_pct, r.churn_rate_pct_prev),
                     "unit": "%", "direction": None})
    reasons = br_c["churn_reasons"].merge(br_p["churn_reasons"], on="churn_reason", how="outer",
                                          suffixes=("", "_prev")).fillna(0)
    reasons["change"] = reasons["churned_customers"] - reasons["churned_customers_prev"]
    reasons = reasons.sort_values("churned_customers", ascending=False)
    for r in reasons.head(5).itertuples():
        rows.append({"step": "6. Churn reasons", "metric": f"'{r.churn_reason}' churners", "this_period": r.churned_customers,
                     "previous_period": r.churned_customers_prev, "change_pct": _delta(r.churned_customers, r.churned_customers_prev),
                     "unit": "", "direction": None})
    ev = pd.DataFrame(rows)
    for col in ("this_period", "previous_period"):
        ev[col] = pd.to_numeric(ev[col], errors="coerce").round(2)
    res.evidence = ev
    res.steps = [{"step": s, "rows": int((ev["step"] == s).sum())} for s in ev["step"].unique()]
    res.narrative = _template(res, ev, plan, reasons)

    llm = get_llm()
    if llm.available:
        system = ("You are a churn analyst. Explain the most likely drivers of the churn change using ONLY the evidence "
                  "table. Never state a number that is not in the table. Be explicit about uncertainty: this is "
                  "correlational evidence. 120-180 words, then one line starting 'Next check:' with a follow-up analysis.")
        user = (f"Question: {question}\nScope: {scope}; {period.label} vs {prev.label}\nData notes: {res.notes or 'none'}\n\n"
                f"Evidence:\n{ev.to_string(index=False)}")
        resp = llm.complete(system, user, max_tokens=600)
        if resp:
            bad = ungrounded_numbers(resp.text, [ev, {"a": period.label, "b": prev.label}])
            if not bad:
                res.narrative, res.mode = resp.text, f"llm:{resp.provider}"
            else:
                res.mode = "offline (LLM text contained unverified numbers)"
    log_event("root_cause", question=question, country=country, period=period.label, mode=res.mode)
    return res


def _fmt(v, unit=""):
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v:,.2f}{unit}" if isinstance(v, float) and v != int(v) else f"{v:,.0f}{unit}"


def _template(res: RCAResult, ev: pd.DataFrame, plan: pd.DataFrame, reasons: pd.DataFrame) -> str:
    scope = res.country or "all regions"
    ch = ev.iloc[0]
    if ch["change_pct"] is None or pd.isna(ch["change_pct"]):
        head = f"Churn in {scope} for {res.period.label} cannot be compared with {res.previous.label} (no data in one of the periods)."
    else:
        verb = "rose" if ch["change_pct"] > 0 else "fell" if ch["change_pct"] < 0 else "was unchanged"
        head = (f"In {scope}, the churn rate {verb} from {_fmt(ch['previous_period'], '%')} in {res.previous.label} to "
                f"{_fmt(ch['this_period'], '%')} in {res.period.label} ({ch['change_pct']:+.1f}%).")
    signals = ev[ev["step"].isin(["2. Engagement", "3. Support", "4. Payments"])].dropna(subset=["change_pct"])
    signals = signals.reindex(signals["change_pct"].abs().sort_values(ascending=False).index)
    lines = []
    for r in signals.head(3).itertuples():
        if abs(r.change_pct) < 3:
            continue
        lines.append(f"{r.metric} moved from {_fmt(r.previous_period, r.unit)} to {_fmt(r.this_period, r.unit)} "
                     f"({r.change_pct:+.1f}%)")
    body = (" The largest movements in the usual churn drivers: " + "; ".join(lines) + ".") if lines else \
        " Engagement, support and payment signals were broadly stable (none moved by 3% or more)."
    if len(plan) and plan["churn_rate_pct"].notna().any():
        top = plan.sort_values("churn_rate_pct", ascending=False).iloc[0]
        body += (f" By plan, {top['plan_name']} had the highest churn rate this month ({_fmt(top['churn_rate_pct'], '%')}, "
                 f"previously {_fmt(top['churn_rate_pct_prev'], '%')}).")
    if len(reasons):
        r = reasons.iloc[0]
        body += (f" The most cited reason was '{r['churn_reason']}' ({_fmt(r['churned_customers'])} customers, "
                 f"previously {_fmt(r['churned_customers_prev'])}).")
    caveat = " These are correlations across one month, not proof of cause."
    if res.notes:
        caveat += " Note: " + " ".join(res.notes)
    return head + body + caveat
