"""Capability 4 — automated business report generator.

period (weekly / monthly / quarterly) -> metrics via SQL for this period and the
previous one -> an executive report in two clearly separated parts:

  1. Calculated facts — tables straight from the database.
  2. AI interpretation — executive summary, key findings, risks and
     recommendations written by the LLM (or a rule-based template offline).
     The interpretation is rejected if it contains a number that is not in the
     facts.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src import config
from src.analytics.metrics import Period, covered, coverage_notes, make_period, period_metrics, risk_snapshot, top_breakdowns
from src.database.connection import Database, get_db
from src.llm.audit import log_event
from src.llm.client import get_llm
from src.llm.grounding import ungrounded_numbers

KPI_ROWS = [
    ("Active customers (end of period)", "active_at_end", "{:,.0f}"),
    ("New customers", "new_customers", "{:,.0f}"),
    ("Churned customers", "churned", "{:,.0f}"),
    ("Churn rate (% of active at start)", "churn_rate_pct", "{:.2f}%"),
    ("MRR at period end (USD)", "mrr_at_end", "${:,.2f}"),
    ("Billed revenue (USD)", "billed_revenue", "${:,.2f}"),
    ("Payment failure rate", "payment_failure_rate_pct", "{:.2f}%"),
    ("Active viewers", "active_viewers", "{:,.0f}"),
    ("Watch minutes", "watch_minutes", "{:,.0f}"),
    ("Minutes per viewer", "minutes_per_viewer", "{:,.1f}"),
    ("Support tickets", "tickets", "{:,.0f}"),
    ("Average CSAT (1-5)", "avg_csat", "{:.2f}"),
    ("Average resolution (hours)", "avg_resolution_hours", "{:.1f}"),
    ("Negative feedback share", "negative_feedback_pct", "{:.1f}%"),
]
LOWER_IS_BETTER = {"churned", "churn_rate_pct", "payment_failure_rate_pct", "tickets", "avg_resolution_hours",
                   "negative_feedback_pct"}


def _fmt(fmt: str, v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return fmt.format(v)


def kpi_table(cur: dict, prev: dict, period: Period | None = None, previous: Period | None = None) -> pd.DataFrame:
    rows = []
    for label, key, fmt in KPI_ROWS:
        c, p = cur.get(key), prev.get(key)
        if period is not None and not covered(key, period):
            c = None          # source data does not cover the period: show "—", never a misleading 0
        if previous is not None and not covered(key, previous):
            p = None
        change = None
        if c is not None and p not in (None, 0):
            change = round(100 * (c - p) / abs(p), 1)
        signal = ""
        if change is not None and abs(change) >= 5:
            good = (change < 0) if key in LOWER_IS_BETTER else (change > 0)
            signal = "better" if good else "worse"
        rows.append({"metric": label, "key": key, "this_period": _fmt(fmt, c), "previous_period": _fmt(fmt, p),
                     "change_pct": change, "signal": signal, "value": c, "previous_value": p})
    return pd.DataFrame(rows)


def _template(kind: str, period: Period, kpis: pd.DataFrame, br: dict, risk: dict) -> dict:
    k = kpis.set_index("key")

    def line(key):
        r = k.loc[key]
        ch = "" if r["change_pct"] is None or pd.isna(r["change_pct"]) else f" ({r['change_pct']:+.1f}% vs previous)"
        return f"{r['metric']}: {r['this_period']}{ch}"

    worse = kpis[kpis["signal"] == "worse"]
    better = kpis[kpis["signal"] == "better"]
    summary = (f"In {period.label}, the business ended with {k.loc['active_at_end', 'this_period']} active customers. "
               f"{k.loc['churned', 'this_period']} customers churned, a churn rate of {k.loc['churn_rate_pct', 'this_period']}"
               + ("" if pd.isna(k.loc["churn_rate_pct", "change_pct"]) or k.loc["churn_rate_pct", "change_pct"] is None
                  else f" ({k.loc['churn_rate_pct', 'change_pct']:+.1f}% vs the previous period)") + ". "
               f"MRR at period end was {k.loc['mrr_at_end', 'this_period']}.")
    findings = [line(x) for x in ("churn_rate_pct", "mrr_at_end", "minutes_per_viewer", "avg_csat")]
    if len(br.get("top_complaints", [])):
        tc = br["top_complaints"].iloc[0]
        findings.append(f"Top complaint: {tc['issue_subcategory']} ({int(tc['tickets'])} tickets).")
    if len(br.get("churn_reasons", [])):
        cr = br["churn_reasons"].iloc[0]
        findings.append(f"Most common churn reason: {cr['churn_reason']} ({int(cr['churned_customers'])} customers).")
    risks = [f"{r.metric} moved the wrong way: {r.this_period} vs {r.previous_period} ({r.change_pct:+.1f}%)."
             for r in worse.itertuples()]
    if risk.get("high_risk_customers"):
        risks.append(f"{risk['high_risk_customers']:,.0f} active customers are High churn risk, with "
                     f"${risk['revenue_at_risk_12m']:,.2f} of 12-month revenue at risk across all active customers.")
    recs = []
    keys = set(worse["key"])
    if "churn_rate_pct" in keys or "churned" in keys:
        recs.append("Prioritise the High-risk list on the Churn Prediction page for retention outreach this week.")
    if "payment_failure_rate_pct" in keys:
        recs.append("Run a card-update campaign for customers with recent failed payments.")
    if {"avg_csat", "avg_resolution_hours", "tickets"} & keys:
        recs.append("Review staffing and scripts for the top complaint categories to bring CSAT back up.")
    if "minutes_per_viewer" in keys or "active_viewers" in keys:
        recs.append("Push personalised recommendations to customers whose viewing dropped.")
    if not recs:
        recs.append("Keep current retention programmes; no metric deteriorated by 5% or more.")
    return {"executive_summary": summary, "key_findings": findings,
            "risks": risks or ["No metric deteriorated by 5% or more."],
            "recommendations": recs, "positives": [f"{r.metric} improved ({r.change_pct:+.1f}%)." for r in better.itertuples()]}


SYSTEM = """You are the head of analytics writing an executive report for a streaming subscription business.
Use ONLY the numbers in the facts provided; do not compute new numbers. Be specific and concise.
Return JSON with keys: executive_summary (3-4 sentences), key_findings (3-5 bullet strings),
risks (2-3 bullet strings), recommendations (3 bullet strings, each an action)."""


def generate_report(kind: str = "monthly", end: str | None = None, db: Database | None = None) -> dict:
    db = db or get_db()
    period = make_period(kind, end)
    prev = period.previous(kind)
    cur_m, prev_m = period_metrics(period, db=db), period_metrics(prev, db=db)
    kpis = kpi_table(cur_m, prev_m, period, prev)
    br = top_breakdowns(period, db=db)
    risk = risk_snapshot(db)
    notes = coverage_notes(period) + [f"Previous period: {n}" for n in coverage_notes(prev)]
    interp = _template(kind, period, kpis, br, risk)
    mode = "offline"
    llm = get_llm()
    if llm.available:
        facts = kpis[["metric", "this_period", "previous_period", "change_pct"]].to_string(index=False)
        extra = "\n\n".join(f"{k}:\n{v.to_string(index=False)}" for k, v in br.items() if len(v))
        out = llm.complete_json(SYSTEM, f"Report: {kind} — {period.label} (previous: {prev.label})\n\nKPIs:\n{facts}\n\n"
                                         f"{extra}\n\nCurrent risk snapshot: {risk}\nData notes: {notes or 'none'}",
                                max_tokens=1200)
        if out and all(k in out for k in ("executive_summary", "key_findings", "risks", "recommendations")):
            text = " ".join([str(out["executive_summary"])] + [str(x) for k in ("key_findings", "risks", "recommendations")
                                                               for x in out[k]])
            evidence = [kpis[["this_period", "previous_period", "change_pct", "value", "previous_value"]], risk,
                        *br.values(), cur_m, prev_m]
            if not ungrounded_numbers(text, evidence):
                interp = {**interp, **{k: out[k] for k in ("executive_summary", "key_findings", "risks", "recommendations")}}
                mode = f"llm:{llm.provider}"
            else:
                mode = "offline (LLM text contained unverified numbers)"
    report = {"kind": kind, "period": period, "previous": prev, "kpis": kpis, "breakdowns": br, "risk": risk,
              "notes": notes, "interpretation": interp, "mode": mode,
              "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    report["markdown"] = to_markdown(report)
    log_event("report", kind=kind, period=period.label, mode=mode)
    return report


def to_markdown(r: dict) -> str:
    p, prev = r["period"], r["previous"]
    k = r["kpis"][["metric", "this_period", "previous_period", "change_pct", "signal"]].copy()
    k["change_pct"] = k["change_pct"].map(lambda v: "—" if v is None or pd.isna(v) else f"{v:+.1f}%")
    i = r["interpretation"]
    md = [f"# {r['kind'].capitalize()} business report — {p.label}", "",
          f"*Period {p.start} to {p.end}, compared with {prev.label} ({prev.start} to {prev.end}). "
          f"Generated {r['generated_at']}. Interpretation: {r['mode']}.*", "",
          "## Part 1 — Calculated facts (from the database)", "", k.to_markdown(index=False), ""]
    for name, title in (("top_complaints", "Top complaints"), ("churn_reasons", "Top churn reasons"),
                        ("churn_by_plan", "Churn by plan")):
        df = r["breakdowns"].get(name)
        if df is not None and len(df):
            md += [f"### {title}", "", df.to_markdown(index=False), ""]
    rk = r["risk"]
    if rk:
        md += ["### Current risk snapshot (model scores, all active customers)", "",
               f"- High-risk customers: {rk.get('high_risk_customers', 0):,.0f}",
               f"- Medium-risk customers: {rk.get('medium_risk_customers', 0):,.0f}",
               f"- 12-month revenue at risk: ${rk.get('revenue_at_risk_12m', 0):,.2f}", ""]
    if r["notes"]:
        md += ["### Data notes", ""] + [f"- {n}" for n in r["notes"]] + [""]
    md += ["## Part 2 — AI interpretation", "",
           "> Written from the facts above. Numbers in this section are checked against Part 1.", "",
           "### Executive summary", "", str(i["executive_summary"]), "",
           "### Key findings", ""] + [f"- {x}" for x in i["key_findings"]] + ["", "### Risks", ""] + \
         [f"- {x}" for x in i["risks"]] + ["", "### Recommendations", ""] + [f"- {x}" for x in i["recommendations"]]
    return "\n".join(md) + "\n"


def save_report(report: dict) -> str:
    name = f"{report['kind']}_report_{report['period'].end}.md"
    path = config.REPORTS_DIR / name
    path.write_text(report["markdown"], encoding="utf-8")
    return str(path)
