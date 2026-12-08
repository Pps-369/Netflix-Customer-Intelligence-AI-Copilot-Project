"""Automated Reports — weekly / monthly / quarterly drafts, plus root-cause analysis."""
import datetime as dt

import pandas as pd
import streamlit as st

import ui
from src import config
from src.data_processing.cleaning import CANONICAL_COUNTRIES
from src.llm import reports, root_cause

ui.page("Automated Reports", "Executive report drafts and root-cause analysis, generated from the database")

tab_rep, tab_rca, tab_saved = st.tabs(["Business report", "Root-cause analysis", "Saved reports"])

with tab_rep:
    c = st.columns([1, 1, 2])
    kind = c[0].selectbox("Period", ["monthly", "weekly", "quarterly"], key="rep_kind")
    end = c[1].date_input("Period ending", dt.date(2026, 6, 30), min_value=dt.date(2019, 3, 31),
                          max_value=dt.date(2026, 6, 30), key="rep_end")
    c[2].caption("Monthly and quarterly periods snap to the calendar month/quarter containing the chosen date. "
                 "Billing data ends 2026-05-31 and churn events start 2025-10-01.")
    if st.button("Generate report", type="primary", key="rep_go") or "report" not in st.session_state:
        with st.spinner("Pulling metrics and drafting…"):
            st.session_state["report"] = reports.generate_report(kind, str(end))
    r = st.session_state["report"]
    st.caption(f"Interpretation written by: {r['mode']}")
    st.markdown(r["markdown"])
    l, m = st.columns(2)
    l.download_button("Download (.md)", r["markdown"].encode(), f"{r['kind']}_report_{r['period'].end}.md",
                      "text/markdown", key="rep_dl")
    if m.button("Save to reports/ folder", key="rep_save"):
        st.success(f"Saved {reports.save_report(r)}")

with tab_rca:
    st.markdown("The agent runs six fixed steps — churn delta, engagement, support, payments, plan mix, stated "
                "reasons — and may only quote numbers that the queries returned.")
    c = st.columns(3)
    country = c[0].selectbox("Region", ["All regions"] + CANONICAL_COUNTRIES, index=6, key="rca_country")
    months = [f"2026-{m:02d}" for m in range(6, 0, -1)] + [f"2025-{m:02d}" for m in range(12, 9, -1)]
    month = c[1].selectbox("Month", months, index=1, key="rca_month")
    question = c[2].text_input("Question", f"Why did churn change in {country} in {month}?", key="rca_q")
    month_end = (pd.Timestamp(month + "-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    res = root_cause.analyze(question, country=None if country == "All regions" else country, month_end=month_end)
    st.markdown(f"**{res.period.label} vs {res.previous.label} · {res.country or 'All regions'}**")
    st.markdown(res.narrative)
    st.caption(f"Narrative: {res.mode}")
    ui.table(res.evidence, height=520)

with tab_saved:
    files = sorted(config.REPORTS_DIR.glob("*_report_*.md"), reverse=True)
    if not files:
        st.caption("No saved reports yet. Generate one and click 'Save to reports/ folder'.")
    for f in files:
        with st.expander(f.name):
            text = f.read_text(encoding="utf-8")
            st.markdown(text)
            st.download_button("Download", text.encode(), f.name, "text/markdown", key=f"dl_{f.name}")
