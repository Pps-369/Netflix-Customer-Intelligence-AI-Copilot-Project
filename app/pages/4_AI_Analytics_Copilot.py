"""AI Analytics Copilot — chat with the data (six capabilities behind one box)."""
import pandas as pd
import streamlit as st

import ui
from src.llm import copilot
from src.llm.audit import read_log
from src.llm.client import get_llm

ui.page("AI Analytics Copilot",
        "Ask in plain English. Every answer is computed from the database and models; generated SQL is shown and logged.")

EXAMPLES = {
    "Data question": ["What is the churn rate by plan?", "Monthly revenue trend", "Top 10 most watched titles",
                      "How many high-risk customers by country?", "Average CSAT by issue category"],
    "Support & feedback": ["What are customers saying about payment failures?", "What do customers complain about streaming quality?"],
    "Explain a customer": ["Why is CUST000625 at high risk?"],
    "Root cause": ["Why did churn increase in Germany in May 2026?"],
    "Retention": ["What should we do to retain CUST001982?", "Which retention actions should we prioritise?"],
    "Report": ["Generate the monthly business report"],
}

llm = get_llm()
if not llm.available:
    st.info("Running in **offline mode**: questions are matched to a built-in semantic layer (metrics x dimensions) "
            "and summaries use templates. Add an API key in `.env` for free-form questions and AI-written answers.")

with st.sidebar:
    st.markdown("#### Copilot")
    forced = st.selectbox("Capability", ["Auto-detect"] + list(copilot.CAPABILITIES.values()), key="cop_cap")
    if st.button("Clear conversation", key="cop_clear"):
        st.session_state["chat"] = []

if "chat" not in st.session_state:
    st.session_state["chat"] = []

with st.expander("Example questions", expanded=not st.session_state["chat"]):
    for group, qs in EXAMPLES.items():
        st.markdown(f"**{group}**")
        cols = st.columns(len(qs))
        for col, q in zip(cols, qs):
            if col.button(q, key=f"ex_{q}"):
                st.session_state["pending"] = q


def render(reply: dict) -> None:
    st.markdown(reply["text"])
    if reply.get("sql"):
        with st.expander("Generated SQL", expanded=False):
            st.code(reply["sql"], language="sql")
    for name, df in reply.get("tables", {}).items():
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            continue
        chart = reply.get("chart") or {}
        if chart.get("type") in ("bar", "line") and name == "Result" and chart.get("x") in df.columns \
                and chart.get("y") in df.columns:
            (ui.line if chart["type"] == "line" else ui.bar)(df, chart["x"], chart["y"], height=320)
        st.caption(name)
        ui.table(df, height=min(420, 38 + 35 * len(df)))
    if reply.get("chart", {}).get("data") is not None:
        ch = reply["chart"]
        ui.line(ch["data"], ch["x"], ch["y"], height=260, title="Watch minutes per month")
    if reply.get("report_md"):
        st.download_button("Download report (.md)", reply["report_md"].encode(), "report.md", "text/markdown",
                           key=f"dl_{len(st.session_state['chat'])}_{hash(reply['report_md']) % 10000}")
    st.caption(f"Capability: {copilot.CAPABILITIES.get(reply['capability'], reply['capability'])} · {reply['mode']}")


for turn in st.session_state["chat"]:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render(turn["reply"])

question = st.chat_input("Ask about customers, churn, revenue, complaints…")
question = question or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        cap = None if forced == "Auto-detect" else next(k for k, v in copilot.CAPABILITIES.items() if v == forced)
        history = [{"question": t["question"], "sql": t["reply"].get("sql")} for t in st.session_state["chat"]]
        with st.spinner("Working…"):
            r = copilot.ask(question, history=history, capability=cap)
        chart = dict(r.chart or {})
        reply = {"capability": r.capability, "text": r.text, "sql": r.sql, "tables": r.tables, "chart": chart,
                 "mode": r.mode, "report_md": r.extra.get("report", {}).get("markdown") if r.capability == "report" else None}
        if r.capability == "report":
            reply["text"] = r.extra["report"]["markdown"]
        render(reply)
    st.session_state["chat"].append({"question": question, "reply": reply})

with st.expander("Audit log (latest copilot actions)"):
    log = read_log(100)
    if log.empty:
        st.caption("No copilot activity yet.")
    else:
        keep = [c for c in ["ts", "capability", "question", "status", "mode", "rows", "sql", "error", "customer_id"]
                if c in log.columns]
        ui.table(log[keep], height=300)
