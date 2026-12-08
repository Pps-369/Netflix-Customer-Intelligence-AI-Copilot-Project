"""Support Intelligence — complaint search (RAG), sentiment and ticket trends."""
import datetime as dt

import streamlit as st

import ui
from src.llm import rag

ui.page("Support Intelligence", "What customers are saying, how support is performing, and what is changing")

db_d = ui.get_db().dialect
info = rag.index_info()
st.caption(f"Search index: {info['records']:,} records ({info['unique_texts']} distinct texts) · "
           f"embeddings: {info['embedder']} · vector store: {info['vector_store']}")

tab_search, tab_trends, tab_sent = st.tabs(["Complaint search", "Ticket trends", "Sentiment"])

with tab_search:
    q = st.text_input("What do you want to know?", "What are customers saying about payment failures?", key="si_q")
    c = st.columns(4)
    source = c[0].selectbox("Source", ["Both", "ticket", "feedback"], key="si_src")
    countries = ["All"] + sorted(ui.customers_frame()["country"].unique())
    country = c[1].selectbox("Country", countries, key="si_country")
    start = c[2].date_input("From", dt.date(2019, 1, 1), key="si_from")
    end = c[3].date_input("To", dt.date(2026, 6, 30), key="si_to")
    if q:
        with st.spinner("Searching…"):
            s = rag.summarize(q, source=None if source == "Both" else source,
                              country=None if country == "All" else country,
                              start=str(start), end=str(end))
        st.markdown(f"*{s['header']}*")
        st.markdown(s["summary"])
        st.caption(f"Summary: {s['mode']}")
        ev = s["evidence"]
        if ev:
            l, r = st.columns(2)
            with l:
                if "themes" in ev:
                    st.markdown("**Matched complaint texts**")
                    ui.table(ev["themes"])
                if "by_subcategory" in ev:
                    ui.table(ev["by_subcategory"])
            with r:
                if "by_month" in ev:
                    ui.bar(ev["by_month"], "month", "records", title="Matching records per month (last 12)", height=260)
                if "by_country" in ev:
                    ui.bar(ev["by_country"], "country", "records", title="Top countries", horizontal=True, height=260)
            with st.expander("Matching records"):
                rec = s["retrieval"].records.sort_values("date", ascending=False)
                ui.table(rec[["record_id", "source", "date", "customer_id", "country", "category", "subcategory",
                              "score", "sentiment", "churned", "text"]].head(300), height=360)

with tab_trends:
    t = ui.query(f"""
        SELECT {db_d.year_month('ticket_date')} AS month, issue_category, COUNT(*) AS tickets,
               ROUND(CAST(AVG(resolution_time_hours) AS NUMERIC), 1) AS avg_resolution_hours,
               ROUND(CAST(AVG(customer_satisfaction_score) AS NUMERIC), 2) AS avg_csat
        FROM support_tickets WHERE ticket_date >= '2024-07-01'
        GROUP BY {db_d.year_month('ticket_date')}, issue_category ORDER BY month""")
    ui.bar(t, "month", "tickets", color="issue_category", barmode="stack", title="Tickets per month by category", height=360)
    tot = ui.query(f"""
        SELECT {db_d.year_month('ticket_date')} AS month,
               ROUND(CAST(AVG(resolution_time_hours) AS NUMERIC), 1) AS avg_resolution_hours
        FROM support_tickets WHERE ticket_date >= '2024-07-01'
        GROUP BY {db_d.year_month('ticket_date')} ORDER BY month""")
    l, r = st.columns(2)
    with l:
        ui.line(tot, "month", "avg_resolution_hours", title="Average resolution time (hours)", height=280)
    with r:
        cat = ui.query("""
            SELECT issue_category, COUNT(*) AS tickets,
                   ROUND(CAST(AVG(customer_satisfaction_score) AS NUMERIC), 2) AS avg_csat,
                   ROUND(CAST(AVG(resolution_time_hours) AS NUMERIC), 1) AS avg_resolution_hours
            FROM support_tickets GROUP BY issue_category ORDER BY tickets DESC""")
        ui.bar(cat, "issue_category", "avg_csat", title="Average CSAT by complaint category", height=280)
    sub = ui.query("""
        SELECT t.issue_subcategory, t.issue_category, COUNT(*) AS tickets,
               ROUND(CAST(AVG(t.customer_satisfaction_score) AS NUMERIC), 2) AS avg_csat,
               ROUND(CAST(100.0 * AVG(CASE WHEN cl.churned THEN 1.0 ELSE 0 END) AS NUMERIC), 1) AS raiser_churn_rate_pct
        FROM support_tickets t JOIN churn_labels cl ON cl.customer_id = t.customer_id
        GROUP BY t.issue_subcategory, t.issue_category ORDER BY tickets DESC""")
    st.markdown("**Complaint types: volume, satisfaction and churn of the customers who raised them**")
    ui.table(sub, height=420)

with tab_sent:
    s = ui.query(f"""
        SELECT {db_d.year_month('feedback_date')} AS month, sentiment_validated AS sentiment, COUNT(*) AS entries
        FROM customer_feedback WHERE feedback_date >= '2024-07-01'
        GROUP BY {db_d.year_month('feedback_date')}, sentiment_validated ORDER BY month""")
    ui.bar(s, "month", "entries", color="sentiment", barmode="stack", title="Feedback by validated sentiment",
           height=340, color_map={"Positive": "#7ED321", "Neutral": "#8E8E93", "Negative": "#E50914"})
    mis = ui.query("""
        SELECT sentiment_label AS shipped_label, sentiment_validated AS rating_based_label, COUNT(*) AS entries
        FROM customer_feedback GROUP BY sentiment_label, sentiment_validated ORDER BY entries DESC""")
    l, r = st.columns(2)
    with l:
        st.markdown("**Shipped sentiment labels vs rating-based labels**")
        ui.table(mis)
        st.caption("About 5% of shipped labels contradict the star rating, so analysis uses the rating-based label.")
    with r:
        texts = ui.query("""
            SELECT feedback_text, sentiment_validated AS sentiment, COUNT(*) AS entries,
                   ROUND(CAST(AVG(rating) AS NUMERIC), 2) AS avg_rating
            FROM customer_feedback GROUP BY feedback_text, sentiment_validated ORDER BY entries DESC""")
        st.markdown("**Most common feedback**")
        ui.table(texts.head(10))
