"""Executive Dashboard — the app's home page.

Run with:  streamlit run app/dashboard.py
"""
import pandas as pd
import streamlit as st

import ui
from src.analytics.metrics import make_period, period_metrics, risk_snapshot
from src.database.connection import get_db

ui.page("Executive Dashboard",
        "Netflix-style subscription business · customers, revenue, churn and risk at a glance")

db = get_db()
d = db.dialect
cust = ui.customers_frame()
active = cust[cust["churned"] == 0]


@st.cache_data(show_spinner=False)
def headline():
    m_jun = period_metrics(make_period("monthly", "2026-06-30"))
    m_may = period_metrics(make_period("monthly", "2026-05-31"))
    m_apr = period_metrics(make_period("monthly", "2026-04-30"))
    return m_jun, m_may, m_apr, risk_snapshot()


jun, may, apr, risk = headline()

c = st.columns(4)
c[0].metric("Total customers", ui.number(len(cust)))
c[1].metric("Active customers", ui.number(len(active)),
            delta=f"{jun['active_at_end'] - may['active_at_end']:+,.0f} vs May", delta_color="normal")
c[2].metric("Overall churn rate", ui.pct(100 * cust["churned"].mean(), 2),
            help="Share of all customers who have churned (churn_labels).")
c[3].metric("June churn rate", ui.pct(jun["churn_rate_pct"], 2),
            delta=f"{jun['churn_rate_pct'] - may['churn_rate_pct']:+.2f} pts vs May", delta_color="inverse",
            help="Customers churned in June / customers active on 1 June.")
c = st.columns(4)
c[0].metric("MRR (active subscriptions)", ui.money(jun["mrr_at_end"]),
            delta=f"{jun['mrr_at_end'] - may['mrr_at_end']:+,.0f} vs May")
c[1].metric("Billed revenue, May 2026", ui.money(may["billed_revenue"]),
            delta=f"{may['billed_revenue'] - apr['billed_revenue']:+,.0f} vs April",
            help="Successful payments. Billing data ends 2026-05-31.")
c[2].metric("High-risk active customers", ui.number(risk.get("high_risk_customers")),
            help="Churn probability at least 1.5x the average churn rate.")
c[3].metric("Avg support satisfaction", f"{cust['avg_customer_satisfaction'].mean():.2f} / 5",
            help="Mean CSAT over surveyed tickets.")
st.caption(f"12-month revenue at risk across active customers: **{ui.money(risk.get('revenue_at_risk_12m'))}** "
           f"(monthly price x 12 x churn probability).")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Monthly churn")
    churn_m = ui.query(f"""
        SELECT {d.year_month('churn_date')} AS month, COUNT(*) AS churned_customers
        FROM churn_labels WHERE churned GROUP BY {d.year_month('churn_date')} ORDER BY month""")
    ui.bar(churn_m, "month", "churned_customers", height=300)
    st.caption("Churn events start in October 2025 in this dataset.")
with right:
    st.subheader("MRR by plan (active customers)")
    mrr = ui.query("""
        SELECT sp.plan_name AS plan, ROUND(CAST(SUM(s.monthly_price) AS NUMERIC), 2) AS mrr, COUNT(*) AS customers
        FROM subscriptions s JOIN subscription_plans sp ON sp.plan_id = s.plan_id
        WHERE s.subscription_status = 'Active' GROUP BY sp.plan_name ORDER BY mrr DESC""")
    ui.pie(mrr, "plan", "mrr", height=300)

left, right = st.columns(2)
with left:
    st.subheader("Billed revenue by month")
    rev = ui.query(f"""
        SELECT {d.year_month('payment_date')} AS month,
               ROUND(CAST(SUM(CASE WHEN payment_status = 'Success' THEN amount ELSE 0 END) AS NUMERIC), 2) AS revenue,
               ROUND(CAST(100.0 * AVG(CASE WHEN payment_status = 'Failed' THEN 1.0 ELSE 0 END) AS NUMERIC), 2) AS failure_rate_pct
        FROM payments WHERE payment_date >= '2024-06-01' GROUP BY {d.year_month('payment_date')} ORDER BY month""")
    ui.line(rev, "month", "revenue", height=300)
with right:
    st.subheader("Active customers by churn risk")
    tiers = active.groupby("risk_tier").agg(customers=("customer_id", "size"),
                                            revenue_at_risk=("revenue_at_risk_12m", "sum")).reset_index()
    tiers["risk_tier"] = pd.Categorical(tiers["risk_tier"], ["High", "Medium", "Low"])
    tiers = tiers.sort_values("risk_tier")
    ui.bar(tiers, "risk_tier", "customers", color="risk_tier", color_map=ui.RISK_COLORS, height=300)

left, right = st.columns(2)
with left:
    st.subheader("Why customers left")
    reasons = cust[cust["churned"] == 1].merge(
        ui.query("SELECT customer_id, churn_reason FROM churn_labels WHERE churned"), on="customer_id")
    r = reasons["churn_reason"].value_counts().rename_axis("reason").reset_index(name="customers")
    ui.bar(r, "reason", "customers", horizontal=True, height=340)
with right:
    st.subheader("Churn rate by plan and segment")
    seg = cust.groupby(["segment_name", "current_plan"])["churned"].mean().mul(100).round(1).unstack()
    ui.heatmap(seg, height=340, zmid=float(100 * cust["churned"].mean()))

st.divider()
st.subheader("Top 10 active customers by revenue at risk")
top = active.sort_values("revenue_at_risk_12m", ascending=False).head(10)
ui.table(top[["customer_id", "customer_name", "country", "current_plan", "churn_probability", "risk_tier",
              "segment_name", "revenue_at_risk_12m", "recommended_action"]]
         .rename(columns={"churn_probability": "churn_prob", "revenue_at_risk_12m": "revenue_at_risk_12m_usd"}))
st.caption("Open **Churn Prediction** for the reasons behind any customer's score and a retention plan.")
