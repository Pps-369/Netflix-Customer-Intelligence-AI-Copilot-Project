"""Customer Segmentation — K-Means segments with business framing, plus the CLV model."""
import pandas as pd
import streamlit as st

import ui

ui.page("Customer Segmentation", "Behavioural segments (K-Means) and customer lifetime value")

seg = ui.artifact("segmentation_model")
clv = ui.artifact("clv_model")
cust = ui.customers_frame()
summ = seg["summary"].copy()

st.markdown(f"**{seg['k']} segments** from engagement, billing, tenure and support signals. "
            f"Silhouette score {seg['silhouette']:.3f} (behavioural data rarely separates cleanly; K comes from the "
            f"elbow at K={seg['elbow_k']}, checked against the silhouette).")

PLAYBOOK = {
    "At-Risk Low-Engagement": "Re-engagement series: personalised picks, 'continue watching' reminders; offer only if risk is High.",
    "Support-Frustrated": "Service recovery: follow up on poorly rated tickets, route to senior agents, fix root causes.",
    "Premium Regulars": "Protect and reward: loyalty perks, early access; avoid discounting healthy customers.",
    "High-Value Loyal": "Protect and reward: loyalty perks, early access; avoid discounting healthy customers.",
    "Price-Sensitive Regulars": "Value messaging and annual-plan offers; test ad-supported or bundle options.",
    "Price-Sensitive Long-Timers": "Value messaging and annual-plan offers; test ad-supported or bundle options.",
    "Payment-Trouble Subscribers": "Billing hygiene: card-update reminders, smart retries, alternative payment methods.",
    "Engaged New Signups": "Onboarding: help them discover more genres and set up profiles in the first 90 days.",
}
cols = st.columns(len(summ))
for col, r in zip(cols, summ.itertuples()):
    with col:
        with st.container(border=True):
            st.markdown(f"#### {r.segment_name}")
            st.caption(r.description)
            st.metric("Customers", f"{r.customers:,}", f"{r.share:.0%} of base", delta_color="off")
            st.metric("Churn rate", ui.pct(100 * r.churn_rate))
            st.metric("Avg lifetime value", ui.money(r.avg_clv))
            st.markdown(f"**Play:** {PLAYBOOK.get(r.segment_name, 'Monitor.')}")

st.divider()
l, r = st.columns(2)
with l:
    z = seg["centroids_z"].set_index("segment_name")
    z.columns = [c.replace("_", " ") for c in z.columns]
    ui.heatmap(z.T, title="Segment profiles (standard deviations from the average customer)", height=420)
with r:
    kt = seg["k_table"]
    ui.line(kt, "k", "inertia", title="Elbow: within-cluster inertia by K", height=200)
    ui.line(kt, "k", "silhouette", title="Silhouette score by K", height=200)

l, r = st.columns(2)
with l:
    risk = cust[cust["churned"] == 0].groupby(["segment_name", "risk_tier"]).size().rename("customers").reset_index()
    ui.bar(risk, "segment_name", "customers", color="risk_tier", color_map=ui.RISK_COLORS, barmode="stack",
           title="Active customers by segment and churn-risk tier", height=360)
with r:
    sample = cust.sample(2500, random_state=7)
    ui.scatter(sample, "customer_tenure_days", "monthly_price", color="segment_name",
               title="Tenure vs plan price by segment (sample)", hover=["customer_id"], height=360, opacity=0.5)

st.divider()
st.subheader("Customer lifetime value model")
m, b = clv["test_metrics"], clv["baseline"]
c = st.columns(4)
c[0].metric("Model", clv["model_name"])
c[1].metric("Test MAE", f"${m['mae']:.2f}", help=f"Predicting the average gives ${b['mae']:.2f}")
c[2].metric("Test RMSE", f"${m['rmse']:.2f}", help=f"Predicting the average gives ${b['rmse']:.2f}")
c[3].metric("Test R²", f"{m['r2']:.3f}")
l, r = st.columns(2)
with l:
    ui.table(clv["comparison"].round(3))
    st.caption("Target: sum of successful payments. Payment-derived features are excluded to avoid leaking the target. "
               "Billing history covers at most 15 cycles per customer, so value saturates for long-tenure customers.")
with r:
    pv = pd.DataFrame({"actual_clv": clv["test_true"], "predicted_clv": clv["test_pred"]})
    ui.scatter(pv, "actual_clv", "predicted_clv", title="Predicted vs actual CLV (test set)", height=320, opacity=0.4)
by_seg = cust.groupby("segment_name").agg(avg_clv=("clv_actual", "mean"), avg_predicted=("clv_predicted", "mean"),
                                          expected_revenue_12m=("expected_revenue_12m", "sum")).round(2).reset_index()
ui.table(by_seg)
