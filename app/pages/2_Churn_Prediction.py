"""Churn Prediction — customer risk, reasons, AI explanation and a retention plan."""
import pandas as pd
import streamlit as st

import ui
from src.llm import explainer, retention_agent

ui.page("Churn Prediction", "Who is likely to cancel, why, and what to do about it")

cust = ui.customers_frame()
art = ui.artifact("churn_model")
active = cust[cust["churned"] == 0]

tab_one, tab_list, tab_plan, tab_model = st.tabs(["Customer view", "High-risk list", "Retention plan", "Model performance"])

with tab_list:
    l, m, r = st.columns(3)
    tier = l.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High"], key="cp_tier")
    country = m.multiselect("Country", sorted(active["country"].unique()), key="cp_country")
    plan = r.multiselect("Plan", ["Basic", "Standard", "Premium"], key="cp_plan")
    lst = active.copy()
    if tier:
        lst = lst[lst["risk_tier"].isin(tier)]
    if country:
        lst = lst[lst["country"].isin(country)]
    if plan:
        lst = lst[lst["current_plan"].isin(plan)]
    lst = lst.sort_values("churn_probability", ascending=False)
    st.caption(f"{len(lst):,} active customers · 12-month revenue at risk {ui.money(lst['revenue_at_risk_12m'].sum())}")
    ui.table(lst[["customer_id", "customer_name", "country", "current_plan", "churn_probability", "risk_tier",
                  "segment_name", "clv_predicted", "revenue_at_risk_12m", "recommended_action"]], height=460)
    st.download_button("Download list (CSV)", lst.to_csv(index=False).encode(), "high_risk_customers.csv", "text/csv")

with tab_one:
    high = active.sort_values("churn_probability", ascending=False)
    options = high["customer_id"].tolist() + cust[cust["churned"] == 1]["customer_id"].tolist()
    names = dict(zip(cust["customer_id"], cust["customer_name"]))
    l, r = st.columns([2, 1])
    picked = l.selectbox("Customer (active customers sorted by risk; type to search)", options, index=0,
                         format_func=lambda c: f"{c} · {names.get(c, '')}", key="cp_customer")
    typed = r.text_input("…or enter an id", "", key="cp_typed", placeholder="CUST000123")
    cid = (typed.strip().upper() or picked)
    with st.spinner("Explaining…"):
        e = explainer.explain(cid)
    if not e.found:
        st.error(e.text)
        st.stop()
    f = e.facts
    c = st.columns([1.2, 1, 1, 1])
    with c[0]:
        ui.gauge(e.probability, thresholds=(art["medium_threshold"], art["high_threshold"]))
    c[1].metric("Risk tier", f["risk_tier"])
    c[1].metric("Status", f["status"])
    c[2].metric("Plan", f"{f['plan']} · ${f['monthly_price']:.2f}")
    c[2].metric("Segment", f["segment"])
    c[3].metric("Lifetime value", ui.money(f["lifetime_value"]))
    c[3].metric("Revenue at risk (12 mo)", ui.money(f["revenue_at_risk_12m"]))

    st.markdown("#### Why this score")
    st.markdown(e.text)
    st.caption(f"Explanation: {e.mode}. Impacts are percentage points of churn probability versus a typical "
               "customer, from the model that never saw this customer's outcome.")
    l, r = st.columns(2)
    with l:
        g = e.drivers.copy()
        ui.bar(g.sort_values("impact_pct_points"), "group", "impact_pct_points", horizontal=True,
               title="Drivers by behaviour group (+ raises risk)", height=300)
    with r:
        ui.bar(e.monthly_minutes, "month", "minutes", title="Watch minutes per month", height=300)
    with st.expander("Feature-level detail"):
        ui.table(e.feature_drivers[["label", "value", "typical", "impact", "direction"]])
    with st.expander("All facts used"):
        st.json(f)

    st.markdown("#### Recommended retention action")
    plan_ = retention_agent.plan_for_customer(cid)
    st.markdown(plan_.rationale)
    for t in plan_.decision.get("tactics", []):
        st.markdown(f"- {t}")
    st.text_area("Suggested outreach message", plan_.message, height=110, key=f"msg_{cid}")

with tab_plan:
    st.markdown("Rules decide the action from **churn risk x customer value**; signals such as failed payments or a "
                "poorly rated ticket add tactics. Priority 1 is most urgent.")
    pf = retention_agent.portfolio()
    ui.table(pf)
    ui.bar(pf.groupby("recommended_action", as_index=False)["revenue_at_risk_12m"].sum()
           .sort_values("revenue_at_risk_12m"), "recommended_action", "revenue_at_risk_12m", horizontal=True,
           title="12-month revenue at risk by recommended action", height=320)

with tab_model:
    m = art["test_metrics"]
    st.markdown(f"**Model:** {art['model_name']} (calibrated) · chosen with the one-standard-error rule from "
                f"{len(art['comparison'])} candidates · held-out test set of {art['test_size']:,} customers.")
    c = st.columns(6)
    c[0].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    c[1].metric("PR-AUC", f"{m['pr_auc']:.3f}", help=f"Random = base rate {art['base_rate']:.3f}")
    c[2].metric("Precision", f"{m['precision']:.2f}")
    c[3].metric("Recall", f"{m['recall']:.2f}")
    c[4].metric("F1", f"{m['f1']:.2f}")
    c[5].metric("Top-decile lift", f"{art['lift_top_decile']:.2f}x")
    st.caption(f"Precision/recall at the profit-optimal offer threshold {art['threshold']:.2f} "
               f"(offer cost ${art['economics']['offer_cost']:.0f}, save rate {art['economics']['save_rate']:.0%}, "
               f"{art['economics']['horizon_months']} months of revenue per save). Risk tiers: High ≥ "
               f"{art['high_threshold']:.2f}, Medium ≥ {art['medium_threshold']:.2f}.")
    l, r = st.columns(2)
    with l:
        comp = art["comparison"][["model", "roc_auc", "roc_auc_std", "pr_auc", "f1", "recall", "precision"]].round(3)
        st.markdown("**Cross-validated comparison (training set, 5 folds)**")
        ui.table(comp)
        cm = pd.DataFrame(m["confusion_matrix"], index=["Actual: stayed", "Actual: churned"],
                          columns=["Predicted: stay", "Predicted: churn"])
        st.markdown("**Confusion matrix (test set)**")
        ui.table(cm.reset_index().rename(columns={"index": ""}))
    with r:
        curve = art["profit_curve_test"]
        ui.line(curve, "threshold", "expected_profit", title="Expected retention profit by threshold (test set)", height=260)
        roc = pd.DataFrame({"false_positive_rate": art["roc"]["fpr"], "true_positive_rate": art["roc"]["tpr"]})
        ui.line(roc, "false_positive_rate", "true_positive_rate", title=f"ROC curve (AUC {m['roc_auc']:.3f})",
                height=260, markers=False)
    imp = art["importance"].head(15).sort_values("importance")
    ui.bar(imp, "feature", "importance", horizontal=True, height=420,
           title="Permutation importance (drop in test ROC-AUC when shuffled)")
    audit_path = ui.config.MODELS_DIR / "leakage_audit.json"
    if audit_path.exists():
        import json
        audit = pd.DataFrame(json.loads(audit_path.read_text()))
        st.markdown("**Leakage audit** (same features and model, three ways of choosing each customer's observation date)")
        ui.table(audit.round(3))
        st.info("Cutting churners' history at their churn date scores highest, but only because active customers are "
                "observed later, during the May-June 2026 viewing surge. With calendar-matched cut-offs the score drops "
                "to about 0.61. Treat that as the conservative expectation for live use; the snapshot model used here "
                "follows the dataset's documented framing. Details in notebooks/04_churn_prediction.ipynb.")
