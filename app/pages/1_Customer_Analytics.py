"""Customer Analytics — demographics, engagement, subscription behaviour, segments."""
import pandas as pd
import streamlit as st

import ui

ui.page("Customer Analytics", "Who our customers are, how they watch, and how they subscribe")

cust = ui.customers_frame()

with st.sidebar:
    st.markdown("#### Filters")
    countries = st.multiselect("Country", sorted(cust["country"].unique()), key="ca_country")
    plans = st.multiselect("Plan", ["Basic", "Standard", "Premium"], key="ca_plan")
    status = st.radio("Customers", ["All", "Active", "Churned"], horizontal=True, key="ca_status")

df = cust.copy()
if countries:
    df = df[df["country"].isin(countries)]
if plans:
    df = df[df["current_plan"].isin(plans)]
if status != "All":
    df = df[df["status"] == status]
if df.empty:
    st.info("No customers match these filters.")
    st.stop()

c = st.columns(5)
c[0].metric("Customers", ui.number(len(df)))
c[1].metric("Churn rate", ui.pct(100 * df["churned"].mean()))
c[2].metric("Median age", f"{df['age'].median():.0f}")
c[3].metric("Avg tenure", f"{df['tenure_years'].mean():.1f} yrs")
c[4].metric("Avg watch minutes (12 mo)", ui.number(df["total_watch_minutes"].mean()))

tab1, tab2, tab3, tab4 = st.tabs(["Demographics", "Engagement", "Subscriptions", "Segments"])

with tab1:
    l, r = st.columns(2)
    with l:
        by_country = df.groupby("country").agg(customers=("customer_id", "size"), churn_rate=("churned", "mean")).reset_index()
        by_country["churn_rate"] = (100 * by_country["churn_rate"]).round(1)
        ui.bar(by_country.sort_values("customers", ascending=False).head(15), "country", "customers",
               title="Customers by country (top 15)", horizontal=True, height=420)
    with r:
        ages = df.groupby("age_band", observed=True).agg(customers=("customer_id", "size"),
                                                         churn_rate=("churned", "mean")).reset_index()
        ages["churn_rate"] = (100 * ages["churn_rate"]).round(1)
        ages["age_band"] = ages["age_band"].astype(str)
        ui.bar(ages, "age_band", "customers", title="Age bands", height=200)
        ui.bar(ages, "age_band", "churn_rate", title="Churn rate % by age band", height=200)
    l, r = st.columns(2)
    with l:
        ch = df.groupby("acquisition_channel").agg(customers=("customer_id", "size"), churn_rate=("churned", "mean")).reset_index()
        ch["churn_rate"] = (100 * ch["churn_rate"]).round(1)
        ui.bar(ch.sort_values("customers"), "acquisition_channel", "customers", title="Acquisition channel",
               horizontal=True, height=340)
    with r:
        ui.bar(ch.sort_values("churn_rate"), "acquisition_channel", "churn_rate", title="Churn rate % by channel",
               horizontal=True, height=340)
    g = df["gender"].value_counts().rename_axis("gender").reset_index(name="customers")
    ui.pie(g, "gender", "customers", title="Gender", height=280)

with tab2:
    l, r = st.columns(2)
    with l:
        ui.histogram(df, "total_watch_minutes", color="status", title="Watch minutes over 12 months")
    with r:
        ui.histogram(df, "days_since_last_activity", color="status", title="Days since last viewing")
    dev = ui.query("""SELECT device_type, SUM(watch_duration_minutes) AS minutes, COUNT(*) AS sessions
                      FROM viewing_activity GROUP BY device_type ORDER BY minutes DESC""")
    gen = ui.query("""SELECT ct.genre, SUM(v.watch_duration_minutes) AS minutes,
                             ROUND(CAST(AVG(v.completion_percentage) AS NUMERIC), 1) AS avg_completion
                      FROM viewing_activity v JOIN content ct ON ct.content_id = v.content_id
                      GROUP BY ct.genre ORDER BY minutes DESC""")
    l, r = st.columns(2)
    with l:
        ui.pie(dev, "device_type", "minutes", title="Viewing minutes by device (all customers)")
    with r:
        ui.bar(gen, "genre", "minutes", title="Viewing minutes by genre (all customers)", horizontal=True, height=380)
    try:
        quint = pd.qcut(df["engagement_score"], 5, labels=["Lowest", "Low", "Mid", "High", "Highest"])
        eng = df.groupby(quint, observed=True)["churned"].mean().mul(100).round(1).rename("churn_rate").reset_index()
        eng["engagement_score"] = eng["engagement_score"].astype(str)
        ui.bar(eng, "engagement_score", "churn_rate", title="Churn rate % by engagement quintile", height=300)
    except ValueError:
        st.caption("Too few customers in this selection for engagement quintiles.")

with tab3:
    l, r = st.columns(2)
    with l:
        p = df.groupby("current_plan").agg(customers=("customer_id", "size"), churn_rate=("churned", "mean"),
                                           avg_clv=("customer_lifetime_value", "mean")).reset_index()
        p["churn_rate"] = (100 * p["churn_rate"]).round(1)
        p["avg_clv"] = p["avg_clv"].round(2)
        ui.pie(p, "current_plan", "customers", title="Current plan mix")
        ui.table(p)
    with r:
        ar = df.assign(auto_renew=df["auto_renew"].map({1.0: "On", 0.0: "Off"})).groupby("auto_renew") \
            .agg(customers=("customer_id", "size"), churn_rate=("churned", "mean")).reset_index()
        ar["churn_rate"] = (100 * ar["churn_rate"]).round(1)
        ui.bar(ar, "auto_renew", "churn_rate", title="Churn rate % by auto-renew", height=260)
        fp = df.assign(failed=pd.cut(df["failed_payment_count"], [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])) \
            .groupby("failed", observed=True)["churned"].mean().mul(100).round(1).rename("churn_rate").reset_index()
        fp["failed"] = fp["failed"].astype(str)
        ui.bar(fp, "failed", "churn_rate", title="Churn rate % by number of failed payments", height=260)
    mig = ui.query("""
        SELECT fp.plan_name AS from_plan, tp.plan_name AS to_plan, COUNT(*) AS customers
        FROM subscriptions s
        JOIN subscriptions s2 ON s2.customer_id = s.customer_id AND s2.subscription_start_date = s.subscription_end_date
        JOIN subscription_plans fp ON fp.plan_id = s.plan_id
        JOIN subscription_plans tp ON tp.plan_id = s2.plan_id
        GROUP BY fp.plan_name, tp.plan_name ORDER BY customers DESC""")
    st.markdown("**Plan changes** (customers with two subscription segments)")
    ui.bar(mig.assign(path=mig["from_plan"] + " → " + mig["to_plan"]), "path", "customers", horizontal=True, height=320)

with tab4:
    seg = ui.artifact("segmentation_model")
    summ = seg["summary"]
    cols = st.columns(len(summ))
    for col, r in zip(cols, summ.itertuples()):
        with col:
            st.markdown(f"**{r.segment_name}**")
            st.metric("Customers", f"{r.customers:,}", help=r.description)
            st.metric("Churn rate", ui.pct(100 * r.churn_rate))
    sample = df.sample(min(len(df), 2500), random_state=1)
    ui.scatter(sample, "watch_minutes_last_90d", "days_since_last_activity", color="segment_name",
               title="Segments: recent viewing vs days since last activity (sample)", hover=["customer_id", "current_plan"])
    st.caption("Full segment profiles are on the **Customer Segmentation** page.")
