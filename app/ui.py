"""Shared helpers for every Streamlit page: paths, cached data, charts, layout."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.database.connection import get_db  # noqa: E402

try:  # plotly is optional; Streamlit's built-in charts are the fallback
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:  # pragma: no cover
    HAS_PLOTLY = False

NETFLIX_RED = "#E50914"
PALETTE = ["#E50914", "#221F1F", "#B81D24", "#F5A623", "#4A90D9", "#7ED321", "#9B59B6", "#8E8E93"]
RISK_COLORS = {"High": "#E50914", "Medium": "#F5A623", "Low": "#7ED321"}


# ----------------------------------------------------------------- layout
def page(title: str, subtitle: str = "") -> None:
    st.set_page_config(page_title=f"{title} · Customer Intelligence", layout="wide", page_icon="📊")
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    sidebar()
    require_pipeline()


def sidebar() -> None:
    from src.llm.client import get_llm

    with st.sidebar:
        st.markdown("### Customer Intelligence")
        st.caption(f"Snapshot date **{config.AS_OF_DATE}**")
        try:
            st.caption(f"Database: {get_db().describe()}")
        except Exception as e:  # pragma: no cover
            st.caption(f"Database: unavailable ({e})")
        llm = get_llm()
        st.caption(f"AI: {llm.label()}")
        if not llm.available:
            st.caption("Set ANTHROPIC_API_KEY (or OpenAI / Ollama) in `.env` for free-form AI answers.")


def require_pipeline() -> None:
    missing = [p.name for p in (config.MODELS_DIR / "churn_model.joblib", config.PROCESSED_DIR / "customer_scores.csv")
               if not p.exists()]
    db_ok = False
    try:
        db_ok = get_db().exists()
    except Exception:
        pass
    if missing or not db_ok:
        st.warning("The data pipeline hasn't been run yet. From the project folder run:\n\n"
                   "```\npython -m src.pipeline\n```\n\nIt cleans the data, loads the database and trains the models "
                   "(about 3 minutes). Then refresh this page.")
        st.stop()


def show(fig) -> None:
    """Render a plotly figure full-width on old and new Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # Streamlit < 1.46
        st.plotly_chart(fig, use_container_width=True)


def table(df: pd.DataFrame, height: int | None = None, **kw) -> None:
    args = {"hide_index": True, **kw}
    if height:
        args["height"] = height
    try:
        st.dataframe(df, width="stretch", **args)
    except TypeError:
        st.dataframe(df, use_container_width=True, **args)


def _layout(fig, height=360, title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      title=title, legend_title_text="", colorway=PALETTE)
    return fig


def bar(df, x, y, color=None, title=None, horizontal=False, height=360, text=None, color_map=None, barmode="group"):
    if df is None or df.empty:
        st.info("No data for this chart.")
        return
    if HAS_PLOTLY:
        fig = px.bar(df, x=y if horizontal else x, y=x if horizontal else y, color=color, text=text,
                     orientation="h" if horizontal else "v", color_discrete_map=color_map, barmode=barmode,
                     color_discrete_sequence=PALETTE)
        if horizontal:
            fig.update_yaxes(categoryorder="total ascending")
        show(_layout(fig, height, title))
    else:
        if title:
            st.caption(title)
        if _supports_horizontal():
            st.bar_chart(df, x=x, y=y, color=color, horizontal=horizontal)
        else:
            st.bar_chart(df.set_index(x)[y])


def line(df, x, y, color=None, title=None, height=340, markers=True):
    if df is None or df.empty:
        st.info("No data for this chart.")
        return
    if HAS_PLOTLY:
        fig = px.line(df, x=x, y=y, color=color, markers=markers, color_discrete_sequence=PALETTE)
        show(_layout(fig, height, title))
    else:
        if title:
            st.caption(title)
        st.line_chart(df, x=x, y=y, color=color)


def pie(df, names, values, title=None, height=320, color_map=None):
    if df is None or df.empty:
        st.info("No data for this chart.")
        return
    if HAS_PLOTLY:
        fig = px.pie(df, names=names, values=values, hole=0.45, color=names, color_discrete_map=color_map,
                     color_discrete_sequence=PALETTE)
        show(_layout(fig, height, title))
    else:
        bar(df, names, values, title=title, height=height)


def histogram(df, x, color=None, title=None, nbins=40, height=320):
    if df is None or df.empty:
        st.info("No data for this chart.")
        return
    if HAS_PLOTLY:
        fig = px.histogram(df, x=x, color=color, nbins=nbins, barmode="overlay", opacity=0.75,
                           color_discrete_sequence=PALETTE)
        show(_layout(fig, height, title))
    else:
        counts = pd.cut(df[x], nbins).value_counts().sort_index()
        if title:
            st.caption(title)
        st.bar_chart(pd.DataFrame({x: counts.index.astype(str), "customers": counts.values}).set_index(x))


def scatter(df, x, y, color=None, title=None, height=420, hover=None, opacity=0.6):
    if df is None or df.empty:
        st.info("No data for this chart.")
        return
    if HAS_PLOTLY:
        fig = px.scatter(df, x=x, y=y, color=color, hover_data=hover, opacity=opacity, color_discrete_sequence=PALETTE)
        show(_layout(fig, height, title))
    else:
        if title:
            st.caption(title)
        st.scatter_chart(df, x=x, y=y, color=color)


def heatmap(matrix: pd.DataFrame, title=None, height=380, zmid=0.0):
    if HAS_PLOTLY:
        fig = px.imshow(matrix, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                        color_continuous_midpoint=zmid)
        show(_layout(fig, height, title))
    else:
        if title:
            st.caption(title)
        table(matrix.round(2).reset_index())


def gauge(value: float, title: str = "Churn probability", thresholds=(0.25, 0.37)):
    if HAS_PLOTLY:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=round(100 * value, 1), number={"suffix": "%"}, title={"text": title},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#221F1F"},
                   "steps": [{"range": [0, 100 * thresholds[0]], "color": "#d9f2c4"},
                             {"range": [100 * thresholds[0], 100 * thresholds[1]], "color": "#fde3b5"},
                             {"range": [100 * thresholds[1], 100], "color": "#f7b9bc"}]}))
        show(_layout(fig, 250))
    else:
        st.metric(title, f"{100 * value:.1f}%")
        st.progress(min(max(value, 0.0), 1.0))


def _supports_horizontal() -> bool:
    import inspect
    try:
        return "horizontal" in inspect.signature(st.bar_chart).parameters
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    return get_db().query(sql, dict(params))


@st.cache_data(show_spinner=False)
def customers_frame() -> pd.DataFrame:
    """One row per customer: profile + features + model scores."""
    feats = pd.read_csv(config.PROCESSED_DIR / "customer_features.csv")
    scores = pd.read_csv(config.PROCESSED_DIR / "customer_scores.csv")
    cust = pd.read_csv(config.PROCESSED_DIR / "customers.csv", parse_dates=["registration_date"])
    df = feats.merge(scores, on="customer_id", how="left").merge(
        cust[["customer_id", "first_name", "last_name", "city", "registration_date"]], on="customer_id", how="left")
    df["status"] = df["churned"].map({1: "Churned", 0: "Active"})
    df["customer_name"] = df["first_name"] + " " + df["last_name"]
    df["age_band"] = pd.cut(df["age"], [12, 24, 34, 44, 54, 120], labels=["13-24", "25-34", "35-44", "45-54", "55+"])
    df["tenure_years"] = (df["customer_tenure_days"] / 365).round(1)
    return df


@st.cache_resource(show_spinner=False)
def artifact(name: str) -> dict:
    from src.models.common import load_artifact
    return load_artifact(name)


def money(v) -> str:
    return "—" if v is None or pd.isna(v) else f"${v:,.0f}"


def pct(v, d=1) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.{d}f}%"


def number(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:,.0f}"
