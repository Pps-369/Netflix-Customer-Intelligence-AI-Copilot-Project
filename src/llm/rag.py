"""Capability 2 — RAG over support-ticket and feedback text.

Index
  Every ticket_description and feedback_text is a record with metadata
  (source, date, category, CSAT/rating, sentiment, country, churned). Texts are
  embedded and stored in a vector store:
    * embeddings: sentence-transformers (all-MiniLM-L6-v2) when installed,
      otherwise TF-IDF word + character n-grams (no download, works offline);
    * vector store: FAISS inner-product index when installed, otherwise a
      NumPy matrix. Both live in data/vector_store/.
  The dataset repeats a small set of complaint templates (32 ticket texts, 13
  feedback texts across ~11k rows), so each distinct text is embedded once and
  its records are attached to it. Counts therefore reflect real volume.

Retrieval
  query -> similar texts -> all records carrying those texts -> metadata filters.
  The summary always states how many records it is based on.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src import config
from src.llm.audit import log_event
from src.llm.client import get_llm

INDEX_META = config.VECTOR_DIR / "records.csv"
INDEX_TEXTS = config.VECTOR_DIR / "texts.csv"
INDEX_VECS = config.VECTOR_DIR / "vectors.npy"
INDEX_MODEL = config.VECTOR_DIR / "embedder.joblib"
INDEX_INFO = config.VECTOR_DIR / "index_info.json"

SYNONYMS = {  # light query expansion for the TF-IDF backend
    "payment": "payment billing charge card failed declined",
    "billing": "billing payment charge invoice refund",
    "refund": "refund charged money back duplicate charge",
    "buffering": "buffering streaming quality lag loading",
    "login": "login log password account access locked",
    "price": "price expensive cost value money",
    "content": "content catalogue shows movies titles library new",
    "app": "app crash crashing loading device",
    "support": "support customer service response agent",
    "cancel": "cancel cancellation leave subscription",
}


# ----------------------------------------------------------------- embedding
class _TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def encode(self, texts) -> np.ndarray:
        m = self.vec.transform(texts).toarray().astype("float32")
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)


class _SentenceEmbedder:  # pragma: no cover - optional dependency
    name = "sentence-transformers"

    def __init__(self, model="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model_name = model
        self.model = SentenceTransformer(model)

    def fit(self, texts):
        return self

    def encode(self, texts) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype="float32")

    def __getstate__(self):
        return {"model_name": self.model_name}

    def __setstate__(self, state):
        self.__init__(state["model_name"])


def _make_embedder():
    import os
    if os.getenv("EMBEDDINGS", "auto") != "tfidf":
        try:
            return _SentenceEmbedder()
        except Exception:
            pass
    return _TfidfEmbedder()


# --------------------------------------------------------------------- index
def _records(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cust = tables["customers"][["customer_id", "country"]]
    churn = tables["churn_labels"][["customer_id", "churned"]]
    t = tables["support_tickets"]
    tk = pd.DataFrame({
        "record_id": t["ticket_id"], "source": "ticket", "customer_id": t["customer_id"], "date": t["ticket_date"],
        "category": t["issue_category"], "subcategory": t["issue_subcategory"], "priority": t["priority"],
        "status": t["ticket_status"], "score": t["customer_satisfaction_score"], "sentiment": None,
        "text": t["ticket_description"]})
    f = tables["customer_feedback"]
    fb = pd.DataFrame({
        "record_id": f["feedback_id"], "source": "feedback", "customer_id": f["customer_id"], "date": f["feedback_date"],
        "category": "Feedback", "subcategory": None, "priority": None, "status": None, "score": f["rating"],
        "sentiment": f["sentiment_validated"], "text": f["feedback_text"]})
    rec = pd.concat([tk, fb], ignore_index=True)
    rec = rec.merge(cust, on="customer_id", how="left").merge(churn, on="customer_id", how="left")
    rec["date"] = pd.to_datetime(rec["date"], errors="coerce")
    return rec


def build_index(tables: dict[str, pd.DataFrame] | None = None) -> int:
    if tables is None:
        from src.data_processing.cleaning import load_processed
        tables = load_processed()
    rec = _records(tables)
    texts = pd.DataFrame({"text": rec["text"].dropna().unique()})
    texts["text_id"] = np.arange(len(texts))
    rec = rec.merge(texts, on="text", how="left")
    emb = _make_embedder().fit(texts["text"].tolist())
    vecs = emb.encode(texts["text"].tolist())
    np.save(INDEX_VECS, vecs)
    joblib.dump(emb, INDEX_MODEL)
    texts.to_csv(INDEX_TEXTS, index=False)
    rec.drop(columns=["text"]).to_csv(INDEX_META, index=False, date_format="%Y-%m-%d")
    store = "numpy"
    try:  # pragma: no cover - optional
        import faiss
        idx = faiss.IndexFlatIP(vecs.shape[1])
        idx.add(vecs)
        faiss.write_index(idx, str(config.VECTOR_DIR / "faiss.index"))
        store = "faiss"
    except Exception:
        pass
    INDEX_INFO.write_text(json.dumps({"records": len(rec), "unique_texts": len(texts), "embedder": emb.name,
                                      "vector_store": store, "dim": int(vecs.shape[1])}, indent=2))
    _STORE.clear()
    return len(rec)


_STORE: dict = {}


def _load():
    if not _STORE:
        if not INDEX_META.exists():
            build_index()
        _STORE["records"] = pd.read_csv(INDEX_META, parse_dates=["date"])
        _STORE["texts"] = pd.read_csv(INDEX_TEXTS)
        _STORE["vecs"] = np.load(INDEX_VECS)
        _STORE["embedder"] = joblib.load(INDEX_MODEL)
        _STORE["info"] = json.loads(INDEX_INFO.read_text())
    return _STORE


def index_info() -> dict:
    return _load()["info"]


# ----------------------------------------------------------------- retrieval
@dataclass
class RetrievalResult:
    query: str
    texts: pd.DataFrame        # matched distinct texts with similarity and record counts
    records: pd.DataFrame      # all matching records (after filters)
    filters: dict


def _expand(query: str) -> str:
    q = query.lower()
    extra = [v for k, v in SYNONYMS.items() if k in q]
    return query + " " + " ".join(extra)


def search(query: str, source: str | None = None, country: str | None = None, category: str | None = None,
           start: str | None = None, end: str | None = None, sentiment: str | None = None,
           top_texts: int = 8, min_similarity: float = 0.08) -> RetrievalResult:
    s = _load()
    emb = s["embedder"]
    qv = emb.encode([_expand(query) if getattr(emb, "name", "") == "tfidf" else query])[0]
    sims = s["vecs"] @ qv
    texts = s["texts"].assign(similarity=sims).sort_values("similarity", ascending=False)
    best = texts["similarity"].iloc[0] if len(texts) else 0
    keep = texts[(texts["similarity"] >= max(min_similarity, best * 0.45))].head(top_texts)

    rec = s["records"][s["records"]["text_id"].isin(keep["text_id"])]
    filters = {k: v for k, v in dict(source=source, country=country, category=category, start=start, end=end,
                                     sentiment=sentiment).items() if v}
    if source:
        rec = rec[rec["source"] == source]
    if country:
        rec = rec[rec["country"] == country]
    if category:
        rec = rec[rec["category"] == category]
    if sentiment:
        rec = rec[rec["sentiment"] == sentiment]
    if start:
        rec = rec[rec["date"] >= pd.Timestamp(start)]
    if end:
        rec = rec[rec["date"] <= pd.Timestamp(end)]
    counts = rec.groupby("text_id").size().rename("records").reset_index()
    keep = keep.merge(counts, on="text_id", how="inner").sort_values(["similarity", "records"], ascending=False)
    rec = rec.merge(keep[["text_id", "text", "similarity"]], on="text_id")
    return RetrievalResult(query, keep.reset_index(drop=True), rec.reset_index(drop=True), filters)


def evidence_tables(r: RetrievalResult) -> dict[str, pd.DataFrame]:
    rec = r.records
    out = {}
    if rec.empty:
        return out
    out["themes"] = r.texts[["text", "records", "similarity"]].round({"similarity": 3})
    tk = rec[rec["source"] == "ticket"]
    if len(tk):
        out["by_subcategory"] = (tk.groupby(["category", "subcategory"])
                                 .agg(tickets=("record_id", "size"), avg_csat=("score", "mean"))
                                 .round(2).sort_values("tickets", ascending=False).reset_index())
    fb = rec[rec["source"] == "feedback"]
    if len(fb):
        out["feedback_sentiment"] = (fb.groupby("sentiment").agg(entries=("record_id", "size"),
                                                                 avg_rating=("score", "mean")).round(2).reset_index())
    dated = rec.dropna(subset=["date"])
    if len(dated):
        out["by_month"] = (dated.assign(month=dated["date"].dt.to_period("M").astype(str))
                           .groupby("month").size().rename("records").reset_index().tail(12))
    out["by_country"] = rec.groupby("country").size().rename("records").sort_values(ascending=False).head(8).reset_index()
    return out


def _trend_sentence(by_month: pd.DataFrame | None) -> str:
    if by_month is None or len(by_month) < 6:
        return ""
    last3, prev3 = by_month["records"].iloc[-3:].sum(), by_month["records"].iloc[-6:-3].sum()
    if prev3 == 0:
        return ""
    ch = (last3 - prev3) / prev3
    word = "up" if ch > 0.1 else "down" if ch < -0.1 else "roughly flat"
    return (f"Volume in the latest three months ({by_month['month'].iloc[-3]} to {by_month['month'].iloc[-1]}) was "
            f"{last3:,} records, {word} {abs(ch):.0%} versus the three months before ({prev3:,}).")


def summarize(query: str, **filters) -> dict:
    """Retrieve, then produce a grounded summary. Returns dict with summary, evidence, counts."""
    r = search(query, **filters)
    n = len(r.records)
    ev = evidence_tables(r)
    header = (f"Based on {n:,} records ({(r.records['source'] == 'ticket').sum():,} support tickets, "
              f"{(r.records['source'] == 'feedback').sum():,} feedback entries)") if n else "No matching records."
    if n == 0:
        out = {"summary": "No support tickets or feedback match that question with the current filters.",
               "header": header, "n_records": 0, "evidence": ev, "retrieval": r, "mode": "none"}
        log_event("rag", question=query, filters=r.filters, records=0, mode="none")
        return out

    llm = get_llm()
    context_lines = [f"- [{row.records} records, similarity {row.similarity:.2f}] \"{row.text}\""
                     for row in r.texts.itertuples()]
    stats = []
    for name, df in ev.items():
        if name != "themes":
            stats.append(f"{name}:\n{df.to_string(index=False)}")
    trend = _trend_sentence(ev.get("by_month"))
    summary, mode = None, "offline"
    if llm.available:
        system = ("You are a customer-support analyst. Summarise what customers are saying using ONLY the retrieved "
                  "records and statistics provided. Every number you write must appear in the context. Group the "
                  "complaints into 2-4 themes, say which is most common, mention any trend, and end with one practical "
                  "suggestion. 120-180 words, plain business English, no headings.")
        user = (f"Question: {query}\nFilters: {r.filters or 'none'}\nTotal matching records: {n}\n\n"
                f"Retrieved complaint texts (with record counts):\n" + "\n".join(context_lines) +
                "\n\nStatistics:\n" + "\n\n".join(stats) + (f"\n\nTrend: {trend}" if trend else ""))
        resp = llm.complete(system, user, max_tokens=600)
        if resp:
            summary, mode = resp.text, f"llm:{resp.provider}"
    if summary is None:
        top = r.texts.head(4)
        bullets = "\n".join(f"- **{row.records:,} records:** \"{row.text}\"" for row in top.itertuples())
        extra = ""
        if "by_subcategory" in ev:
            s = ev["by_subcategory"].iloc[0]
            csat = "no CSAT yet" if pd.isna(s["avg_csat"]) else f"average CSAT {s['avg_csat']:.2f} / 5"
            extra = f"\n\nThe largest ticket group is **{s['subcategory']}** ({s['category']}): {int(s['tickets']):,} tickets, {csat}."
        summary = f"The most relevant complaints are:\n{bullets}{extra}" + (f"\n\n{trend}" if trend else "")
    log_event("rag", question=query, filters=r.filters, records=n, mode=mode)
    return {"summary": summary, "header": header, "n_records": n, "evidence": ev, "retrieval": r, "mode": mode}
