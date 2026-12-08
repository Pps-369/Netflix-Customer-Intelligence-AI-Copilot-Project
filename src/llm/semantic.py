"""A small semantic layer: metrics x dimensions x filters -> portable SQL.

Two jobs:
* Offline text-to-SQL. Without an LLM, a question like "churn rate by plan
  in India" is matched to a metric, a dimension and filters, and the SQL is
  generated here. It runs on PostgreSQL and SQLite.
* Few-shot examples for the LLM prompt (consistent business definitions).

It is not a general NL parser. Questions it cannot map return None, and the
copilot says so instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src import config
from src.data_processing.cleaning import CANONICAL_COUNTRIES, _COUNTRY_ALIASES
from src.database.connection import Dialect

# --------------------------------------------------------------------------- bases
CURRENT_PLAN_JOIN = (
    "LEFT JOIN subscriptions cur ON cur.customer_id = c.customer_id "
    "AND cur.subscription_start_date = (SELECT MAX(s2.subscription_start_date) FROM subscriptions s2 "
    "WHERE s2.customer_id = c.customer_id) "
    "LEFT JOIN subscription_plans cp ON cp.plan_id = cur.plan_id"
)

BASES = {
    "customer": ("FROM customers c JOIN churn_labels cl ON cl.customer_id = c.customer_id "
                 "LEFT JOIN customer_scores cs ON cs.customer_id = c.customer_id " + CURRENT_PLAN_JOIN),
    "payment": ("FROM payments p JOIN customers c ON c.customer_id = p.customer_id "
                "LEFT JOIN subscriptions ps ON ps.subscription_id = p.subscription_id "
                "LEFT JOIN subscription_plans pp ON pp.plan_id = ps.plan_id"),
    "ticket": "FROM support_tickets t JOIN customers c ON c.customer_id = t.customer_id",
    "viewing": ("FROM viewing_activity v JOIN customers c ON c.customer_id = v.customer_id "
                "JOIN content ct ON ct.content_id = v.content_id"),
    "feedback": "FROM customer_feedback f JOIN customers c ON c.customer_id = f.customer_id",
}
DATE_COL = {"payment": "p.payment_date", "ticket": "t.ticket_date", "viewing": "v.viewing_date",
            "feedback": "f.feedback_date", "customer": "c.registration_date"}
PLAN_COL = {"customer": "cp.plan_name", "payment": "pp.plan_name"}

R2 = "ROUND(CAST({} AS NUMERIC), 2)"


@dataclass
class Metric:
    key: str
    label: str
    base: str
    expr: str
    keywords: list[str]
    where: str = ""               # always-on filter for this metric
    higher_is: str = "more"


METRICS = [
    Metric("churn_rate", "churn_rate_pct", "customer", R2.format("100.0 * AVG(CASE WHEN cl.churned THEN 1.0 ELSE 0 END)"),
           ["churn rate", "churn %", "churn percentage", "attrition rate", "attrition", "churn"]),
    Metric("churned_customers", "churned_customers", "customer", "SUM(CASE WHEN cl.churned THEN 1 ELSE 0 END)",
           ["churned customers", "customers churned", "cancellations", "cancelled", "lost customers", "how many churned"]),
    Metric("retention_rate", "retention_rate_pct", "customer",
           R2.format("100.0 * AVG(CASE WHEN cl.churned THEN 0 ELSE 1.0 END)"), ["retention rate", "retention"]),
    Metric("active_customers", "active_customers", "customer", "SUM(CASE WHEN cl.churned THEN 0 ELSE 1 END)",
           ["active customers", "active subscribers", "current customers", "active members"]),
    Metric("high_risk_customers", "high_risk_customers", "customer",
           "SUM(CASE WHEN NOT cl.churned AND cs.risk_tier = 'High' THEN 1 ELSE 0 END)",
           ["high risk", "high-risk", "at risk customers", "at-risk customers"]),
    Metric("revenue_at_risk", "revenue_at_risk_12m", "customer",
           R2.format("SUM(CASE WHEN NOT cl.churned THEN cs.revenue_at_risk_12m ELSE 0 END)"),
           ["revenue at risk", "at-risk revenue", "at risk revenue"]),
    Metric("avg_churn_probability", "avg_churn_probability_pct", "customer",
           R2.format("100.0 * AVG(CASE WHEN NOT cl.churned THEN cs.churn_probability END)"),
           ["churn probability", "risk score", "churn risk", "predicted churn"]),
    Metric("mrr", "mrr_usd", "customer", R2.format("SUM(CASE WHEN NOT cl.churned THEN cur.monthly_price ELSE 0 END)"),
           ["mrr", "monthly recurring revenue", "recurring revenue"]),
    Metric("avg_clv", "avg_lifetime_value", "customer", R2.format("AVG(cs.clv_actual)"),
           ["lifetime value", "clv", "ltv", "customer value"]),
    Metric("avg_age", "avg_age", "customer", R2.format("AVG(c.age)"), ["average age", "avg age", "age"]),
    Metric("customers", "customers", "customer", "COUNT(*)",
           ["new customers", "signups", "sign-ups", "sign ups", "registrations", "customers", "subscribers", "users", "accounts"]),
    Metric("revenue", "revenue_usd", "payment",
           R2.format("SUM(CASE WHEN p.payment_status = 'Success' THEN p.amount ELSE 0 END)"),
           ["revenue", "sales", "income", "earnings", "money", "billed", "spend"]),
    Metric("failure_rate", "payment_failure_rate_pct", "payment",
           R2.format("100.0 * AVG(CASE WHEN p.payment_status = 'Failed' THEN 1.0 ELSE 0 END)"),
           ["payment failure rate", "failure rate", "decline rate"]),
    Metric("failed_payments", "failed_payments", "payment",
           "SUM(CASE WHEN p.payment_status = 'Failed' THEN 1 ELSE 0 END)",
           ["failed payments", "failed payment", "payment failures", "payment failure", "declined payments", "declines"]),
    Metric("payments", "payments", "payment", "COUNT(*)", ["payments", "transactions"]),
    Metric("avg_csat", "avg_csat", "ticket", R2.format("AVG(t.customer_satisfaction_score)"),
           ["csat", "satisfaction score", "customer satisfaction", "satisfaction"]),
    Metric("avg_resolution", "avg_resolution_hours", "ticket", R2.format("AVG(t.resolution_time_hours)"),
           ["resolution time", "time to resolve", "resolution hours", "resolve"]),
    Metric("tickets", "tickets", "ticket", "COUNT(*)",
           ["support tickets", "tickets", "complaints", "support requests", "support cases", "issues"]),
    Metric("viewers", "active_viewers", "viewing", "COUNT(DISTINCT v.customer_id)",
           ["monthly active users", "active viewers", "viewers", "mau"]),
    Metric("avg_completion", "avg_completion_pct", "viewing", R2.format("AVG(v.completion_percentage)"),
           ["completion rate", "completion percentage", "completion"]),
    Metric("avg_session_watch", "avg_minutes_per_session", "viewing", R2.format("AVG(v.watch_duration_minutes)"),
           ["minutes per session", "average watch time", "avg watch time", "watch time per session"]),
    Metric("watch_minutes", "watch_minutes", "viewing", "SUM(v.watch_duration_minutes)",
           ["watch time", "watch minutes", "minutes watched", "viewing minutes", "viewing time", "most watched",
            "watched", "engagement", "viewing"]),
    Metric("sessions", "sessions", "viewing", "COUNT(*)", ["sessions", "views", "plays", "streams"]),
    Metric("avg_rating", "avg_rating", "feedback", R2.format("AVG(f.rating)"), ["rating", "stars", "review score"]),
    Metric("negative_feedback_share", "negative_feedback_pct", "feedback",
           R2.format("100.0 * AVG(CASE WHEN f.sentiment_validated = 'Negative' THEN 1.0 ELSE 0 END)"),
           ["negative feedback", "negative reviews", "unhappy"]),
    Metric("feedback", "feedback_entries", "feedback", "COUNT(*)", ["feedback", "reviews"]),
]
METRIC_BY_KEY = {m.key: m for m in METRICS}


@dataclass
class Dimension:
    key: str
    label: str
    keywords: list[str]
    exprs: dict[str, str]          # base -> SQL expression


def _dims() -> list[Dimension]:
    cust_bases = ["customer", "payment", "ticket", "viewing", "feedback"]
    d = [
        Dimension("country", "country", ["country", "countries", "region", "regions", "market", "markets", "geography"],
                  {b: "c.country" for b in cust_bases}),
        Dimension("plan", "plan", ["plan", "plans", "tier", "tiers", "subscription type"], dict(PLAN_COL)),
        Dimension("channel", "acquisition_channel", ["acquisition channel", "channel", "channels", "acquisition source", "source"],
                  {b: "c.acquisition_channel" for b in cust_bases}),
        Dimension("customer_segment", "customer_segment", ["customer segment", "customer type", "account type"],
                  {b: "c.customer_segment" for b in cust_bases}),
        Dimension("model_segment", "segment_name", ["cluster", "clusters", "segment", "segments", "persona"],
                  {"customer": "cs.segment_name"}),
        Dimension("risk_tier", "risk_tier", ["risk tier", "risk level", "risk band", "risk group"], {"customer": "cs.risk_tier"}),
        Dimension("gender", "gender", ["gender", "male", "female"], {b: "c.gender" for b in cust_bases}),
        Dimension("language", "preferred_language", ["language", "languages"], {b: "c.preferred_language" for b in cust_bases}),
        Dimension("age_band", "age_band", ["age group", "age band", "age bracket", "age range"],
                  {b: "CASE WHEN c.age IS NULL THEN 'Unknown' WHEN c.age < 25 THEN '13-24' WHEN c.age < 35 THEN '25-34' "
                      "WHEN c.age < 45 THEN '35-44' WHEN c.age < 55 THEN '45-54' ELSE '55+' END" for b in cust_bases}),
        Dimension("churn_reason", "churn_reason", ["churn reason", "reasons", "reason for churn", "why customers left",
                                                   "cancellation reason"], {"customer": "cl.churn_reason"}),
        Dimension("device", "device_type", ["device", "devices"], {"viewing": "v.device_type"}),
        Dimension("genre", "genre", ["genre", "genres"], {"viewing": "ct.genre"}),
        Dimension("content_type", "content_type", ["content type", "type of content", "format"], {"viewing": "ct.content_type"}),
        Dimension("title", "title", ["title", "titles", "show", "shows", "movie", "movies", "content"], {"viewing": "ct.title"}),
        Dimension("payment_method", "payment_method", ["payment method", "payment methods", "method", "methods"],
                  {"payment": "p.payment_method"}),
        Dimension("failure_reason", "failed_payment_reason", ["failure reason", "decline reason", "why payments fail"],
                  {"payment": "p.failed_payment_reason"}),
        Dimension("issue_category", "issue_category", ["category", "categories", "issue type", "issue category"],
                  {"ticket": "t.issue_category"}),
        Dimension("issue_subcategory", "issue_subcategory", ["subcategory", "subcategories", "complaint type", "issue"],
                  {"ticket": "t.issue_subcategory"}),
        Dimension("priority", "priority", ["priority"], {"ticket": "t.priority"}),
        Dimension("ticket_status", "ticket_status", ["ticket status", "status"], {"ticket": "t.ticket_status"}),
        Dimension("sentiment", "sentiment", ["sentiment"], {"feedback": "f.sentiment_validated"}),
        Dimension("month", "month", ["month", "monthly", "per month", "each month", "over time", "trend", "trends", "timeline"],
                  {}),  # filled per dialect
        Dimension("year", "year", ["year", "yearly", "annual", "annually", "per year"], {}),
    ]
    return d


DIMENSIONS = _dims()
DIM_BY_KEY = {d.key: d for d in DIMENSIONS}
PLANS = ["Basic", "Standard", "Premium"]
TICKET_CATEGORIES = {
    "Billing & Payments": ["billing", "payment tickets", "billing tickets"],
    "Streaming Quality": ["streaming", "buffering", "streaming quality"],
    "Account Access": ["account access", "login", "log in"],
    "Device & App": ["device & app", "app issues", "app tickets"],
    "Content": ["content tickets", "content issues"],
    "Subscription": ["subscription tickets", "subscription issues"],
}


@dataclass
class Intent:
    metric: Metric | None = None
    dimension: Dimension | None = None
    filters: dict[str, str] = field(default_factory=dict)
    top_n: int | None = None
    order: str = "desc"
    special: str | None = None
    notes: list[str] = field(default_factory=list)


def _find_country(q: str) -> str | None:
    ql = f" {q.lower()} "
    for c in sorted(CANONICAL_COUNTRIES, key=len, reverse=True):
        if f" {c.lower()}" in ql:
            return c
    for alias, c in _COUNTRY_ALIASES.items():
        if len(alias) >= 3 and re.search(rf"\b{re.escape(alias)}\b", ql):
            return c
    if re.search(r"\b(usa|us|u\.s\.)\b", ql):
        return "United States"
    if re.search(r"\buk\b", ql):
        return "United Kingdom"
    return None


def parse_question(question: str) -> Intent | None:
    q = question.lower().strip()
    it = Intent()

    m = re.search(r"\b(top|bottom|best|worst|highest|lowest|most|least)\s+(\d{1,3})\b", q)
    if m:
        it.top_n = min(int(m.group(2)), 100)
        it.order = "asc" if m.group(1) in ("bottom", "worst", "lowest", "least") else "desc"
    elif re.search(r"\b(lowest|least|fewest|worst)\b", q):
        it.order = "asc"

    # special intents first
    if re.search(r"\bcust\d{6}\b", q):
        it.special = "customer_profile"
        it.filters["customer_id"] = re.search(r"\bcust\d{6}\b", q).group().upper()
        return it
    if re.search(r"\b(list|show|who are|which customers|give me|find)\b", q) and re.search(r"high[- ]risk|at[- ]risk|likely to (churn|cancel|leave)", q) \
            and not re.search(r"\b(by|per|across|for each)\b", q):
        it.special = "high_risk_list"
    country = _find_country(q)
    if country:
        it.filters["country"] = country
    for p in PLANS:
        if re.search(rf"\b{p.lower()}\b", q):
            it.filters["plan"] = p
    for cat, words in TICKET_CATEGORIES.items():
        if re.search(r"\b(" + "|".join(words) + r")\b", q):
            it.filters["issue_category"] = cat
            break
    yr = re.search(r"\b(?:in|during|for)\s+(20(?:19|2[0-6]))\b", q)
    if yr:
        it.filters["year"] = yr.group(1)
    if re.search(r"\bactive (customers|subscribers|users|members)\b", q) and "how many active" not in q:
        it.filters["active_only"] = "1"
    if it.special:
        return it

    # metric: longest matching keyword wins; "average/avg/mean" favours averaged metrics
    wants_avg = bool(re.search(r"\b(average|avg|mean)\b", q))
    best = None
    for met in METRICS:
        for kw in met.keywords:
            if re.search(rf"\b{re.escape(kw)}\b", q):
                score = len(kw) + (20 if wants_avg and "AVG(" in met.expr else 0)
                if best is None or score > best[0]:
                    best = (score, met)
    if best is None:
        return None
    it.metric = best[1]
    if it.metric.key == "active_customers":
        it.filters.pop("active_only", None)

    # dimension: prefer words after by/per/across/for each
    tail = re.search(r"\b(?:by|per|across|for each|for every|split by|broken down by|grouped by|in each)\s+(.+)$", q)
    search_space = [tail.group(1)] if tail else []
    search_space.append(q)
    for space in search_space:
        found = None
        for dim in DIMENSIONS:
            for kw in dim.keywords:
                mt = re.search(rf"\b{re.escape(kw)}\b", space)
                if mt and (found is None or mt.start() < found[0] or (mt.start() == found[0] and len(kw) > found[1])):
                    found = (mt.start(), len(kw), dim)
        if found:
            dim = found[2]
            # words that are also filters/metrics should not double as the dimension
            if dim.key == "plan" and "plan" in it.filters and not tail:
                continue
            if dim.key == "issue_subcategory" and it.metric.base != "ticket":
                continue
            if dim.key == "title" and it.metric.base != "viewing":
                continue
            if dim.key == "gender" and not tail:
                continue
            it.dimension = dim
            break
    if it.dimension is None and re.search(r"\b(most|top|which)\b.*\b(title|show|movie)s?\b", q):
        it.dimension = DIM_BY_KEY["title"]
    if it.metric.key == "churned_customers" and it.dimension is None and "reason" in q:
        it.dimension = DIM_BY_KEY["churn_reason"]
    if it.dimension and it.dimension.key == "churn_reason" and it.metric.base == "customer":
        it.metric = METRIC_BY_KEY["churned_customers"]
    if it.dimension and it.dimension.key == "title" and it.top_n is None:
        it.top_n = 10
    return it


def _dim_expr(dim: Dimension, base: str, d: Dialect) -> str | None:
    if dim.key == "month":
        return d.year_month(DATE_COL[base])
    if dim.key == "year":
        return d.year_month(DATE_COL[base]).replace("'%Y-%m'", "'%Y'").replace("'YYYY-MM'", "'YYYY'")
    return dim.exprs.get(base)


def build_sql(it: Intent, d: Dialect) -> tuple[str, str] | None:
    """Return (sql, plain-English description) or None if the combination is unsupported."""
    if it.special == "customer_profile":
        cid = it.filters["customer_id"]
        sql = (f"SELECT c.customer_id, c.first_name, c.last_name, c.country, c.customer_segment, cp.plan_name AS current_plan, "
               f"cur.monthly_price, c.registration_date, cl.churned, cl.churn_date, cl.churn_reason, "
               f"cs.churn_probability, cs.risk_tier, cs.segment_name, cs.clv_actual, cs.health_score, cs.recommended_action "
               f"{BASES['customer']} WHERE c.customer_id = '{cid}'")
        return sql, f"Profile of customer {cid}"
    if it.special == "high_risk_list":
        where = ["NOT cl.churned", "cs.risk_tier = 'High'"]
        if "country" in it.filters:
            where.append(f"c.country = '{it.filters['country']}'")
        if "plan" in it.filters:
            where.append(f"cp.plan_name = '{it.filters['plan']}'")
        n = it.top_n or 25
        sql = (f"SELECT c.customer_id, c.first_name || ' ' || c.last_name AS customer_name, c.country, cp.plan_name AS plan, "
               f"ROUND(CAST(cs.churn_probability AS NUMERIC), 3) AS churn_probability, cs.segment_name, "
               f"cs.revenue_at_risk_12m, cs.recommended_action {BASES['customer']} "
               f"WHERE {' AND '.join(where)} ORDER BY cs.churn_probability DESC LIMIT {n}")
        return sql, f"Top {n} active customers with High churn risk" + _filter_text(it)

    met = it.metric
    if met is None:
        return None
    base = met.base
    where = [met.where] if met.where else []
    if "country" in it.filters:
        where.append(f"c.country = '{it.filters['country']}'")
    if "plan" in it.filters:
        col = PLAN_COL.get(base)
        if col:
            where.append(f"{col} = '{it.filters['plan']}'")
        else:
            it.notes.append(f"Plan filter ignored: {met.label} is not tied to a plan.")
    if "issue_category" in it.filters:
        if base == "ticket":
            where.append(f"t.issue_category = '{it.filters['issue_category']}'")
        else:
            it.filters.pop("issue_category")
    if "year" in it.filters:
        y = it.filters["year"]
        date_col = "cl.churn_date" if met.key == "churned_customers" else DATE_COL[base]
        where.append(f"{date_col} >= '{y}-01-01' AND {date_col} < '{int(y) + 1}-01-01'")
    if it.filters.get("active_only") and base == "customer":
        where.append("NOT cl.churned")
    if it.dimension and it.dimension.key == "churn_reason":
        where.append("cl.churned")

    select = []
    group = ""
    dim_label = None
    if it.dimension:
        expr = _dim_expr(it.dimension, base, d)
        if it.dimension.key == "month" and met.key == "churned_customers":
            expr = d.year_month("cl.churn_date")
            where.append("cl.churned")
        if expr is None:
            it.notes.append(f"'{it.dimension.key}' is not available for {met.label}; showing the overall figure.")
        else:
            dim_label = it.dimension.label
            select.append(f"{expr} AS {dim_label}")
            if it.dimension.key in ("month", "year"):
                where.append(f"{expr} IS NOT NULL")
            group = f" GROUP BY {expr}"
    select.append(f"{met.expr} AS {met.label}")
    if met.key not in ("customers", "churned_customers", "payments", "tickets", "sessions", "feedback") and (
            dim_label or met.key in ("churn_rate", "retention_rate", "avg_churn_probability")):
        select.append("COUNT(*) AS customers" if base == "customer" else "COUNT(*) AS records")
    sql = "SELECT " + ", ".join(select) + " " + BASES[base]
    if where:
        sql += " WHERE " + " AND ".join(f"({w})" for w in where)
    sql += group
    if dim_label:
        if it.dimension.key in ("month", "year"):
            sql += f" ORDER BY {dim_label}"
        else:
            sql += f" ORDER BY {met.label} {'ASC' if it.order == 'asc' else 'DESC'}"
        if it.top_n:
            sql += f" LIMIT {it.top_n}"
    desc = pretty(met.label) + (f" by {pretty(dim_label).lower()}" if dim_label else "") + _filter_text(it)
    return sql, desc


def pretty(label: str) -> str:
    """churn_rate_pct -> 'Churn rate (%)', revenue_usd -> 'Revenue (USD)'."""
    out = label.replace("_pct", " (%)").replace("_usd", " (USD)").replace("_12m", " (12 months)").replace("_", " ")
    return out[:1].upper() + out[1:]


def _filter_text(it: Intent) -> str:
    parts = []
    if "country" in it.filters:
        parts.append(it.filters["country"])
    if "plan" in it.filters:
        parts.append(f"{it.filters['plan']} plan")
    if "year" in it.filters:
        parts.append(it.filters["year"])
    if it.filters.get("active_only"):
        parts.append("active customers")
    if "issue_category" in it.filters:
        parts.append(f"{it.filters['issue_category']} tickets")
    return f" ({', '.join(parts)})" if parts else ""


def question_to_sql(question: str, dialect: Dialect) -> tuple[str, str, list[str]] | None:
    it = parse_question(question)
    if it is None:
        return None
    built = build_sql(it, dialect)
    if built is None:
        return None
    return built[0], built[1], it.notes


EXAMPLES = [
    ("What is the churn rate by plan?", "churn_rate", "plan"),
    ("Monthly revenue trend", "revenue", "month"),
    ("Top 10 most watched titles", "watch_minutes", "title"),
    ("Average CSAT by issue category", "avg_csat", "issue_category"),
]


def few_shot_examples(d: Dialect) -> str:
    out = []
    for q, mk, dk in EXAMPLES:
        it = Intent(metric=METRIC_BY_KEY[mk], dimension=DIM_BY_KEY[dk], top_n=10 if dk == "title" else None)
        out.append(f"Q: {q}\nSQL: {build_sql(it, d)[0]}")
    return "\n\n".join(out)
