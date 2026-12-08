"""
Reporting and chart generation for token usage and cost.

Provides aggregation queries against the usage collection and
generates matplotlib bar charts as PNGs.
"""

import io
import base64
from datetime import date, timedelta
from moofile import sum as moo_sum

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from storage import get_usage_db


# Every usage row carries the same five counters. One tuple of accumulators
# shared by all the report queries, so a new counter is added in one place.
_USAGE_AGG = (
    moo_sum("cost"),
    moo_sum("input_tokens"),
    moo_sum("output_tokens"),
    moo_sum("cached_tokens"),
    moo_sum("requests"),
)


def _report_row(row: dict, key_field: str, key_name: str) -> dict:
    """Shape one aggregate row into a report row.

    ``input_tokens`` in the DB *includes* cached tokens; the reports expose the
    non-cached (fresh, fully-priced) subset as ``input_tokens`` and keep the
    raw total as ``total_input_tokens``. Row arithmetic (ratios, per-request
    cost) stays in Python — see ``_enrich_row``.
    """
    total_input = row.get("sum_input_tokens", 0)
    cached = row.get("sum_cached_tokens", 0)
    return {
        key_name: row[key_field],
        "cost": round(row.get("sum_cost", 0.0), 6),
        "input_tokens": max(total_input - cached, 0),
        "output_tokens": row.get("sum_output_tokens", 0),
        "cached_tokens": cached,
        "requests": row.get("sum_requests", 0),
        "total_input_tokens": total_input,
    }


def get_daily_usage(days: int = 30) -> list:
    """
    Return daily usage summaries for the last N days.

    Each row: {date, cost, input_tokens (non-cached), output_tokens,
               cached_tokens, total_input_tokens, requests}

    Grouped in the store: the old version fetched every record in the window
    and accumulated a defaultdict, which is the same answer with more decode.
    """
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    with get_usage_db() as db:
        rows = (
            db.find({"date": {"$gte": cutoff}})
            .group("date")
            .agg(*_USAGE_AGG)
            .sort("date")
            .to_list()
        )
    return [_report_row(r, "date", "date") for r in rows]


def get_weekly_summary(days: int = 91) -> list:
    """Aggregate cost by ISO week. Returns [{week, cost, …}, …].

    ``week`` is written by ``usage_tracker.record_usage`` (``%Y-W%W``) and
    backfilled onto older records, so this is a plain group by a stored field
    rather than a date parse per document.
    """
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    with get_usage_db() as db:
        rows = (
            db.find({"date": {"$gte": cutoff}})
            .group("week")
            .agg(*_USAGE_AGG)
            .sort("week")
            .to_list()
        )
    return [_report_row(r, "week", "week") for r in rows]


def get_monthly_summary(days: int = 365) -> list:
    """Aggregate cost by month. Returns [{month, cost, …}, …]."""
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    with get_usage_db() as db:
        rows = (
            db.find({"date": {"$gte": cutoff}})
            .group("month")
            .agg(*_USAGE_AGG)
            .sort("month")
            .to_list()
        )
    return [_report_row(r, "month", "month") for r in rows]


def get_per_model_summary(days: int = 30) -> list:
    """Cost breakdown by model for the last N days.

    The group key coalesces: ``model_display`` falling back to ``model_name``,
    so a record written before display names existed still lands under a real
    model instead of a ``None`` bucket. Sorted by total cost, descending; ties
    keep first-seen order.
    """
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    with get_usage_db() as db:
        rows = (
            db.find({"date": {"$gte": cutoff}})
            .group("model_display", fallbacks=["model_name"])
            .agg(*_USAGE_AGG)
            .sort([("sum_cost", True)])
            .to_list()
        )
    return [_report_row(r, "model_display", "model") for r in rows]


def get_lifetime_summary() -> dict:
    """Running totals over *every* usage record the proxy has ever logged.

    No date filter — a true lifetime figure across the whole collection, folded
    in the store (``totals()`` is ``group(None)``: one row of sums) instead of
    fetching the whole collection to add it up here.
    """
    with get_usage_db() as db:
        row = db.find({}).totals(*_USAGE_AGG).first() or {}

    total_input = row.get("sum_input_tokens", 0)
    cached = row.get("sum_cached_tokens", 0)
    output = row.get("sum_output_tokens", 0)

    non_cached = max(total_input - cached, 0)
    total = total_input + output

    def _pct(x):
        return round(x / total * 100) if total else 0

    return {
        "total_input_tokens": total_input,
        "non_cached_input_tokens": non_cached,
        "cached_tokens": cached,
        "output_tokens": output,
        "requests": row.get("sum_requests", 0),
        "cost": round(row.get("sum_cost", 0.0), 6),
        "total_tokens": total,
        "total_input_pct": _pct(total_input),
        "non_cached_pct": _pct(non_cached),
        "cached_pct": _pct(cached),
        "output_pct": _pct(output),
    }


def _row_totals(rows: list) -> dict:
    """Sum input/output/cached/requests/cost across aggregated rows.

    Used for table footer "accumulated total" rows. Note the aggregated rows
    already expose ``input_tokens`` as *non-cached* input, so the footer Input
    column is the sum of non-cached input across the window. Each token bucket
    also carries its share of the window's total tokens (``_pct`` fields).
    """
    input_tok = sum(r.get("input_tokens", 0) for r in rows)
    cached = sum(r.get("cached_tokens", 0) for r in rows)
    output = sum(r.get("output_tokens", 0) for r in rows)
    total = input_tok + cached + output

    def _pct(x):
        return round(x / total * 100) if total else 0

    return {
        "input_tokens": input_tok,
        "output_tokens": output,
        "cached_tokens": cached,
        "requests": sum(r.get("requests", 0) for r in rows),
        "cost": round(sum(r.get("cost", 0) for r in rows), 6),
        "total_tokens": total,
        "input_pct": _pct(input_tok),
        "cached_pct": _pct(cached),
        "output_pct": _pct(output),
    }


def get_lifetime_summary() -> dict:
    """Running totals over *every* usage record the proxy has ever logged.

    No date filter — a true lifetime figure across the whole collection.
    Input tokens are returned both raw (including cached) and as the
    non-cached (fresh, fully-priced) subset for clarity.
    """
    with get_usage_db() as db:
        records = db.find({}).to_list()

    total_input = 0
    cached = 0
    output = 0
    requests = 0
    cost = 0.0
    for r in records:
        total_input += r.get("input_tokens", 0)
        cached += r.get("cached_tokens", 0)
        output += r.get("output_tokens", 0)
        requests += r.get("requests", 0)
        cost += r.get("cost", 0)

    non_cached = max(total_input - cached, 0)
    total = total_input + output

    def _pct(x):
        return round(x / total * 100) if total else 0

    return {
        "total_input_tokens": total_input,
        "non_cached_input_tokens": non_cached,
        "cached_tokens": cached,
        "output_tokens": output,
        "requests": requests,
        "cost": round(cost, 6),
        "total_tokens": total,
        "total_input_pct": _pct(total_input),
        "non_cached_pct": _pct(non_cached),
        "cached_pct": _pct(cached),
        "output_pct": _pct(output),
    }


def _enrich_row(row: dict) -> dict:
    """Add derived fields to an aggregated usage row (mutates and returns it).

    - total_tokens     : total input (incl. cached) + output tokens
    - cached_ratio     : fraction of input tokens served from cache (0..1)
    - cost_per_request : average cost per request in the window
    """
    total_input = row.get(
        "total_input_tokens", row["input_tokens"] + row["cached_tokens"]
    )
    row["total_tokens"] = total_input + row["output_tokens"]
    row["cached_ratio"] = (
        round(row["cached_tokens"] / total_input, 6) if total_input else 0.0
    )
    row["cost_per_request"] = (
        round(row["cost"] / row["requests"], 6) if row["requests"] else 0.0
    )
    return row


def get_reports_payload(days: int = 30) -> dict:
    """
    Everything the /reports page shows, as plain data (no charts) for the
    JSON API. ``days`` controls the daily + per-model window; weekly and
    monthly use fixed lookbacks (91 and 365 days) so the growth series stay
    stable as ``days`` changes.
    """
    daily = get_daily_usage(days)
    weekly = get_weekly_summary(91)
    monthly = get_monthly_summary(365)
    per_model = get_per_model_summary(days)

    today = date.today().isoformat()
    week_start = (date.today() - timedelta(days=date.today().weekday())).isoformat()
    month_start = date.today().replace(day=1).isoformat()

    def _sum_costs(rows, since):
        return round(sum(r["cost"] for r in rows if r.get("date", "") >= since), 6)

    total_cost = sum(r["cost"] for r in per_model)

    for r in daily:
        _enrich_row(r)
    for r in weekly:
        _enrich_row(r)
    for r in monthly:
        _enrich_row(r)
    for r in per_model:
        _enrich_row(r)
        r["pct_of_total_cost"] = round(r["cost"] / total_cost, 6) if total_cost else 0.0

    return {
        "generated": date.today().isoformat(),
        "days": days,
        "totals": {
            "today": _sum_costs(daily, today),
            "week": _sum_costs(daily, week_start),
            "month": _sum_costs(daily, month_start),
        },
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "per_model": per_model,
        "daily_totals": _row_totals(daily),
        "per_model_totals": _row_totals(per_model),
        "lifetime": get_lifetime_summary(),
    }


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------

def _fig_to_b64(fig: plt.Figure) -> str:
    """Convert a matplotlib figure to a base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


def daily_cost_chart(days: int = 30) -> str:
    """Bar chart of daily cost over the last N days. Returns base64 PNG."""
    data = get_daily_usage(days)
    if not data:
        return ""

    dates = [d["date"] for d in data]
    costs = [d["cost"] for d in data]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(dates, costs, color="#4a90d9", edgecolor="white")
    ax.set_title("Daily Token Spend", fontsize=14, fontweight="bold")
    ax.set_ylabel("Cost ($)")
    ax.set_xlabel("Date")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("$%.2f"))
    fig.autofmt_xdate(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_b64(fig)


def monthly_cost_chart(months: int = 12) -> str:
    """Bar chart of monthly cost. Returns base64 PNG."""
    data = get_monthly_summary(months * 31)
    if not data:
        return ""

    months_labels = [d["month"] for d in data]
    costs = [d["cost"] for d in data]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(months_labels, costs, color="#e67e22", edgecolor="white")
    ax.set_title("Monthly Token Spend", fontsize=14, fontweight="bold")
    ax.set_ylabel("Cost ($)")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("$%.2f"))
    fig.autofmt_xdate(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_b64(fig)


def model_breakdown_chart(days: int = 30) -> str:
    """Horizontal bar chart of cost per model. Returns base64 PNG."""
    data = get_per_model_summary(days)
    if not data:
        return ""

    models = [d["model"] for d in data]
    costs = [d["cost"] for d in data]

    fig, ax = plt.subplots(figsize=(8, max(3, len(models) * 0.5)))
    colors = ["#4a90d9", "#e67e22", "#2ecc71", "#e74c3c", "#9b59b6",
              "#1abc9c", "#f39c12", "#34495e"]
    ax.barh(models, costs, color=colors[:len(models)], edgecolor="white")
    ax.set_title(f"Cost per Model (last {days} days)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Cost ($)")
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("$%.2f"))
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    fig.tight_layout()
    return _fig_to_b64(fig)


def token_volume_chart(days: int = 30) -> str:
    """
    Stacked bar chart: non-cached input + cached input + output tokens per day.

    ``get_daily_usage`` now returns ``input_tokens`` as non-cached input,
    so we stack: non-cached (blue), cached (green), output (orange).
    """
    data = get_daily_usage(days)
    if not data:
        return ""

    dates = [d["date"] for d in data]
    non_cached = [d["input_tokens"] for d in data]    # already non-cached
    caches = [d["cached_tokens"] for d in data]
    outputs = [d["output_tokens"] for d in data]
    # Total input = non-cached + cached (for the bottom of output bar)
    total_input = [non_cached[i] + caches[i] for i in range(len(data))]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(dates, non_cached, label="Input (non-cached)", color="#4a90d9", edgecolor="white")
    ax.bar(dates, caches, bottom=non_cached, label="Input (cached)",
           color="#2ecc71", edgecolor="white")
    ax.bar(dates, outputs, bottom=total_input, label="Output tokens",
           color="#e67e22", edgecolor="white")
    ax.set_title("Daily Token Volume (input cached / non-cached / output)",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("Tokens (millions)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x / 1_000_000:.1f}M"))
    ax.legend()
    fig.autofmt_xdate(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_b64(fig)
