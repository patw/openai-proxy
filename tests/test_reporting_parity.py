"""The store-side reports must equal the old Python-loop implementations.

The daily/weekly/monthly/per-model/lifetime rollups were rewritten from
defaultdict accumulation into grouped queries. These tests keep a reference
implementation of the *old* shape and assert the two agree row for row, so a
future query change cannot quietly alter a report — the same technique used to
verify the rewrite against a copy of the live database.
"""

from datetime import date, timedelta
from collections import defaultdict

import pytest

import reporting
from storage import get_usage_db
from usage_tracker import _day_keys, backfill_usage_keys, record_usage


# ---------------------------------------------------------------------------
# Reference rows
# ---------------------------------------------------------------------------

def _seed():
    """Twelve records over six dates, three models, one legacy row.

    Costs are awkward on purpose (repeating decimals) so a rounding or
    summation-order difference would show up.
    """
    rows = []
    base = date(2026, 11, 20)
    for i in range(6):
        day = (base + timedelta(days=i)).isoformat()
        for m, (inp, out, cached, cost) in {
            "m-a": (1000, 100, 400, 0.0333333),
            "m-b": (250, 25, 0, 0.0166667),
        }.items():
            rows.append({
                "_id": f"{day}:{m}:{i}", "date": day, "model_name": m,
                "model_display": m.upper(), "model_type": "remote",
                "input_tokens": inp, "output_tokens": out,
                "cached_tokens": cached, "cost": cost, "requests": 1,
            })
    # A legacy record with no display name, and no week/month keys.
    rows.append({
        "_id": "legacy", "date": (base + timedelta(days=2)).isoformat(),
        "model_name": "legacy-model", "model_type": "local",
        "input_tokens": 10, "output_tokens": 1, "cached_tokens": 0,
        "cost": 0.000001, "requests": 1,
    })
    with get_usage_db() as db:
        db.insert_many(rows)


def _records():
    with get_usage_db() as db:
        return db.find({}).to_list()


def _ref_rows(key_fn, name, days):
    """The old implementation: fetch, accumulate, sort."""
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    acc = defaultdict(lambda: {"cost": 0.0, "input_tokens": 0, "output_tokens": 0,
                               "cached_tokens": 0, "requests": 0})
    for r in _records():
        if r["date"] < cutoff:
            continue
        k = key_fn(r)
        acc[k]["cost"] += r.get("cost", 0)
        acc[k]["input_tokens"] += r.get("input_tokens", 0)
        acc[k]["output_tokens"] += r.get("output_tokens", 0)
        acc[k]["cached_tokens"] += r.get("cached_tokens", 0)
        acc[k]["requests"] += r.get("requests", 0)
    out = []
    for k in sorted(acc):
        v = acc[k]
        total = v["input_tokens"]
        out.append({
            name: k, "cost": round(v["cost"], 6),
            "input_tokens": max(total - v["cached_tokens"], 0),
            "output_tokens": v["output_tokens"], "cached_tokens": v["cached_tokens"],
            "requests": v["requests"], "total_input_tokens": total,
        })
    return out


# ---------------------------------------------------------------------------
# Derived keys
# ---------------------------------------------------------------------------

def test_day_keys_are_the_read_time_keys_the_reports_used():
    # Same expressions the old weekly/monthly reports computed per record.
    for day in ("2026-12-08", "2026-01-01", "2026-01-04", "2025-12-31"):
        d = date.fromisoformat(day)
        assert _day_keys(day) == (d.strftime("%Y-W%W"), day[:7])


def test_day_keys_is_cached_per_day():
    assert _day_keys("2026-12-08") is _day_keys("2026-12-08")


def test_record_usage_writes_week_and_month():
    record_usage("m1", "Model One", "remote", 10, 2, 3, 0.01)
    row = [r for r in _records() if r["model_name"] == "m1"][0]
    assert row["week"] == _day_keys(row["date"])[0]
    assert row["month"] == row["date"][:7]


# ---------------------------------------------------------------------------
# Backfill
# ---------------------------------------------------------------------------

def test_backfill_fills_legacy_rows_and_is_idempotent():
    _seed()
    assert all("week" not in r for r in _records())
    assert backfill_usage_keys() == 13
    assert backfill_usage_keys() == 0
    for r in _records():
        assert r["week"] == _day_keys(r["date"])[0]
        assert r["month"] == r["date"][:7]


def test_backfill_skips_a_record_without_a_date():
    with get_usage_db() as db:
        db.insert({"_id": "no-date", "cost": 1.0})
    assert backfill_usage_keys() == 0
    row = [r for r in _records() if r["_id"] == "no-date"][0]
    assert "week" not in row


# ---------------------------------------------------------------------------
# Reports == reference
# ---------------------------------------------------------------------------

@pytest.fixture
def seeded():
    _seed()
    backfill_usage_keys()
    return None


def test_daily_matches_reference(seeded):
    assert reporting.get_daily_usage(30) == _ref_rows(lambda r: r["date"], "date", 30)


def test_weekly_matches_reference(seeded):
    assert reporting.get_weekly_summary(91) == _ref_rows(
        lambda r: _day_keys(r["date"])[0], "week", 91
    )


def test_monthly_matches_reference(seeded):
    assert reporting.get_monthly_summary(365) == _ref_rows(
        lambda r: r["date"][:7], "month", 365
    )


def test_per_model_matches_reference(seeded):
    cutoff = (date.today() - timedelta(days=30)).isoformat()
    acc = defaultdict(lambda: {"cost": 0.0, "input_tokens": 0, "output_tokens": 0,
                               "cached_tokens": 0, "requests": 0})
    for r in _records():
        if r["date"] < cutoff:
            continue
        mn = r.get("model_display") or r["model_name"]
        acc[mn]["cost"] += r.get("cost", 0)
        acc[mn]["input_tokens"] += r.get("input_tokens", 0)
        acc[mn]["output_tokens"] += r.get("output_tokens", 0)
        acc[mn]["cached_tokens"] += r.get("cached_tokens", 0)
        acc[mn]["requests"] += r.get("requests", 0)
    want = []
    for mn in sorted(acc, key=lambda m: acc[m]["cost"], reverse=True):
        v = acc[mn]
        total = v["input_tokens"]
        want.append({"model": mn, "cost": round(v["cost"], 6),
                     "input_tokens": max(total - v["cached_tokens"], 0),
                     "output_tokens": v["output_tokens"],
                     "cached_tokens": v["cached_tokens"], "requests": v["requests"],
                     "total_input_tokens": total})
    assert reporting.get_per_model_summary(30) == want


def test_per_model_coalesces_a_missing_or_null_display(seeded):
    models = {m["model"] for m in reporting.get_per_model_summary(30)}
    # The legacy row has no model_display: it belongs to "legacy-model",
    # never to a None bucket.
    assert "legacy-model" in models
    assert None not in models


def test_lifetime_matches_reference(seeded):
    rows = _records()
    total_input = sum(r.get("input_tokens", 0) for r in rows)
    cached = sum(r.get("cached_tokens", 0) for r in rows)
    output = sum(r.get("output_tokens", 0) for r in rows)
    got = reporting.get_lifetime_summary()
    assert got["total_input_tokens"] == total_input
    assert got["cached_tokens"] == cached
    assert got["output_tokens"] == output
    assert got["requests"] == len(rows)
    assert got["cost"] == round(sum(r.get("cost", 0) for r in rows), 6)
    assert got["total_tokens"] == total_input + output
    assert got["non_cached_input_tokens"] == max(total_input - cached, 0)


def test_lifetime_on_an_empty_collection_is_zeroed(seeded):
    from storage import get_usage_db as opener

    with opener() as db:
        db.delete_many({})
    got = reporting.get_lifetime_summary()
    assert got["cost"] == 0 and got["requests"] == 0 and got["total_tokens"] == 0
