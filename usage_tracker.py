"""
Extract token usage from LLM responses and persist daily aggregates.

Handles multiple provider response formats gracefully:
  - Standard OpenAI-compatible  (usage.prompt_tokens / completion_tokens)
  - Google Gemini               (usageMetadata.promptTokenCount / …)
  - Falls back to returning None when usage is unrecognised
"""

import json
from datetime import date
from functools import lru_cache
from storage import get_usage_db


# ---------------------------------------------------------------------------
# Derived day keys (week / month), stored at write time
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _day_keys(day: str) -> tuple[str, str]:
    """``(week, month)`` keys for an ISO date string.

    The one place these are computed: :func:`record_usage` stores them on every
    upsert and :func:`backfill_usage_keys` fills them in for older records, so
    the writer and the migration cannot drift apart. Cached per day because
    the writer runs on every proxied request and a strftime per request is
    pure overhead.

    ``%Y-W%W`` is deliberately the key the weekly report used to compute at
    read time, bit for bit (Monday-based weeks; days before the first Monday
    of a year land in week 00), so grouping by the stored field reproduces the
    old numbers exactly.
    """
    d = date.fromisoformat(day)
    return d.strftime("%Y-W%W"), day[:7]


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def extract_usage_from_json(data: dict) -> dict | None:
    """
    Given a parsed JSON response body from a chat completion, return:

        {
            "input_tokens": int,    # total prompt tokens (cached_tokens is a subset)
            "output_tokens": int,
            "cached_tokens": int,   # subset of input_tokens; 0 if unknown
        }

    or None if no usage information was found.
    """
    usage = data.get("usage")
    if usage and isinstance(usage, dict):
        return {
            "input_tokens":  usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "cached_tokens": _cached_tokens(usage),
        }

    # Google Gemini format (usageMetadata)
    gm = data.get("usageMetadata")
    if gm and isinstance(gm, dict):
        return {
            "input_tokens":  gm.get("promptTokenCount", 0),
            "output_tokens": gm.get("candidatesTokenCount", 0),
            "cached_tokens": gm.get("cachedContentTokenCount", 0),
        }

    return None


def _cached_tokens(usage: dict) -> int:
    """Try to find a cached-token count in an OpenAI-style usage block."""
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        return details.get("cached_tokens", 0)
    # Some providers nest under usage.prompt_cache_hit_tokens, etc.
    for key in ("prompt_cache_hit_tokens", "cache_read_input_tokens", "cached_tokens"):
        if key in usage:
            return usage[key]
    return 0


def extract_usage_from_sse_line(data_line: str) -> dict | None:
    """
    Parse an SSE data line (the string between 'data: ' and the newline).
    Returns usage dict or None.
    """
    if not data_line or data_line == "[DONE]":
        return None
    try:
        return extract_usage_from_json(json.loads(data_line))
    except (json.JSONDecodeError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def record_usage(
    model_name: str,
    model_display: str,
    model_type: str,        # "remote" or "local"
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int,
    cost: float,
    duration_seconds: float = 0.0,
):
    """Upsert the daily usage record for a model, accumulating values.

    One atomic upsert replaces the old find-then-insert-or-update (two round
    trips, and a race between the check and the write).  ``date`` and the
    model metadata ride along via ``set`` so an inserted record carries
    them, exactly as the old insert path did.
    """
    today = date.today().isoformat()
    record_id = f"{today}:{model_name}"
    week, month = _day_keys(today)

    with get_usage_db() as db:
        db.update_one(
            {"_id": record_id},
            set={
                "date": today,
                # Derived keys, written here so the weekly/monthly reports are
                # a plain group() instead of a per-document date parse. set=
                # makes every write self-healing if an older record is missing
                # them; backfill_usage_keys() covers the rest.
                "week": week,
                "month": month,
                "model_name": model_name,
                "model_display": model_display,
                "model_type": model_type,
            },
            inc={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
                "cost": cost,
                "requests": 1,
                "duration_seconds": duration_seconds,
            },
            upsert=True,
        )

    # Compact monthly when dead records exceed 30%
    if date.today().day == 1:
        _maybe_compact("usage")


def backfill_usage_keys() -> int:
    """Set ``week``/``month`` on usage records that predate the fields.

    Idempotent: returns the number of documents updated, 0 on an already
    migrated or empty collection, so it is safe to run on every startup and
    from the command line (``python usage_tracker.py --backfill``). Same shape
    as BotTalk's ``backfill_modified_at``.

    A record with no ``date`` is left alone — it cannot be keyed, and the
    reports filter on ``date`` anyway.
    """
    with get_usage_db() as db:
        stale = db.find({"week": {"$exists": False}}).to_list()
        migrated = 0
        for r in stale:
            day = r.get("date")
            if not day:
                continue
            week, month = _day_keys(day)
            db.update_one({"_id": r["_id"]}, set={"week": week, "month": month})
            migrated += 1
    return migrated


def _maybe_compact(collection_name: str):
    """Check dead_ratio and compact if above 30%."""
    from storage import get_usage_db, get_models_db, get_settings_db

    dbs = {
        "usage": get_usage_db,
        "models": get_models_db,
        "settings": get_settings_db,
    }
    opener = dbs.get(collection_name)
    if not opener:
        return
    try:
        with opener() as db:
            stats = db.stats()
            if stats.get("dead_ratio", 0) > 0.30:
                print(f"[moofile] Compacting {collection_name}.bson "
                      f"(dead_ratio={stats['dead_ratio']:.0%})")
                db.compact()
    except Exception as e:
        print(f"[moofile] Compaction failed for {collection_name}: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Usage tracker maintenance.")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="set week/month on usage records that lack them (idempotent)",
    )
    args = parser.parse_args()
    if args.backfill:
        print(f"backfilled week/month on {backfill_usage_keys()} usage record(s)")
