#!/usr/bin/env python3
"""
DIAGNOSTIC (report only, never writes): stored cost vs cost recomputed from tokens.

What it measures
----------------
The proxy prices a request as

    cost = max(input - cached, 0)/1e6 * input_price
         +      output          /1e6 * output_price
         +      cached          /1e6 * cached_price

(proxy.calculate_cost — same formula below).  This script recomputes every row
from its tokens and reports where that disagrees with the stored cost.

⚠️ THE DISAGREEMENTS ARE USUALLY NOT ERRORS — DO NOT "FIX" THEM.
A row's cost was written with the price in force *at the time*, and prices change.
Measured on deepseek-flash-latest (2026-09-15): 89 of 109 rows disagree, in both
directions (2026-08-06 stored $2.0730 vs recomputed $0.7105).  A blanket
recompute would overwrite months of correct history in order to repair the two
rows the fold actually damaged.

So this script has no --apply, on purpose.  The surgical repair lives in
repair_folded_cost.py, which identifies damaged rows by a positive test — the
row's delta must equal a known incoming row's cost to 1e-6 — instead of assuming
every delta is damage.

Usage
-----
    python3 maintenance/recompute_unit_cost.py
"""

import os
import sys

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)

from storage import get_models_db, get_usage_db  # noqa: E402

UNIT = "deepseek-flash-latest"
TOL = 1e-6


def recompute_cost(model: dict, rec: dict) -> float:
    it = int(rec.get("input_tokens", 0))
    ot = int(rec.get("output_tokens", 0))
    ct = int(rec.get("cached_tokens", 0))
    return ((max(it - ct, 0) / 1e6) * model.get("input_price_per_million", 0)
            + (ot / 1e6) * model.get("output_price_per_million", 0)
            + (ct / 1e6) * model.get("cached_price_per_million", 0))


def main() -> int:
    with get_models_db() as db:
        models = {m["name"]: m for m in db.find({}).to_list()}
    with get_usage_db() as db:
        records = db.find({}).to_list()

    print("=== disagreement by model (rows are not all written at today's prices) ===")
    print("  %-30s %5s %14s %16s" % ("model", "rows", "total delta", "worst row delta"))
    for name, m in sorted(models.items()):
        if m.get("type") == "local":
            continue                      # priced on time, not tokens
        rows = [r for r in records if r.get("model_name") == name]
        if not rows:
            continue
        deltas = [recompute_cost(m, r) - float(r.get("cost", 0.0)) for r in rows]
        print("  %-30s %5d %14.6f %16.6f" % (name, len(rows), sum(deltas),
                                             max(abs(d) for d in deltas)))

    unit = models.get(UNIT)
    if unit is None:
        sys.exit("no model named %s" % UNIT)

    rows = sorted([r for r in records if r.get("model_name") == UNIT],
                  key=lambda r: r.get("date", ""))
    off = [(r, recompute_cost(unit, r) - float(r.get("cost", 0.0))) for r in rows]
    off = [(r, d) for r, d in off if abs(d) > TOL]

    print()
    print("=== %s: %d of %d rows disagree ===" % (UNIT, len(off), len(rows)))
    print("  (price %.3f / %.3f / %.3f)"
          % (unit.get("input_price_per_million", 0),
             unit.get("output_price_per_million", 0),
             unit.get("cached_price_per_million", 0)))
    for r, d in off:
        print("    %s  stored $%10.6f  recomputed $%10.6f  delta $%+10.6f"
              % (r.get("date"), float(r.get("cost", 0.0)),
                 float(r.get("cost", 0.0)) + d, d))
    print()
    print("  Reminder: this is a diagnostic.  Most of these deltas are price")
    print("  history and must stay.  Damaged rows are identified by exact match")
    print("  against a known incoming cost — see repair_folded_cost.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
