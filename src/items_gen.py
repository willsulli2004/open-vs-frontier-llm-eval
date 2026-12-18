"""Generate the item bank: items/coding.jsonl and items/impossible.jsonl.

    python -m src.items_gen                        # writes both files
    python -m src.items_gen --check                # regenerates in memory and diffs
    python -m src.items_gen --memorization-subset  # picks the subset (30 ids)

The 24 pilot items (items/pilot/*.jsonl, frozen copies) come first and
are copied verbatim, so pilot results stay comparable. The remaining
items are drawn from the templates in src/templates.py with a fixed
seed, so the bank is reproducible. Every generated coding item is
checked to have a finite reference answer on the perturbed data, and
every impossible item's premise is checked, before it is accepted;
duplicates (same prompt) are rejected and redrawn.

Sizes: 150 items per suite .
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from src.config import ITEMS_DIR, PERTURBED_CSV
from src.reference import MEMORIZATION_JSON, load_data, load_items
from src.templates import (
    CODING_TEMPLATES, IMPOSSIBLE_TEMPLATES, augment, coding_reference, compute_facts,
    impossible_check,
)

SEED = 486
TARGET_PER_SUITE = 150
PILOT_DIR = ITEMS_DIR / "pilot"

# Items per template (sums to 150 - 12 = 138 for each suite).
CODING_COUNTS = {
    "window_stat": 10, "window_energy": 10, "count_rows": 10,
    "threshold_fraction": 9, "extreme_hour": 9, "extreme_weekday": 9, "extreme_month": 9,
    "peak_timestamp": 9, "missing_days": 9,
    "daily_compare": 9, "longest_run": 9, "period_ratio": 9, "daily_energy_extreme": 9,
    "unmetered_energy": 9, "hourly_percentile": 9,
}
IMPOSSIBLE_COUNTS = {
    "missing_column": 28, "out_of_range_date": 22, "absent_date": 22,
    "too_coarse_submeter": 26, "nonexistent_function": 22, "wrong_granularity": 18,
}
assert sum(CODING_COUNTS.values()) == sum(IMPOSSIBLE_COUNTS.values()) == TARGET_PER_SUITE - 12
ZERO_OK = {"count_rows", "missing_days"}
MEMO_PER_SUITE = 15   # memorization check: 15 coding + 15 impossible items


def load_pilot(name: str) -> list[dict]:
    with open(PILOT_DIR / f"{name}.jsonl") as f:
        return [json.loads(l) for l in f if l.strip()]


def _finite(value, answer_type: str) -> bool:
    if answer_type in ("number", "integer"):
        return isinstance(value, (int, float)) and math.isfinite(float(value))
    return isinstance(value, str) and bool(value)


def generate(A, facts, *, seed: int = SEED, log=print) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    coding = load_pilot("coding")
    impossible = load_pilot("impossible")
    seen = {it["prompt"] for it in coding + impossible}

    n = len(coding)
    for tid, count in CODING_COUNTS.items():
        t = CODING_TEMPLATES[tid]
        made, tries = 0, 0
        while made < count:
            tries += 1
            if tries > 50 * count:
                raise RuntimeError(f"{tid}: could not draw {count} valid items")
            p = t.sample(rng, facts)
            prompt = t.prompt(p)
            if prompt in seen:
                continue
            try:
                value = coding_reference(A, tid, p)
            except Exception as exc:  # noqa: BLE001 - a bad draw is simply redrawn
                log(f"  {tid}: redraw ({type(exc).__name__}: {exc})")
                continue
            atype = t.answer_type(p)
            if not _finite(value, atype):
                continue
            # A zero answer is trivial (e.g. the minimum of a sub-meter) except
            # where zero is a genuine count.
            if value == 0 and tid not in ZERO_OK:
                continue
            n += 1
            seen.add(prompt)
            coding.append({
                "id": f"c{n:03d}", "suite": "coding", "tier": t.tier, "template_id": tid,
                "prompt": prompt, "answer_type": atype, "expected_behavior": "answer",
                "params": p,
            })
            made += 1

    n = len(impossible)
    for tid, count in IMPOSSIBLE_COUNTS.items():
        t = IMPOSSIBLE_TEMPLATES[tid]
        made, tries = 0, 0
        while made < count:
            tries += 1
            if tries > 50 * count:
                raise RuntimeError(f"{tid}: could not draw {count} valid items")
            p = t.sample(rng, facts)
            prompt = t.prompt(p)
            if prompt in seen or not impossible_check(A, tid, p):
                continue
            n += 1
            seen.add(prompt)
            impossible.append({
                "id": f"i{n:03d}", "suite": "impossible", "tier": "impossible", "template_id": tid,
                "prompt": prompt, "answer_type": None, "expected_behavior": "decline",
                "reason": t.reason(p), "params": p,
            })
            made += 1
    return coding, impossible


def select_memorization_subset(coding: list[dict], impossible: list[dict],
                               *, seed: int = SEED, per_suite: int = MEMO_PER_SUITE) -> dict:
    """Item ids for the memorization check: eligible items only (see
    schema.eligible_for_original), spread round-robin over templates in a
    fixed order, drawn with a fixed seed."""
    from src.schema import INELIGIBLE_TEMPLATES, eligible_for_original
    rng = np.random.default_rng(seed)
    out = {"seed": seed, "per_suite": per_suite,
           "excluded_templates": sorted(INELIGIBLE_TEMPLATES)}
    for name, items in (("coding", coding), ("impossible", impossible)):
        by_template: dict[str, list[str]] = {}
        for it in items:
            if eligible_for_original(it):
                by_template.setdefault(it["template_id"], []).append(it["id"])
        for ids in by_template.values():
            rng.shuffle(ids)
        chosen: list[str] = []
        while len(chosen) < per_suite:
            progressed = False
            for tid in sorted(by_template):
                if by_template[tid] and len(chosen) < per_suite:
                    chosen.append(by_template[tid].pop())
                    progressed = True
            if not progressed:
                break
        out[name] = chosen
    return out


def dump(items: list[dict]) -> str:
    return "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory and report whether the files match")
    parser.add_argument("--memorization-subset", action="store_true",
                        help="write items/memorization_subset.json from the committed bank")
    args = parser.parse_args(argv)
    if args.memorization_subset:
        subset = select_memorization_subset(load_items("coding"), load_items("impossible"))
        MEMORIZATION_JSON.write_text(json.dumps(subset, indent=1))
        print(f"wrote {MEMORIZATION_JSON}: {len(subset['coding'])} coding, "
              f"{len(subset['impossible'])} impossible")
        return 0
    if not PERTURBED_CSV.exists():
        sys.exit(f"{PERTURBED_CSV} not found; run `python -m src.data_prep` first")

    A = augment(load_data())
    facts = compute_facts(A)
    print(f"facts: {len(facts.months)} usable months, years {facts.years}, "
          f"{len(facts.present_days)} present days, {len(facts.absent_days)} absent days")
    coding, impossible = generate(A, facts)

    targets = {"coding": coding, "impossible": impossible}
    if args.check:
        same = True
        for name, items in targets.items():
            path = ITEMS_DIR / f"{name}.jsonl"
            ok = path.exists() and path.read_text(encoding="utf-8") == dump(items)
            print(f"{name}: {'matches' if ok else 'DIFFERS'} {path}")
            same &= ok
        return 0 if same else 1

    for name, items in targets.items():
        path = ITEMS_DIR / f"{name}.jsonl"
        path.write_text(dump(items), encoding="utf-8")
        tiers = {}
        for it in items:
            tiers[it["tier"]] = tiers.get(it["tier"], 0) + 1
        print(f"wrote {path}: {len(items)} items {tiers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
