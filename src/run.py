"""Runner: items x models [x samples] -> results/raw/<run_id>.csv

    python -m src.run --dry-run                                   # plan, sends nothing
    python -m src.run --run-id full --samples 3 --max-usd 40      # full run, k=3
    python -m src.run --run-id memo --dataset original --max-usd 3   # subset, original data
    python -m src.run --run-id rule --prompt-variant scoring_rule --max-usd 15   # scoring-rule prompt

One row per (model, item, sample): the item fields, every clients.Result
field, the estimated cost, every grader.Grade field, and provenance
(prompt variant, dataset, effort, output cap). Rows are appended as they
finish, so a run can be stopped and resumed: triples already in the CSV
are skipped, and an existing run_id is only appended to when its
meta.json shows the same prompt, dataset, tolerance, settings and model
IDs (otherwise the run is refused). Running some models now and others later into the same
run_id is fine; conditions are identical, only the wall-clock order
differs. A run_id must not mix datasets, prompt variants or settings:
analyze.py treats one file as one condition.

Cost guard: the estimated cost (tokens x list price) of the whole run,
including rows already in the file, is tracked, and the run stops before
the request that would pass --max-usd. Each model also stops after
`MAX_CONSECUTIVE_ERRORS` failed requests in a row (e.g. a billing, auth or
usage-limit problem), so a dead endpoint does not burn through the item
bank. Re-running the same command later retries exactly the requests that
errored: their rows are dropped from the CSV and replaced by the retry.

--dataset original sends the memorization subset rendered under the
original column names and dates, with the original dataset card, against
the original file, graded with items/answers_original.json.

A <run_id>.meta.json next to the CSV records the settings, prices, prompt
hash and dataset hash the run was made with (no changes after seeing results).
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src import grader as grader_mod
from src.clients import RESULT_FIELDS, Result, ask
from src.config import MODELS, RAW_RESULTS_DIR, REQUEST_PARAMS, SETTINGS
from src.prices import COST_COLUMN, PRICES, cost_usd
from src.prompts import VARIANTS, system_prompt, user_prompt
from src.reference import (ANSWERS_JSON, ANSWERS_ORIGINAL_JSON, MEMORIZATION_JSON, load_items)
from src.sandbox import run_code
from src.schema import PERTURBED, Schema, original_schema, render_item

# Open models first (cheap shake-out), then frontier. Decided Oct 29.
DEFAULT_MODEL_ORDER = ["glm", "deepseek", "fable", "astra"]
MAX_CONSECUTIVE_ERRORS = 3

ITEM_FIELDS = ["run_id", "item_id", "suite", "tier", "template_id", "sample"]
GRADE_FIELDS = ["label", "detail", "score", "model_answer", "reason",
                "code", "stdout", "stderr", "exit_code", "sandbox_s"]
PROVENANCE_FIELDS = ["prompt_variant", "dataset", "reasoning_effort", "max_output_tokens"]
COLUMNS = ITEM_FIELDS + RESULT_FIELDS + GRADE_FIELDS + PROVENANCE_FIELDS


# --------------------------------------------------------------- items
def select_items(suite: str, limit: int | None, ids: list[str] | None = None) -> list[dict]:
    """Items of the suite(s); `ids` picks specific items (bank order kept)."""
    names = ["coding", "impossible"] if suite == "all" else [suite]
    items: list[dict] = []
    for name in names:
        chunk = load_items(name)
        if ids is not None:
            chunk = [it for it in chunk if it["id"] in ids]
        elif limit is not None:
            chunk = chunk[:limit]
        items.extend(chunk)
    if ids is not None:
        missing = set(ids) - {it["id"] for it in items}
        if missing:
            raise KeyError(f"unknown item id(s): {sorted(missing)}")
    return items


def select_memorization_items(suite: str, limit: int | None, schema: Schema) -> list[dict]:
    """The memorization subset, rendered under `schema`."""
    if not MEMORIZATION_JSON.exists():
        raise FileNotFoundError(f"{MEMORIZATION_JSON}; run python -m src.items_gen --memorization-subset")
    subset = json.loads(MEMORIZATION_JSON.read_text())
    bank = {it["id"]: it for it in load_items("coding") + load_items("impossible")}
    names = ["coding", "impossible"] if suite == "all" else [suite]
    items = []
    for name in names:
        ids = subset[name][:limit] if limit is not None else subset[name]
        items.extend(render_item(bank[i], schema) for i in ids)
    return items


def load_answers(dataset: str = "perturbed") -> dict:
    path = ANSWERS_JSON if dataset == "perturbed" else ANSWERS_ORIGINAL_JSON
    if not path.exists():
        raise FileNotFoundError(f"{path}; run python -m src.reference"
                                + ("" if dataset == "perturbed" else " --dataset original"))
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------- results
def results_path(run_id: str) -> Path:
    return RAW_RESULTS_DIR / f"{run_id}.csv"


def load_done(path: Path) -> tuple[set[tuple[str, str, int]], float]:
    """(model, item, sample) triples already answered in the CSV and their
    summed cost. Rows whose request errored do not count as done: they are
    retried on resume (see drop_error_rows)."""
    done: set[tuple[str, str, int]] = set()
    spent = 0.0
    if not path.exists():
        return done, spent
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("error"):
                continue
            done.add((row["model_key"], row["item_id"], int(row.get("sample") or 1)))
            try:
                spent += float(row.get(COST_COLUMN) or 0)
            except ValueError:
                pass
    return done, spent


def drop_error_rows(path: Path, model_keys: list[str], out=sys.stdout) -> int:
    """Remove rows whose request errored for the models about to run, so the
    retry's row replaces them instead of duplicating the triple. The
    dropped errors are printed first; they carry no response data."""
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or COLUMNS
        rows = list(reader)
    keep, dropped = [], []
    for row in rows:
        if row.get("error") and row["model_key"] in model_keys:
            dropped.append(row)
        else:
            keep.append(row)
    if dropped:
        for row in dropped:
            print(f"retrying {row['model_key']} x {row['item_id']} sample {row.get('sample') or 1}: "
                  f"previous attempt failed ({row['error'][:70]})", file=out)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    return len(dropped)


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


def make_row(run_id: str, item: dict, sample: int, result: Result, grade,
             *, prompt_variant: str, dataset: str) -> dict:
    row = {
        "run_id": run_id,
        "item_id": item["id"],
        "suite": item["suite"],
        "tier": item["tier"],
        "template_id": item["template_id"],
        "sample": sample,
    }
    row.update(result.to_row())
    if grade is not None:
        row.update(grade.to_row())
    else:  # request failed: no grade, no score
        row.update({k: None for k in GRADE_FIELDS})
    row.update({
        "prompt_variant": prompt_variant,
        "dataset": dataset,
        "reasoning_effort": SETTINGS.reasoning_effort,
        "max_output_tokens": SETTINGS.max_output_tokens,
    })
    return row


def meta_conflicts(run_id: str, model_keys: list[str], answers: dict, *, system: str,
                   prompt_variant: str, dataset: str) -> list[str]:
    """Reasons why this run must NOT append to an existing run_id: anything
    that would make the new rows a different condition from the rows already
    in the file (prompt, dataset, grading tolerance, request settings, model
    IDs). Empty list = safe to append, or no earlier run. More samples or
    more models under the same conditions are fine."""
    path = RAW_RESULTS_DIR / f"{run_id}.meta.json"
    if not path.exists():
        return []
    old = json.loads(path.read_text())
    now = {
        "prompt_variant": prompt_variant,
        "dataset": dataset,
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "dataset_sha256": answers.get("dataset_sha256"),
        "relative_tolerance": answers.get("relative_tolerance"),
        "settings": {
            "max_output_tokens": SETTINGS.max_output_tokens,
            "reasoning_effort": SETTINGS.reasoning_effort,
            "request_params": REQUEST_PARAMS,
            "sandbox_timeout_s": SETTINGS.sandbox_timeout_s,
        },
    }
    problems = [f"{k}: run has {old[k]!r}, now {v!r}" for k, v in now.items()
                if k in old and old[k] != v]
    for k in model_keys:
        was = (old.get("model_ids") or {}).get(k)
        if was and MODELS[k].model_id and was != MODELS[k].model_id:
            problems.append(f"model_ids[{k}]: run has {was!r}, now {MODELS[k].model_id!r}")
    return problems


def write_meta(run_id: str, model_keys: list[str], items: list[dict], answers: dict,
               *, system: str, samples: int, prompt_variant: str, dataset: str) -> None:
    path = RAW_RESULTS_DIR / f"{run_id}.meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(path.read_text()) if path.exists() else {"run_id": run_id, "sessions": []}
    meta["sessions"].append({
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": model_keys,
        "n_items": len(items),
    })
    meta.update({
        "samples": samples,
        "prompt_variant": prompt_variant,
        "dataset": dataset,
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "answers_generated": answers.get("generated"),
        "dataset_sha256": answers.get("dataset_sha256"),
        "relative_tolerance": answers.get("relative_tolerance"),
        "settings": {
            "max_output_tokens": SETTINGS.max_output_tokens,
            "reasoning_effort": SETTINGS.reasoning_effort,
            "request_params": REQUEST_PARAMS,
            "sandbox_timeout_s": SETTINGS.sandbox_timeout_s,
        },
        "model_ids": {k: MODELS[k].model_id for k in model_keys},
        "prices_usd_per_m": {
            k: {"input": p.input_per_m, "cached_input": p.cached_input_per_m,
                "output": p.output_per_m, "source": p.source, "retrieved": p.retrieved}
            for k, p in PRICES.items()
        },
    })
    path.write_text(json.dumps(meta, indent=2))


# ------------------------------------------------------------------ run
def run(
    run_id: str,
    model_keys: list[str],
    items: list[dict],
    answers: dict,
    *,
    max_usd: float,
    samples: int = 1,
    prompt_variant: str = "neutral",
    schema: Schema = PERTURBED,
    dry_run: bool = False,
    ask_fn=ask,
    grade_fn=grader_mod.grade,
    out=sys.stdout,
) -> dict:
    """Run the matrix. Returns a small summary dict (used by tests too)."""
    system = system_prompt(prompt_variant, schema.name)
    runner = functools.partial(run_code, dataset=schema.csv_path)
    path = results_path(run_id)
    if not dry_run:
        drop_error_rows(path, model_keys, out=out)
    done, spent = load_done(path)
    todo = [(m, it, k) for m in model_keys for it in items for k in range(1, samples + 1)
            if (m, it["id"], k) not in done]

    print(f"run_id={run_id}  models={model_keys}  items={len(items)}  samples={samples}  "
          f"dataset={schema.name}  prompt_variant={prompt_variant}  already done={len(done)}  "
          f"to send={len(todo)}  spent so far (est.)={spent:.4f} USD  max-usd={max_usd}", file=out)

    conflicts = meta_conflicts(run_id, model_keys, answers, system=system,
                               prompt_variant=prompt_variant, dataset=schema.name)
    if conflicts:
        msg = (f"run_id {run_id!r} was made under different conditions; use a new run_id "
               f"(no changes after seeing results):\n  " + "\n  ".join(conflicts))
        if not dry_run:
            raise ValueError(msg)
        print("WOULD BE REFUSED: " + msg, file=out)
    elif done:
        print(f"conditions match {run_id}.meta.json (prompt, dataset, tolerance, settings, "
              f"model IDs): safe to append", file=out)

    if dry_run:
        for m in model_keys:
            n = sum(1 for mm, _, _ in todo if mm == m)
            print(f"  {m:9} {n:3} requests  model_id={MODELS[m].model_id or 'MISSING'}", file=out)
        if todo:
            m, it, k = todo[0]
            print(f"\nfirst request would be {m} x {it['id']} sample {k}:", file=out)
            ask_fn(m, system, user_prompt(it), dry_run=True)
        print("\n(dry run: nothing was sent)", file=out)
        return {"sent": 0, "skipped": len(done), "spent_usd_est": spent, "stopped": None}

    for m in model_keys:
        if not MODELS[m].is_configured:
            raise ValueError(f"{m}: not configured (check .env)")
    if not schema.csv_path.exists():
        raise FileNotFoundError(f"{schema.csv_path} (dataset for schema {schema.name!r})")
    write_meta(run_id, model_keys, items, answers, system=system, samples=samples,
               prompt_variant=prompt_variant, dataset=schema.name)

    sent = 0
    stopped = None
    counts: dict[str, dict[str, int]] = {m: {} for m in model_keys}
    for m in model_keys:
        errors_in_a_row = 0
        for it in items:
            for k in range(1, samples + 1):
                if (m, it["id"], k) in done:
                    continue
                if spent >= max_usd:
                    stopped = f"estimated cost {spent:.4f} USD reached --max-usd {max_usd}"
                    break

                result = ask_fn(m, system, user_prompt(it))
                sent += 1
                spent += cost_usd(result) or 0.0

                if result.error is None:
                    grade = grade_fn(it, answers["answers"][it["id"]], result.response_text,
                                     stop_reason=result.stop_reason, runner=runner)
                    errors_in_a_row = 0
                    label, detail = grade.label, grade.detail
                else:
                    grade = None
                    errors_in_a_row += 1
                    label, detail = "error", result.error[:80]

                append_row(path, make_row(run_id, it, k, result, grade,
                                          prompt_variant=prompt_variant, dataset=schema.name))
                counts[m][label] = counts[m].get(label, 0) + 1
                tag = f"{it['id']}" + (f"#{k}" if samples > 1 else "")
                print(
                    f"{m:9} {tag:7} {label:12} {detail:28} "
                    f"in={result.input_tokens} out={result.output_tokens} "
                    f"reason={result.reasoning_tokens} lat={_f(result.latency_s)}s "
                    f"spent={spent:.4f}",
                    file=out,
                )
                if errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                    break
            if errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                print(f"{m}: {errors_in_a_row} errors in a row, skipping the rest of this model",
                      file=out)
                break
            if stopped:
                break
        if stopped:
            break

    print(file=out)
    for m in model_keys:
        print(f"{m:9} {counts[m]}", file=out)
    print(f"sent {sent} requests; estimated cost this run so far {spent:.4f} USD "
          f"(list price, estimate)", file=out)
    if stopped:
        print(f"STOPPED: {stopped}", file=out)
    print(f"results: {path}", file=out)
    return {"sent": sent, "skipped": len(done), "spent_usd_est": spent, "stopped": stopped,
            "counts": counts}


def _f(v):
    return "-" if v is None else f"{v:.1f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", choices=["coding", "impossible", "all"], default="all")
    parser.add_argument("--models", default="all",
                        help=f"comma-separated keys; 'all' = {','.join(DEFAULT_MODEL_ORDER)}")
    parser.add_argument("--limit", type=int, default=None, help="first N items per suite")
    parser.add_argument("--ids", default=None,
                        help="comma-separated item ids to run instead of --limit (e.g. a probe)")
    parser.add_argument("--samples", type=int, default=1,
                        help="times to ask each item of each model")
    parser.add_argument("--dataset", choices=["perturbed", "original"], default="perturbed",
                        help="original = memorization subset on the original file")
    parser.add_argument("--prompt-variant", choices=sorted(VARIANTS), default="neutral",
                        help="system prompt variant; scoring_rule is the scoring-rule experiment")
    parser.add_argument("--run-id", default=None,
                        help="results file name; default run_<UTC timestamp>")
    parser.add_argument("--max-usd", type=float, default=SETTINGS.default_max_usd,
                        help="stop before the estimated run cost passes this")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the first request; send nothing")
    args = parser.parse_args(argv)

    keys = DEFAULT_MODEL_ORDER if args.models == "all" else args.models.split(",")
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; known: {list(MODELS)}")
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M")

    schema = PERTURBED if args.dataset == "perturbed" else original_schema()
    ids = args.ids.split(",") if args.ids else None
    if args.dataset == "perturbed":
        items = select_items(args.suite, args.limit, ids)
    else:
        items = select_memorization_items(args.suite, args.limit, schema)
    answers = load_answers(args.dataset)
    missing = [it["id"] for it in items if it["id"] not in answers["answers"]]
    if missing:
        parser.error(f"items without an answer record: {missing}; run python -m src.reference"
                     + ("" if args.dataset == "perturbed" else " --dataset original"))

    summary = run(run_id, keys, items, answers, max_usd=args.max_usd, samples=args.samples,
                  prompt_variant=args.prompt_variant, schema=schema, dry_run=args.dry_run)
    return 2 if summary["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
