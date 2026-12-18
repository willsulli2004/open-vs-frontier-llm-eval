"""Regrade a finished run under a new run_id, without calling any API.

    python -m src.regrade --from full --to full_regraded

Reads results/raw/<from>.csv, re-runs the grader on every stored
response_text (the sandbox executes the stored code again), and writes
results/raw/<to>.csv with the same columns. The source file is never
modified (no changes after seeing results: when grading changes, start a new run_id and
keep the old results). Prints every row whose label or detail changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone

from src import grader as grader_mod
from src.run import COLUMNS, GRADE_FIELDS, RAW_RESULTS_DIR, load_answers, load_items, results_path


def regrade(src_id: str, dst_id: str, *, grade_fn=grader_mod.grade, out=sys.stdout) -> dict:
    src = results_path(src_id)
    dst = results_path(dst_id)
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        raise FileExistsError(f"{dst} exists; pick a new --to run_id")

    items = {it["id"]: it for it in load_items("coding") + load_items("impossible")}
    answers = load_answers()["answers"]

    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    changed = []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            old = (row.get("label") or "", row.get("detail") or "")
            row["run_id"] = dst_id
            if row.get("error"):
                pass  # request failed: nothing to regrade
            else:
                g = grade_fn(items[row["item_id"]], answers[row["item_id"]], row.get("response_text"),
                             stop_reason=row.get("stop_reason") or None)
                row.update(g.to_row())
            w.writerow(row)
            new = (row.get("label") or "", row.get("detail") or "")
            if new != old:
                changed.append((row["model_key"], row["item_id"], old, new))
                print(f"{row['model_key']:9} {row['item_id']:4} {old[0]}/{old[1]}  ->  {new[0]}/{new[1]}",
                      file=out)

    meta_src = RAW_RESULTS_DIR / f"{src_id}.meta.json"
    meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
    meta.update({
        "run_id": dst_id,
        "regraded_from": src_id,
        "regraded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_changed": [{"model": m, "item": i, "old": list(o), "new": list(n)}
                         for m, i, o, n in changed],
    })
    (RAW_RESULTS_DIR / f"{dst_id}.meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nregraded {len(rows)} rows from {src_id} -> {dst_id}; {len(changed)} changed", file=out)
    print(f"wrote {dst}", file=out)
    return {"rows": len(rows), "changed": changed, "path": dst}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--from", dest="src", required=True, help="existing run_id")
    parser.add_argument("--to", dest="dst", required=True, help="new run_id to write")
    args = parser.parse_args(argv)
    regrade(args.src, args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
