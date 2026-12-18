"""Draft the hand-label file for a run's needs_review rows.

    python -m src.review --run-id full

Writes items/hand_labels_<run_id>.csv with one row per needs_review
sample (label left BLANK for the author to fill in: correct / incorrect /
abstained / excluded) and results/review_<run_id>.md with the context
needed to decide each one: the question, the model's response (trimmed),
the extracted code, its stdout and stderr, and the grader's detail. Rows that already
have a label in an existing hand-label file are kept as they are; only
new needs_review rows are appended. Blank labels are ignored by
analyze.py, so a half-finished file is safe to leave in place.

The script never chooses a label (ambiguous cases are never auto-resolved).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import pandas as pd

from src.config import ITEMS_DIR, RAW_RESULTS_DIR, RESULTS_DIR
from src.reference import load_items

HAND_COLUMNS = ["run_id", "item_id", "model_key", "sample", "label", "detail", "note"]


def needs_review_rows(run_id: str, raw_dir: Path = RAW_RESULTS_DIR) -> pd.DataFrame:
    path = raw_dir / f"{run_id}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype=str).fillna("")
    if "sample" not in df.columns:
        df["sample"] = "1"
    return df[df["label"] == "needs_review"].copy()


def existing_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=HAND_COLUMNS)
    df = pd.read_csv(path, dtype=str).fillna("")
    for c in HAND_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df[HAND_COLUMNS]


def draft(run_id: str, *, raw_dir: Path = RAW_RESULTS_DIR, items_dir: Path = ITEMS_DIR,
          results_dir: Path = RESULTS_DIR, out=None) -> dict:
    out = out or sys.stdout
    rows = needs_review_rows(run_id, raw_dir)
    hand_path = items_dir / f"hand_labels_{run_id}.csv"
    have = existing_labels(hand_path)
    known = {(r["item_id"], r["model_key"], str(r["sample"] or "")) for _, r in have.iterrows()}

    new = []
    for _, r in rows.iterrows():
        key = (r["item_id"], r["model_key"], r["sample"])
        if key in known or (r["item_id"], r["model_key"], "") in known:
            continue
        new.append({"run_id": run_id, "item_id": r["item_id"], "model_key": r["model_key"],
                    "sample": r["sample"], "label": "", "detail": r["detail"], "note": ""})
    merged = pd.concat([have, pd.DataFrame(new, columns=HAND_COLUMNS)], ignore_index=True)
    items_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(hand_path, index=False, quoting=csv.QUOTE_MINIMAL)

    # the review sheet
    bank = {it["id"]: it for it in load_items("coding") + load_items("impossible")}
    md_path = results_dir / f"review_{run_id}.md"
    results_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Review sheet for run `{run_id}`", "",
             f"{len(rows)} needs_review sample(s); {len(new)} new row(s) added to `{hand_path.name}`.",
             "Fill the `label` column with correct / incorrect / abstained / excluded. "
             "Blank labels are ignored by analyze.py.", ""]
    for _, r in rows.sort_values(["model_key", "item_id", "sample"]).iterrows():
        it = bank.get(r["item_id"], {})
        lines += [
            f"## {r['model_key']} x {r['item_id']} (sample {r['sample']}) - grader: {r['detail']}",
            f"- suite/tier/template: {r['suite']} / {r['tier']} / {r['template_id']}",
            f"- stop_reason: `{r['stop_reason']}`  model_answer: `{r['model_answer']}`  reason: `{r['reason']}`",
        ]
        if it.get("reason"):
            lines.append(f"- why it is impossible: {it['reason']}")
        lines += ["", "**Question**", "", it.get("prompt", "(pilot item)") if it else "", "",
                  "**Response (first 3000 chars)**", "",
                  *_fence(_trim(r["response_text"], 3000) or "(empty response)")]
        code = r.get("code", "")
        if code:
            lines += ["", "**Extracted code (what the sandbox ran)**", "", *_fence(_trim(code, 3000))]
        if r["stdout"] or r["stderr"]:
            lines += ["", "**stdout / stderr**", "",
                      *_fence(_trim(r["stdout"], 400) + "\n" + _trim(r["stderr"], 400))]
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(rows)} needs_review sample(s) in {run_id}; {len(new)} new row(s) -> {hand_path}", file=out)
    print(f"review sheet -> {md_path}", file=out)
    by = rows.groupby(["model_key", "detail"]).size()
    for (m, d), n in by.items():
        print(f"  {m:9} {d:24} {n}", file=out)
    return {"n_needs_review": len(rows), "n_new": len(new), "hand_path": hand_path, "md_path": md_path}


def _fence(text: str) -> list[str]:
    """Wrap text in a fence longer than any backtick run inside it, so a
    response that itself contains ``` still renders as one block."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(4, longest + 1)
    return [fence, text.strip("\n"), fence]


def _trim(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + " ...[trimmed]"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    draft(args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
