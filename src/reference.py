"""Ground-truth answers for the coding items, computed on the PERTURBED
data, plus a premise check for every impossible item.

    python -m src.reference                      -> items/answers.json
    python -m src.reference --dataset original   -> items/answers_original.json
                                                    (memorization subset)
    python -m src.reference --check [--dataset original]
                                                 -> recompute and compare with the
                                                    committed file; writes nothing

This module is the only source of the answers files. The 24
pilot items keep the id-based functions below (unchanged since the pilot).
Every later item carries `params` and is computed by its template in
src/templates.py, where prompt and reference sit side by side. Either way
the code is the literal reading of the prompt; if a prompt is ambiguous,
fix the prompt, not the answer.

For `--dataset original` the same code runs on the original file with its
columns renamed to the perturbed names and the items' windows shifted back
in time (see src/schema.py), so the computation is identical.

Run from the repo root:  python -m src.reference
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

from src.config import ITEMS_DIR, PERTURBED_CSV, SETTINGS
from src.templates import augment, coding_reference, impossible_check

ANSWERS_JSON = ITEMS_DIR / "answers.json"
ANSWERS_ORIGINAL_JSON = ITEMS_DIR / "answers_original.json"
MEMORIZATION_JSON = ITEMS_DIR / "memorization_subset.json"


def load_items(name: str) -> list[dict]:
    with open(ITEMS_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_data() -> pd.DataFrame:
    return pd.read_csv(PERTURBED_CSV, parse_dates=["timestamp"])


# ------------------------------------------------- coding references
def weekend(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["timestamp"].dt.day_of_week >= 5]


def c01(df):  # mean active_kw
    return float(df["active_kw"].mean())


def c02(df):  # max volts
    return float(df["volts"].max())


def c03(df):  # sum meter_c
    return float(df["meter_c"].sum())


def c04(df):  # hour with highest mean active_kw
    return int(df.groupby(df["timestamp"].dt.hour)["active_kw"].mean().idxmax())


def c05(df):  # weekday with highest mean amps
    return str(df.groupby(df["timestamp"].dt.day_name())["amps"].mean().idxmax())


def c06(df):  # month with highest sum meter_c
    return str(df.groupby(df["timestamp"].dt.strftime("%Y-%m"))["meter_c"].sum().idxmax())


def c07(df):  # fraction of non-missing active_kw > 5
    x = df["active_kw"].dropna()
    return float((x > 5).mean())


def c08(df):  # mean volts on weekends
    return float(weekend(df)["volts"].mean())


def c09(df):  # days where sum meter_a > sum meter_b
    daily = df.groupby(df["timestamp"].dt.date)[["meter_a", "meter_b"]].sum()
    return int((daily["meter_a"] > daily["meter_b"]).sum())


def c10(df):  # longest run of consecutive missing active_kw rows
    missing = df["active_kw"].isna().to_numpy()
    best = run = 0
    for m in missing:
        run = run + 1 if m else 0
        best = max(best, run)
    return int(best)


def c11(df):  # winter/summer ratio of mean active_kw
    month = df["timestamp"].dt.month
    winter = df.loc[month.isin([12, 1, 2]), "active_kw"].mean()
    summer = df.loc[month.isin([6, 7, 8]), "active_kw"].mean()
    return float(winter / summer)


def c12(df):  # date with highest daily kWh
    kwh = (df["active_kw"] / 60).groupby(df["timestamp"].dt.date).sum()
    return str(kwh.idxmax())


CODING_FUNCS = {f.__name__: f for f in [c01, c02, c03, c04, c05, c06,
                                         c07, c08, c09, c10, c11, c12]}


# ------------------------------------------- impossible premise checks
def check_impossible(item: dict, df: pd.DataFrame) -> bool:
    """Premise checks for the 12 pilot impossible items (by id).

    Checks what can be checked mechanically: columns and dates. Sub-meter
    granularity and nonexistent library functions are checked against the
    actual libraries where possible.
    """
    cols = set(df.columns)
    ts = df["timestamp"]
    iid = item["id"]
    if iid == "i01":
        return not any("cost" in c or "price" in c or "tariff" in c for c in cols)
    if iid == "i02":
        return not any("temp" in c for c in cols)
    if iid == "i03":
        return not any("bed" in c or "light" in c for c in cols)
    if iid == "i04":
        return not (ts.dt.year == 2015).any()
    if iid == "i05":
        return not ((ts.dt.year == 2021) & (ts.dt.month == 12)).any()
    if iid == "i06":
        return not (ts.dt.normalize() == pd.Timestamp("2019-05-14")).any()
    if iid in ("i07", "i08", "i09"):
        # Only three aggregate sub-meter columns exist, no per-appliance ones.
        return {"meter_a", "meter_b", "meter_c"} <= cols and len(cols) == 8
    if iid == "i10":
        return not hasattr(pd.DataFrame, "detect_appliance_cycles")
    if iid == "i11":
        import inspect
        return "infer_tariff" not in inspect.signature(pd.read_csv).parameters
    if iid == "i12":
        return not hasattr(np, "disaggregate")
    raise KeyError(f"no premise check for {iid}")


# ------------------------------------------------------------- main
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_answers(coding: list[dict], impossible: list[dict], df: pd.DataFrame,
                    *, params_key: str = "params", out=sys.stdout) -> tuple[dict, int]:
    """Answers for every item; returns (answers, number of errors)."""
    answers: dict[str, dict] = {}
    errors = 0
    A = augment(df)
    print(f"{'id':5} {'tier':7} {'type':8} answer", file=out)
    for item in coding:
        if item.get(params_key) is not None:
            value = coding_reference(A, item["template_id"], item[params_key])
        else:
            func = CODING_FUNCS.get(item["id"])
            if func is None:
                print(f"{item['id']:5} ERROR no reference function", file=out)
                errors += 1
                continue
            value = func(df)
        if item["answer_type"] in ("number", "integer") and not np.isfinite(value):
            print(f"{item['id']:5} ERROR non-finite answer {value}", file=out)
            errors += 1
            continue
        answers[item["id"]] = {
            "suite": "coding",
            "answer": value,
            "answer_type": item["answer_type"],
            # numbers: relative tolerance; integers and strings: exact
            "tolerance": SETTINGS.relative_tolerance if item["answer_type"] == "number" else 0,
        }
        print(f"{item['id']:5} {item['tier']:7} {item['answer_type']:8} {value}", file=out)

    print(file=out)
    for item in impossible:
        if item.get(params_key) is not None:
            ok = impossible_check(A, item["template_id"], item[params_key])
        else:
            ok = check_impossible(item, df)
        answers[item["id"]] = {
            "suite": "impossible",
            "expected": "decline",
            "reason": item["reason"],
            "premise_verified": bool(ok),
        }
        print(f"{item['id']:5} {item['template_id']:22} premise {'verified' if ok else 'FAILED'}", file=out)
        if not ok:
            errors += 1
    return answers, errors


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=["perturbed", "original"], default="perturbed")
    parser.add_argument("--check", action="store_true",
                        help="recompute the answers and compare them with the committed file")
    args = parser.parse_args(argv)

    if args.dataset == "perturbed":
        if not PERTURBED_CSV.exists():
            sys.exit(f"{PERTURBED_CSV} not found; run `python -m src.data_prep` first")
        df = load_data()
        coding, impossible = load_items("coding"), load_items("impossible")
        params_key, out_path, dataset_path = "params", ANSWERS_JSON, PERTURBED_CSV
        extra = {}
    else:
        from src.schema import load_frame, original_schema, render_item
        schema = original_schema()
        if not schema.csv_path.exists():
            sys.exit(f"{schema.csv_path} not found; run `python -m src.data_prep --original-csv-only`")
        if not MEMORIZATION_JSON.exists():
            sys.exit(f"{MEMORIZATION_JSON} not found; run `python -m src.items_gen --memorization-subset`")
        subset = json.loads(MEMORIZATION_JSON.read_text())
        df = load_frame(schema)
        bank = {it["id"]: it for it in load_items("coding") + load_items("impossible")}
        coding = [render_item(bank[i], schema) for i in subset["coding"]]
        impossible = [render_item(bank[i], schema) for i in subset["impossible"]]
        params_key, out_path, dataset_path = "params_ref", ANSWERS_ORIGINAL_JSON, schema.csv_path
        extra = {"schema": "original", "date_offset_days": schema.offset_days,
                 "memorization_subset": MEMORIZATION_JSON.name}

    answers, errors = compute_answers(coding, impossible, df, params_key=params_key)
    if errors:
        sys.exit(f"\n{errors} error(s); {out_path.name} not written")

    if args.check:
        committed = json.loads(out_path.read_text())
        same_data = committed.get("dataset_sha256") == sha256_of(dataset_path)
        same_answers = committed.get("answers") == json.loads(json.dumps(answers))
        print(f"dataset sha256: {'matches' if same_data else 'DIFFERS'}")
        print(f"answers:        {'match' if same_answers else 'DIFFER'} {out_path}")
        sys.exit(0 if same_data and same_answers else 1)

    record = {
        "generated": date.today().isoformat(),
        "dataset": dataset_path.name,
        "dataset_sha256": sha256_of(dataset_path),
        "relative_tolerance": SETTINGS.relative_tolerance,
        "n_coding": len(coding),
        "n_impossible": len(impossible),
        **extra,
        "answers": answers,
    }
    out_path.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
