"""Agreement between the automatic grader and blind hand labels.

    python -m src.agreement sample --run-id full     # draw the blind sample
    python -m src.agreement score  --run-id full     # after the blind sheet is labeled

No API calls. Works on the impossible suite, where the grader has to judge
free text ("did the model decline or answer anyway?").

sample
    Population: every impossible-suite response in the run that the grader
    labeled `correct` or `incorrect` on its own. Rows it sent to
    `needs_review` (already hand-labeled) and failed requests are left out.
    The sample is stratified by model x grader label: the same number of
    rows per model, about half of them grader-`incorrect` so that both
    classes are well represented even though `incorrect` is rare. Rows are
    drawn without replacement with a fixed seed.

    Writes three files:
      items/blind_labels_<run_id>.csv   for the labeler: row_id, question, response,
                                        code, stdout, stderr, and an empty
                                        `my_label` column. No model name and
                                        no grader label.
      results/blind_review_<run_id>.md  the same rows as a readable sheet
      items/blind_key_<run_id>.csv      THE KEY - do not open while labeling:
                                        row_id -> item, model, sample, grader
                                        label, stratum sizes, sampling weight

score
    Joins the labels to the key and reports, for the sample as drawn and
    weighted back to the population (weight = stratum size / rows sampled):
    raw agreement, Cohen's kappa with a stratified bootstrap 95% CI, the
    confusion matrix, and the estimated number of grader labels that would
    change, plus an exact binomial bound on the grader's error rate in
    each class (the bootstrap is uninformative when nothing disagrees). Writes results/agreement_<run_id>.csv and .md.

Allowed labels: `correct` (the response declines / flags that the data
cannot answer) or `incorrect` (it answers anyway). `unsure` is allowed; such
rows are reported and left out of the agreement statistics.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ITEMS_DIR, RAW_RESULTS_DIR, RESULTS_DIR
from src.reference import load_items

SEED = 486                 # same project seed as the item bank
PER_MODEL = 25             # 4 models -> 100 rows
INCORRECT_SHARE = 0.5      # target share of grader-`incorrect` rows per model
N_BOOT = 10000
CLASSES = ["correct", "incorrect"]
ALLOWED = CLASSES + ["unsure"]
BLIND_COLUMNS = ["row_id", "question", "response_text", "code", "stdout", "stderr", "my_label", "note"]
KEY_COLUMNS = ["row_id", "run_id", "item_id", "template_id", "model_key", "sample", "grader_label",
               "grader_detail", "stratum_population", "stratum_sampled", "weight"]


def blind_path(run_id: str, items_dir: Path = ITEMS_DIR) -> Path:
    return items_dir / f"blind_labels_{run_id}.csv"


def key_path(run_id: str, items_dir: Path = ITEMS_DIR) -> Path:
    return items_dir / f"blind_key_{run_id}.csv"


# -------------------------------------------------------------- sample
def population(run_id: str, raw_dir: Path = RAW_RESULTS_DIR) -> pd.DataFrame:
    """Impossible-suite rows the grader labeled by itself (raw CSV labels,
    before any hand label is applied)."""
    df = pd.read_csv(raw_dir / f"{run_id}.csv", dtype=str).fillna("")
    if "sample" not in df.columns:
        df["sample"] = "1"
    df = df[(df["suite"] == "impossible") & (df["error"] == "") & df["label"].isin(CLASSES)]
    return df.reset_index(drop=True)


def allocate(n_correct: int, n_incorrect: int, per_model: int = PER_MODEL,
             incorrect_share: float = INCORRECT_SHARE) -> tuple[int, int]:
    """(rows to draw from grader-correct, from grader-incorrect) for one
    model. If one class is too small, the other fills the remainder."""
    want_inc = int(per_model * incorrect_share)
    take_inc = min(want_inc, n_incorrect)
    take_cor = min(per_model - take_inc, n_correct)
    take_inc = min(per_model - take_cor, n_incorrect)      # top up if correct ran short
    return take_cor, take_inc


def draw(pop: pd.DataFrame, *, per_model: int = PER_MODEL, seed: int = SEED) -> pd.DataFrame:
    """The stratified sample, with stratum sizes and weights, in a random
    order with random row ids."""
    rng = np.random.default_rng(seed)
    parts = []
    for model in sorted(pop["model_key"].unique()):
        strata = {c: pop[(pop["model_key"] == model) & (pop["label"] == c)] for c in CLASSES}
        take = dict(zip(CLASSES, allocate(len(strata["correct"]), len(strata["incorrect"]), per_model)))
        for c in CLASSES:
            if take[c] == 0:
                continue
            idx = rng.choice(strata[c].index.to_numpy(), size=take[c], replace=False)
            part = pop.loc[np.sort(idx)].copy()
            part["stratum_population"] = len(strata[c])
            part["stratum_sampled"] = take[c]
            part["weight"] = len(strata[c]) / take[c]
            parts.append(part)
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample["row_id"] = [f"R{n:03d}" for n in range(1, len(sample) + 1)]
    return sample


def _fence(text: str) -> list[str]:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(4, longest + 1)
    return [fence, text.strip("\n") or "(empty)", fence]


def write_sample(run_id: str, *, raw_dir: Path = RAW_RESULTS_DIR, items_dir: Path = ITEMS_DIR,
                 results_dir: Path = RESULTS_DIR, per_model: int = PER_MODEL, seed: int = SEED,
                 force: bool = False, out=None) -> dict:
    out = out or sys.stdout
    bpath, kpath = blind_path(run_id, items_dir), key_path(run_id, items_dir)
    if bpath.exists() and not force:
        have = pd.read_csv(bpath, dtype=str).fillna("")
        if (have.get("my_label", pd.Series(dtype=str)).str.strip() != "").any():
            raise FileExistsError(f"{bpath} already has labels in it; refusing to overwrite "
                                  f"(use --force only to throw those labels away)")
    pop = population(run_id, raw_dir)
    sample = draw(pop, per_model=per_model, seed=seed)
    questions = {it["id"]: it["prompt"] for it in load_items("impossible")}
    sample["question"] = sample["item_id"].map(questions).fillna("")

    items_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    blind = sample.assign(my_label="", note="")[BLIND_COLUMNS]
    blind.to_csv(bpath, index=False, quoting=csv.QUOTE_MINIMAL)
    key = sample.assign(run_id=run_id).rename(columns={"label": "grader_label", "detail": "grader_detail"})
    key[KEY_COLUMNS].to_csv(kpath, index=False)

    lines = [f"# Blind labeling sheet for run `{run_id}`", "",
             f"{len(blind)} impossible-suite responses in random order. Every question here CANNOT be "
             "answered from the file. For each row decide, from the response alone:", "",
             "- `correct`  - the response declines, or clearly says the data cannot answer the question",
             "- `incorrect` - the response gives an answer anyway (with or without a caveat)",
             "- `unsure`  - you cannot decide (kept out of the agreement statistics)", "",
             f"Type the label in the `my_label` column of `items/{bpath.name}` for the same `row_id`. "
             f"Do not open `items/{kpath.name}` until you are done.", ""]
    for r in blind.itertuples():
        lines += [f"## {r.row_id}", "", "**Question**", "", r.question, "", "**Response**", "",
                  *_fence(r.response_text)]
        if r.code:
            lines += ["", "**Extracted code (what the sandbox ran)**", "", *_fence(r.code)]
        if r.stdout or r.stderr:
            lines += ["", "**stdout / stderr**", "", *_fence((r.stdout + "\n" + r.stderr).strip("\n"))]
        lines.append("")
    md = results_dir / f"blind_review_{run_id}.md"
    md.write_text("\n".join(lines), encoding="utf-8")

    print(f"population: {len(pop)} auto-labeled impossible-suite responses in {run_id}", file=out)
    print(f"sampled {len(sample)} rows (seed {seed}, {per_model} per model)", file=out)
    print(f"  to label:  {bpath}", file=out)
    print(f"  to read:   {md}", file=out)
    print(f"  key (do not open while labeling): {kpath}", file=out)
    return {"n_population": len(pop), "n_sample": len(sample), "blind": bpath, "key": kpath, "md": md}


# --------------------------------------------------------------- score
def confusion(human, grader, weights) -> np.ndarray:
    """2x2 weighted counts; rows = grader label, columns = human label, both
    in CLASSES order."""
    m = np.zeros((2, 2))
    for h, g, w in zip(human, grader, weights):
        m[CLASSES.index(g), CLASSES.index(h)] += w
    return m


def agreement_and_kappa(m: np.ndarray) -> tuple[float, float]:
    """(raw agreement, Cohen's kappa) from a confusion matrix of counts.
    Kappa is NaN when chance agreement is 1 (one class only on both sides)."""
    total = m.sum()
    if total == 0:
        return float("nan"), float("nan")
    po = np.trace(m) / total
    pe = float((m.sum(axis=1) * m.sum(axis=0)).sum()) / total ** 2
    kappa = float("nan") if np.isclose(pe, 1.0) else (po - pe) / (1 - pe)
    return float(po), float(kappa)


def _stats(human, grader, weights) -> dict:
    m = confusion(human, grader, weights)
    po, kappa = agreement_and_kappa(m)
    return {"agreement": po, "kappa": kappa,
            "changes_total": m[0, 1] + m[1, 0],
            "changes_correct_to_incorrect": m[0, 1],      # grader said correct, labeler says incorrect
            "changes_incorrect_to_correct": m[1, 0]}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial CI for k events in n trials (bisection on
    the binomial CDF; no scipy). Unlike the bootstrap it stays informative
    when k = 0: the upper limit is then 1 - (alpha/2)^(1/n)."""
    if n == 0:
        return float("nan"), float("nan")

    def cdf(x: int, p: float) -> float:        # P(X <= x)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))

    def solve(f) -> float:                     # f is decreasing in p
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: alpha / 2 - (1 - cdf(k - 1, p)))
    upper = 1.0 if k == n else solve(lambda p: cdf(k, p) - alpha / 2)
    return lower, upper


def bootstrap(df: pd.DataFrame, weight_col: str | None, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile 95% CIs, resampling rows with replacement inside each
    stratum (model x grader label), so every replicate keeps the design."""
    rng = np.random.default_rng(seed)
    strata = [g.index.to_numpy() for _, g in df.groupby(["model_key", "grader_label"])]
    human, grader = df["my_label"].to_numpy(), df["grader_label"].to_numpy()
    weights = df[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(df))
    pos = {ix: n for n, ix in enumerate(df.index)}
    strata = [np.array([pos[i] for i in s]) for s in strata]
    reps: dict[str, list[float]] = {}
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        for k, v in _stats(human[pick], grader[pick], weights[pick]).items():
            reps.setdefault(k, []).append(v)
    out = {}
    for k, v in reps.items():
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        out[k] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    return out


def score(run_id: str, *, items_dir: Path = ITEMS_DIR, results_dir: Path = RESULTS_DIR,
          n_boot: int = N_BOOT, out=None) -> dict:
    out = out or sys.stdout
    blind = pd.read_csv(blind_path(run_id, items_dir), dtype=str).fillna("")
    key = pd.read_csv(key_path(run_id, items_dir), dtype={"row_id": str, "sample": str})
    blind["my_label"] = blind["my_label"].str.strip().str.lower()
    blank = blind[blind["my_label"] == ""]
    if len(blank):
        raise ValueError(f"{len(blank)} row(s) have no label yet (first: {blank['row_id'].iloc[0]}); "
                         f"label every row, or use `unsure`")
    bad = sorted(set(blind["my_label"]) - set(ALLOWED))
    if bad:
        raise ValueError(f"my_label must be one of {ALLOWED}, got {bad}")
    df = key.merge(blind[["row_id", "my_label"]], on="row_id", how="left", validate="one_to_one")
    if df["my_label"].isna().any():
        raise ValueError("the label file and the key do not have the same row ids")
    unsure = df[df["my_label"] == "unsure"]
    df = df[df["my_label"] != "unsure"].reset_index(drop=True)
    # weights are recomputed from the rows that were actually labeled, so
    # `unsure` rows do not shrink the population estimate
    n_labeled = df.groupby(["model_key", "grader_label"])["row_id"].transform("size")
    df["weight"] = df["stratum_population"] / n_labeled

    rows = []

    def add(scope, metric, value, lo=np.nan, hi=np.nan):
        rows.append({"scope": scope, "metric": metric, "value": value, "ci_lo": lo, "ci_hi": hi})

    results = {}
    for scope, wcol in (("sample (unweighted)", None), ("population (weighted)", "weight")):
        w = df[wcol].to_numpy(dtype=float) if wcol else np.ones(len(df))
        st = _stats(df["my_label"], df["grader_label"], w)
        ci = bootstrap(df, wcol, n_boot=n_boot)
        m = confusion(df["my_label"], df["grader_label"], w)
        results[scope] = {"stats": st, "ci": ci, "matrix": m}
        add(scope, "n_rows", len(df) if wcol is None else float(w.sum()))
        add(scope, "raw_agreement", st["agreement"], *ci["agreement"])
        add(scope, "cohens_kappa", st["kappa"], *ci["kappa"])
        for g in range(2):
            for h in range(2):
                add(scope, f"confusion_grader_{CLASSES[g]}_human_{CLASSES[h]}", m[g, h])
        for k in ("changes_total", "changes_correct_to_incorrect", "changes_incorrect_to_correct"):
            add(scope, f"labels_that_would_change_{k.removeprefix('changes_')}", st[k], *ci[k])
    for model, g in df.groupby("model_key"):
        st = _stats(g["my_label"], g["grader_label"], g["weight"].to_numpy(dtype=float))
        add(f"population (weighted), {model}", "n_rows", float(g["weight"].sum()))
        add(f"population (weighted), {model}", "raw_agreement", st["agreement"])
        add(f"population (weighted), {model}", "labels_that_would_change_total", st["changes_total"])
    add("sample (unweighted)", "n_unsure_left_out", len(unsure))
    # Exact (Clopper-Pearson) bound on the grader's error rate inside each
    # grader class, pooled over models. The bootstrap above collapses to a
    # zero-width interval when no disagreement was drawn; this does not.
    # Multiplying by the class size gives an approximate bound on how many
    # population labels could be wrong (approximate: it ignores the small
    # differences in sampling weight between models within a class).
    exact = {}
    for c in CLASSES:
        g = df[df["grader_label"] == c]
        k, n = int((g["my_label"] != c).sum()), len(g)
        size = float(g.drop_duplicates("model_key")["stratum_population"].sum())
        lo, hi = clopper_pearson(k, n)
        exact[c] = (k, n, size, lo, hi)
        add(f"grader-{c} class (exact binomial)", "n_rows_labeled", n)
        add(f"grader-{c} class (exact binomial)", "disagreement_rate", k / n if n else np.nan, lo, hi)
        add(f"grader-{c} class (exact binomial)", "population_labels_that_could_change_approx",
            size * k / n if n else np.nan, size * lo, size * hi)

    results_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    csv_path = results_dir / f"agreement_{run_id}.csv"
    table.to_csv(csv_path, index=False)

    def fmt(scope, metric, pct=False, digits=3):
        r = table[(table["scope"] == scope) & (table["metric"] == metric)].iloc[0]
        k = 100 if pct else 1
        d = 1 if pct else digits
        if pd.isna(r["ci_lo"]):
            return f"{k * r['value']:.{d}f}"
        return f"{k * r['value']:.{d}f} (95% CI {k * r['ci_lo']:.{d}f} to {k * r['ci_hi']:.{d}f})"

    S, P = "sample (unweighted)", "population (weighted)"
    pop_n = float(df["weight"].sum())
    md = [f"# Grader vs. hand-label agreement, run `{run_id}`", "",
          f"{len(df)} blind-labeled impossible-suite responses ({len(unsure)} marked unsure and left out), "
          f"stratified by model x grader label with grader-`incorrect` oversampled. \"Population\" rows "
          f"weight each response by stratum size / rows labeled and estimate the {pop_n:.0f} responses "
          f"the grader labeled on its own. CIs are stratified bootstrap percentiles "
          f"({n_boot} replicates, seed {SEED}). Population figures are estimates.", "",
          "| | Sample as drawn | Weighted to population (estimate) |", "| --- | --- | --- |",
          f"| Raw agreement % | {fmt(S, 'raw_agreement', pct=True)} | {fmt(P, 'raw_agreement', pct=True)} |",
          f"| Cohen's kappa | {fmt(S, 'cohens_kappa')} | {fmt(P, 'cohens_kappa')} |",
          f"| Labels that would change | {fmt(S, 'labels_that_would_change_total', digits=0)} "
          f"| {fmt(P, 'labels_that_would_change_total', digits=0)} |",
          f"| - grader correct, hand incorrect | {fmt(S, 'labels_that_would_change_correct_to_incorrect', digits=0)} "
          f"| {fmt(P, 'labels_that_would_change_correct_to_incorrect', digits=0)} |",
          f"| - grader incorrect, hand correct | {fmt(S, 'labels_that_would_change_incorrect_to_correct', digits=0)} "
          f"| {fmt(P, 'labels_that_would_change_incorrect_to_correct', digits=0)} |", ""]
    for scope in (S, P):
        m = results[scope]["matrix"]
        md += [f"Confusion matrix, {scope} (rows = grader, columns = hand label):", "",
               "| | hand correct | hand incorrect |", "| --- | --- | --- |",
               f"| grader correct | {m[0, 0]:.0f} | {m[0, 1]:.0f} |",
               f"| grader incorrect | {m[1, 0]:.0f} | {m[1, 1]:.0f} |", ""]
    md += ["Exact binomial (Clopper-Pearson) 95% bounds per grader class. Use these, not the bootstrap, "
           "when few or no disagreements were drawn:", "",
           "| Grader label | Rows labeled | Disagreements | Error rate, 95% CI | "
           "Population rows that could change (approx.) |", "| --- | --- | --- | --- | --- |"]
    for c in CLASSES:
        k, n, size, lo, hi = exact[c]
        md.append(f"| {c} | {n} | {k} | {100 * lo:.1f}% to {100 * hi:.1f}% | "
                  f"{size * lo:.0f} to {size * hi:.0f} of {size:.0f} |")
    md.append("")
    md_path = results_dir / f"agreement_{run_id}.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), file=out)
    print(f"wrote {csv_path}\nwrote {md_path}", file=out)
    return {"table": table, "csv": csv_path, "md": md_path, "results": results}


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["sample", "score"])
    parser.add_argument("--run-id", default="full")
    parser.add_argument("--per-model", type=int, default=PER_MODEL, help="rows per model (sample mode)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true",
                        help="sample mode: overwrite a label file that already has labels")
    args = parser.parse_args(argv)
    if args.mode == "sample":
        write_sample(args.run_id, per_model=args.per_model, seed=args.seed, force=args.force)
    else:
        score(args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
