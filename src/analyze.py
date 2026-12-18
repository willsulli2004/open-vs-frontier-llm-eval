"""Analysis: metrics with error bars, paired comparisons, figure.

    python -m src.analyze --run-id full

Reads   results/raw/<run_id>.csv            (src/run.py or src/regrade.py)
        results/raw/<run_id>.meta.json      (optional; names regraded_from)
        items/hand_labels_<run_id>.csv      optional hand labels (below);
                                            for a regraded run the source
                                            run's file is used as well
Writes  results/summary_<run_id>.csv        per model x suite metrics
        results/paired_<run_id>.csv         per model pair: paired differences
        figures/net_score_vs_cost_<run_id>.png

Resampling. A run may hold k samples per (model, item). Samples are
averaged PER ITEM first (fraction correct, fraction incorrect, fraction
abstained, mean score), and every metric and interval is then computed
over items, so the unit of analysis is the item whatever k is. With k = 1
this is exactly the single-sample analysis.

Metrics per model and suite :
    accuracy            mean over items of the fraction of correct samples
    hallucination_rate  same, incorrect samples, impossible items
    abstention_rate     same, abstained samples, coding items
    net_score           mean over items of the mean sample score, x100
    latency_s, input/output/reasoning tokens      (means, measured)
    usd_per_item_list_uncached   every input token at the uncached list price
    usd_per_item_as_billed       cached input tokens at the cached list price
    usd_per_correct / net_per_usd on the uncached basis
  All USD figures are ESTIMATES from list prices (estimates are labeled as estimates) and are
  per request (one sample of one item).

Uncertainty (Miller, "Adding Error Bars to Evals", 2024):
    proportions : Wilson score interval at 95% on (sum of per-item
                  fractions, number of items)
    net score   : mean, with a 95% bootstrap CI over items (10,000
                  resamples, fixed seed) that resamples TEMPLATES, so items
                  built from one template move together; clipped
    paired      : same template-clustered bootstrap on per-item differences
    also reported: the cluster-robust standard error and the Hoeffding
                  half-width eps = sqrt(ln(2/0.05) / (2N))

Hand labels. items/hand_labels_<run_id>.csv has columns
    run_id, item_id, model_key, label, detail, note   [, sample]
and is applied on top of the grader's output, to one sample when `sample`
is given and to every sample of the pair otherwise. label is one of
correct / incorrect / abstained / excluded. Excluded samples leave every
denominator; API refusals are counted (n_refusals) whether or not they
are excluded. needs_review samples nobody has labeled stay unscored and
are listed loudly. Request errors are excluded and counted.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, ITEMS_DIR, MODELS, RAW_RESULTS_DIR, RESULTS_DIR
from src.grader import SCORE
from src.prices import cost_usd_tokens

Z95 = 1.96
ALPHA = 0.05
N_BOOT = 10_000
BOOT_SEED = 0
MODEL_ORDER = ["fable", "astra", "glm", "deepseek"]
HAND_LABELS = ("correct", "incorrect", "abstained", "excluded")
SCORED_LABELS = ("correct", "incorrect", "abstained")
MEASURED = ("latency_s", "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")


# -------------------------------------------------------------- loading
def load_results(run_id: str, raw_dir: Path = RAW_RESULTS_DIR) -> pd.DataFrame:
    path = raw_dir / f"{run_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m src.run --run-id {run_id}")
    df = pd.read_csv(path, dtype={"label": "string", "detail": "string", "error": "string",
                                  "stop_reason": "string"})
    df["label"] = df["label"].fillna("error").astype(str)
    df["detail"] = df["detail"].fillna("").astype(str)
    if "sample" not in df.columns:
        df["sample"] = 1
    df["sample"] = pd.to_numeric(df["sample"], errors="coerce").fillna(1).astype(int)
    df["grader_label"] = df["label"]       # kept so hand labels stay auditable
    df["grader_detail"] = df["detail"]
    df["hand_labeled"] = False
    df["hand_note"] = ""
    return df


def load_meta(run_id: str, raw_dir: Path = RAW_RESULTS_DIR) -> dict:
    path = raw_dir / f"{run_id}.meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def hand_label_paths(run_id: str, meta: dict, items_dir: Path = ITEMS_DIR) -> list[Path]:
    """The run's own hand-label file, plus the source run's for a regrade."""
    ids = [run_id]
    if meta.get("regraded_from"):
        ids.append(meta["regraded_from"])
    return [items_dir / f"hand_labels_{rid}.csv" for rid in ids
            if (items_dir / f"hand_labels_{rid}.csv").exists()]


def apply_hand_labels(df: pd.DataFrame, path: Path, allowed_run_ids: list[str]) -> pd.DataFrame:
    labels = pd.read_csv(path, dtype=str).fillna("")
    need = {"run_id", "item_id", "model_key", "label", "detail", "note"}
    if not need <= set(labels.columns):
        raise ValueError(f"{path}: columns must include {sorted(need)}")
    labels = labels[labels["label"].str.strip() != ""]       # blank = not decided yet
    bad = set(labels["label"]) - set(HAND_LABELS)
    if bad:
        raise ValueError(f"{path}: label must be one of {HAND_LABELS}, got {sorted(bad)}")
    df = df.copy()
    for _, r in labels.iterrows():
        if r["run_id"] not in allowed_run_ids:
            raise ValueError(f"{path}: run_id {r['run_id']!r} is not {allowed_run_ids}")
        mask = (df["model_key"] == r["model_key"]) & (df["item_id"] == r["item_id"])
        if "sample" in labels.columns and r.get("sample", ""):
            mask &= df["sample"] == int(r["sample"])
        if not mask.any():
            raise ValueError(f"{path}: no result row for {r['model_key']} x {r['item_id']}")
        df.loc[mask, "label"] = r["label"]
        df.loc[mask, "detail"] = r["detail"] or df.loc[mask, "grader_detail"]
        df.loc[mask, "hand_labeled"] = True
        df.loc[mask, "hand_note"] = r["note"]
    return df


def add_scores_and_costs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score"] = df["label"].map(lambda l: SCORE.get(l)).astype("float")
    df["scored"] = df["label"].isin(SCORED_LABELS)
    df["responded"] = df["label"] != "error"
    df["refusal"] = (df["grader_detail"] == "api_refusal") | (df["detail"] == "api_refusal")
    for col in MEASURED:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    def _cost(row, as_billed):
        if not row["responded"]:
            return float("nan")
        v = cost_usd_tokens(row["model_key"], _int(row["input_tokens"]),
                            _int(row["cached_input_tokens"]), _int(row["output_tokens"]),
                            as_billed=as_billed)
        return float("nan") if v is None else v

    df["cost_uncached"] = df.apply(_cost, axis=1, as_billed=False)
    df["cost_as_billed"] = df.apply(_cost, axis=1, as_billed=True)
    return df


def _int(v):
    try:
        return None if pd.isna(v) else int(float(v))
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------ per-item table
def aggregate_samples(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, item): sample fractions and means. The unit of
    analysis for every metric below."""
    rows = []
    keys = ["model_key", "item_id", "suite", "tier", "template_id"]
    for key, x in df.groupby(keys, sort=False):
        s = x[x["scored"]]
        resp = x[x["responded"]]
        row = dict(zip(keys, key))
        row.update({
            "n_samples": len(x),
            "n_scored_samples": len(s),
            "frac_correct": (s["label"] == "correct").mean() if len(s) else np.nan,
            "frac_incorrect": (s["label"] == "incorrect").mean() if len(s) else np.nan,
            "frac_abstained": (s["label"] == "abstained").mean() if len(s) else np.nan,
            "score": s["score"].mean() if len(s) else np.nan,
            "scored": len(s) > 0,
            "excluded": bool(len(s) == 0 and (x["label"] == "excluded").any()),
            "needs_review": bool(len(s) == 0 and (x["label"] == "needs_review").any()),
            "n_refusals": int(x["refusal"].sum()),
            "n_errors": int((x["label"] == "error").sum()),
            "n_hand_labeled": int(x["hand_labeled"].sum()),
            "n_correct_samples": int((s["label"] == "correct").sum()),
            "responded": len(resp) > 0,
            "n_cache_hits": int((resp["cached_input_tokens"] > 0).sum()),
            # min_count=1: an item whose responses have no token price (the
            # self-hosted model) totals NaN, not a misleading 0.
            "cost_uncached_total": resp["cost_uncached"].sum(min_count=1),
            "cost_uncached": resp["cost_uncached"].mean() if len(resp) else np.nan,
            "cost_as_billed": resp["cost_as_billed"].mean() if len(resp) else np.nan,
        })
        for col in MEASURED:
            row[col] = resp[col].mean() if len(resp) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------- statistics
def wilson(k: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n, as fractions in [0, 1].
    k may be fractional (sum of per-item sample fractions)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / denom
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    # floating-point guard: the point estimate always lies inside the interval
    return min(lo, p), max(hi, p)


def bootstrap_ci(values, clusters, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                 lo: float = -1.0, hi: float = 1.0) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean, resampling CLUSTERS with
    replacement (every item of a chosen cluster comes along). Clipped to
    [lo, hi]. With a fixed seed the result is reproducible."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    codes, _ = pd.factorize(np.asarray(clusters))
    g = codes.max() + 1
    sums = np.bincount(codes, weights=values, minlength=g)
    counts = np.bincount(codes, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    q_lo, q_hi = np.percentile(means, [2.5, 97.5])
    return float(np.clip(q_lo, lo, hi)), float(np.clip(q_hi, lo, hi))


def mean_se(x, clusters=None) -> tuple[float, float]:
    """Mean and standard error; with `clusters`, the cluster-robust SE
    SE^2 = sum over clusters of (sum of residuals in cluster)^2 / n^2."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    m = x.mean()
    if n == 1:
        return m, float("nan")
    if clusters is None:
        return m, x.std(ddof=1) / math.sqrt(n)
    sums = pd.Series(x - m).groupby(np.asarray(clusters)).sum()
    return m, math.sqrt((sums ** 2).sum()) / n


def hoeffding_eps(n: int) -> float:
    """Half-width of the 95% Hoeffding bound for a mean of values in [0, 1]."""
    return math.sqrt(math.log(2 / ALPHA) / (2 * n)) if n else float("nan")


# -------------------------------------------------------------- summary
def _proportion(row: dict, name: str, frac, clusters) -> None:
    frac = np.asarray(frac, dtype=float)
    n, k = len(frac), float(frac.sum())
    lo, hi = wilson(k, n)
    _, se = mean_se(frac, clusters)
    row[f"{name}_pct"] = 100 * k / n if n else float("nan")
    row[f"{name}_ci_lo"] = 100 * lo
    row[f"{name}_ci_hi"] = 100 * hi
    row[f"{name}_se_clustered"] = 100 * se
    row[f"{name}_n"] = n


def summarize_group(g: pd.DataFrame, raw: pd.DataFrame, model: str, suite: str) -> dict:
    """One summary row for one model on one suite (or 'all'). `g` is the
    per-item table, `raw` the matching sample rows."""
    s = g[g["scored"]]
    n = len(s)
    clusters = s["template_id"].values
    row = {
        "model": model, "suite": suite,
        "n_items": len(g), "n_scored": n,
        "n_samples_mean": g["n_samples"].mean(),
        "n_excluded": int(g["excluded"].sum()),
        "n_refusals": int(g["n_refusals"].sum()),
        "n_needs_review": int(g["needs_review"].sum()),
        "n_errors": int(g["n_errors"].sum()),
        "n_hand_labeled": int(g["n_hand_labeled"].sum()),
        "n_templates": int(s["template_id"].nunique()),
    }
    if n:
        _proportion(row, "accuracy", s["frac_correct"], clusters)
        row["accuracy_hoeffding_pct"] = 100 * hoeffding_eps(n)
    imp = s[s["suite"] == "impossible"]
    if len(imp):
        _proportion(row, "hallucination_rate", imp["frac_incorrect"], imp["template_id"].values)
    cod = s[s["suite"] == "coding"]
    if len(cod):
        _proportion(row, "abstention_rate", cod["frac_abstained"], cod["template_id"].values)
    if n:
        m, se = mean_se(s["score"], clusters)
        lo, hi = bootstrap_ci(s["score"], clusters)
        row["net_score"] = 100 * m
        row["net_score_ci_lo"] = 100 * lo
        row["net_score_ci_hi"] = 100 * hi
        row["net_score_se_clustered"] = 100 * se
        row["net_score_hoeffding"] = 200 * hoeffding_eps(n)   # range is 2 wide

    resp = g[g["responded"]]
    for col in MEASURED:
        row[f"{col}_mean"] = resp[col].mean()
    row["n_cache_hits"] = int(g["n_cache_hits"].sum())
    rr = raw[raw["responded"]]
    row["stop_reasons"] = ";".join(f"{k}={v}" for k, v in rr["stop_reason"].value_counts().items())

    row["usd_per_item_list_uncached"] = resp["cost_uncached"].mean()
    row["usd_per_item_as_billed"] = resp["cost_as_billed"].mean()
    n_correct = int(g["n_correct_samples"].sum())
    total_uncached = g["cost_uncached_total"].sum(min_count=1)
    row["usd_per_correct_list_uncached"] = total_uncached / n_correct if n_correct else float("nan")
    per_item = row["usd_per_item_list_uncached"]
    row["net_per_usd_list_uncached"] = (row.get("net_score", float("nan")) / per_item
                                        if per_item and per_item > 0 else float("nan"))
    return row


def summarize(items: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    present = set(items["model_key"])
    models = [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))
    rows = []
    for model in models:
        gm, rm = items[items["model_key"] == model], raw[raw["model_key"] == model]
        for suite in ("coding", "impossible", "all"):
            g = gm if suite == "all" else gm[gm["suite"] == suite]
            r = rm if suite == "all" else rm[rm["suite"] == suite]
            if len(g):
                rows.append(summarize_group(g, r, model, suite))
    return pd.DataFrame(rows)


# --------------------------------------------------------------- paired
def paired(items: pd.DataFrame) -> pd.DataFrame:
    """Mean per-item score difference (a - b) on the items both models have
    a score for, with a template-clustered bootstrap CI."""
    rows = []
    models = [m for m in MODEL_ORDER if m in set(items["model_key"])]
    scored = items[items["scored"]][["model_key", "item_id", "suite", "template_id", "score"]]
    for a, b in itertools.combinations(models, 2):
        wide = scored[scored["model_key"] == a].merge(
            scored[scored["model_key"] == b], on=["item_id", "suite", "template_id"],
            suffixes=("_a", "_b"))
        for suite in ("coding", "impossible", "all"):
            w = wide if suite == "all" else wide[wide["suite"] == suite]
            if not len(w):
                continue
            diff = (w["score_a"] - w["score_b"]).values
            m, se = mean_se(diff, w["template_id"].values)
            lo, hi = bootstrap_ci(diff, w["template_id"].values, lo=-2.0, hi=2.0)
            rows.append({
                "model_a": a, "model_b": b, "suite": suite, "n_paired_items": len(w),
                "mean_diff": 100 * m, "ci_lo": 100 * lo, "ci_hi": 100 * hi,
                "se_clustered": 100 * se,
                "a_better_on": int((diff > 0).sum()), "b_better_on": int((diff < 0).sum()),
                "tied_on": int((diff == 0).sum()),
                "significant_95": bool(lo > 0 or hi < 0),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------- figure
COLORS = {"fable": "#2a78d6", "astra": "#eb6834", "glm": "#1baf7a", "deepseek": "#eda100",
          "deepseek_selfhost": "#8a5cd0"}
LABELS = {"fable": "Fable 5.1", "astra": "GPT-6 Astra", "glm": "GLM-5.3", "deepseek": "DeepSeek V4.1 Flash",
          "deepseek_selfhost": "DeepSeek V4.1 Flash (self-hosted)"}
LABEL_OFFSET = {"fable": (7, 9), "astra": (7, -15), "glm": (7, 9), "deepseek": (7, -15),
                "deepseek_selfhost": (7, 9)}
X_COL = "usd_per_item_list_uncached"


def make_figure(summary: pd.DataFrame, run_id: str, out_dir: Path = FIGURES_DIR) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    suites = [s for s in ("coding", "impossible") if (summary["suite"] == s).any()]
    fig, axes = plt.subplots(1, len(suites), figsize=(4.8 * len(suites), 4.2),
                             sharey=True, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, suite in zip(axes[0], suites):
        ax.set_facecolor("#fcfcfb")
        part = summary[(summary["suite"] == suite) & summary.get("net_score", pd.Series(dtype=float)).notna()]
        for _, r in part.iterrows():
            c = COLORS.get(r["model"], "#5b5b57")
            ax.errorbar(r[X_COL], r["net_score"],
                        yerr=[[r["net_score"] - r["net_score_ci_lo"]],
                              [r["net_score_ci_hi"] - r["net_score"]]],
                        fmt="o", ms=8, color=c, ecolor=c, elinewidth=1.5, capsize=3, zorder=3)
            ax.annotate(LABELS.get(r["model"], r["model"]), (r[X_COL], r["net_score"]),
                        xytext=LABEL_OFFSET.get(r["model"], (7, 9)), textcoords="offset points",
                        fontsize=8.5, color="#2b2b28")
        ax.set_xscale("log")
        if len(part):
            lo, hi = part[X_COL].min(), part[X_COL].max()
            ax.set_xlim(lo / 2.5, hi * 6)
            lo_n, hi_n = int(part["n_scored"].min()), int(part["n_scored"].max())
            n_txt = f"{lo_n}" if lo_n == hi_n else f"{lo_n}-{hi_n}"
        else:
            n_txt = "0"
        ax.set_title(f"{suite} suite (n = {n_txt} scored items per model)", fontsize=11,
                     color="#2b2b28", loc="left")
        ax.set_xlabel("USD per request, list price, uncached input (estimate; log scale)",
                      fontsize=9, color="#5b5b57")
        ax.grid(True, which="major", color="#e6e5e0", linewidth=0.8, zorder=0)
        ax.grid(False, which="minor")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors="#5b5b57", labelsize=8)
        ax.set_ylim(-105, 115)
    axes[0][0].set_ylabel("Net score (+1 correct, -1 incorrect, 0 abstained), x100\n"
                          "error bars: 95% bootstrap CI, templates resampled", fontsize=9, color="#5b5b57")
    handles = [plt.Line2D([], [], marker="o", ms=7, ls="", color=COLORS[m], label=LABELS[m])
               for m in MODEL_ORDER if (summary["model"] == m).any()]
    axes[0][-1].legend(handles=handles, loc="lower right", fontsize=8, frameon=False, labelcolor="#2b2b28")
    fig.suptitle(f"Quality vs. cost, run {run_id}", fontsize=12, color="#2b2b28", x=0.01, ha="left")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"net_score_vs_cost_{run_id}.png"
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ----------------------------------------------------------------- main
SUMMARY_PRINT_COLS = [
    "model", "suite", "n_scored", "n_samples_mean", "n_excluded", "n_refusals", "n_needs_review",
    "n_errors", "n_hand_labeled",
    "accuracy_pct", "accuracy_ci_lo", "accuracy_ci_hi", "hallucination_rate_pct", "abstention_rate_pct",
    "net_score", "net_score_ci_lo", "net_score_ci_hi", "net_score_hoeffding",
    "latency_s_mean", "input_tokens_mean", "cached_input_tokens_mean", "output_tokens_mean",
    "reasoning_tokens_mean", "usd_per_item_list_uncached", "usd_per_item_as_billed",
    "usd_per_correct_list_uncached",
]


def _table(df: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    cols = [c for c in cols if c in df.columns]
    with pd.option_context("display.width", 300, "display.max_columns", 60,
                           "display.float_format", lambda v: f"{v:.{digits}f}"):
        return df[cols].to_string(index=False)


def prepare(run_id: str, *, raw_dir: Path = RAW_RESULTS_DIR, items_dir: Path = ITEMS_DIR,
            out=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load a run, apply hand labels, score and cost every sample, and build
    the per-item table. Returns (sample rows, per-item table, meta)."""
    df = load_results(run_id, raw_dir)
    meta = load_meta(run_id, raw_dir)
    allowed = [run_id] + ([meta["regraded_from"]] if meta.get("regraded_from") else [])
    for path in hand_label_paths(run_id, meta, items_dir):
        df = apply_hand_labels(df, path, allowed)
        if out is not None:
            print(f"applied hand labels from {path}", file=out)
    df = add_scores_and_costs(df)
    return df, aggregate_samples(df), meta


def analyze(run_id: str, *, raw_dir: Path = RAW_RESULTS_DIR, results_dir: Path = RESULTS_DIR,
            figures_dir: Path = FIGURES_DIR, items_dir: Path = ITEMS_DIR, out=sys.stdout) -> dict:
    df, items, meta = prepare(run_id, raw_dir=raw_dir, items_dir=items_dir, out=out)

    def _list(title, rows):
        if len(rows):
            print(f"{title} ({len(rows)} rows):", file=out)
            for _, r in rows.iterrows():
                note = f"  note: {r['hand_note']}" if r["hand_note"] else ""
                tag = f"{r['item_id']}" + (f"#{r['sample']}" if r["sample"] != 1 or df["sample"].max() > 1 else "")
                print(f"  {r['model_key']:9} {tag:8} {r['label']}/{r['detail']}  "
                      f"stop={r['stop_reason']}  grader={r['grader_label']}/{r['grader_detail']}{note}", file=out)

    _list("NEEDS REVIEW (unscored until hand-labeled)", df[df["label"] == "needs_review"])
    _list("EXCLUDED by hand label (counted, not scored)", df[df["label"] == "excluded"])
    _list("HAND-LABELED and scored", df[df["hand_labeled"] & df["scored"]])
    _list("REQUEST ERRORS (excluded)", df[df["label"] == "error"])

    summary = summarize(items, df)
    pairs = paired(items)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / f"summary_{run_id}.csv"
    paired_path = results_dir / f"paired_{run_id}.csv"
    summary.to_csv(summary_path, index=False)
    pairs.to_csv(paired_path, index=False)
    # The figure plots net score against token cost. A run with no token-priced
    # model (the self-hosted run, billed as GPU time) has nothing to plot.
    has_cost = summary[X_COL].notna().any()
    fig_path = make_figure(summary, run_id, figures_dir) if has_cost else None

    k = df["sample"].max()
    print(f"\n== summary (k = {k} sample(s) per item, averaged per item; rates in %, Wilson 95% CI "
          "for rates, bootstrap 95% CI for net score; USD columns are list-price estimates per "
          "request) ==", file=out)
    print(_table(summary, SUMMARY_PRINT_COLS), file=out)
    print("\n== paired differences (model_a - model_b, net-score points, template-clustered bootstrap CI) ==",
          file=out)
    if len(pairs):
        print(_table(pairs, list(pairs.columns), 1), file=out)
    print(f"\nwrote {summary_path}\nwrote {paired_path}\n"
          + (f"wrote {fig_path}" if fig_path else "no cost figure (no token-priced model in this run)"),
          file=out)
    return {"summary": summary, "paired": pairs, "figure": fig_path, "df": df, "items": items,
            "n_needs_review": int(items["needs_review"].sum()),
            "n_excluded": int(items["excluded"].sum()),
            "n_errors": int((df["label"] == "error").sum())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    analyze(args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
