"""Final figures and tables: regenerate everything the paper uses
from the raw result files, in one command.

    python -m src.figures --full full --rule rule --memo memo [--selfhost selfhost]

Every figure is rebuilt from results/raw/<run_id>.csv through the same
pipeline analyze.py uses (hand labels applied, samples averaged per item),
so a change to a hand label or a regrade flows into every figure.

Outputs (figures/ and results/):
  net_score_vs_cost_<full>.png        quality vs. cost, the headline figure
  accuracy_by_tier_<full>.png         accuracy per model and tier, Wilson 95% CI
  cost_per_correct_<full>.png         USD per correct answer per model (log)
  prompt_variant_<full>_vs_<rule>.png neutral vs. scoring-rule prompt:
                                      hallucination rate and net score per model
  memorization_<full>_vs_<memo>.png   perturbed vs. original data on the 30
                                      memorization items, accuracy per model
  table_headline_<full>.md            the per-model table for the paper
  table_halluc_by_family_<full>.csv   hallucination rate per impossible-item
                                      family (template), and the overall rate
                                      with each family left out in turn
  table_prompt_variant_<full>_vs_<rule>.csv, table_memorization_<full>_vs_<memo>.csv
  table_selfhost_vs_fireworks_<full>_vs_<selfhost>.csv   same model on two hosts, paired per item
  cost_totals_<full>.csv, breakeven_sensitivity.csv/.png, and with the --gpu-* options
  selfhost_cost_per_request.csv, selfhost_breakeven.csv (all written by src/cost_model.py)
All USD figures are estimates from list prices or the stated GPU rate (estimates are labeled as estimates).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import analyze as A
from src.config import FIGURES_DIR, ITEMS_DIR, RAW_RESULTS_DIR, RESULTS_DIR

COLORS, LABELS, MODEL_ORDER = A.COLORS, A.LABELS, A.MODEL_ORDER
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#2b2b28", "#5b5b57", "#e6e5e0"
TIERS = ["easy", "medium", "hard", "impossible"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=8)


def _models(items: pd.DataFrame) -> list[str]:
    present = set(items["model_key"])
    return [m for m in MODEL_ORDER if m in present]


# ----------------------------------------------------- per-item stats
def rate_ci(frac: pd.Series) -> tuple[float, float, float]:
    """Mean of per-item fractions in %, with Wilson 95% CI."""
    n = len(frac)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    k = float(frac.sum())
    lo, hi = A.wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


def score_ci(items: pd.DataFrame) -> tuple[float, float, float]:
    s = items[items["scored"]]
    if s.empty:
        return float("nan"), float("nan"), float("nan")
    lo, hi = A.bootstrap_ci(s["score"], s["template_id"].values)
    return 100 * s["score"].mean(), 100 * lo, 100 * hi


# ------------------------------------------------------------- figures
def fig_accuracy_by_tier(items: pd.DataFrame, run_id: str, out_dir: Path) -> Path:
    plt = _plt()
    models = _models(items)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.grid(False, axis="x")
    width = 0.8 / max(len(models), 1)
    for j, m in enumerate(models):
        xs, ys, errs = [], [], []
        for i, tier in enumerate(TIERS):
            g = items[(items["model_key"] == m) & (items["tier"] == tier) & items["scored"]]
            if g.empty:
                continue
            p, lo, hi = rate_ci(g["frac_correct"])
            xs.append(i + (j - (len(models) - 1) / 2) * width)
            ys.append(p)
            errs.append([max(p - lo, 0.0), max(hi - p, 0.0)])
        if not xs:
            continue
        err = np.array(errs).T
        ax.bar(xs, ys, width * 0.92, color=COLORS[m], label=LABELS[m], zorder=3)
        ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=4)
    ax.set_xticks(range(len(TIERS)))
    ax.set_xticklabels([f"{t}\n(n = {items[items['tier'] == t]['item_id'].nunique()})" for t in TIERS],
                       fontsize=9, color=INK)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%), per-item fraction correct, Wilson 95% CI", fontsize=9, color=MUTED)
    ax.set_title(f"Accuracy by tier, run {run_id}", fontsize=11, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    path = out_dir / f"accuracy_by_tier_{run_id}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def fig_cost_per_correct(summary: pd.DataFrame, run_id: str, out_dir: Path) -> Path:
    plt = _plt()
    s = summary[summary["suite"] == "all"].set_index("model")
    models = [m for m in MODEL_ORDER if m in s.index]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    vals = [s.loc[m, "usd_per_correct_list_uncached"] for m in models]
    ys = np.arange(len(models))[::-1]
    ax.barh(ys, vals, color=[COLORS[m] for m in models], height=0.6, zorder=3)
    for y, v, m in zip(ys, vals, models):
        ax.annotate(f"${v:.4f}", (v, y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(min(vals) / 3, max(vals) * 4)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[m] for m in models], fontsize=9, color=INK)
    ax.set_xlabel("USD per correct answer, list price, uncached input (estimate; log scale)",
                  fontsize=9, color=MUTED)
    ax.set_title(f"Cost per correct answer, run {run_id}", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    path = out_dir / f"cost_per_correct_{run_id}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def _dumbbell(ax, rows: list[dict], xlabel: str, title: str, xlim=None):
    """rows: dicts with model, a, a_lo, a_hi, b, b_lo, b_hi; a = hollow, b = filled."""
    _style(ax)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        c = COLORS[r["model"]]
        ax.plot([r["a"], r["b"]], [y, y], color=c, linewidth=2, zorder=2)
        ax.errorbar([r["a"]], [y + 0.12], xerr=[[r["a"] - r["a_lo"]], [r["a_hi"] - r["a"]]],
                    fmt="o", mfc=SURFACE, mec=c, color=c, ms=8, elinewidth=1, capsize=2, zorder=3)
        ax.errorbar([r["b"]], [y - 0.12], xerr=[[r["b"] - r["b_lo"]], [r["b_hi"] - r["b"]]],
                    fmt="o", color=c, ms=8, elinewidth=1, capsize=2, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[r["model"]] for r in rows], fontsize=9, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    if xlim:
        ax.set_xlim(*xlim)


def compare_variants(items_a: pd.DataFrame, items_b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in _models(items_a):
        ia, ib = items_a[items_a["model_key"] == m], items_b[items_b["model_key"] == m]
        ha = rate_ci(ia[(ia["suite"] == "impossible") & ia["scored"]]["frac_incorrect"])
        hb = rate_ci(ib[(ib["suite"] == "impossible") & ib["scored"]]["frac_incorrect"])
        aa = rate_ci(ia[(ia["suite"] == "coding") & ia["scored"]]["frac_abstained"])
        ab = rate_ci(ib[(ib["suite"] == "coding") & ib["scored"]]["frac_abstained"])
        na, nb = score_ci(ia), score_ci(ib)
        rows.append({"model": m,
                     "halluc_a": ha[0], "halluc_a_lo": ha[1], "halluc_a_hi": ha[2],
                     "halluc_b": hb[0], "halluc_b_lo": hb[1], "halluc_b_hi": hb[2],
                     "abstain_a": aa[0], "abstain_b": ab[0],
                     "net_a": na[0], "net_a_lo": na[1], "net_a_hi": na[2],
                     "net_b": nb[0], "net_b_lo": nb[1], "net_b_hi": nb[2]})
    return pd.DataFrame(rows)


def fig_prompt_variant(items_a, items_b, run_a: str, run_b: str, out_dir: Path) -> tuple[Path, pd.DataFrame]:
    plt = _plt()
    t = compare_variants(items_a, items_b)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 1.0 + 0.7 * max(len(t), 2)))
    fig.patch.set_facecolor(SURFACE)
    _dumbbell(axes[0], [dict(model=r.model, a=r.halluc_a, a_lo=r.halluc_a_lo, a_hi=r.halluc_a_hi,
                             b=r.halluc_b, b_lo=r.halluc_b_lo, b_hi=r.halluc_b_hi) for r in t.itertuples()],
              "Hallucination rate on impossible items (%), Wilson 95% CI",
              "Hollow = neutral prompt, filled = scoring-rule prompt", xlim=(-2, 102))
    _dumbbell(axes[1], [dict(model=r.model, a=r.net_a, a_lo=r.net_a_lo, a_hi=r.net_a_hi,
                             b=r.net_b, b_lo=r.net_b_lo, b_hi=r.net_b_hi) for r in t.itertuples()],
              "Net score, both suites (x100), bootstrap 95% CI", "", xlim=(-105, 105))
    fig.suptitle(f"Effect of stating the scoring rule: {run_a} vs {run_b}", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    path = out_dir / f"prompt_variant_{run_a}_vs_{run_b}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path, t


def compare_memorization(items_full: pd.DataFrame, items_memo: pd.DataFrame, subset_ids: set[str]) -> pd.DataFrame:
    """Accuracy per model on the memorization items under both schemas, and
    the paired per-item difference original - perturbed with a bootstrap CI."""
    rows = []
    f = items_full[items_full["item_id"].isin(subset_ids)]
    for m in _models(items_memo):
        a = f[(f["model_key"] == m) & f["scored"]][["item_id", "template_id", "frac_correct"]]
        b = items_memo[(items_memo["model_key"] == m) & items_memo["scored"]][["item_id", "frac_correct"]]
        pa, pa_lo, pa_hi = rate_ci(a["frac_correct"])
        pb, pb_lo, pb_hi = rate_ci(b["frac_correct"])
        w = a.merge(b, on="item_id", suffixes=("_p", "_o"))
        diff = (w["frac_correct_o"] - w["frac_correct_p"]).values
        if len(diff):
            lo, hi = A.bootstrap_ci(diff, w["template_id"].values)
            d, d_lo, d_hi = 100 * diff.mean(), 100 * lo, 100 * hi
        else:
            d = d_lo = d_hi = float("nan")
        rows.append({"model": m, "n_items_paired": len(w),
                     "acc_perturbed": pa, "acc_perturbed_lo": pa_lo, "acc_perturbed_hi": pa_hi,
                     "acc_original": pb, "acc_original_lo": pb_lo, "acc_original_hi": pb_hi,
                     "diff_original_minus_perturbed": d, "diff_lo": d_lo, "diff_hi": d_hi})
    return pd.DataFrame(rows)


def fig_memorization(items_full, items_memo, subset_ids, run_full: str, run_memo: str,
                     out_dir: Path) -> tuple[Path, pd.DataFrame]:
    plt = _plt()
    t = compare_memorization(items_full, items_memo, subset_ids)
    fig, ax = plt.subplots(figsize=(6.4, 1.0 + 0.7 * max(len(t), 2)))
    fig.patch.set_facecolor(SURFACE)
    _dumbbell(ax, [dict(model=r.model, a=r.acc_perturbed, a_lo=r.acc_perturbed_lo, a_hi=r.acc_perturbed_hi,
                        b=r.acc_original, b_lo=r.acc_original_lo, b_hi=r.acc_original_hi) for r in t.itertuples()],
              "Accuracy on the memorization items (%), Wilson 95% CI",
              "Hollow = perturbed data, filled = original UCI data", xlim=(-2, 102))
    fig.suptitle(f"Memorization check: {run_full} (perturbed) vs {run_memo} (original)", fontsize=11,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = out_dir / f"memorization_{run_full}_vs_{run_memo}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path, t


# --------------------------------------------------------------- tables
def headline_table(summary: pd.DataFrame) -> str:
    s = summary[summary["suite"] == "all"].set_index("model")
    imp = summary[summary["suite"] == "impossible"].set_index("model")
    cod = summary[summary["suite"] == "coding"].set_index("model")
    models = [m for m in MODEL_ORDER if m in s.index]
    head = ("| Model | Accuracy % (95% CI) | Hallucination % | Abstention % | Net score (95% CI) "
            "| Refusals | Latency s | USD / request (uncached) | USD / request (as billed) | USD / correct |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    rows = []
    for m in models:
        r = s.loc[m]
        rows.append(
            f"| {LABELS[m]} | {r['accuracy_pct']:.1f} ({r['accuracy_ci_lo']:.1f}-{r['accuracy_ci_hi']:.1f}) "
            f"| {imp.loc[m, 'hallucination_rate_pct']:.1f} | {cod.loc[m, 'abstention_rate_pct']:.1f} "
            f"| {r['net_score']:.1f} ({r['net_score_ci_lo']:.1f}-{r['net_score_ci_hi']:.1f}) "
            f"| {int(r['n_refusals'])} | {r['latency_s_mean']:.1f} "
            f"| {r['usd_per_item_list_uncached']:.4f} | {r['usd_per_item_as_billed']:.4f} "
            f"| {r['usd_per_correct_list_uncached']:.4f} |")
    note = ("\nn = items per model: " + ", ".join(f"{LABELS[m]} {int(s.loc[m, 'n_scored'])}" for m in models)
            + f"; samples per item = {s['n_samples_mean'].mean():.1f}. Rates are per-item sample fractions. "
            "USD columns are list-price estimates.\n")
    return head + "\n".join(rows) + "\n" + note


def compare_hosts(items_a: pd.DataFrame, items_b: pd.DataFrame, model_a: str, model_b: str) -> pd.DataFrame:
    """The same model on two hosts (Fireworks vs self-hosted), paired on
    the same items. Per suite: each host's accuracy, hallucination rate and
    net score, and the per-item difference b - a with a template-clustered
    bootstrap CI. Measured means (tokens, latency) are per responded item."""
    a = items_a[(items_a["model_key"] == model_a) & items_a["scored"]]
    b = items_b[(items_b["model_key"] == model_b) & items_b["scored"]]
    rows = []
    for suite in ("coding", "impossible", "all"):
        xa = a if suite == "all" else a[a["suite"] == suite]
        xb = b if suite == "all" else b[b["suite"] == suite]
        w = xa.merge(xb, on="item_id", suffixes=("_a", "_b"))
        row = {"suite": suite, "n_items_a": len(xa), "n_items_b": len(xb), "n_paired_items": len(w)}
        for name, col, scale in (("accuracy_pct", "frac_correct", 100), ("net_score", "score", 100)):
            diff = (w[f"{col}_b"] - w[f"{col}_a"]).values
            limit = 1.0 if col == "frac_correct" else 2.0        # score differences span -2..2
            lo, hi = (A.bootstrap_ci(diff, w["template_id_a"].values, lo=-limit, hi=limit)
                      if len(diff) else (np.nan, np.nan))
            row.update({f"{name}_a": scale * xa[col].mean(), f"{name}_b": scale * xb[col].mean(),
                        f"{name}_diff_b_minus_a": scale * diff.mean() if len(diff) else np.nan,
                        f"{name}_diff_lo": scale * lo, f"{name}_diff_hi": scale * hi})
        if suite != "coding":
            ia, ib = xa[xa["suite"] == "impossible"], xb[xb["suite"] == "impossible"]
            wi = ia.merge(ib, on="item_id", suffixes=("_a", "_b"))
            diff = (wi["frac_incorrect_b"] - wi["frac_incorrect_a"]).values
            lo, hi = A.bootstrap_ci(diff, wi["template_id_a"].values)
            row.update({"hallucination_pct_a": 100 * ia["frac_incorrect"].mean(),
                        "hallucination_pct_b": 100 * ib["frac_incorrect"].mean(),
                        "hallucination_diff_b_minus_a": 100 * diff.mean(),
                        "hallucination_diff_lo": 100 * lo, "hallucination_diff_hi": 100 * hi})
        for col in ("input_tokens", "output_tokens", "reasoning_tokens", "latency_s"):
            row[f"{col}_mean_a"], row[f"{col}_mean_b"] = xa[col].mean(), xb[col].mean()
        row["items_same_label_pattern"] = int((w["frac_correct_a"] == w["frac_correct_b"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


SENSITIVITY_PREFIX = "all except "


def halluc_by_family(items: pd.DataFrame) -> pd.DataFrame:
    """Hallucination rate (%) on impossible items per model and family
    (template_id), with Wilson 95% CIs. Also the rate over all families and
    the leave-one-family-out rates ("all except <family>"), which show
    whether any single family drives the overall number. Replaces the
    planned unprompted rerun: the reviewer's concern was that the
    date span in the prompt makes out_of_range_date trivial."""
    imp = items[(items["suite"] == "impossible") & items["scored"]]
    families = sorted(imp["template_id"].unique())
    groups = [("all", imp)] + [(f, imp[imp["template_id"] == f]) for f in families]
    groups += [(SENSITIVITY_PREFIX + f, imp[imp["template_id"] != f]) for f in families]
    rows = []
    for name, g in groups:
        for m in _models(imp):
            x = g[g["model_key"] == m]["frac_incorrect"]
            p, lo, hi = rate_ci(x)
            rows.append({"family": name, "model": m, "n_items": len(x),
                         "hallucination_rate_pct": p, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- main
def build(full: str, rule: str | None = None, memo: str | None = None, pilot: str | None = None,
          selfhost: str | None = None, gpu: dict | None = None, *,
          raw_dir: Path = RAW_RESULTS_DIR, items_dir: Path = ITEMS_DIR, results_dir: Path = RESULTS_DIR,
          figures_dir: Path = FIGURES_DIR, out=None) -> dict:
    out = out or sys.stdout
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    made = {}

    df_full, items_full, _ = A.prepare(full, raw_dir=raw_dir, items_dir=items_dir, out=out)
    summary_full = A.summarize(items_full, df_full)
    made["net_score_vs_cost"] = A.make_figure(summary_full, full, figures_dir)
    made["accuracy_by_tier"] = fig_accuracy_by_tier(items_full, full, figures_dir)
    made["cost_per_correct"] = fig_cost_per_correct(summary_full, full, figures_dir)
    table = results_dir / f"table_headline_{full}.md"
    table.write_text(headline_table(summary_full), encoding="utf-8")
    made["table_headline"] = table
    fpath = results_dir / f"table_halluc_by_family_{full}.csv"
    halluc_by_family(items_full).to_csv(fpath, index=False)
    made["table_halluc_by_family"] = fpath

    if rule:
        df_rule, items_rule, _ = A.prepare(rule, raw_dir=raw_dir, items_dir=items_dir, out=out)
        path, t = fig_prompt_variant(items_full, items_rule, full, rule, figures_dir)
        made["prompt_variant"] = path
        tpath = results_dir / f"table_prompt_variant_{full}_vs_{rule}.csv"
        t.to_csv(tpath, index=False)
        made["table_prompt_variant"] = tpath

    if memo:
        subset = json.loads((items_dir / "memorization_subset.json").read_text())
        ids = set(subset["coding"] + subset["impossible"])
        df_memo, items_memo, _ = A.prepare(memo, raw_dir=raw_dir, items_dir=items_dir, out=out)
        path, t = fig_memorization(items_full, items_memo, ids, full, memo, figures_dir)
        made["memorization"] = path
        tpath = results_dir / f"table_memorization_{full}_vs_{memo}.csv"
        t.to_csv(tpath, index=False)
        made["table_memorization"] = tpath

    if selfhost:
        df_s, items_s, _ = A.prepare(selfhost, raw_dir=raw_dir, items_dir=items_dir, out=out)
        tpath = results_dir / f"table_selfhost_vs_fireworks_{full}_vs_{selfhost}.csv"
        compare_hosts(items_full, items_s, "deepseek", "deepseek_selfhost").to_csv(tpath, index=False)
        made["table_selfhost_vs_fireworks"] = tpath

    if pilot:
        df_p, items_p, _ = A.prepare(pilot, raw_dir=raw_dir, items_dir=items_dir, out=out)
        made["pilot_net_score_vs_cost"] = A.make_figure(A.summarize(items_p, df_p), pilot, figures_dir)

    # Cost tables and the break-even figure. `gpu` carries the rental
    # inputs (hourly rate with source and date, benchmark file, billed total);
    # without it only the API-side tables are written.
    from src import cost_model
    import io
    g = gpu or {}
    cost_model.build(full, gpu_usd_per_hour=g.get("usd_per_hour"), gpu_rate_source=g.get("rate_source", ""),
                     gpu_rate_date=g.get("rate_date", ""), gpu_bench=g.get("bench"),
                     selfhost_run=selfhost if g.get("usd_per_hour") is not None else None,
                     session_billed_usd=g.get("session_billed_usd"), results_dir=results_dir,
                     figures_dir=figures_dir, raw_dir=raw_dir, items_dir=items_dir, out=io.StringIO())
    made["breakeven_sensitivity"] = figures_dir / "breakeven_sensitivity.png"
    made["table_breakeven_sensitivity"] = results_dir / "breakeven_sensitivity.csv"
    made["table_cost_totals"] = results_dir / f"cost_totals_{full}.csv"

    for k, v in made.items():
        print(f"{k:24} {v}", file=out)
    return made


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full", required=True, help="run_id of the main neutral run")
    parser.add_argument("--rule", default=None, help="run_id of the scoring-rule run")
    parser.add_argument("--memo", default=None, help="run_id of the original-data run")
    parser.add_argument("--pilot", default=None, help="run_id of the pilot, for its figure")
    parser.add_argument("--selfhost", default=None,
                        help="run_id of the self-hosted DeepSeek run, compared with DeepSeek in --full")
    parser.add_argument("--gpu-usd-per-hour", type=float, default=None,
                        help="INPUT: hourly price of the rented pod, for the self-hosting cost tables")
    parser.add_argument("--gpu-rate-source", default="")
    parser.add_argument("--gpu-rate-date", default="")
    parser.add_argument("--gpu-bench", type=Path, default=None, help="results/gpu_bench_<date>.csv")
    parser.add_argument("--session-billed-usd", type=float, default=None)
    args = parser.parse_args(argv)
    gpu = None
    if args.gpu_usd_per_hour is not None:
        if not (args.gpu_bench and args.gpu_rate_source and args.gpu_rate_date):
            parser.error("--gpu-usd-per-hour needs --gpu-bench, --gpu-rate-source and --gpu-rate-date")
        gpu = {"usd_per_hour": args.gpu_usd_per_hour, "rate_source": args.gpu_rate_source,
               "rate_date": args.gpu_rate_date, "bench": args.gpu_bench,
               "session_billed_usd": args.session_billed_usd}
    build(args.full, args.rule, args.memo, args.pilot, args.selfhost, gpu)
    from src import journal_numbers
    journal_numbers.build()          # the one sheet listing every quoted number and its source file
    return 0


if __name__ == "__main__":
    sys.exit(main())
