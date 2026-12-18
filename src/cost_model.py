"""Cost model and break-even.

    python -m src.cost_model --run-id full
    python -m src.cost_model --run-id full --gpu-usd-per-hour 21.16 \
        --gpu-rate-source "RunPod deploy page, 4x H200 on-demand" --gpu-rate-date 2026-12-16 \
        --gpu-bench results/gpu_bench_2026-12-17.csv --selfhost-run selfhost --session-billed-usd 106.48

Token counts, latencies and benchmark throughput are MEASURED. Every USD
figure is an ESTIMATE built from them and a price (list prices from
src/prices.py, or the GPU hourly rate given on the command line), and is
named `_est` or described as an estimate (estimates are labeled as estimates).

Outputs in results/:
    cost_api_<run>.csv            per model: USD per request / per correct answer (list, uncached)
    cost_totals_<run>.csv         total cost of the run per model, uncached list and as billed,
                                  with each model's share and the frontier share
    breakeven_sensitivity.csv     break-even cost of one uncaught fabricated answer for each
                                  frontier-open pair, over a grid of unanswerable-question
                                  share and review catch rate (see breakeven_sensitivity())
    figures/breakeven_sensitivity.png
With --gpu-usd-per-hour and --gpu-bench:
    selfhost_cost_per_request.csv hourly rate / measured requests per hour at each concurrency
    selfhost_breakeven.csv        monthly volume at which an always-on pod matches each API
With --selfhost-run:
    selfhost_serving_cost_<run>.csv   sum of measured latencies x hourly rate

`self_host()` below is the older assumption-based estimate (tokens per second
supplied by hand); it is kept for reference and is no longer used by main().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import RESULTS_DIR

HOURS_PER_MONTH = 720.0


def api_costs(summary: pd.DataFrame) -> pd.DataFrame:
    """Per-model API cost table from the 'all' rows of a summary file."""
    s = summary[summary["suite"] == "all"].copy()
    if s.empty:
        raise ValueError("summary has no suite == 'all' rows")
    out = pd.DataFrame({
        "model": s["model"],
        "n_requests": (s["n_items"] * s["n_samples_mean"]).round().astype(int)
        if "n_samples_mean" in s else s["n_items"],
        "accuracy_pct": s["accuracy_pct"],
        "net_score": s["net_score"],
        "input_tokens_per_request": s["input_tokens_mean"],
        "output_tokens_per_request": s["output_tokens_mean"],
        "usd_per_request": s["usd_per_item_list_uncached"],
        "usd_per_request_as_billed": s["usd_per_item_as_billed"],
        "usd_per_correct": s["usd_per_correct_list_uncached"],
    }).reset_index(drop=True)
    out["usd_per_1000_requests"] = 1000 * out["usd_per_request"]
    out["requests_per_usd"] = 1 / out["usd_per_request"]
    out["cost_ratio_vs_cheapest"] = out["usd_per_request"] / out["usd_per_request"].min()
    out["net_score_per_usd"] = out["net_score"] / out["usd_per_request"]
    return out


def self_host(api: pd.DataFrame, *, gpu_usd_per_hour: float, gpu_output_tokens_per_s: float,
              hours_per_month: float = HOURS_PER_MONTH, output_tokens_per_request: float | None = None,
              monthly_requests: float | None = None) -> dict:
    """Always-on rented GPU versus each model's API, at a monthly volume."""
    if output_tokens_per_request is None:
        # the open models' measured output length is the relevant workload
        output_tokens_per_request = float(api["output_tokens_per_request"].mean())
    usd_month = gpu_usd_per_hour * hours_per_month
    capacity = hours_per_month * 3600 * gpu_output_tokens_per_s / output_tokens_per_request
    rows = []
    for _, r in api.iterrows():
        be = usd_month / r["usd_per_request"]
        rows.append({
            "model": r["model"],
            "api_usd_per_request": r["usd_per_request"],
            "break_even_requests_per_month": be,
            "break_even_within_capacity": bool(be <= capacity),
        })
    served = monthly_requests if monthly_requests is not None else capacity
    return {
        "assumptions": {
            "gpu_usd_per_hour": gpu_usd_per_hour,
            "gpu_output_tokens_per_s": gpu_output_tokens_per_s,
            "hours_per_month": hours_per_month,
            "output_tokens_per_request": output_tokens_per_request,
            "input_tokens_ignored": True,
        },
        "gpu_usd_per_month": usd_month,
        "gpu_capacity_requests_per_month": capacity,
        "gpu_usd_per_request_at_capacity": usd_month / capacity,
        "gpu_usd_per_request_at_volume": usd_month / served if served else float("nan"),
        "volume_requests_per_month": served,
        "break_even": pd.DataFrame(rows),
    }


# ------------------------------------------------- run totals
FRONTIER = ("fable", "astra")
OPEN = ("glm", "deepseek")


def run_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Total cost of a run per model, both ways, from the per-response rows
    (analyze.prepare): `uncached` prices every input token at the list input
    price; `as_billed` prices cached input tokens at the cached rate. Adds a
    TOTAL row and each model's share. Token counts are measured; the USD
    values are list-price estimates."""
    r = df[df["responded"]]
    t = r.groupby("model_key").agg(n_requests=("cost_uncached", "size"),
                                   usd_total_list_uncached_est=("cost_uncached", "sum"),
                                   usd_total_as_billed_est=("cost_as_billed", "sum")).reset_index()
    t = t.rename(columns={"model_key": "model"})
    order = [m for m in FRONTIER + OPEN if m in set(t["model"])]
    t = t.set_index("model").loc[order + sorted(set(t["model"]) - set(order))].reset_index()
    total = {"model": "TOTAL", "n_requests": int(t["n_requests"].sum()),
             "usd_total_list_uncached_est": t["usd_total_list_uncached_est"].sum(),
             "usd_total_as_billed_est": t["usd_total_as_billed_est"].sum()}
    front = t[t["model"].isin(FRONTIER)]
    frontier = {"model": "FRONTIER (fable + astra)", "n_requests": int(front["n_requests"].sum()),
                "usd_total_list_uncached_est": front["usd_total_list_uncached_est"].sum(),
                "usd_total_as_billed_est": front["usd_total_as_billed_est"].sum()}
    out = pd.concat([t, pd.DataFrame([frontier, total])], ignore_index=True)
    out["share_pct_list_uncached"] = 100 * out["usd_total_list_uncached_est"] / total["usd_total_list_uncached_est"]
    out["share_pct_as_billed"] = 100 * out["usd_total_as_billed_est"] / total["usd_total_as_billed_est"]
    return out


# ------------------------------------- break-even error cost
UNANSWERABLE_FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)
REVIEW_CATCH_RATES = (0.0, 0.5, 0.9)


def halluc_gap(items: pd.DataFrame, frontier: str, open_model: str) -> dict:
    """Hallucination rates of two models on the impossible items both were
    scored on, and the paired difference open - frontier with a
    template-clustered bootstrap 95% CI (all as fractions)."""
    from src import analyze as A
    imp = items[(items["suite"] == "impossible") & items["scored"]]
    a = imp[imp["model_key"] == frontier][["item_id", "template_id", "frac_incorrect"]]
    b = imp[imp["model_key"] == open_model][["item_id", "frac_incorrect"]]
    w = a.merge(b, on="item_id", suffixes=("_frontier", "_open"))
    diff = (w["frac_incorrect_open"] - w["frac_incorrect_frontier"]).values
    lo, hi = A.bootstrap_ci(diff, w["template_id"].values)
    return {"n_paired_items": len(w), "halluc_frontier": float(w["frac_incorrect_frontier"].mean()),
            "halluc_open": float(w["frac_incorrect_open"].mean()),
            "gap": float(diff.mean()), "gap_lo": lo, "gap_hi": hi}


def _break_even(premium: float, gap: float, f: float, r: float) -> float:
    """USD an unreviewed fabricated answer must cost for the frontier premium
    to pay for itself. Infinite when the frontier model avoids no errors."""
    avoided = gap * f * (1 - r)          # fabrications avoided per request
    return premium / avoided if avoided > 0 else float("inf")


def breakeven_sensitivity(api: pd.DataFrame, items: pd.DataFrame, *, rates_run: str,
                          fractions=UNANSWERABLE_FRACTIONS, catch_rates=REVIEW_CATCH_RATES) -> pd.DataFrame:
    """Break-even error cost for every frontier-open pair over a grid.

        premium per request   = frontier USD/request - open USD/request (list, uncached)
        errors avoided/request = (open halluc. rate - frontier halluc. rate)
                                 x f (share of questions that are unanswerable)
                                 x (1 - r) (share of errors that review does NOT catch)
        break-even error cost = premium / errors avoided

    If one uncaught fabricated answer costs the user more than this, paying
    the frontier price is worth it on this task; below it, the open model is
    cheaper overall. Only fabrication on unanswerable questions is counted:
    differences in accuracy on answerable questions are left out. Every USD
    value is an ESTIMATE built from list prices and measured rates; the _lo /
    _hi columns carry the 95% CI of the hallucination gap through (a wide gap
    CI means a wide range here, and a gap CI that reaches 0 means no finite
    upper bound)."""
    cost = api.set_index("model")["usd_per_request"]
    rows = []
    for fr in FRONTIER:
        for op in OPEN:
            if fr not in cost.index or op not in cost.index:
                continue
            g = halluc_gap(items, fr, op)
            premium = float(cost[fr] - cost[op])
            for f in fractions:
                for r in catch_rates:
                    rows.append({
                        "rates_from_run": rates_run, "frontier": fr, "open": op,
                        "n_paired_items": g["n_paired_items"],
                        "premium_usd_per_request_est": premium,
                        "halluc_frontier_pct": 100 * g["halluc_frontier"],
                        "halluc_open_pct": 100 * g["halluc_open"],
                        "halluc_gap_pct_points": 100 * g["gap"],
                        "halluc_gap_ci_lo": 100 * g["gap_lo"], "halluc_gap_ci_hi": 100 * g["gap_hi"],
                        "unanswerable_fraction_pct": 100 * f, "review_catch_rate_pct": 100 * r,
                        "breakeven_error_cost_usd_est": _break_even(premium, g["gap"], f, r),
                        # a larger gap means a LOWER break-even, so the bounds swap
                        "breakeven_error_cost_usd_est_lo": _break_even(premium, g["gap_hi"], f, r),
                        "breakeven_error_cost_usd_est_hi": _break_even(premium, g["gap_lo"], f, r),
                    })
    return pd.DataFrame(rows)


def fig_breakeven(table: pd.DataFrame, out_path: Path) -> Path:
    """One panel per frontier-open pair: break-even error cost against the
    share of unanswerable questions, one line per review catch rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from src import analyze as A
    pairs = list(table.groupby(["frontier", "open"], sort=False).groups)
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.3 * len(pairs), 3.6), sharey=True, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    shades = {0.0: "#2b2b28", 50.0: "#7a7a75", 90.0: "#b5b4ad"}
    for ax, (fr, op) in zip(axes[0], pairs):
        t = table[(table["frontier"] == fr) & (table["open"] == op)]
        for r, g in t.groupby("review_catch_rate_pct"):
            g = g.sort_values("unanswerable_fraction_pct")
            ax.plot(g["unanswerable_fraction_pct"], g["breakeven_error_cost_usd_est"], marker="o",
                    markersize=4, linewidth=1.6, color=shades.get(r, "#2b2b28"),
                    label=f"review catches {r:.0f}%")
        gap = t["halluc_gap_pct_points"].iloc[0]
        ax.set_title(f"{A.LABELS[fr]} vs {A.LABELS[op]}\ngap {gap:.1f} pts "
                     f"({t['halluc_gap_ci_lo'].iloc[0]:.1f} to {t['halluc_gap_ci_hi'].iloc[0]:.1f})",
                     fontsize=8.5, color="#2b2b28", loc="left")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ticks = sorted(t["unanswerable_fraction_pct"].unique())
        ax.set_xticks(ticks); ax.set_xticklabels([f"{x:g}" for x in ticks]); ax.minorticks_off()
        ax.set_xlabel("Unanswerable questions (% of all)", fontsize=8, color="#5b5b57")
        ax.grid(True, color="#e6e5e0", linewidth=0.8)
        ax.set_facecolor("#fcfcfb"); ax.tick_params(colors="#5b5b57", labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("Break-even cost of one uncaught\nfabricated answer (USD, estimate)",
                          fontsize=8, color="#5b5b57")
    axes[0][-1].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle("When is the frontier price worth paying? Above the line, yes (estimates from list "
                 "prices and measured rates)", fontsize=10, color="#2b2b28", x=0.01, ha="left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#fcfcfb")
    plt.close(fig)
    return out_path


# ------------------------------- self-hosting from the benchmark
def selfhost_costs(bench: pd.DataFrame, api: pd.DataFrame, *, gpu_usd_per_hour: float,
                   hours_per_month: float = HOURS_PER_MONTH) -> pd.DataFrame:
    """Cost of one self-hosted request at each MEASURED concurrency level:
    hourly rate / measured requests per hour. This is the cost while the pod
    is kept exactly that busy; an idle pod costs the same per hour and serves
    nothing. Also the ratio to each API's list price per request."""
    cost = api.set_index("model")["usd_per_request"]
    rows = []
    for _, b in bench.sort_values("concurrency").iterrows():
        usd = gpu_usd_per_hour / b["requests_per_hour"]
        row = {"concurrency": int(b["concurrency"]), "requests_per_hour_measured": b["requests_per_hour"],
               "capacity_requests_per_month": b["requests_per_hour"] * hours_per_month,
               "mean_e2el_ms_measured": b["mean_e2el_ms"],
               "gpu_usd_per_hour_input": gpu_usd_per_hour,
               "selfhost_usd_per_request_est": usd}
        for m in cost.index:
            row[f"ratio_to_{m}_api"] = usd / cost[m]
        rows.append(row)
    return pd.DataFrame(rows)


def selfhost_breakeven(bench: pd.DataFrame, api: pd.DataFrame, *, gpu_usd_per_hour: float,
                       hours_per_month: float = HOURS_PER_MONTH) -> pd.DataFrame:
    """Monthly volume at which a pod rented around the clock costs the same as
    each API, and whether the pod can serve that volume. Capacity is the
    highest MEASURED throughput in the benchmark, which is a lower bound when
    the sweep did not reach saturation."""
    usd_month = gpu_usd_per_hour * hours_per_month
    top = bench.sort_values("requests_per_hour").iloc[-1]
    capacity = top["requests_per_hour"] * hours_per_month
    levels = bench.sort_values("concurrency")
    rows = []
    for _, a in api.iterrows():
        be = usd_month / a["usd_per_request"]
        need_per_hour = be / hours_per_month
        enough = levels[levels["requests_per_hour"] >= need_per_hour]
        rows.append({
            "api_model": a["model"], "api_usd_per_request_est": a["usd_per_request"],
            "gpu_usd_per_hour_input": gpu_usd_per_hour, "gpu_usd_per_month_est": usd_month,
            "breakeven_requests_per_month_est": be,
            "breakeven_requests_per_hour_est": need_per_hour,
            "lowest_measured_concurrency_that_reaches_it":
                int(enough["concurrency"].iloc[0]) if len(enough) else None,
            "max_measured_capacity_requests_per_month": capacity,
            "max_measured_concurrency": int(top["concurrency"]),
            "breakeven_as_pct_of_max_measured_capacity": 100 * be / capacity,
            "within_measured_capacity": bool(be <= capacity),
        })
    return pd.DataFrame(rows)


def serving_cost_of_run(df: pd.DataFrame, gpu_usd_per_hour: float) -> dict:
    """GPU time actually spent answering a run's requests: the sum of the
    measured latencies times the hourly rate (requests were sent one at a
    time). Excludes download, load and idle time."""
    r = df[df["responded"]]
    seconds = float(r["latency_s"].sum())
    usd = seconds / 3600 * gpu_usd_per_hour
    return {"n_requests": len(r), "latency_sum_s_measured": seconds,
            "serving_usd_est": usd, "serving_usd_per_request_est": usd / len(r) if len(r) else float("nan")}


def load_summary(run_id: str, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    path = results_dir / f"summary_{run_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path}; run python -m src.analyze --run-id {run_id}")
    return pd.read_csv(path)


def build(run_id: str = "full", *, gpu_usd_per_hour: float | None = None, gpu_rate_source: str = "",
          gpu_rate_date: str = "", gpu_bench: Path | None = None, selfhost_run: str | None = None,
          session_billed_usd: float | None = None, results_dir: Path = RESULTS_DIR,
          figures_dir: Path | None = None, raw_dir: Path | None = None, items_dir: Path | None = None,
          out=None) -> dict:
    """Write every cost table (and the break-even figure). Returns the frames."""
    from src import analyze as A
    from src.config import FIGURES_DIR, ITEMS_DIR, RAW_RESULTS_DIR
    out = out or sys.stdout
    figures_dir = figures_dir or FIGURES_DIR
    where = {"raw_dir": raw_dir or RAW_RESULTS_DIR, "items_dir": items_dir or ITEMS_DIR}
    made: dict = {}

    def show(title, frame):
        with pd.option_context("display.width", 250, "display.max_columns", 30,
                               "display.float_format", lambda v: f"{v:,.4g}"):
            print(f"\n== {title} ==\n{frame.to_string(index=False)}", file=out)

    # Recompute the summary from the raw results (same pipeline as analyze.py),
    # so the cost tables can never lag behind a changed hand label.
    df, items, _ = A.prepare(run_id, **where)
    results_dir.mkdir(parents=True, exist_ok=True)
    api = api_costs(A.summarize(items, df))
    api.to_csv(results_dir / f"cost_api_{run_id}.csv", index=False)
    show("API cost per model (list price, uncached input; ESTIMATES)", api)

    totals = run_totals(df)
    totals.to_csv(results_dir / f"cost_totals_{run_id}.csv", index=False)
    show(f"Total cost of run {run_id} (list-price ESTIMATES from measured tokens)", totals)

    be = breakeven_sensitivity(api, items, rates_run=run_id)
    be.to_csv(results_dir / "breakeven_sensitivity.csv", index=False)
    made["breakeven_figure"] = fig_breakeven(be, figures_dir / "breakeven_sensitivity.png")
    show("Break-even error cost, r = 0 (ESTIMATES; full grid in breakeven_sensitivity.csv)",
         be[be["review_catch_rate_pct"] == 0][["frontier", "open", "premium_usd_per_request_est",
                                               "halluc_gap_pct_points", "unanswerable_fraction_pct",
                                               "breakeven_error_cost_usd_est",
                                               "breakeven_error_cost_usd_est_lo",
                                               "breakeven_error_cost_usd_est_hi"]])
    made.update(api=api, totals=totals, breakeven=be)

    if gpu_usd_per_hour is None or gpu_bench is None:
        print("\n(no --gpu-usd-per-hour / --gpu-bench given: self-hosting tables skipped)", file=out)
        return made
    bench = pd.read_csv(gpu_bench)
    sc = selfhost_costs(bench, api, gpu_usd_per_hour=gpu_usd_per_hour)
    sb = selfhost_breakeven(bench, api, gpu_usd_per_hour=gpu_usd_per_hour)
    for frame in (sc, sb):
        frame["gpu_rate_source"] = gpu_rate_source
        frame["gpu_rate_date"] = gpu_rate_date
        frame["benchmark_file"] = Path(gpu_bench).name
    sc.to_csv(results_dir / "selfhost_cost_per_request.csv", index=False)
    sb.to_csv(results_dir / "selfhost_breakeven.csv", index=False)
    show(f"Self-hosted cost per request at {gpu_usd_per_hour} USD/hour (rate is an INPUT: "
         f"{gpu_rate_source}, {gpu_rate_date}; throughput measured)", sc.drop(
             columns=["gpu_rate_source", "gpu_rate_date", "benchmark_file"]))
    show("Monthly volume at which an always-on pod matches each API (ESTIMATES)", sb.drop(
        columns=["gpu_rate_source", "gpu_rate_date", "benchmark_file"]))
    made.update(selfhost_costs=sc, selfhost_breakeven=sb)

    if selfhost_run:
        sdf, _, _ = A.prepare(selfhost_run, **where)
        serving = serving_cost_of_run(sdf, gpu_usd_per_hour)
        serving.update({"run_id": selfhost_run, "gpu_usd_per_hour_input": gpu_usd_per_hour,
                        "gpu_rate_source": gpu_rate_source, "gpu_rate_date": gpu_rate_date,
                        "session_billed_usd_reported": session_billed_usd,
                        "serving_share_of_bill_pct": (100 * serving["serving_usd_est"] / session_billed_usd
                                                      if session_billed_usd else None)})
        sv = pd.DataFrame([serving])
        sv.to_csv(results_dir / f"selfhost_serving_cost_{selfhost_run}.csv", index=False)
        show(f"GPU time spent serving run {selfhost_run} (sum of measured latencies x hourly rate)", sv)
        made["serving"] = sv
    return made


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", default="full")
    parser.add_argument("--gpu-usd-per-hour", type=float, default=None,
                        help="INPUT: hourly price of the rented pod (give its source and date too)")
    parser.add_argument("--gpu-rate-source", default="", help="where the hourly rate was read")
    parser.add_argument("--gpu-rate-date", default="", help="date the hourly rate was read")
    parser.add_argument("--gpu-bench", type=Path, default=None,
                        help="results/gpu_bench_<date>.csv from scripts/gpu_bench.py")
    parser.add_argument("--selfhost-run", default=None,
                        help="run_id of the self-hosted quality run, for its serving cost")
    parser.add_argument("--session-billed-usd", type=float, default=None,
                        help="total the provider charged for the rental session, as reported")
    args = parser.parse_args(argv)
    if (args.gpu_usd_per_hour is None) != (args.gpu_bench is None):
        parser.error("--gpu-usd-per-hour and --gpu-bench go together")
    if args.gpu_usd_per_hour is not None and not (args.gpu_rate_source and args.gpu_rate_date):
        parser.error("--gpu-rate-source and --gpu-rate-date are required with --gpu-usd-per-hour "
                     "(no invented model IDs, prices or parameters)")
    build(args.run_id, gpu_usd_per_hour=args.gpu_usd_per_hour, gpu_rate_source=args.gpu_rate_source,
          gpu_rate_date=args.gpu_rate_date, gpu_bench=args.gpu_bench, selfhost_run=args.selfhost_run,
          session_billed_usd=args.session_billed_usd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
