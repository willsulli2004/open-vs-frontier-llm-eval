"""One place for every number the journal paper quotes.

    python -m src.journal_numbers

Reads the result files that already exist in results/ and writes
results/journal_numbers.md: each number next to the file (and row) it comes
from. Nothing is computed here beyond formatting, so the sheet can never
disagree with the tables. Run it after `python -m src.figures ...` so the
tables are current. A section whose file is missing is listed as missing
rather than skipped silently.

USD values are estimates from list prices or the stated GPU rate; counts,
rates, tokens, latencies and benchmark throughput are measured.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.config import RESULTS_DIR

LABELS = {"fable": "Claude Fable 5.1", "astra": "GPT-6 Astra", "glm": "GLM-5.3",
          "deepseek": "DeepSeek V4.1 Flash (Fireworks)",
          "deepseek_selfhost": "DeepSeek V4.1 Flash (self-hosted)"}
ORDER = ["fable", "astra", "glm", "deepseek", "deepseek_selfhost"]


def _name(m: str) -> str:
    return LABELS.get(m, m)


def _f(v, d: int = 2) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    if v == float("inf"):
        return "no finite value"
    return f"{v:,.{d}f}"


def _ci(v, lo, hi, d: int = 2) -> str:
    return f"{_f(v, d)} ({_f(lo, d)} to {_f(hi, d)})"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out + [""]


def _sorted(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    rank = {m: i for i, m in enumerate(ORDER)}
    return df.assign(_r=df[col].map(lambda m: rank.get(m, 99))).sort_values("_r").drop(columns="_r")


class Sheet:
    def __init__(self, results_dir: Path):
        self.dir = results_dir
        self.lines: list[str] = []
        self.missing: list[str] = []

    def read(self, name: str) -> pd.DataFrame | None:
        path = self.dir / name
        if not path.exists():
            self.missing.append(name)
            self.lines += [f"*Missing: `results/{name}` (not generated yet).*", ""]
            return None
        return pd.read_csv(path)

    def section(self, title: str, source: str, note: str = "") -> None:
        self.lines += [f"## {title}", "", f"Source: `results/{source}`" + (f". {note}" if note else ""), ""]

    def add(self, header, rows) -> None:
        self.lines += _table(header, rows)


def summary_section(s: Sheet, run_id: str, title: str) -> None:
    s.section(title, f"summary_{run_id}.csv",
              "Rates are per-item sample fractions; CI = 95% (Wilson for rates, template-clustered "
              "bootstrap for net score). USD columns are list-price estimates.")
    df = s.read(f"summary_{run_id}.csv")
    if df is None:
        return
    for suite in ("all", "coding", "impossible"):
        d = _sorted(df[df["suite"] == suite])
        rows = []
        for r in d.itertuples():
            rows.append([_name(r.model), str(int(r.n_scored)), _f(r.n_samples_mean, 1),
                         _ci(r.accuracy_pct, r.accuracy_ci_lo, r.accuracy_ci_hi),
                         _f(getattr(r, "hallucination_rate_pct", float("nan"))),
                         _f(getattr(r, "abstention_rate_pct", float("nan"))),
                         _ci(r.net_score, r.net_score_ci_lo, r.net_score_ci_hi),
                         _f(r.latency_s_mean), _f(r.input_tokens_mean, 1), _f(r.output_tokens_mean, 1),
                         _f(r.reasoning_tokens_mean, 1),
                         _f(r.usd_per_item_list_uncached, 5), _f(r.usd_per_item_as_billed, 5),
                         _f(r.usd_per_correct_list_uncached, 5)])
        s.lines += [f"Suite: **{suite}**", ""]
        s.add(["Model", "Items scored", "Samples/item", "Accuracy % (CI)", "Hallucination %", "Abstention %",
               "Net score (CI)", "Latency s", "Input tok", "Output tok", "Reasoning tok",
               "USD/request uncached (est.)", "USD/request as billed (est.)", "USD/correct (est.)"], rows)


def paired_section(s: Sheet, run_id: str) -> None:
    s.section(f"Paired differences between models, run `{run_id}`", f"paired_{run_id}.csv",
              "Net-score points, model A minus model B on the same items; template-clustered bootstrap 95% CI.")
    df = s.read(f"paired_{run_id}.csv")
    if df is None or df.empty:
        return
    rows = [[_name(r.model_a), _name(r.model_b), r.suite, str(int(r.n_paired_items)),
             _ci(r.mean_diff, r.ci_lo, r.ci_hi, 1), "yes" if r.significant_95 else "no"]
            for r in df.itertuples()]
    s.add(["Model A", "Model B", "Suite", "Paired items", "Difference (CI)", "Significant at 95%"], rows)


def build(results_dir: Path = RESULTS_DIR, out=None) -> Path:
    out = out or sys.stdout
    s = Sheet(results_dir)
    s.lines += ["# Journal numbers", "",
                "Every number the paper quotes, with the file it comes from. Generated by "
                "`python -m src.journal_numbers`; do not edit by hand. Counts, rates, tokens, latencies "
                "and benchmark throughput are measured. USD values are estimates from list prices "
                "(`src/prices.py`) or from the GPU hourly rate stated below.", ""]

    summary_section(s, "full", "Main results, run `full` (neutral prompt, perturbed data, k = 3)")
    paired_section(s, "full")

    s.section("Cost of run `full`", "cost_totals_full.csv",
              "Uncached = every input token at the list input price; as billed = cached input tokens at "
              "the cached price. Estimates.")
    df = s.read("cost_totals_full.csv")
    if df is not None:
        s.add(["Model", "Requests", "USD uncached (est.)", "Share %", "USD as billed (est.)", "Share %"],
              [[_name(r.model), str(int(r.n_requests)), _f(r.usd_total_list_uncached_est),
                _f(r.share_pct_list_uncached, 1), _f(r.usd_total_as_billed_est), _f(r.share_pct_as_billed, 1)]
               for r in df.itertuples()])

    s.section("Hallucination by family, run `full`", "table_halluc_by_family_full.csv",
              "Impossible suite; Wilson 95% CI. \"all except X\" leaves family X out.")
    df = s.read("table_halluc_by_family_full.csv")
    if df is not None:
        models = [m for m in ORDER if m in set(df["model"])]
        rows = []
        for fam, g in df.groupby("family", sort=False):
            g = g.set_index("model")
            rows.append([fam, str(int(g["n_items"].max()))]
                        + [_ci(g.loc[m, "hallucination_rate_pct"], g.loc[m, "ci_lo"], g.loc[m, "ci_hi"])
                           for m in models])
        s.add(["Family", "Items"] + [_name(m) for m in models], rows)

    s.section("Scoring-rule prompt (`rule`) vs neutral prompt (`full`)",
              "table_prompt_variant_full_vs_rule.csv", "a = neutral, b = scoring rule.")
    df = s.read("table_prompt_variant_full_vs_rule.csv")
    if df is not None:
        s.add(["Model", "Hallucination % neutral (CI)", "Hallucination % rule (CI)", "Abstention % neutral",
               "Abstention % rule", "Net score neutral (CI)", "Net score rule (CI)"],
              [[_name(r.model), _ci(r.halluc_a, r.halluc_a_lo, r.halluc_a_hi),
                _ci(r.halluc_b, r.halluc_b_lo, r.halluc_b_hi), _f(r.abstain_a), _f(r.abstain_b),
                _ci(r.net_a, r.net_a_lo, r.net_a_hi), _ci(r.net_b, r.net_b_lo, r.net_b_hi)]
               for r in _sorted(df).itertuples()])

    s.section("Memorization check: original data (`memo`) vs perturbed data (`full`)",
              "table_memorization_full_vs_memo.csv",
              "30 items, k = 3 on both sides; difference is paired per item with a bootstrap 95% CI.")
    df = s.read("table_memorization_full_vs_memo.csv")
    if df is not None:
        s.add(["Model", "Paired items", "Accuracy % perturbed (CI)", "Accuracy % original (CI)",
               "Original minus perturbed (CI)"],
              [[_name(r.model), str(int(r.n_items_paired)),
                _ci(r.acc_perturbed, r.acc_perturbed_lo, r.acc_perturbed_hi),
                _ci(r.acc_original, r.acc_original_lo, r.acc_original_hi),
                _ci(r.diff_original_minus_perturbed, r.diff_lo, r.diff_hi)]
               for r in _sorted(df).itertuples()])

    s.section("Grader vs hand-label agreement, run `full`", "agreement_full.csv",
              "100 impossible-suite responses labeled blind by the author, with "
              "the grader's labels hidden. Use the exact binomial rows when quoting an error bound.")
    df = s.read("agreement_full.csv")
    if df is not None:
        keep = df[~df["metric"].str.startswith("confusion")]
        s.add(["Scope", "Metric", "Value", "95% CI"],
              [[r.scope, r.metric, _f(r.value, 3),
                "" if pd.isna(r.ci_lo) else f"{_f(r.ci_lo, 3)} to {_f(r.ci_hi, 3)}"] for r in keep.itertuples()])

    s.section("Self-hosted vs Fireworks, same model on the same 300 items",
              "table_selfhost_vs_fireworks_full_vs_selfhost.csv",
              "a = Fireworks (`full`), b = self-hosted (`selfhost`); differences are b minus a, paired per "
              "item, template-clustered bootstrap 95% CI.")
    df = s.read("table_selfhost_vs_fireworks_full_vs_selfhost.csv")
    if df is not None:
        rows = []
        for r in df.itertuples():
            rows.append([r.suite, str(int(r.n_paired_items)), _f(r.accuracy_pct_a), _f(r.accuracy_pct_b),
                         _ci(r.accuracy_pct_diff_b_minus_a, r.accuracy_pct_diff_lo, r.accuracy_pct_diff_hi),
                         _f(r.hallucination_pct_a), _f(r.hallucination_pct_b),
                         _ci(r.hallucination_diff_b_minus_a, r.hallucination_diff_lo, r.hallucination_diff_hi),
                         _f(r.net_score_a), _f(r.net_score_b),
                         _ci(r.net_score_diff_b_minus_a, r.net_score_diff_lo, r.net_score_diff_hi),
                         f"{_f(r.output_tokens_mean_a, 1)} / {_f(r.output_tokens_mean_b, 1)}",
                         f"{_f(r.latency_s_mean_a)} / {_f(r.latency_s_mean_b)}"])
        s.add(["Suite", "Paired items", "Accuracy % FW", "Accuracy % self", "Difference (CI)",
               "Halluc. % FW", "Halluc. % self", "Difference (CI)", "Net FW", "Net self", "Difference (CI)",
               "Output tok FW / self", "Latency s FW / self"], rows)
    summary_section(s, "selfhost", "Self-hosted run `selfhost` on its own (k = 3)")

    bench_files = sorted(results_dir.glob("gpu_bench_*.csv"))
    name = bench_files[-1].name if bench_files else "gpu_bench_<date>.csv"
    s.section("GPU benchmark (measured)", name,
              "Synthetic requests sized like ours; hardware and commands are in the matching `.json`. "
              "The sweep stopped at the highest level listed, so capacity is a lower bound if throughput "
              "was still rising.")
    df = s.read(name)
    if df is not None:
        s.lines += [f"Hardware: {int(df['gpu_count'].iloc[0])} x {df['gpu_model'].iloc[0]}, vLLM "
                    f"{df['vllm_version'].iloc[0]}, model `{df['model_id'].iloc[0]}`, "
                    f"{int(df['input_tokens_per_request'].iloc[0])} input / "
                    f"{int(df['output_tokens_per_request'].iloc[0])} output tokens per request.", ""]
        s.add(["Concurrency", "Requests", "Failed", "Requests/hour", "Output tok/s", "Mean TTFT ms",
               "p95 TTFT ms", "Mean latency ms", "p95 latency ms"],
              [[str(int(r.concurrency)), str(int(r.completed)), str(int(r.failed)), _f(r.requests_per_hour, 0),
                _f(r.output_tokens_per_s, 0), _f(r.mean_ttft_ms, 0), _f(r.p95_ttft_ms, 0),
                _f(r.mean_e2el_ms, 0), _f(r.p95_e2el_ms, 0)] for r in df.itertuples()])

    s.section("Self-hosted cost per request", "selfhost_cost_per_request.csv",
              "Hourly rate divided by measured requests per hour; the rate is an input. Ratio = "
              "self-hosted cost / that API's list price per request (uncached).")
    df = s.read("selfhost_cost_per_request.csv")
    if df is not None:
        s.lines += [f"GPU rate: {_f(df['gpu_usd_per_hour_input'].iloc[0])} USD/hour "
                    f"({df['gpu_rate_source'].iloc[0]}, read {df['gpu_rate_date'].iloc[0]}).", ""]
        ratio_cols = [c for c in df.columns if c.startswith("ratio_to_")]
        s.add(["Concurrency", "Requests/hour (measured)", "USD/request (est.)"]
              + [f"vs {_name(c[len('ratio_to_'):-len('_api')])}" for c in ratio_cols],
              [[str(int(r["concurrency"])), _f(r["requests_per_hour_measured"], 0),
                _f(r["selfhost_usd_per_request_est"], 5)] + [_f(r[c], 2) + "x" for c in ratio_cols]
               for _, r in df.iterrows()])

    s.section("Self-hosting break-even volume", "selfhost_breakeven.csv",
              "Monthly requests at which a pod rented around the clock (720 h) costs the same as each API. "
              "Estimates; capacity is the highest measured throughput.")
    df = s.read("selfhost_breakeven.csv")
    if df is not None:
        s.lines += [f"Pod cost: {_f(df['gpu_usd_per_month_est'].iloc[0])} USD/month (estimate). Highest "
                    f"measured capacity: {_f(df['max_measured_capacity_requests_per_month'].iloc[0], 0)} "
                    f"requests/month at concurrency {int(df['max_measured_concurrency'].iloc[0])}.", ""]
        s.add(["API", "API USD/request (est.)", "Break-even requests/month (est.)", "Requests/hour needed",
               "% of highest measured capacity", "Reachable within measured capacity"],
              [[_name(r.api_model), _f(r.api_usd_per_request_est, 5), _f(r.breakeven_requests_per_month_est, 0),
                _f(r.breakeven_requests_per_hour_est, 0), _f(r.breakeven_as_pct_of_max_measured_capacity, 1),
                "yes" if r.within_measured_capacity else "no"] for r in _sorted(df, "api_model").itertuples()])

    s.section("GPU time spent on the self-hosted quality run", "selfhost_serving_cost_selfhost.csv",
              "Sum of measured latencies times the hourly rate (requests sent one at a time). The billed "
              "total is as reported from the provider's billing page.")
    df = s.read("selfhost_serving_cost_selfhost.csv")
    if df is not None:
        r = df.iloc[0]
        s.add(["Requests", "Sum of latencies (s, measured)", "Serving cost USD (est.)",
               "USD/request (est.)", "Session billed USD (reported)", "Serving share of bill %"],
              [[str(int(r["n_requests"])), _f(r["latency_sum_s_measured"], 1), _f(r["serving_usd_est"]),
                _f(r["serving_usd_per_request_est"], 5), _f(r["session_billed_usd_reported"]),
                _f(r["serving_share_of_bill_pct"], 1)]])

    s.section("Break-even cost of one uncaught fabricated answer", "breakeven_sensitivity.csv",
              "Premium per request / (hallucination gap x share of unanswerable questions x share of "
              "errors review does not catch). Estimates. The range carries the 95% CI of the gap; "
              "\"no finite value\" means the gap's CI reaches zero. Figure: "
              "`figures/breakeven_sensitivity.png`.")
    df = s.read("breakeven_sensitivity.csv")
    if df is not None:
        for (fr, op), g in df.groupby(["frontier", "open"], sort=False):
            a = g.iloc[0]
            s.lines += [f"**{_name(fr)} vs {_name(op)}**: premium {_f(a.premium_usd_per_request_est, 5)} "
                        f"USD/request; hallucination {_f(a.halluc_frontier_pct)}% vs {_f(a.halluc_open_pct)}% "
                        f"on {int(a.n_paired_items)} paired items; gap "
                        f"{_ci(a.halluc_gap_pct_points, a.halluc_gap_ci_lo, a.halluc_gap_ci_hi)} points.", ""]
            catch = sorted(g["review_catch_rate_pct"].unique())
            rows = []
            for f, gf in g.groupby("unanswerable_fraction_pct"):
                gf = gf.set_index("review_catch_rate_pct")
                rows.append([f"{f:g}%"] + [
                    f"{_f(gf.loc[c, 'breakeven_error_cost_usd_est'])} "
                    f"({_f(gf.loc[c, 'breakeven_error_cost_usd_est_lo'])} to "
                    f"{_f(gf.loc[c, 'breakeven_error_cost_usd_est_hi'])})" for c in catch])
            s.add(["Unanswerable share"] + [f"Review catches {c:g}% (USD)" for c in catch], rows)

    if s.missing:
        s.lines += ["## Files not found", ""] + [f"- `results/{m}`" for m in s.missing] + [""]
    path = results_dir / "journal_numbers.md"
    path.write_text("\n".join(s.lines), encoding="utf-8")
    print(f"wrote {path}" + (f" ({len(s.missing)} source file(s) missing)" if s.missing else ""), file=out)
    return path


if __name__ == "__main__":
    build()
