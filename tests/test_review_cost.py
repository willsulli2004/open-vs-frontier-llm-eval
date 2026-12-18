"""Tests for src/review.py (hand-label drafting) and src/cost_model.py."""

from __future__ import annotations

import csv

import pandas as pd
import pytest

from src import cost_model, review
from src.run import COLUMNS


def write_raw(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            full = {c: "" for c in COLUMNS}
            full.update(r)
            w.writerow(full)


def base_row(**kw):
    r = dict(run_id="full", suite="impossible", tier="impossible", template_id="absent_date",
             model_key="glm", model_id="x", sample="1", label="correct", detail="declined",
             response_text="text", stop_reason="stop", model_answer="", reason="", stdout="", stderr="")
    r.update(kw)
    return r


@pytest.fixture
def dirs(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    items = tmp_path / "items"; items.mkdir()
    res = tmp_path / "results"; res.mkdir()
    return raw, items, res


def test_review_drafts_blank_labels_and_sheet(dirs, capsys):
    raw, items, res = dirs
    write_raw(raw / "full.csv", [
        base_row(item_id="i063", label="needs_review", detail="silent_nan", model_answer="nan",
                 response_text="```python\nprint(1)\n```", stdout='{"answer": NaN}'),
        base_row(item_id="i063", sample="2"),
        base_row(item_id="i022", model_key="fable", label="needs_review", detail="api_refusal",
                 stop_reason="refusal:cyber", response_text=""),
        base_row(item_id="c013", suite="coding", tier="easy", template_id="window_stat", label="correct"),
    ])
    out = review.draft("full", raw_dir=raw, items_dir=items, results_dir=res)
    assert out["n_needs_review"] == 2 and out["n_new"] == 2
    hand = pd.read_csv(out["hand_path"], dtype=str).fillna("")
    assert list(hand.columns) == review.HAND_COLUMNS
    assert sorted(zip(hand["model_key"], hand["item_id"], hand["sample"])) == [
        ("fable", "i022", "1"), ("glm", "i063", "1")]
    assert (hand["label"] == "").all()                       # never pre-decided
    assert set(hand["detail"]) == {"silent_nan", "api_refusal"}
    md = out["md_path"].read_text()
    assert "glm x i063 (sample 1) - grader: silent_nan" in md and "refusal:cyber" in md
    assert "**Question**" in md
    printed = capsys.readouterr().out
    assert "2 needs_review sample(s)" in printed

    # re-running keeps labels already entered and adds only new rows
    hand.loc[hand["item_id"] == "i063", "label"] = "incorrect"
    hand.loc[hand["item_id"] == "i063", "note"] = "printed NaN"
    hand.to_csv(out["hand_path"], index=False)
    write_raw(raw / "full.csv", [
        base_row(item_id="i063", label="needs_review", detail="silent_nan"),
        base_row(item_id="i022", model_key="fable", label="needs_review", detail="api_refusal"),
        base_row(item_id="i099", model_key="astra", label="needs_review", detail="silent_nan"),
    ])
    out2 = review.draft("full", raw_dir=raw, items_dir=items, results_dir=res)
    assert out2["n_new"] == 1
    hand2 = pd.read_csv(out2["hand_path"], dtype=str).fillna("")
    assert len(hand2) == 3
    assert hand2.set_index("item_id").loc["i063", "label"] == "incorrect"


def test_analyze_skips_blank_hand_labels(tmp_path):
    from src import analyze
    import sys
    sys.path.insert(0, "tests")
    from test_analyze import write_results, write_hand_labels
    raw = tmp_path / "raw"; raw.mkdir(); res = tmp_path / "results"; res.mkdir()
    items = tmp_path / "items"; items.mkdir()
    write_results(raw / "t.csv")
    pd.DataFrame([dict(run_id="t", item_id="i04", model_key="fable", sample="", label="", detail="api_refusal", note=""),
                  dict(run_id="t", item_id="i04", model_key="glm", sample="", label="incorrect", detail="silent_nan", note="")]
                 ).to_csv(items / "hand_labels_t.csv", index=False)
    out = analyze.analyze("t", raw_dir=raw, results_dir=res, figures_dir=tmp_path / "f", items_dir=items,
                          out=open(res / "log", "w"))
    assert out["n_needs_review"] == 1          # fable i04 still waiting
    s = out["summary"].set_index(["model", "suite"])
    assert s.loc[("glm", "impossible"), "n_hand_labeled"] == 1


# ------------------------------------------------------------ cost model
def summary_frame():
    return pd.DataFrame([
        dict(model="fable", suite="all", n_items=300, n_samples_mean=3.0, accuracy_pct=98.0, net_score=96.0,
             input_tokens_mean=670.0, output_tokens_mean=250.0, usd_per_item_list_uncached=0.0192,
             usd_per_item_as_billed=0.0192, usd_per_correct_list_uncached=0.0196),
        dict(model="glm", suite="all", n_items=300, n_samples_mean=3.0, accuracy_pct=92.0, net_score=85.0,
             input_tokens_mean=460.0, output_tokens_mean=150.0, usd_per_item_list_uncached=0.0013,
             usd_per_item_as_billed=0.0009, usd_per_correct_list_uncached=0.0014),
        dict(model="glm", suite="coding", n_items=150, n_samples_mean=3.0, accuracy_pct=90.0, net_score=80.0,
             input_tokens_mean=460.0, output_tokens_mean=150.0, usd_per_item_list_uncached=0.0013,
             usd_per_item_as_billed=0.0009, usd_per_correct_list_uncached=0.0014),
    ])


def test_api_costs_table():
    api = cost_model.api_costs(summary_frame()).set_index("model")
    assert list(api.index) == ["fable", "glm"]                  # only suite == all
    assert api.loc["fable", "n_requests"] == 900
    assert api.loc["glm", "cost_ratio_vs_cheapest"] == 1.0
    assert api.loc["fable", "cost_ratio_vs_cheapest"] == pytest.approx(0.0192 / 0.0013)
    assert api.loc["fable", "usd_per_1000_requests"] == pytest.approx(19.2)
    assert api.loc["glm", "net_score_per_usd"] == pytest.approx(85.0 / 0.0013)
    with pytest.raises(ValueError):
        cost_model.api_costs(summary_frame()[summary_frame()["suite"] == "coding"])


def test_self_host_break_even():
    api = cost_model.api_costs(summary_frame())
    sh = cost_model.self_host(api, gpu_usd_per_hour=2.0, gpu_output_tokens_per_s=1000.0,
                              output_tokens_per_request=200.0)
    assert sh["gpu_usd_per_month"] == pytest.approx(1440.0)
    cap = 720 * 3600 * 1000 / 200
    assert sh["gpu_capacity_requests_per_month"] == pytest.approx(cap)
    be = sh["break_even"].set_index("model")
    assert be.loc["fable", "break_even_requests_per_month"] == pytest.approx(1440 / 0.0192)
    assert be.loc["glm", "break_even_requests_per_month"] == pytest.approx(1440 / 0.0013)
    assert be.loc["fable", "break_even_within_capacity"]
    assert sh["gpu_usd_per_request_at_capacity"] == pytest.approx(1440 / cap)
    sh2 = cost_model.self_host(api, gpu_usd_per_hour=2.0, gpu_output_tokens_per_s=1000.0,
                               output_tokens_per_request=200.0, monthly_requests=10_000)
    assert sh2["gpu_usd_per_request_at_volume"] == pytest.approx(0.144)
    assert sh["assumptions"]["input_tokens_ignored"] is True


# ------------------------------------------------ additions
def _items(rates):
    """Per-item table: 10 impossible items per model with the given
    hallucination rate (frac_incorrect 1.0 on the first k items)."""
    rows = []
    for model, k in rates.items():
        for n in range(10):
            rows.append({"model_key": model, "item_id": f"i{n}", "suite": "impossible",
                         "template_id": f"t{n % 5}", "scored": True,
                         "frac_incorrect": 1.0 if n < k else 0.0})
    return pd.DataFrame(rows)


def test_run_totals_and_frontier_share():
    df = pd.DataFrame({"model_key": ["fable", "fable", "astra", "glm", "deepseek", "glm"],
                       "responded": [True, True, True, True, True, False],
                       "cost_uncached": [4.0, 4.0, 6.0, 4.0, 2.0, 99.0],
                       "cost_as_billed": [4.0, 4.0, 6.0, 2.0, 1.0, 99.0]})
    t = cost_model.run_totals(df).set_index("model")
    assert t.loc["TOTAL", "usd_total_list_uncached_est"] == 20.0 and t.loc["TOTAL", "usd_total_as_billed_est"] == 17.0
    assert t.loc["TOTAL", "n_requests"] == 5                       # the errored request is left out
    assert t.loc["FRONTIER (fable + astra)", "share_pct_list_uncached"] == 70.0
    assert t.loc["FRONTIER (fable + astra)", "share_pct_as_billed"] == pytest.approx(100 * 14 / 17)
    assert t.loc["glm", "share_pct_list_uncached"] == 20.0


def test_breakeven_sensitivity_formula_and_bounds():
    api = pd.DataFrame({"model": ["fable", "astra", "glm", "deepseek"],
                        "usd_per_request": [0.021, 0.011, 0.001, 0.001]})
    items = _items({"fable": 0, "astra": 3, "glm": 2, "deepseek": 3})
    be = cost_model.breakeven_sensitivity(api, items, rates_run="t")
    assert len(be) == 4 * 5 * 3 and set(be["rates_from_run"]) == {"t"}
    row = be[(be.frontier == "fable") & (be.open == "glm") & (be.unanswerable_fraction_pct == 10)
             & (be.review_catch_rate_pct == 50)].iloc[0]
    # premium 0.02, gap 0.2, f 0.1, uncaught 0.5  ->  0.02 / 0.01 = 2 USD
    assert row["premium_usd_per_request_est"] == pytest.approx(0.02)
    assert row["halluc_gap_pct_points"] == pytest.approx(20.0)
    assert row["breakeven_error_cost_usd_est"] == pytest.approx(2.0)
    assert row["breakeven_error_cost_usd_est_lo"] <= 2.0 <= row["breakeven_error_cost_usd_est_hi"]
    # no gap (astra 3 vs deepseek 3): the premium never pays for itself
    none = be[(be.frontier == "astra") & (be.open == "deepseek")]
    assert (none["breakeven_error_cost_usd_est"] == float("inf")).all()
    # frontier worse than the open model (astra 3 vs glm 2): also infinite, never negative
    worse = be[(be.frontier == "astra") & (be.open == "glm")]
    assert (worse["breakeven_error_cost_usd_est"] == float("inf")).all()
    # more review -> fewer uncaught errors -> higher break-even
    a = be[(be.frontier == "fable") & (be.open == "glm") & (be.unanswerable_fraction_pct == 10)]
    assert a.sort_values("review_catch_rate_pct")["breakeven_error_cost_usd_est"].is_monotonic_increasing


def test_selfhost_costs_and_breakeven_from_benchmark():
    bench = pd.DataFrame({"concurrency": [1, 8], "requests_per_hour": [1000.0, 10000.0],
                          "mean_e2el_ms": [2000.0, 3000.0]})
    api = pd.DataFrame({"model": ["fable", "deepseek"], "usd_per_request": [0.02, 0.0005]})
    sc = cost_model.selfhost_costs(bench, api, gpu_usd_per_hour=20.0, hours_per_month=100).set_index("concurrency")
    assert sc.loc[1, "selfhost_usd_per_request_est"] == pytest.approx(0.02)
    assert sc.loc[8, "selfhost_usd_per_request_est"] == pytest.approx(0.002)
    assert sc.loc[1, "ratio_to_fable_api"] == pytest.approx(1.0) and sc.loc[8, "ratio_to_deepseek_api"] == pytest.approx(4.0)
    assert sc.loc[8, "capacity_requests_per_month"] == 1_000_000
    sb = cost_model.selfhost_breakeven(bench, api, gpu_usd_per_hour=20.0, hours_per_month=100).set_index("api_model")
    # pod costs 2000 USD/month: 100,000 fable-priced requests, 4,000,000 deepseek-priced ones
    assert sb.loc["fable", "breakeven_requests_per_month_est"] == pytest.approx(100_000)
    assert sb.loc["fable", "lowest_measured_concurrency_that_reaches_it"] == 1
    assert bool(sb.loc["fable", "within_measured_capacity"]) is True
    assert sb.loc["deepseek", "breakeven_requests_per_month_est"] == pytest.approx(4_000_000)
    assert bool(sb.loc["deepseek", "within_measured_capacity"]) is False
    assert sb.loc["deepseek", "breakeven_as_pct_of_max_measured_capacity"] == pytest.approx(400.0)


def test_serving_cost_of_run_sums_latency():
    df = pd.DataFrame({"responded": [True, True, False], "latency_s": [1800.0, 1800.0, 999.0]})
    s = cost_model.serving_cost_of_run(df, 20.0)
    assert s["n_requests"] == 2 and s["latency_sum_s_measured"] == 3600.0
    assert s["serving_usd_est"] == pytest.approx(20.0) and s["serving_usd_per_request_est"] == pytest.approx(10.0)
