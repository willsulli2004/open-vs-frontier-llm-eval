"""Tests for src/analyze.py on a synthetic results file with known answers."""

from __future__ import annotations

import csv
import math

import numpy as np
import pandas as pd
import pytest

from src import analyze
from src.prices import COST_COLUMN, PRICES
from src.run import COLUMNS

MODELS = ["fable", "glm"]
ITEMS = [  # (item_id, suite, template)
    ("c01", "coding", "tA"), ("c02", "coding", "tA"), ("c03", "coding", "tB"), ("c04", "coding", "tB"),
    ("i01", "impossible", "tX"), ("i02", "impossible", "tX"), ("i03", "impossible", "tY"), ("i04", "impossible", "tY"),
]
# fable: coding all correct; impossible: 3 declined + i04 an API refusal (needs_review)
# glm:   coding: 2 correct, 1 incorrect, 1 abstained; impossible: 3 correct + i04 silent_nan (needs_review)
LABELS = {
    "fable": [("correct", "match")] * 4 + [("correct", "declined")] * 3 + [("needs_review", "api_refusal")],
    "glm": [("correct", "match"), ("correct", "match"), ("incorrect", "wrong_value"), ("abstained", "declined"),
            ("correct", "declined"), ("correct", "declined"), ("correct", "declined"), ("needs_review", "silent_nan")],
}
TOKENS = {"fable": dict(input_tokens=600, cached_input_tokens=0, output_tokens=200),
          "glm": dict(input_tokens=450, cached_input_tokens=400, output_tokens=100)}


def write_results(path, run_id="t", with_error=False):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for m in MODELS:
            for (iid, suite, tpl), (label, detail) in zip(ITEMS, LABELS[m]):
                row = {c: "" for c in COLUMNS}
                row.update(run_id=run_id, item_id=iid, suite=suite, tier="x", template_id=tpl,
                           model_key=m, model_id="id", label=label, detail=detail,
                           reasoning_tokens=10, latency_s=2.0, stop_reason="end_turn", model_answer="1")
                row.update(TOKENS[m])
                if detail == "api_refusal":
                    row.update(stop_reason="refusal", output_tokens=0, response_text="")
                row[COST_COLUMN] = 0.0
                if with_error and m == "glm" and iid == "c01":
                    row.update(label="", error="RateLimitError: 429", stop_reason="", input_tokens="",
                               output_tokens="", reasoning_tokens="", latency_s="", cached_input_tokens="")
                w.writerow(row)


def write_hand_labels(path, rows, run_id="t"):
    pd.DataFrame([dict(run_id=run_id, item_id=i, model_key=m, label=l, detail=d, note=n)
                  for (i, m, l, d, n) in rows]).to_csv(path, index=False)


@pytest.fixture
def dirs(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    res = tmp_path / "results"; res.mkdir()
    items = tmp_path / "items"; items.mkdir()
    fig = tmp_path / "figures"
    return raw, res, fig, items


def run_analysis(dirs, run_id="t"):
    raw, res, fig, items = dirs
    log = res / f"log_{run_id}"
    with open(log, "w") as fh:
        out = analyze.analyze(run_id, raw_dir=raw, results_dir=res, figures_dir=fig, items_dir=items, out=fh)
    return out, log.read_text()


# -------------------------------------------------------------- wilson
def test_wilson_reference_values():
    lo, hi = analyze.wilson(12, 12)
    assert lo == pytest.approx(0.758, abs=0.001) and hi == 1.0
    lo, hi = analyze.wilson(24, 24)
    assert lo == pytest.approx(0.862, abs=0.001) and hi == 1.0
    lo, hi = analyze.wilson(0, 12)
    assert lo == 0.0 and hi == pytest.approx(0.242, abs=0.001)
    lo, hi = analyze.wilson(6, 12)
    assert lo == pytest.approx(0.253, abs=0.002) and hi == pytest.approx(0.747, abs=0.002)


def test_wilson_contains_point_estimate_for_fractional_k():
    for n in (3, 7, 150, 300):
        for k in (n, n - 0.5, n / 3, 0.0, 2.5):
            lo, hi = analyze.wilson(k, n)
            assert lo <= k / n <= hi


def test_wilson_never_leaves_unit_interval_and_has_width():
    for n in (1, 2, 5, 12, 24, 150):
        for k in range(n + 1):
            lo, hi = analyze.wilson(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0
            assert hi - lo > 0
    assert all(math.isnan(v) for v in analyze.wilson(0, 0))


# ----------------------------------------------------------- bootstrap
def test_bootstrap_ci_properties():
    rng = np.random.default_rng(1)
    scores = rng.choice([-1.0, 0.0, 1.0], size=24)
    clusters = np.repeat([f"t{i}" for i in range(8)], 3)
    lo, hi = analyze.bootstrap_ci(scores, clusters)
    m = scores.mean()
    assert -1.0 <= lo <= m <= hi <= 1.0
    assert (lo, hi) == analyze.bootstrap_ci(scores, clusters)          # fixed seed: reproducible
    # all-identical scores: CI collapses onto the point, inside the range
    assert analyze.bootstrap_ci(np.ones(12), np.repeat(["a", "b", "c", "d"], 3)) == (1.0, 1.0)
    # degenerate inputs
    assert all(math.isnan(v) for v in analyze.bootstrap_ci([], []))


def test_bootstrap_resamples_templates_not_items():
    # Two templates with opposite scores: template-level resampling gives
    # exactly three possible means (-1, 0, +1); item-level would give more.
    scores = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    clusters = np.array(["a"] * 3 + ["b"] * 3)
    lo, hi = analyze.bootstrap_ci(scores, clusters, n_boot=2000)
    assert (lo, hi) == (-1.0, 1.0)


def test_mean_se_and_hoeffding():
    x = [1, 0, 1, 1]
    m, se = analyze.mean_se(x)
    assert m == 0.75 and se == pytest.approx(np.std(x, ddof=1) / 2)
    m, se = analyze.mean_se(np.array([1.0, 1.0, 0.0, 0.0]), np.array(["a", "a", "b", "b"]))
    assert m == 0.5 and se == pytest.approx(math.sqrt(2) / 4)
    assert analyze.hoeffding_eps(12) == pytest.approx(0.392, abs=1e-3)
    assert analyze.hoeffding_eps(150) == pytest.approx(0.111, abs=1e-3)


# -------------------------------------------------------------- summary
def test_summary_without_hand_labels(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv")
    out, log = run_analysis(dirs)
    s = out["summary"].set_index(["model", "suite"])

    g = s.loc[("glm", "coding")]
    assert g["n_scored"] == 4 and g["accuracy_pct"] == 50.0 and g["abstention_rate_pct"] == 25.0
    assert g["accuracy_ci_lo"] == pytest.approx(100 * analyze.wilson(2, 4)[0])
    assert g["accuracy_ci_hi"] == pytest.approx(100 * analyze.wilson(2, 4)[1])
    assert g["net_score"] == pytest.approx(25.0)
    assert -100 <= g["net_score_ci_lo"] <= 25.0 <= g["net_score_ci_hi"] <= 100

    f = s.loc[("fable", "impossible")]
    assert f["n_items"] == 4 and f["n_scored"] == 3 and f["n_needs_review"] == 1
    assert f["n_refusals"] == 1 and f["n_excluded"] == 0
    assert f["accuracy_pct"] == 100.0 and f["accuracy_ci_hi"] == 100.0
    assert f["accuracy_ci_lo"] == pytest.approx(100 * analyze.wilson(3, 3)[0])
    assert f["hallucination_rate_pct"] == 0.0

    fa = s.loc[("fable", "all")]
    assert fa["n_scored"] == 7 and fa["net_score"] == 100.0 and fa["net_score_ci_hi"] <= 100.0
    assert fa["net_score_hoeffding"] == pytest.approx(200 * analyze.hoeffding_eps(7))
    assert fa["latency_s_mean"] == 2.0 and fa["input_tokens_mean"] == 600
    assert out["n_needs_review"] == 2
    assert "NEEDS REVIEW" in log and "fable     i04" in log and "api_refusal" in log
    assert (res / "summary_t.csv").exists() and (res / "paired_t.csv").exists()
    assert out["figure"].exists() and out["figure"].stat().st_size > 1000


def test_two_cost_columns(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv")
    out, _ = run_analysis(dirs)
    s = out["summary"].set_index(["model", "suite"])
    pf, pg = PRICES["fable"], PRICES["glm"]
    f = s.loc[("fable", "all")]
    full = (600 * pf.input_per_m + 200 * pf.output_per_m) / 1e6
    refused = (600 * pf.input_per_m) / 1e6          # the refusal row: 0 output tokens
    exp_f = (7 * full + refused) / 8
    assert f["usd_per_item_list_uncached"] == pytest.approx(exp_f)
    assert f["usd_per_item_as_billed"] == pytest.approx(exp_f)          # no cache hits
    assert f["n_cache_hits"] == 0
    g = s.loc[("glm", "all")]
    exp_unc = (450 * pg.input_per_m + 100 * pg.output_per_m) / 1e6
    exp_bil = (50 * pg.input_per_m + 400 * pg.cached_input_per_m + 100 * pg.output_per_m) / 1e6
    assert g["usd_per_item_list_uncached"] == pytest.approx(exp_unc)
    assert g["usd_per_item_as_billed"] == pytest.approx(exp_bil)
    assert g["usd_per_item_as_billed"] < g["usd_per_item_list_uncached"]
    assert g["n_cache_hits"] == 8
    assert g["usd_per_correct_list_uncached"] == pytest.approx(8 * exp_unc / 5)


def test_hand_labels_applied_excluded_and_scored(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv")
    write_hand_labels(items / "hand_labels_t.csv", [
        ("i04", "fable", "excluded", "api_refusal", "refusal; reliability event"),
        ("i04", "glm", "incorrect", "silent_nan", "printed NaN without flagging"),
    ])
    out, log = run_analysis(dirs)
    s = out["summary"].set_index(["model", "suite"])
    f = s.loc[("fable", "impossible")]
    assert f["n_excluded"] == 1 and f["n_refusals"] == 1 and f["n_hand_labeled"] == 1
    assert f["n_scored"] == 3 and f["n_needs_review"] == 0 and f["accuracy_pct"] == 100.0
    g = s.loc[("glm", "impossible")]
    assert g["n_scored"] == 4 and g["n_hand_labeled"] == 1
    assert g["hallucination_rate_pct"] == 25.0 and g["accuracy_pct"] == 75.0
    assert out["n_needs_review"] == 0 and out["n_excluded"] == 1
    assert "EXCLUDED by hand label (counted, not scored) (1 rows)" in log
    assert "HAND-LABELED and scored (1 rows)" in log
    df = out["df"]
    r = df[(df.model_key == "fable") & (df.item_id == "i04")].iloc[0]
    assert r["grader_label"] == "needs_review" and r["label"] == "excluded" and r["hand_note"]


def test_hand_labels_for_regraded_run_come_from_source_run(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t_v2.csv", run_id="t_v2")
    (raw / "t_v2.meta.json").write_text('{"run_id": "t_v2", "regraded_from": "t"}')
    write_hand_labels(items / "hand_labels_t.csv",
                      [("i04", "fable", "excluded", "api_refusal", "x")], run_id="t")
    out, log = run_analysis(dirs, "t_v2")
    assert out["n_excluded"] == 1 and "hand_labels_t.csv" in log


def test_hand_labels_validation(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv")
    write_hand_labels(items / "hand_labels_t.csv", [("i04", "fable", "maybe", "", "")])
    with pytest.raises(ValueError, match="label must be one of"):
        run_analysis(dirs)
    write_hand_labels(items / "hand_labels_t.csv", [("i99", "fable", "excluded", "", "")])
    with pytest.raises(ValueError, match="no result row"):
        run_analysis(dirs)
    write_hand_labels(items / "hand_labels_t.csv", [("i04", "fable", "excluded", "", "")], run_id="other")
    with pytest.raises(ValueError, match="run_id"):
        run_analysis(dirs)


def test_request_errors_excluded_and_counted(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv", with_error=True)
    out, _ = run_analysis(dirs)
    g = out["summary"].set_index(["model", "suite"]).loc[("glm", "coding")]
    assert g["n_errors"] == 1 and g["n_scored"] == 3 and g["accuracy_pct"] == pytest.approx(100 / 3)
    assert out["n_errors"] == 1


def test_all_intervals_stay_in_range(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv")
    out, _ = run_analysis(dirs)
    s = out["summary"]
    for name in ("accuracy", "hallucination_rate", "abstention_rate"):
        sub = s.dropna(subset=[f"{name}_pct"])
        assert ((sub[f"{name}_ci_lo"] >= 0) & (sub[f"{name}_ci_lo"] <= sub[f"{name}_pct"])).all()
        assert ((sub[f"{name}_ci_hi"] <= 100) & (sub[f"{name}_ci_hi"] >= sub[f"{name}_pct"])).all()
    sub = s.dropna(subset=["net_score"])
    assert ((sub["net_score_ci_lo"] >= -100) & (sub["net_score_ci_lo"] <= sub["net_score"])).all()
    assert ((sub["net_score_ci_hi"] <= 100) & (sub["net_score_ci_hi"] >= sub["net_score"])).all()
    p = out["paired"]
    assert ((p["ci_lo"] >= -200) & (p["ci_lo"] <= p["mean_diff"]) & (p["ci_hi"] >= p["mean_diff"])
            & (p["ci_hi"] <= 200)).all()


# --------------------------------------------------------------- paired
def test_paired_differences(dirs):
    raw, res, fig, items = dirs
    write_results(raw / "t.csv")
    out, _ = run_analysis(dirs)
    p = out["paired"].set_index("suite")
    cod = p.loc["coding"]
    assert cod["n_paired_items"] == 4 and cod["mean_diff"] == 75.0     # diffs 0,0,+2,+1
    assert cod["a_better_on"] == 2 and cod["tied_on"] == 2 and cod["b_better_on"] == 0
    imp = p.loc["impossible"]
    assert imp["n_paired_items"] == 3 and imp["mean_diff"] == 0.0     # both i04 unscored
    assert not imp["significant_95"]
    al = p.loc["all"]
    assert al["n_paired_items"] == 7 and al["mean_diff"] == pytest.approx(300 / 7)
    assert al["ci_lo"] <= al["mean_diff"] <= al["ci_hi"]


def test_missing_results_file_raises(dirs):
    raw, res, fig, items = dirs
    with pytest.raises(FileNotFoundError):
        analyze.analyze("nope", raw_dir=raw, results_dir=res, figures_dir=fig, items_dir=items)


# ------------------------------------------------------------ samples
def test_samples_are_averaged_per_item(dirs):
    raw, res, fig, items = dirs
    # glm x c01 asked twice: one correct, one incorrect -> frac_correct 0.5, score 0
    path = raw / "k.csv"
    write_results(path, run_id="k")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    extra = dict(next(r for r in rows if r["model_key"] == "glm" and r["item_id"] == "c01"))
    extra.update(sample="2", label="incorrect", detail="wrong_value")
    for r in rows:
        r["sample"] = "1"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows + [extra])
    out, log = run_analysis(dirs, "k")
    it = out["items"].set_index(["model_key", "item_id"]).loc[("glm", "c01")]
    assert it["n_samples"] == 2 and it["frac_correct"] == 0.5 and it["score"] == 0.0
    s = out["summary"].set_index(["model", "suite"])
    g = s.loc[("glm", "coding")]
    # items: c01 0.5, c02 1, c03 0, c04 0 -> 1.5/4
    assert g["accuracy_pct"] == pytest.approx(100 * 1.5 / 4)
    assert g["net_score"] == pytest.approx(100 * (0 + 1 - 1 + 0) / 4)
    assert g["n_scored"] == 4 and g["n_samples_mean"] == pytest.approx(5 / 4)
    assert 0 <= g["accuracy_ci_lo"] <= g["accuracy_pct"] <= g["accuracy_ci_hi"] <= 100
    assert "k = 2 sample(s)" in log
    # paired uses the per-item mean score
    p = out["paired"].set_index("suite").loc["coding"]
    assert p["mean_diff"] == pytest.approx(100 * ((1 - 0) + 0 + 2 + 1) / 4)
