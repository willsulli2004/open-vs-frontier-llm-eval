"""Tests for src/figures.py on synthetic runs (neutral, scoring-rule, memorization)."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pytest

from src import figures
from src.prices import COST_COLUMN
from src.run import COLUMNS

MODELS = ["fable", "glm"]
# (item_id, suite, tier, template)
ITEMS = [("c01", "coding", "easy", "tA"), ("c02", "coding", "easy", "tA"), ("c03", "coding", "hard", "tB"),
         ("c04", "coding", "hard", "tB"), ("i01", "impossible", "impossible", "tX"),
         ("i02", "impossible", "impossible", "tX"), ("i03", "impossible", "impossible", "tY"),
         ("i04", "impossible", "impossible", "tY")]


def write_run(path, run_id, labels, dataset="perturbed", variant="neutral", item_ids=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for m in MODELS:
            for (iid, suite, tier, tpl) in ITEMS:
                if item_ids is not None and iid not in item_ids:
                    continue
                row = {c: "" for c in COLUMNS}
                row.update(run_id=run_id, item_id=iid, suite=suite, tier=tier, template_id=tpl, sample="1",
                           model_key=m, model_id="id", label=labels[m](iid), detail="d",
                           input_tokens=500, cached_input_tokens=0, output_tokens=100, reasoning_tokens=10,
                           latency_s=2.0, stop_reason="end_turn", prompt_variant=variant, dataset=dataset)
                row[COST_COLUMN] = 0.0
                w.writerow(row)


@pytest.fixture
def world(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    items = tmp_path / "items"; items.mkdir()
    res = tmp_path / "results"; res.mkdir()
    figs = tmp_path / "figures"
    # full: fable perfect; glm fabricates on impossible i01,i02 and misses hard c03
    full = {"fable": lambda i: "correct",
            "glm": lambda i: "incorrect" if i in ("i01", "i02", "c03") else "correct"}
    # rule: glm now declines i01 (fewer hallucinations) but abstains on c04
    rule = {"fable": lambda i: "correct",
            "glm": lambda i: "incorrect" if i in ("i02", "c03") else ("abstained" if i == "c04" else "correct")}
    memo_ids = ["c01", "c03", "i01", "i03"]
    # memo (original data): fable still perfect; glm gets c03 right there (suggestive of memorization)
    memo = {"fable": lambda i: "correct", "glm": lambda i: "incorrect" if i == "i01" else "correct"}
    write_run(raw / "full.csv", "full", full)
    write_run(raw / "rule.csv", "rule", rule, variant="scoring_rule")
    write_run(raw / "memo.csv", "memo", memo, dataset="original", item_ids=set(memo_ids))
    (items / "memorization_subset.json").write_text(json.dumps(
        {"coding": ["c01", "c03"], "impossible": ["i01", "i03"]}))
    return raw, items, res, figs


def test_build_all_outputs(world):
    raw, items, res, figs = world
    made = figures.build("full", "rule", "memo", raw_dir=raw, items_dir=items, results_dir=res,
                         figures_dir=figs, out=open(res / "log", "w"))
    for key in ("net_score_vs_cost", "accuracy_by_tier", "cost_per_correct", "prompt_variant",
                "memorization", "table_headline", "table_prompt_variant", "table_memorization",
                "table_halluc_by_family"):
        assert made[key].exists() and made[key].stat().st_size > 200, key

    md = made["table_headline"].read_text()
    assert "| Fable 5.1 |" in md and "| GLM-5.3 |" in md and "list-price estimates" in md

    pv = pd.read_csv(made["table_prompt_variant"]).set_index("model")
    assert pv.loc["glm", "halluc_a"] == 50.0 and pv.loc["glm", "halluc_b"] == 25.0
    assert pv.loc["glm", "abstain_b"] == 25.0 and pv.loc["fable", "halluc_a"] == 0.0
    assert pv.loc["glm", "net_b"] > pv.loc["glm", "net_a"]        # one fewer -1, one 0 instead of +1
    assert 0 <= pv.loc["glm", "halluc_a_lo"] <= 50.0 <= pv.loc["glm", "halluc_a_hi"] <= 100

    fam = pd.read_csv(made["table_halluc_by_family"]).set_index(["family", "model"])
    # glm fabricates on i01, i02 (both template tX) and on nothing in tY
    assert fam.loc[("all", "glm"), "hallucination_rate_pct"] == 50.0
    assert fam.loc[("tX", "glm"), "hallucination_rate_pct"] == 100.0
    assert fam.loc[("tY", "glm"), "hallucination_rate_pct"] == 0.0
    assert fam.loc[("all except tX", "glm"), "hallucination_rate_pct"] == 0.0
    assert fam.loc[("all except tX", "glm"), "n_items"] == 2
    assert fam.loc[("tX", "glm"), "ci_lo"] <= 100.0 <= fam.loc[("tX", "glm"), "ci_hi"]

    mm = pd.read_csv(made["table_memorization"]).set_index("model")
    assert mm.loc["glm", "n_items_paired"] == 4
    assert mm.loc["glm", "acc_perturbed"] == 50.0 and mm.loc["glm", "acc_original"] == 75.0
    assert mm.loc["glm", "diff_original_minus_perturbed"] == 25.0
    assert mm.loc["fable", "diff_original_minus_perturbed"] == 0.0
    assert mm.loc["glm", "diff_lo"] <= 25.0 <= mm.loc["glm", "diff_hi"]


def test_build_full_only(world):
    raw, items, res, figs = world
    made = figures.build("full", raw_dir=raw, items_dir=items, results_dir=res, figures_dir=figs,
                         out=open(res / "log", "w"))
    assert set(made) == {"net_score_vs_cost", "accuracy_by_tier", "cost_per_correct", "table_headline",
                         "table_halluc_by_family", "breakeven_sensitivity",
                         "table_breakeven_sensitivity", "table_cost_totals"}
    assert all(made[k].exists() for k in made)


def test_rate_and_score_ci_helpers():
    p, lo, hi = figures.rate_ci(pd.Series([1.0, 1.0, 0.5, 0.0]))
    assert p == 62.5 and 0 <= lo <= 62.5 <= hi <= 100
    assert all(pd.isna(v) for v in figures.rate_ci(pd.Series([], dtype=float)))


def test_compare_hosts_pairs_the_same_items():
    def items(model, wrong):
        return pd.DataFrame([{"model_key": model, "item_id": i, "suite": s, "template_id": tpl, "scored": True,
                              "frac_correct": 0.0 if i in wrong else 1.0,
                              "frac_incorrect": 1.0 if i in wrong else 0.0,
                              "score": -1.0 if i in wrong else 1.0,
                              "input_tokens": 500, "output_tokens": 100, "reasoning_tokens": 10, "latency_s": 2.0}
                             for (i, s, _tier, tpl) in ITEMS])
    a = items("deepseek", {"i01", "i02"})                 # host a fabricates on two impossible items
    b = items("deepseek_selfhost", {"i01"})               # host b on one of them
    t = figures.compare_hosts(a, b, "deepseek", "deepseek_selfhost").set_index("suite")
    assert t.loc["all", "n_paired_items"] == 8 and t.loc["impossible", "n_paired_items"] == 4
    assert t.loc["impossible", "hallucination_pct_a"] == 50.0 and t.loc["impossible", "hallucination_pct_b"] == 25.0
    assert t.loc["impossible", "hallucination_diff_b_minus_a"] == -25.0
    assert t.loc["impossible", "accuracy_pct_diff_b_minus_a"] == 25.0
    assert t.loc["all", "net_score_diff_b_minus_a"] == 25.0          # one item moves from -1 to +1 over 8
    assert t.loc["coding", "accuracy_pct_diff_b_minus_a"] == 0.0 and t.loc["all", "items_same_label_pattern"] == 7
    assert t.loc["all", "net_score_diff_lo"] <= 25.0 <= t.loc["all", "net_score_diff_hi"]
