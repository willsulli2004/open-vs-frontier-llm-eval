"""Tests for src/agreement.py on a synthetic run (no API calls)."""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

from src import agreement as G
from src.run import COLUMNS

MODELS = ["fable", "glm"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    raw = tmp_path / "raw"; raw.mkdir()
    items = tmp_path / "items"; items.mkdir()
    res = tmp_path / "results"
    monkeypatch.setattr(G, "load_items", lambda suite: [{"id": f"i{n:02d}", "prompt": f"question {n}"}
                                                        for n in range(40)])
    with open(raw / "t.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for m in MODELS:
            for n in range(40):
                # 40 rows per model: 30 correct, 6 incorrect, 3 needs_review, 1 errored; plus coding rows
                label = "correct" if n < 30 else "incorrect" if n < 36 else "needs_review" if n < 39 else ""
                row = {c: "" for c in COLUMNS}
                row.update(run_id="t", item_id=f"i{n:02d}", suite="impossible", tier="impossible",
                           template_id="tX", sample="1", model_key=m, label=label, detail="d",
                           response_text=f"{m} says {n}", code="print(1)", stdout="{}",
                           error="boom" if n == 39 else "")
                w.writerow(row)
            row = {c: "" for c in COLUMNS}
            row.update(run_id="t", item_id="c01", suite="coding", model_key=m, label="incorrect", sample="1")
            w.writerow(row)
    return raw, items, res


def test_allocate_fills_from_the_other_class():
    assert G.allocate(400, 40, 25) == (13, 12)
    assert G.allocate(400, 5, 25) == (20, 5)       # few incorrect: take all, fill with correct
    assert G.allocate(3, 40, 25) == (3, 22)
    assert G.allocate(2, 2, 25) == (2, 2)


def test_sample_is_blind_stratified_and_reproducible(world):
    raw, items, res = world
    kw = dict(raw_dir=raw, items_dir=items, results_dir=res, per_model=10, out=open(raw / "log", "w"))
    made = G.write_sample("t", **kw)
    assert made["n_population"] == 72 and made["n_sample"] == 20
    blind = pd.read_csv(made["blind"], dtype=str).fillna("")
    key = pd.read_csv(made["key"], dtype=str)
    assert list(blind.columns) == G.BLIND_COLUMNS
    assert not {"model_key", "label", "grader_label", "item_id"} & set(blind.columns)
    assert (blind["my_label"] == "").all() and blind["row_id"].is_unique
    assert blind["question"].str.startswith("question").all()
    # 5 correct + 5 incorrect per model; weights = stratum size / drawn
    counts = key.groupby(["model_key", "grader_label"]).size()
    assert (counts == 5).all() and len(counts) == 4
    assert set(key[key.grader_label == "correct"]["weight"].astype(float)) == {6.0}
    assert set(key[key.grader_label == "incorrect"]["weight"].astype(float)) == {1.2}
    assert key["weight"].astype(float).sum() == pytest.approx(72)
    # the sheet shows no model key column and no grader label line
    sheet = made["md"].read_text()
    assert "model_key" not in sheet and "grader" not in sheet.lower()
    # same seed -> same sample; a different seed -> a different one
    first = key[["row_id", "item_id", "model_key"]].copy()
    G.write_sample("t", **kw)
    assert first.equals(pd.read_csv(made["key"], dtype=str)[["row_id", "item_id", "model_key"]])
    G.write_sample("t", seed=1, **kw)
    assert not first.equals(pd.read_csv(made["key"], dtype=str)[["row_id", "item_id", "model_key"]])


def test_sample_refuses_to_overwrite_labels(world):
    raw, items, res = world
    kw = dict(raw_dir=raw, items_dir=items, results_dir=res, per_model=10, out=open(raw / "log", "w"))
    made = G.write_sample("t", **kw)
    blind = pd.read_csv(made["blind"], dtype=str).fillna("")
    blind.loc[0, "my_label"] = "correct"
    blind.to_csv(made["blind"], index=False)
    with pytest.raises(FileExistsError):
        G.write_sample("t", **kw)
    G.write_sample("t", force=True, **kw)


def test_kappa_matches_hand_calculation():
    # 20 agree-correct, 5 grader-correct/human-incorrect, 10 grader-incorrect/human-correct, 15 agree-incorrect
    m = np.array([[20.0, 5.0], [10.0, 15.0]])
    po, kappa = G.agreement_and_kappa(m)
    assert po == pytest.approx(0.70)
    assert kappa == pytest.approx((0.70 - 0.50) / (1 - 0.50))
    po, kappa = G.agreement_and_kappa(np.array([[10.0, 0.0], [0.0, 0.0]]))
    assert po == 1.0 and np.isnan(kappa)


def test_score_weighted_and_unweighted(world):
    raw, items, res = world
    kw = dict(raw_dir=raw, items_dir=items, results_dir=res, per_model=10, out=open(raw / "log", "w"))
    made = G.write_sample("t", **kw)
    blind = pd.read_csv(made["blind"], dtype=str).fillna("")
    key = pd.read_csv(made["key"], dtype=str)
    with pytest.raises(ValueError, match="no label yet"):
        G.score("t", items_dir=items, results_dir=res, n_boot=50, out=open(raw / "log", "w"))
    # human agrees with the grader everywhere except one glm grader-incorrect row
    truth = key.set_index("row_id")["grader_label"].to_dict()
    flip = key[(key.model_key == "glm") & (key.grader_label == "incorrect")]["row_id"].iloc[0]
    blind["my_label"] = [("correct" if r == flip else truth[r]) for r in blind["row_id"]]
    blind.to_csv(made["blind"], index=False)
    r = G.score("t", items_dir=items, results_dir=res, n_boot=200, out=open(raw / "log", "w"))
    t = r["table"].set_index(["scope", "metric"])
    S, P = "sample (unweighted)", "population (weighted)"
    assert t.loc[(S, "raw_agreement"), "value"] == pytest.approx(19 / 20)
    assert t.loc[(S, "labels_that_would_change_total"), "value"] == 1
    # weighted: that one row stands for 6/5 = 1.2 of the 72 population rows
    assert t.loc[(P, "n_rows"), "value"] == pytest.approx(72)
    assert t.loc[(P, "labels_that_would_change_total"), "value"] == pytest.approx(1.2)
    assert t.loc[(P, "labels_that_would_change_incorrect_to_correct"), "value"] == pytest.approx(1.2)
    assert t.loc[(P, "raw_agreement"), "value"] == pytest.approx(1 - 1.2 / 72)
    lo, hi = t.loc[(P, "cohens_kappa"), ["ci_lo", "ci_hi"]]
    assert lo <= t.loc[(P, "cohens_kappa"), "value"] <= hi <= 1.0
    assert r["csv"].exists() and "Cohen's kappa" in r["md"].read_text()

    # `unsure` rows are left out and the weights re-spread over the labeled rows
    blind.loc[blind["row_id"] == flip, "my_label"] = "unsure"
    blind.to_csv(made["blind"], index=False)
    t = G.score("t", items_dir=items, results_dir=res, n_boot=50,
                out=open(raw / "log", "w"))["table"].set_index(["scope", "metric"])
    assert t.loc[(S, "n_unsure_left_out"), "value"] == 1
    assert t.loc[(S, "raw_agreement"), "value"] == 1.0
    assert t.loc[(P, "n_rows"), "value"] == pytest.approx(72)
    blind.loc[0, "my_label"] = "maybe"
    blind.to_csv(made["blind"], index=False)
    with pytest.raises(ValueError, match="must be one of"):
        G.score("t", items_dir=items, results_dir=res, n_boot=50, out=open(raw / "log", "w"))


def test_clopper_pearson_known_values():
    lo, hi = G.clopper_pearson(0, 52)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 52), abs=1e-6)
    lo, hi = G.clopper_pearson(5, 5)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 5), abs=1e-6)
    lo, hi = G.clopper_pearson(1, 10)          # textbook value: 0.0025 to 0.4450
    assert lo == pytest.approx(0.00253, abs=1e-4) and hi == pytest.approx(0.44502, abs=1e-4)
