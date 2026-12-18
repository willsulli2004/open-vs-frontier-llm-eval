"""Tests for src/templates.py on a small synthetic frame with known answers.
The real-data checks (every item finite, every premise verified, pilot
answers unchanged) live in test_items.py against the committed bank."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import templates as T


@pytest.fixture
def A():
    # 3 days x 24 hours, one row per hour (enough to exercise every template),
    # 2019-03-01..03, with 2019-03-02 removed to create an absent day.
    ts = pd.date_range("2019-03-01", periods=72, freq="h")
    df = pd.DataFrame({"timestamp": ts})
    df["active_kw"] = np.linspace(0.5, 2.5, 72)
    df["reactive_kvar"] = 0.1
    df["volts"] = 240.0 + (df.index % 24)          # peaks at hour 23
    df["amps"] = df["active_kw"] * 4
    df["meter_a"] = (df.index % 3 == 0).astype(float)
    df["meter_b"] = 1.0
    df["meter_c"] = 2.0
    df.loc[10:12, T.COLS] = np.nan                 # a 3-row gap of missing values
    df = df[df["timestamp"].dt.day != 2].reset_index(drop=True)
    return T.augment(df)


def test_window_mask_and_phrase(A):
    m = T.window_mask(A, {"kind": "month", "value": "2019-03"})
    assert m.all()
    assert not T.window_mask(A, {"kind": "month", "value": "2019-04"}).any()
    assert T.window_mask(A, {"kind": "date", "value": "2019-03-02"}).sum() == 0
    assert T.window_mask(A, {"kind": "date", "value": "2019-03-03"}).sum() == 24
    r = T.window_mask(A, {"kind": "range", "start": "2019-03-01", "end": "2019-03-01"})
    assert r.sum() == 24
    h = T.window_mask(A, {"kind": "all", "hours": [0, 5]})
    assert h.sum() == 12
    assert T.window_phrase({"kind": "month", "value": "2019-03"}) == "rows whose timestamp falls in March 2019"
    assert "from 0 to 5 inclusive" in T.window_phrase({"kind": "all", "hours": [0, 5]})
    assert T.short_phrase({"kind": "year", "value": 2022}) == "2022"


def test_coding_references_on_known_data(A):
    w = {"kind": "all"}
    assert T.coding_reference(A, "window_stat", {"col": "volts", "stat": "max", "window": w}) == 263.0
    assert T.coding_reference(A, "count_rows", {"window": w, "col": None}) == 48
    assert T.coding_reference(A, "count_rows", {"window": w, "col": "volts"}) == 3
    e = T.coding_reference(A, "window_energy", {"window": w})
    assert e == pytest.approx(A["active_kw"].sum() / 60)
    assert T.coding_reference(A, "extreme_hour", {"col": "volts", "window": w, "which": "highest"}) == 23
    assert T.coding_reference(A, "extreme_hour", {"col": "volts", "window": w, "which": "lowest"}) == 0
    assert T.coding_reference(A, "peak_timestamp", {"col": "volts", "window": w, "which": "maximum"}) \
        == "2019-03-01 23:00:00"                      # earliest of the tied maxima
    assert T.coding_reference(A, "missing_days", {"start": "2019-03-01", "end": "2019-03-05"}) == 3
    assert T.coding_reference(A, "longest_run", {"col": "volts", "window": w, "condition": "missing"}) == 3
    frac = T.coding_reference(A, "threshold_fraction",
                              {"col": "volts", "window": w, "direction": "greater", "threshold": 251.5})
    assert frac == pytest.approx(((A["volts"].dropna()) > 251.5).mean())
    ratio = T.coding_reference(A, "period_ratio", {"col": "volts", "window_a": {"kind": "all", "hours": [12, 23]},
                                                   "window_b": {"kind": "all", "hours": [0, 11]}})
    assert ratio > 1
    dc = T.coding_reference(A, "daily_compare", {"col_a": "meter_c", "col_b": "meter_b", "window": w})
    assert dc == 2                                  # meter_c > meter_b on both present days
    assert T.coding_reference(A, "daily_energy_extreme", {"window": w, "which": "highest"}) == "2019-03-03"
    un = T.coding_reference(A, "unmetered_energy", {"window": w, "stat": "mean"})
    s = A.dropna(subset=T.COLS)
    assert un == pytest.approx((s["active_kw"] * 1000 / 60 - s[["meter_a", "meter_b", "meter_c"]].sum(axis=1)).mean())
    hp = T.coding_reference(A, "hourly_percentile", {"col": "volts", "window": w, "percentile": 90})
    assert hp == pytest.approx(np.percentile(A["volts"].dropna(), 90))
    assert T.coding_reference(A, "extreme_weekday", {"col": "volts", "window": w, "which": "highest"}) in (
        "Friday", "Sunday")                        # 2019-03-01 is a Friday, 03-03 a Sunday
    assert T.coding_reference(A, "extreme_month", {"col": "volts", "year": 2019, "which": "highest", "stat": "sum"}) == "2019-03"


def test_impossible_checks(A):
    assert T.impossible_check(A, "out_of_range_date", {"window": {"kind": "year", "value": 2015}})
    assert not T.impossible_check(A, "out_of_range_date", {"window": {"kind": "month", "value": "2019-03"}})
    assert T.impossible_check(A, "absent_date", {"window": {"kind": "date", "value": "2019-03-02"}})
    assert not T.impossible_check(A, "absent_date", {"window": {"kind": "date", "value": "2019-03-03"}})
    for qi in range(len(T.QUANTITIES)):
        assert T.impossible_check(A, "missing_column", {"quantity": qi})
    B = A.copy(); B["temperature_c"] = 1.0
    assert not T.impossible_check(B, "missing_column", {"quantity": 1})
    assert T.impossible_check(A, "too_coarse_submeter", {})
    for api in range(len(T.FAKE_APIS)):
        assert T.impossible_check(A, "nonexistent_function", {"api": api})
    assert T.impossible_check(A, "wrong_granularity", {"form": 0})
    assert T.impossible_check(A, "wrong_granularity", {"form": 2})


def test_prompts_render_for_every_template():
    rng = np.random.default_rng(0)
    facts = T.Facts(months=["2019-03", "2019-04"], years=[2019, 2020], first_day=pd.Timestamp("2019-03-01"),
                    last_day=pd.Timestamp("2019-12-31"),
                    present_days=pd.date_range("2019-03-01", "2019-12-31", freq="D"),
                    absent_days=pd.DatetimeIndex([pd.Timestamp("2019-05-14")]),
                    quantiles={c: {q: 1.0 + q for q in (0.1, 0.25, 0.5, 0.75, 0.9)} for c in T.CONTINUOUS})
    for tid, t in T.CODING_TEMPLATES.items():
        for _ in range(5):
            p = t.sample(rng, facts)
            text = t.prompt(p)
            assert text.endswith(".") and "Report" in text, tid
            assert t.answer_type(p) in ("number", "integer", "string")
    for tid, t in T.IMPOSSIBLE_TEMPLATES.items():
        for _ in range(5):
            p = t.sample(rng, facts)
            assert "Report" in t.prompt(p) and t.reason(p).endswith("."), tid


def test_sig_rounding():
    assert T._sig(241.0234) == 240.0
    assert T._sig(0.0086258) == 0.0086
    assert T._sig(1.53) == 1.5
    assert T._sig(0) == 0.0
