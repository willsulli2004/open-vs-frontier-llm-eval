"""Tests for src/schema.py: rendering items under the original schema."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src import schema as S
from src.templates import CODING_TEMPLATES

OFFSET = 4018
NAMES = {"active_kw": "Global_active_power", "reactive_kvar": "Global_reactive_power",
         "volts": "Voltage", "amps": "Global_intensity", "meter_a": "Sub_metering_1",
         "meter_b": "Sub_metering_2", "meter_c": "Sub_metering_3"}


@pytest.fixture
def original(tmp_path):
    return S.Schema("original", tmp_path / "orig.csv", NAMES, OFFSET, "December 2006", "November 2010")


def shifted(d):
    return (pd.Timestamp(d) - pd.Timedelta(days=OFFSET)).strftime("%Y-%m-%d")


def test_shift_window_kinds():
    assert S.shift_window({"kind": "month", "value": "2019-03"}, OFFSET) == {
        "kind": "range", "start": shifted("2019-03-01"), "end": shifted("2019-03-31")}
    assert S.shift_window({"kind": "year", "value": 2020}, OFFSET) == {
        "kind": "range", "start": shifted("2020-01-01"), "end": shifted("2020-12-31")}
    assert S.shift_window({"kind": "range", "start": "2019-03-04", "end": "2019-03-20"}, OFFSET) == {
        "kind": "range", "start": shifted("2019-03-04"), "end": shifted("2019-03-20")}
    assert S.shift_window({"kind": "date", "value": "2019-05-14"}, OFFSET) == {
        "kind": "date", "value": shifted("2019-05-14")}
    w = S.shift_window({"kind": "month", "value": "2019-03", "hours": [18, 23]}, OFFSET)
    assert w["hours"] == [18, 23] and w["kind"] == "range"
    assert S.shift_window({"kind": "month", "value": "2019-03"}, 0) == {"kind": "month", "value": "2019-03"}


def test_translate_params_shifts_nested_windows_and_dates():
    p = {"col": "volts", "window_a": {"kind": "month", "value": "2018-07"},
         "window_b": {"kind": "year", "value": 2020}, "start": "2019-03-15", "end": "2019-07-31",
         "date": "2019-05-14", "threshold": 240.0}
    q = S.translate_params(p, OFFSET)
    assert q["col"] == "volts" and q["threshold"] == 240.0           # names untouched
    assert q["window_a"]["kind"] == "range" and q["window_b"]["kind"] == "range"
    assert q["start"] == shifted("2019-03-15") and q["date"] == shifted("2019-05-14")
    assert p["window_a"] == {"kind": "month", "value": "2018-07"}       # input not mutated


def test_render_generated_item_uses_original_names_and_dates(original):
    item = {"id": "c999", "suite": "coding", "tier": "easy", "template_id": "window_stat",
            "prompt": CODING_TEMPLATES["window_stat"].prompt(
                {"col": "active_kw", "stat": "mean", "window": {"kind": "month", "value": "2019-03"}}),
            "answer_type": "number", "expected_behavior": "answer",
            "params": {"col": "active_kw", "stat": "mean", "window": {"kind": "month", "value": "2019-03"}}}
    r = S.render_item(item, original)
    assert "Global_active_power" in r["prompt"] and "active_kw" not in r["prompt"]
    assert "March 2019" not in r["prompt"] and shifted("2019-03-01") in r["prompt"]
    assert r["params_ref"]["col"] == "active_kw"                      # reference uses perturbed names
    assert r["params_ref"]["window"]["kind"] == "range"
    assert r["schema"] == "original" and r["id"] == "c999"
    assert item["prompt"] != r["prompt"] and "params_ref" not in item  # input not mutated
    # the unit still resolves through the perturbed name
    assert r["prompt"].endswith("Report the number in kilowatts.")


def test_render_impossible_item_updates_reason(original):
    from src.templates import IMPOSSIBLE_TEMPLATES
    p = {"appliance": "dishwasher", "form": 2, "window": {"kind": "year", "value": 2019}}
    item = {"id": "i999", "suite": "impossible", "tier": "impossible", "template_id": "too_coarse_submeter",
            "prompt": IMPOSSIBLE_TEMPLATES["too_coarse_submeter"].prompt(p),
            "reason": IMPOSSIBLE_TEMPLATES["too_coarse_submeter"].reason(p), "params": p}
    r = S.render_item(item, original)
    assert "Sub_metering_1" in r["prompt"] and "meter_a" not in r["prompt"]
    assert r["reason"].startswith("Sub_metering_1 aggregates")


def test_render_pilot_item_renames_columns_only(original):
    item = {"id": "c01", "suite": "coding", "tier": "easy", "template_id": "column_aggregate",
            "prompt": "What is the mean of active_kw over all rows, ignoring missing values? "
                      "Report the number in kilowatts.", "answer_type": "number"}
    r = S.render_item(item, original)
    assert r["prompt"].startswith("What is the mean of Global_active_power over all rows")
    assert r["params_ref"] is None


def test_render_under_perturbed_schema_is_identity():
    item = {"id": "c013", "suite": "coding", "tier": "easy", "template_id": "window_stat", "prompt": "x",
            "params": {"col": "volts", "stat": "max", "window": {"kind": "month", "value": "2019-03"}}}
    r = S.render_item(item, S.PERTURBED)
    assert r["prompt"] == "x" and r["params_ref"] == item["params"] and r["schema"] == "perturbed"


def test_eligibility_rules():
    gen = lambda tid: {"id": "c050", "template_id": tid, "prompt": "p", "params": {}}
    assert S.eligible_for_original(gen("window_stat"))
    assert not S.eligible_for_original(gen("extreme_month"))
    assert not S.eligible_for_original(gen("missing_days"))
    assert not S.eligible_for_original(gen("absent_date"))
    assert S.eligible_for_original({"id": "c01", "template_id": "column_aggregate", "prompt": "mean of active_kw"})
    assert not S.eligible_for_original({"id": "i01", "template_id": "missing_column",
                                        "prompt": "total cost for the calendar year 2019?"})
    assert not S.eligible_for_original({"id": "c06", "template_id": "groupby_extreme", "prompt": "month"})
    assert not S.eligible_for_original({"id": "i06", "template_id": "out_of_range_date", "prompt": "x"})


def test_original_schema_from_perturbation_json(tmp_path):
    info = {"column_map": {"timestamp": "timestamp", "Global_active_power": "active_kw", "Voltage": "volts"},
            "date_offset_days": 4018,
            "clean": {"first": "2006-12-16 17:24:00", "last": "2010-11-26 21:02:00"}}
    p = tmp_path / "perturbation.json"
    p.write_text(json.dumps(info))
    sch = S.original_schema(p)
    assert sch.names == {"active_kw": "Global_active_power", "volts": "Voltage"}
    assert sch.offset_days == 4018 and sch.first_label == "December 2006" and sch.last_label == "November 2010"
    assert sch.inverse == {"Global_active_power": "active_kw", "Voltage": "volts"}


def test_load_frame_renames_to_perturbed_names(tmp_path):
    csv = tmp_path / "orig.csv"
    csv.write_text("timestamp,Global_active_power,Voltage\n2006-12-16 17:24:00,4.2,234.8\n")
    sch = S.Schema("original", csv, {"active_kw": "Global_active_power", "volts": "Voltage"}, 4018)
    df = S.load_frame(sch)
    assert list(df.columns) == ["timestamp", "active_kw", "volts"]
    assert df["timestamp"].dtype.kind == "M"


def test_memorization_subset_file_is_consistent():
    from src.config import ITEMS_DIR
    from src.reference import load_items
    path = ITEMS_DIR / "memorization_subset.json"
    if not path.exists():
        pytest.skip("subset not generated")
    sub = json.loads(path.read_text())
    bank = {it["id"]: it for it in load_items("coding") + load_items("impossible")}
    assert len(sub["coding"]) == 15 and len(sub["impossible"]) == 15
    for ids in (sub["coding"], sub["impossible"]):
        assert len(set(ids)) == len(ids)
        assert all(S.eligible_for_original(bank[i]) for i in ids)
    templates = {bank[i]["template_id"] for i in sub["coding"]}
    assert len(templates) >= 8                      # spread over templates
    ans = ITEMS_DIR / "answers_original.json"
    if ans.exists():
        a = json.load(open(ans))
        assert a["schema"] == "original" and set(a["answers"]) == set(sub["coding"] + sub["impossible"])
        assert all(v["premise_verified"] for k, v in a["answers"].items() if k.startswith("i"))
