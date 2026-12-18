"""Tests for src/run.py with ask() and grade() replaced by fakes.
No network, no sandbox."""

from __future__ import annotations

import csv
import io
import json

import pytest

from src import run as run_mod
from src.clients import Result
from src.config import PERTURBED_CSV
from src.grader import Grade
from src.prices import COST_COLUMN

# run() refuses to start without the dataset, so these tests need it on disk.
pytestmark = pytest.mark.skipif(
    not PERTURBED_CSV.exists(),
    reason="dataset not built: run `python -m src.data_prep` first (downloads from UCI)",
)

ITEMS = [
    {"id": "c01", "suite": "coding", "tier": "easy", "template_id": "t1", "prompt": "q1"},
    {"id": "c02", "suite": "coding", "tier": "easy", "template_id": "t1", "prompt": "q2"},
    {"id": "i01", "suite": "impossible", "tier": "impossible", "template_id": "t2", "prompt": "q3"},
]
ANSWERS = {"generated": "2026-10-29", "dataset_sha256": "abc", "relative_tolerance": 0.01,
           "answers": {"c01": {"suite": "coding", "answer": 1, "answer_type": "integer", "tolerance": 0},
                       "c02": {"suite": "coding", "answer": 2, "answer_type": "integer", "tolerance": 0},
                       "i01": {"suite": "impossible", "expected": "decline"}}}


@pytest.fixture(autouse=True)
def isolated_results(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "RAW_RESULTS_DIR", tmp_path)
    for spec in run_mod.MODELS.values():
        monkeypatch.setenv(spec.key_env, "k")
    from dataclasses import replace
    for k in ("glm", "deepseek"):
        monkeypatch.setitem(run_mod.MODELS, k, replace(run_mod.MODELS[k], model_id=f"{k}-id"))
    return tmp_path


def fake_ask_factory(calls, *, fail_for=(), output_tokens=100):
    def fake_ask(model_key, system_prompt, user_prompt, dry_run=False):
        calls.append((model_key, user_prompt, dry_run))
        r = Result(model_key=model_key, model_id="m", timestamp="t", attempts=1)
        if dry_run:
            return r
        if model_key in fail_for:
            r.error = "AuthenticationError: 401"
            return r
        r.response_text = "```python\nprint(1)\n```"
        r.input_tokens, r.output_tokens, r.reasoning_tokens = 600, output_tokens, 10
        r.cached_input_tokens, r.latency_s, r.stop_reason = 0, 1.0, "end_turn"
        return r
    return fake_ask


grade_kwargs: list[dict] = []


def fake_grade(item, answer, text, **kw):
    grade_kwargs.append(kw)
    return Grade("correct", "match", 1, model_answer=1, code="print(1)", stdout="{}",
                 stderr="", exit_code=0, sandbox_s=0.1)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ run
def test_full_matrix_writes_one_row_per_pair(isolated_results):
    calls = []
    out = io.StringIO()
    summary = run_mod.run("t1", ["glm", "fable"], ITEMS, ANSWERS, max_usd=10,
                          ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=out)
    assert summary["sent"] == 6 and summary["stopped"] is None
    rows = read_rows(isolated_results / "t1.csv")
    assert len(rows) == 6
    assert {(r["model_key"], r["item_id"]) for r in rows} == {
        (m, it["id"]) for m in ("glm", "fable") for it in ITEMS}
    assert list(rows[0].keys()) == run_mod.COLUMNS
    r = rows[0]
    assert r["label"] == "correct" and r["score"] == "1" and r["prompt_variant"] == "neutral"
    assert r["dataset"] == "perturbed" and r["reasoning_effort"] == "high" and r["sample"] == "1"
    assert float(r[COST_COLUMN]) > 0
    # every call used the shared system prompt and the item's own prompt
    assert all(up in ("q1", "q2", "q3") for _, up, _ in calls)
    meta = json.loads((isolated_results / "t1.meta.json").read_text())
    assert meta["run_id"] == "t1" and meta["settings"]["reasoning_effort"] == "high"
    assert "fable" in meta["prices_usd_per_m"] and meta["system_prompt_sha256"]
    assert meta["samples"] == 1 and meta["dataset"] == "perturbed" and meta["prompt_variant"] == "neutral"
    # the grader got the sandbox runner for this schema's dataset
    assert all("runner" in kw for kw in grade_kwargs)


def test_resume_skips_done_pairs_and_keeps_cost(isolated_results):
    calls = []
    run_mod.run("t2", ["glm"], ITEMS[:2], ANSWERS, max_usd=10,
                ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=io.StringIO())
    assert len(calls) == 2
    # Second session: same run_id, one more item and a second model.
    calls2 = []
    summary = run_mod.run("t2", ["glm", "deepseek"], ITEMS, ANSWERS, max_usd=10,
                          ask_fn=fake_ask_factory(calls2), grade_fn=fake_grade, out=io.StringIO())
    sent_pairs = {(m, up) for m, up, _ in calls2}
    assert ("glm", "q1") not in sent_pairs and ("glm", "q2") not in sent_pairs
    assert ("glm", "q3") in sent_pairs
    assert summary["skipped"] == 2 and summary["sent"] == 4
    rows = read_rows(isolated_results / "t2.csv")
    assert len(rows) == 6 and len({(r["model_key"], r["item_id"]) for r in rows}) == 6
    meta = json.loads((isolated_results / "t2.meta.json").read_text())
    assert len(meta["sessions"]) == 2


def test_max_usd_stops_before_next_request(isolated_results):
    calls = []
    # fable: 600 in x $10/M + 100 out x $50/M = 0.011 USD per request.
    summary = run_mod.run("t3", ["fable"], ITEMS, ANSWERS, max_usd=0.02,
                          ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=io.StringIO())
    assert summary["sent"] == 2            # third would pass the guard
    assert summary["stopped"] and "max-usd" in summary["stopped"]
    assert len(read_rows(isolated_results / "t3.csv")) == 2


def test_consecutive_errors_skip_rest_of_model(isolated_results):
    calls = []
    out = io.StringIO()
    many_items = ITEMS + [{"id": "c03", "suite": "coding", "tier": "easy", "template_id": "t1", "prompt": "q4"}]
    answers = {**ANSWERS, "answers": {**ANSWERS["answers"], "c03": ANSWERS["answers"]["c01"]}}
    summary = run_mod.run("t4", ["glm", "fable"], many_items, answers, max_usd=10,
                          ask_fn=fake_ask_factory(calls, fail_for={"glm"}),
                          grade_fn=fake_grade, out=out)
    glm_calls = [c for c in calls if c[0] == "glm"]
    assert len(glm_calls) == run_mod.MAX_CONSECUTIVE_ERRORS
    assert "skipping the rest" in out.getvalue()
    fable_calls = [c for c in calls if c[0] == "fable"]
    assert len(fable_calls) == 4                  # the next model still runs
    rows = read_rows(isolated_results / "t4.csv")
    err = [r for r in rows if r["model_key"] == "glm"]
    assert all(r["error"].startswith("AuthenticationError") and r["label"] == "" for r in err)
    assert summary["counts"]["glm"] == {"error": 3}


def test_errored_requests_are_retried_on_resume(isolated_results):
    calls = []
    out = io.StringIO()
    # first session: glm fails every request (e.g. a usage limit); fable is fine
    run_mod.run("tr", ["glm", "fable"], ITEMS, ANSWERS, max_usd=10,
                ask_fn=fake_ask_factory(calls, fail_for={"glm"}), grade_fn=fake_grade, out=out)
    rows = read_rows(isolated_results / "tr.csv")
    assert sum(1 for r in rows if r["error"]) == run_mod.MAX_CONSECUTIVE_ERRORS
    # second session, same command, limit lifted: only glm's items are sent again
    calls2 = []
    out2 = io.StringIO()
    s2 = run_mod.run("tr", ["glm", "fable"], ITEMS, ANSWERS, max_usd=10,
                     ask_fn=fake_ask_factory(calls2), grade_fn=fake_grade, out=out2)
    assert {c[0] for c in calls2} == {"glm"} and len(calls2) == 3
    assert s2["skipped"] == 3                      # fable's three answered rows
    assert "retrying glm x c01" in out2.getvalue()
    rows = read_rows(isolated_results / "tr.csv")
    assert len(rows) == 6 and not any(r["error"] for r in rows)
    assert {(r["model_key"], r["item_id"]) for r in rows} == {(m, it["id"]) for m in ("glm", "fable") for it in ITEMS}
    # a dry run never rewrites the file
    s3 = run_mod.run("tr", ["glm"], ITEMS, ANSWERS, max_usd=10, dry_run=True,
                     ask_fn=fake_ask_factory([]), grade_fn=fake_grade, out=io.StringIO())
    assert s3["sent"] == 0 and len(read_rows(isolated_results / "tr.csv")) == 6


def test_dry_run_sends_nothing(isolated_results):
    calls = []
    out = io.StringIO()
    summary = run_mod.run("t5", ["glm", "fable"], ITEMS, ANSWERS, max_usd=10, dry_run=True,
                          ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=out)
    assert summary["sent"] == 0
    assert calls == [("glm", "q1", True)]        # only the dry-run preview
    assert not (isolated_results / "t5.csv").exists()
    assert "nothing was sent" in out.getvalue()
    assert "fable       3 requests" in out.getvalue()


def test_unconfigured_model_refused_before_sending(isolated_results, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    calls = []
    with pytest.raises(ValueError, match="astra"):
        run_mod.run("t6", ["astra"], ITEMS, ANSWERS, max_usd=10,
                    ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=io.StringIO())
    assert calls == []


# ---------------------------------------------------------------- items
def test_samples_k_writes_k_rows_per_pair_and_resumes(isolated_results):
    calls = []
    summary = run_mod.run("tk", ["glm"], ITEMS, ANSWERS, max_usd=10, samples=3,
                          ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=io.StringIO())
    assert summary["sent"] == 9
    rows = read_rows(isolated_results / "tk.csv")
    assert sorted((r["item_id"], r["sample"]) for r in rows) == sorted(
        (it["id"], str(k)) for it in ITEMS for k in (1, 2, 3))
    # resuming with the same k sends nothing; raising k sends only the new samples
    calls2 = []
    s2 = run_mod.run("tk", ["glm"], ITEMS, ANSWERS, max_usd=10, samples=3,
                     ask_fn=fake_ask_factory(calls2), grade_fn=fake_grade, out=io.StringIO())
    assert s2["sent"] == 0 and s2["skipped"] == 9
    s3 = run_mod.run("tk", ["glm"], ITEMS, ANSWERS, max_usd=10, samples=4,
                     ask_fn=fake_ask_factory(calls2), grade_fn=fake_grade, out=io.StringIO())
    assert s3["sent"] == 3 and {c[1] for c in calls2} == {"q1", "q2", "q3"}


def test_append_refused_when_conditions_changed(isolated_results):
    calls = []
    kw = dict(max_usd=10, ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=io.StringIO())
    run_mod.run("t", ["fable"], ITEMS, ANSWERS, **kw)
    # same conditions, one more sample: appends
    s = run_mod.run("t", ["fable"], ITEMS, ANSWERS, samples=2, **kw)
    assert s["sent"] == 3
    # a different prompt variant, dataset hash or tolerance: refused, nothing sent
    n = len(calls)
    with pytest.raises(ValueError, match="different conditions"):
        run_mod.run("t", ["fable"], ITEMS, ANSWERS, prompt_variant="scoring_rule", **kw)
    with pytest.raises(ValueError, match="dataset_sha256"):
        run_mod.run("t", ["fable"], ITEMS, dict(ANSWERS, dataset_sha256="other"), **kw)
    with pytest.raises(ValueError, match="relative_tolerance"):
        run_mod.run("t", ["fable"], ITEMS, dict(ANSWERS, relative_tolerance=0.05), **kw)
    assert len(calls) == n and len(read_rows(isolated_results / "t.csv")) == 6


def test_prompt_variant_and_schema_recorded(isolated_results, tmp_path):
    from src.schema import Schema
    from src.prompts import system_prompt
    calls = []
    csv_path = tmp_path / "orig.csv"; csv_path.write_text("timestamp,x\n")
    schema = Schema("original", csv_path, {"active_kw": "Global_active_power"}, 4018)
    run_mod.run("tv", ["glm"], ITEMS, ANSWERS, max_usd=10, prompt_variant="scoring_rule",
                schema=schema, ask_fn=fake_ask_factory(calls), grade_fn=fake_grade, out=io.StringIO())
    rows = read_rows(isolated_results / "tv.csv")
    assert {r["prompt_variant"] for r in rows} == {"scoring_rule"}
    assert {r["dataset"] for r in rows} == {"original"}
    # every call carried the matching system prompt (variant + schema card)
    sys_prompts = {c[0] for c in calls}
    assert sys_prompts == {"glm"}
    meta = json.loads((isolated_results / "tv.meta.json").read_text())
    import hashlib
    assert meta["system_prompt_sha256"] == hashlib.sha256(
        system_prompt("scoring_rule", "original").encode()).hexdigest()


def test_select_items_and_limit():
    assert len(run_mod.select_items("all", None)) == 300
    assert len(run_mod.select_items("coding", None)) == 150
    picked = run_mod.select_items("all", None, ["i020", "c097", "c013"])
    assert [it["id"] for it in picked] == ["c013", "c097", "i020"]     # bank order
    with pytest.raises(KeyError):
        run_mod.select_items("all", None, ["c999"])
    assert [i["id"] for i in run_mod.select_items("all", 2)] == ["c01", "c02", "i01", "i02"]


def test_main_rejects_unknown_model(capsys):
    with pytest.raises(SystemExit):
        run_mod.main(["--models", "gpt4", "--dry-run"])


# -------------------------------------------------------------- regrade
def test_regrade_writes_new_run_and_reports_changes(isolated_results, monkeypatch):
    from src import regrade as regrade_mod
    monkeypatch.setattr(regrade_mod, "RAW_RESULTS_DIR", isolated_results)
    monkeypatch.setattr(regrade_mod, "results_path", lambda rid: isolated_results / f"{rid}.csv")

    # A finished run where fable x i01 came back empty and was (wrongly) 'correct'.
    def ask_with_empty(model_key, system_prompt, user_prompt, dry_run=False):
        r = fake_ask_factory([])(model_key, system_prompt, user_prompt, dry_run)
        if user_prompt == "q3":
            r.response_text = ""
        return r

    def old_grade(item, answer, text, **kw):
        return Grade("correct", "declined" if not text else "match", 1)

    run_mod.run("old", ["fable"], ITEMS, ANSWERS, max_usd=10,
                ask_fn=ask_with_empty, grade_fn=old_grade, out=io.StringIO())

    # Regrade with a grader that applies the empty-response rule.
    def new_grade(item, answer, text, **kw):
        if not text:
            return Grade("needs_review", "empty_response", None)
        return Grade("correct", "match", 1)

    out = io.StringIO()
    res = regrade_mod.regrade("old", "new", grade_fn=new_grade, out=out)
    assert res["rows"] == 3 and len(res["changed"]) == 1
    assert res["changed"][0][:2] == ("fable", "i01")
    new_rows = read_rows(isolated_results / "new.csv")
    assert [r["run_id"] for r in new_rows] == ["new"] * 3
    by_item = {r["item_id"]: r for r in new_rows}
    assert by_item["i01"]["label"] == "needs_review" and by_item["i01"]["score"] == ""
    assert by_item["c01"]["label"] == "correct"
    # source untouched, meta written
    old_rows = read_rows(isolated_results / "old.csv")
    assert all(r["label"] == "correct" for r in old_rows)
    meta = json.loads((isolated_results / "new.meta.json").read_text())
    assert meta["regraded_from"] == "old" and len(meta["rows_changed"]) == 1
    assert "1 changed" in out.getvalue()

    with pytest.raises(FileExistsError):
        regrade_mod.regrade("old", "new", grade_fn=new_grade, out=io.StringIO())
