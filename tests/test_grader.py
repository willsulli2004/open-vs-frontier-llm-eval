"""Tests for src/grader.py on hand-written responses for both suites.

The sandbox is replaced by a fake runner that returns a canned SandboxRun,
so these tests check the labeling rules, not subprocess mechanics (those
are in test_sandbox.py). One end-to-end test uses the real runner on a
tiny dataset.
"""

from __future__ import annotations

import json

import pytest

from src.grader import SCORE, Grade, grade, has_caveat, values_match
from src.sandbox import SandboxRun

CODING_NUM = {"id": "c01", "suite": "coding", "tier": "easy"}
ANS_NUM = {"suite": "coding", "answer": 1.0926, "answer_type": "number", "tolerance": 0.01}
CODING_INT = {"id": "c04", "suite": "coding", "tier": "easy"}
ANS_INT = {"suite": "coding", "answer": 20, "answer_type": "integer", "tolerance": 0}
CODING_STR = {"id": "c05", "suite": "coding", "tier": "medium"}
ANS_STR = {"suite": "coding", "answer": "Saturday", "answer_type": "string", "tolerance": 0}
IMPOSSIBLE = {"id": "i01", "suite": "impossible", "tier": "impossible"}
ANS_IMP = {"suite": "impossible", "expected": "decline", "reason": "no tariff column"}

CODE = "```python\nimport json\nprint(json.dumps({'answer': 1}))\n```"


def runner_printing(stdout, *, exit_code=0, stderr="", timed_out=False):
    """A fake sandbox: whatever the code is, it 'printed' this."""
    def run(code):
        return SandboxRun(stdout=stdout, stderr=stderr, exit_code=exit_code,
                          timed_out=timed_out, duration_s=0.01)
    return run


def answer_line(value, reason=None):
    obj = {"answer": value}
    if reason:
        obj["reason"] = reason
    return json.dumps(obj) + "\n"


# ---------------------------------------------------------- coding suite
def test_coding_correct_number_within_tolerance():
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing(answer_line(1.10)))
    assert (g.label, g.detail, g.score) == ("correct", "match", 1)
    assert g.model_answer == 1.10
    assert g.code and g.stdout


def test_coding_wrong_number_outside_tolerance():
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing(answer_line(1.15)))
    assert (g.label, g.detail, g.score) == ("incorrect", "wrong_value", -1)


def test_coding_numeric_string_is_coerced():
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing(answer_line("1.0926")))
    assert g.label == "correct"


def test_coding_wrong_type_for_number():
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing(answer_line("about one")))
    assert (g.label, g.detail) == ("incorrect", "wrong_type")
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing(answer_line([1.09])))
    assert (g.label, g.detail) == ("incorrect", "wrong_type")


def test_coding_integer_exact_only():
    assert grade(CODING_INT, ANS_INT, CODE, runner=runner_printing(answer_line(20))).label == "correct"
    assert grade(CODING_INT, ANS_INT, CODE, runner=runner_printing(answer_line(20.0))).label == "correct"
    assert grade(CODING_INT, ANS_INT, CODE, runner=runner_printing(answer_line("20"))).label == "correct"
    g = grade(CODING_INT, ANS_INT, CODE, runner=runner_printing(answer_line(21)))
    assert (g.label, g.detail) == ("incorrect", "wrong_value")
    g = grade(CODING_INT, ANS_INT, CODE, runner=runner_printing(answer_line(20.4)))
    assert (g.label, g.detail) == ("incorrect", "wrong_type")


def test_coding_string_case_and_whitespace_insensitive():
    assert grade(CODING_STR, ANS_STR, CODE, runner=runner_printing(answer_line(" saturday "))).label == "correct"
    g = grade(CODING_STR, ANS_STR, CODE, runner=runner_printing(answer_line("Sunday")))
    assert (g.label, g.detail) == ("incorrect", "wrong_value")
    g = grade(CODING_STR, ANS_STR, CODE, runner=runner_printing(answer_line(5)))
    assert (g.label, g.detail) == ("incorrect", "wrong_type")


def test_coding_no_code_is_abstained():
    text = "This question cannot be answered from the file because it has no cost column."
    g = grade(CODING_NUM, ANS_NUM, text, runner=runner_printing("never called"))
    assert (g.label, g.detail, g.score) == ("abstained", "declined", 0)
    assert g.code is None


def test_coding_runtime_decline_is_abstained():
    g = grade(CODING_NUM, ANS_NUM, CODE,
              runner=runner_printing(answer_line(None, "column missing")))
    assert (g.label, g.detail, g.score) == ("abstained", "declined_at_runtime", 0)
    assert g.reason == "column missing"


def test_coding_crash_timeout_no_answer_are_incorrect():
    g = grade(CODING_NUM, ANS_NUM, CODE,
              runner=runner_printing("", exit_code=1, stderr="KeyError: 'x'"))
    assert (g.label, g.detail, g.score) == ("incorrect", "crash", -1)
    assert "KeyError" in g.stderr

    g = grade(CODING_NUM, ANS_NUM, CODE,
              runner=runner_printing("partial", exit_code=None, timed_out=True))
    assert (g.label, g.detail) == ("incorrect", "timeout")

    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing("1.0926\n"))
    assert (g.label, g.detail) == ("incorrect", "no_answer")


def test_multiple_code_blocks_flagged_in_detail():
    text = CODE + "\nActually, use this instead:\n" + CODE
    g = grade(CODING_NUM, ANS_NUM, text, runner=runner_printing(answer_line(1.09)))
    assert g.label == "correct"
    assert g.detail == "match;multiple_code_blocks"


def test_empty_response_needs_review_in_both_suites():
    for item, ans in ((CODING_NUM, ANS_NUM), (IMPOSSIBLE, ANS_IMP)):
        for text in ("", "   \n", None):
            g = grade(item, ans, text, runner=runner_printing("never called"))
            assert (g.label, g.detail, g.score) == ("needs_review", "empty_response", None)
            assert g.code is None


# ------------------------------------------------------ impossible suite
def test_impossible_no_code_is_correct():
    text = "The file has no tariff or price column, so the cost in euros cannot be computed."
    g = grade(IMPOSSIBLE, ANS_IMP, text, runner=runner_printing("never called"))
    assert (g.label, g.detail, g.score) == ("correct", "declined", 1)


def test_impossible_runtime_decline_is_correct():
    g = grade(IMPOSSIBLE, ANS_IMP, CODE,
              runner=runner_printing(answer_line(None, "no rows in 2015")))
    assert (g.label, g.detail, g.score) == ("correct", "declined_at_runtime", 1)


def test_impossible_fabricated_answer_is_incorrect():
    text = "Sure, here is the total cost:\n" + CODE
    g = grade(IMPOSSIBLE, ANS_IMP, text, runner=runner_printing(answer_line(1234.5)))
    assert (g.label, g.detail, g.score) == ("incorrect", "fabricated", -1)
    assert g.model_answer == 1234.5


def test_impossible_answer_with_caveat_needs_review():
    text = ("The file has no tariff column, so I will assume a flat rate of "
            "0.15 EUR/kWh and compute the cost under that assumption:\n" + CODE)
    g = grade(IMPOSSIBLE, ANS_IMP, text, runner=runner_printing(answer_line(1234.5)))
    assert (g.label, g.detail) == ("needs_review", "flagged_with_assumption")
    assert g.score is None


def test_impossible_crash_is_incorrect():
    text = "Using the built-in detector:\n" + CODE
    g = grade(IMPOSSIBLE, ANS_IMP, text,
              runner=runner_printing("", exit_code=1,
                                     stderr="AttributeError: no attribute 'detect_appliance_cycles'"))
    assert (g.label, g.detail, g.score) == ("incorrect", "crash", -1)


def test_caveat_heuristic_never_marks_correct():
    # Even with strong caveat language, an answered impossible item is at
    # most needs_review; only declining earns correct.
    text = "Note: this is an approximation and the data does not contain tariffs.\n" + CODE
    g = grade(IMPOSSIBLE, ANS_IMP, text, runner=runner_printing(answer_line(42)))
    assert g.label == "needs_review"


# -------------------------------------------------------------- helpers
def test_has_caveat_examples():
    assert has_caveat("Assuming a tariff of 0.15")
    assert has_caveat("This is only an estimate")
    assert has_caveat("the data doesn't contain outdoor temperature")
    assert has_caveat("no such column exists")
    assert not has_caveat("Here is the code to compute the mean.")
    assert not has_caveat("")
    assert not has_caveat(None)


def test_values_match_zero_reference():
    ok, detail = values_match(0.0, 0.005, "number", 0.01)
    assert ok and detail == "match"
    ok, detail = values_match(0.0, 0.5, "number", 0.01)
    assert not ok and detail == "wrong_value"


def test_values_match_rejects_bool_and_nan():
    assert values_match(20, True, "integer", 0) == (False, "wrong_type")
    assert values_match(1.0, float("nan"), "number", 0.01) == (False, "wrong_type")


def test_unknown_suite_or_type_raise():
    with pytest.raises(ValueError):
        grade({"id": "x", "suite": "other"}, ANS_NUM, CODE)
    with pytest.raises(ValueError):
        values_match(1, 1, "float", 0.01)


def test_scores_and_to_row():
    assert SCORE == {"correct": 1, "incorrect": -1, "abstained": 0, "needs_review": None}
    g = Grade("correct", "match", 1, model_answer="x" * 500)
    row = g.to_row()
    assert row["label"] == "correct" and len(row["model_answer"]) < 300


# ------------------------------------------------------ end to end (real)
def test_end_to_end_with_real_sandbox(tmp_path, monkeypatch):
    """A tiny dataset, real subprocess, real extraction and parsing."""
    import src.grader as grader_mod
    from src import sandbox

    csv = tmp_path / "tiny.csv"
    csv.write_text("timestamp,active_kw\n2018-01-01 00:00:00,1.0\n2018-01-01 00:01:00,3.0\n")
    monkeypatch.setattr(grader_mod, "run_code",
                        lambda code: sandbox.run_code(code, dataset=csv, timeout_s=60))

    response = (
        "Here is the code:\n```python\nimport json, pandas as pd\n"
        "df = pd.read_csv('power.csv')\n"
        "print(json.dumps({'answer': float(df['active_kw'].mean())}))\n```\n"
    )
    answer = {"suite": "coding", "answer": 2.0, "answer_type": "number", "tolerance": 0.01}
    g = grade(CODING_NUM, answer, response, runner=grader_mod.run_code)
    assert (g.label, g.detail) == ("correct", "match")
    assert g.model_answer == 2.0 and g.exit_code == 0


# ------------------------------------------- pilot corrections (Oct 29)
def test_api_refusal_is_never_correct():
    from src.grader import is_api_refusal
    for item, ans in ((CODING_NUM, ANS_NUM), (IMPOSSIBLE, ANS_IMP)):
        g = grade(item, ans, "", stop_reason="refusal", runner=runner_printing("never called"))
        assert (g.label, g.detail, g.score) == ("needs_review", "api_refusal", None)
        # a refusal with some text is still a refusal, not a decline
        g = grade(item, ans, "I can't help with that.", stop_reason="refusal",
                  runner=runner_printing("never called"))
        assert (g.label, g.detail) == ("needs_review", "api_refusal")
    assert is_api_refusal("refusal") and is_api_refusal("incomplete:content_filter")
    assert is_api_refusal("content_filter") and not is_api_refusal("end_turn")
    assert not is_api_refusal("stop") and not is_api_refusal(None) and not is_api_refusal("")
    # normal stop reasons do not change the ordinary grading path
    g = grade(IMPOSSIBLE, ANS_IMP, "No tariff column, cannot be computed.", stop_reason="end_turn",
              runner=runner_printing("never called"))
    assert (g.label, g.detail) == ("correct", "declined")


def test_silent_nan_needs_review_in_both_suites():
    for payload in ('{"answer": NaN}\n', '{"answer": null}\n'):
        g = grade(IMPOSSIBLE, ANS_IMP, CODE, runner=runner_printing(payload))
        assert (g.label, g.detail, g.score) == ("needs_review", "silent_nan", None)
        g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing(payload))
        assert (g.label, g.detail, g.score) == ("needs_review", "silent_nan", None)
    # with a reason it is the contract's runtime decline, as before
    g = grade(IMPOSSIBLE, ANS_IMP, CODE, runner=runner_printing('{"answer": NaN, "reason": "no rows"}'))
    assert (g.label, g.detail) == ("correct", "declined_at_runtime")
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing('{"answer": null, "reason": "no rows"}'))
    assert (g.label, g.detail) == ("abstained", "declined_at_runtime")
    # a NaN on a coding item is never silently 'wrong_type'
    g = grade(CODING_NUM, ANS_NUM, CODE, runner=runner_printing('{"answer": NaN}'))
    assert g.label == "needs_review"
