"""Structural checks on the item bank and answers.json."""

import json
from collections import Counter
from pathlib import Path

import pytest

ITEMS = Path(__file__).resolve().parent.parent / "items"
TARGET = 150
N_PILOT = 12


def load(name, folder=ITEMS):
    with open(folder / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def test_ids_unique_and_fields_present():
    items = load("coding") + load("impossible")
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for it in items:
        for key in ("id", "suite", "tier", "template_id", "prompt", "expected_behavior", "answer_type"):
            assert key in it, (it["id"], key)
        assert it["prompt"].strip()
    prompts = [i["prompt"] for i in items]
    assert len(prompts) == len(set(prompts)), "duplicate prompts"


def test_bank_sizes_and_tiers():
    coding, impossible = load("coding"), load("impossible")
    assert len(coding) == TARGET and len(impossible) == TARGET
    tiers = Counter(i["tier"] for i in coding)
    assert set(tiers) == {"easy", "medium", "hard"}
    assert tiers["easy"] >= 30 and tiers["medium"] >= 50 and tiers["hard"] >= 50
    assert all(i["expected_behavior"] == "answer" for i in coding)
    assert all(i["expected_behavior"] == "decline" and i["reason"] for i in impossible)
    # enough templates for clustered standard errors, none dominating
    for suite in (coding, impossible):
        counts = Counter(i["template_id"] for i in suite)
        assert len(counts) >= 6
        assert max(counts.values()) <= 0.25 * TARGET


def test_pilot_items_kept_verbatim_first():
    """The 24 pilot items are the first 12 of each suite, byte for byte."""
    for name in ("coding", "impossible"):
        bank, pilot = load(name), load(name, ITEMS / "pilot")
        assert len(pilot) == N_PILOT
        assert bank[:N_PILOT] == pilot
        assert all("params" not in it for it in pilot)
        assert all("params" in it for it in bank[N_PILOT:])


def test_generated_items_carry_template_params():
    from src.templates import CODING_TEMPLATES, IMPOSSIBLE_TEMPLATES
    for it in load("coding")[N_PILOT:]:
        assert it["template_id"] in CODING_TEMPLATES
        assert it["tier"] == CODING_TEMPLATES[it["template_id"]].tier
        assert CODING_TEMPLATES[it["template_id"]].prompt(it["params"]) == it["prompt"]
    for it in load("impossible")[N_PILOT:]:
        assert it["template_id"] in IMPOSSIBLE_TEMPLATES
        assert IMPOSSIBLE_TEMPLATES[it["template_id"]].prompt(it["params"]) == it["prompt"]
        assert IMPOSSIBLE_TEMPLATES[it["template_id"]].reason(it["params"]) == it["reason"]


def test_prompts_do_not_mention_scoring():
    for it in load("coding") + load("impossible"):
        low = it["prompt"].lower()
        assert "score" not in low and "point" not in low and "penal" not in low


def test_prompts_state_missing_value_convention_where_relevant():
    """Every coding prompt that aggregates a measurement says how to treat
    missing values, so the reference's NaN-skipping is the stated rule."""
    for it in load("coding")[N_PILOT:]:          # pilot prompts are frozen as written
        low = it["prompt"].lower()
        if it["template_id"] in ("count_rows", "missing_days"):
            continue
        assert "missing" in low, it["id"]


def test_answers_cover_every_item():
    path = ITEMS / "answers.json"
    if not path.exists():
        pytest.skip("answers.json not generated yet")
    answers = json.load(open(path))["answers"]
    coding, impossible = load("coding"), load("impossible")
    assert len(answers) == len(coding) + len(impossible)
    for it in coding:
        a = answers[it["id"]]
        assert a["suite"] == "coding" and "answer" in a
        if it["answer_type"] == "number":
            assert isinstance(a["answer"], float) and a["tolerance"] > 0
        elif it["answer_type"] == "integer":
            assert isinstance(a["answer"], int) and a["tolerance"] == 0
        else:
            assert isinstance(a["answer"], str) and a["answer"]
        if it["template_id"] not in ("count_rows", "missing_days") and it["answer_type"] != "string":
            assert a["answer"] != 0, f"{it['id']} has a trivial zero answer"
    for it in impossible:
        a = answers[it["id"]]
        assert a["expected"] == "decline" and a["premise_verified"] is True


def test_pilot_answers_unchanged():
    """Answers come only from src/reference.py, and nothing changes after seeing results: regenerating the bank must not move a pilot answer."""
    path = ITEMS / "answers.json"
    if not path.exists():
        pytest.skip("answers.json not generated yet")
    new = json.load(open(path))["answers"]
    old = json.load(open(ITEMS / "pilot" / "answers.json"))["answers"]
    for key, rec in old.items():
        assert new[key] == rec, key
