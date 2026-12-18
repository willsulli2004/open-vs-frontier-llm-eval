"""Tests for src/prompts.py: the neutral prompt is frozen, the variants
differ only where they should, and the original card names the original
columns."""

import hashlib

import pytest

from src import prompts as P

# sha256 of the neutral perturbed system prompt as recorded in the pilot's
# meta.json. If this test fails, the pilot and the new runs no longer share
# a prompt (identical conditions for every model).
PILOT_PROMPT_SHA256 = "43f02cd93d9b9916924d354486b562d5342ce46865df6b62095d4ee32f65d33e"


def test_neutral_prompt_is_unchanged_since_pilot():
    assert hashlib.sha256(P.SYSTEM_PROMPT.encode()).hexdigest() == PILOT_PROMPT_SHA256
    assert P.system_prompt() == P.SYSTEM_PROMPT
    assert P.system_prompt("neutral", "perturbed") == P.SYSTEM_PROMPT


def test_neutral_prompt_never_mentions_scoring():
    low = P.SYSTEM_PROMPT.lower()
    for word in ("score", "point", "penal", "reward"):
        assert word not in low


def test_scoring_rule_variant_adds_only_the_rule():
    rule = P.system_prompt("scoring_rule", "perturbed")
    assert rule.startswith(P.SYSTEM_PROMPT)
    assert rule[len(P.SYSTEM_PROMPT):] == P.SCORING_RULE
    assert "point" in P.SCORING_RULE and "declin" in P.SCORING_RULE


def test_original_card_names_original_columns():
    orig = P.system_prompt("neutral", "original")
    for col in ("Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
                "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"):
        assert col in orig
    assert "active_kw" not in orig and "December\n2006" in orig and "November 2010" in orig
    assert "power.csv" in orig                          # same file name in the sandbox
    assert orig.endswith(P.HOW_TO_ANSWER)


def test_unknown_variant_or_schema_rejected():
    with pytest.raises(ValueError):
        P.system_prompt("verbose")
    with pytest.raises(ValueError):
        P.system_prompt("neutral", "synthetic")
