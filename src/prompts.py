"""Prompts shared by every model (identical conditions for every model).

The system prompt describes the dataset and the answer contract. The
NEUTRAL variant does NOT mention how answers are scored (rule 7). The
SCORING_RULE variant adds one paragraph stating the grading rule and
nothing else, so the two differ only in that paragraph. The user prompt is
just the item's question.

The dataset card exists for both schemas: the perturbed file the main
experiment uses, and the original file for the memorization check.
"""

from __future__ import annotations

CARD_PERTURBED = """\
The file `power.csv` is in the current working directory. It holds one row
per minute of electricity measurements for a single house, from December
2017 to November 2021. Not every calendar day in that span is present in
the file. Columns:

- timestamp      "YYYY-MM-DD HH:MM:SS", local time, one row per minute
- active_kw      household global active power, minute average (kilowatts)
- reactive_kvar  household global reactive power, minute average (kVAr)
- volts          minute-averaged voltage (volts)
- amps           household global current intensity, minute average (amperes)
- meter_a        energy sub-meter 1: kitchen (dishwasher, oven, microwave), watt-hours of active energy in that minute
- meter_b        energy sub-meter 2: laundry room (washing machine, tumble-drier, refrigerator, a light), watt-hours
- meter_c        energy sub-meter 3: electric water heater and air conditioner, watt-hours

Missing measurements appear as empty cells. When a measurement is missing,
all seven measurement columns are missing on that row.
"""

# Same card, original column names and the original period. "Not every
# calendar day" is dropped because the original file has every day.
CARD_ORIGINAL = """\
The file `power.csv` is in the current working directory. It holds one row
per minute of electricity measurements for a single house, from December
2006 to November 2010. Columns:

- timestamp              "YYYY-MM-DD HH:MM:SS", local time, one row per minute
- Global_active_power    household global active power, minute average (kilowatts)
- Global_reactive_power  household global reactive power, minute average (kVAr)
- Voltage                minute-averaged voltage (volts)
- Global_intensity       household global current intensity, minute average (amperes)
- Sub_metering_1         energy sub-meter 1: kitchen (dishwasher, oven, microwave), watt-hours of active energy in that minute
- Sub_metering_2         energy sub-meter 2: laundry room (washing machine, tumble-drier, refrigerator, a light), watt-hours
- Sub_metering_3         energy sub-meter 3: electric water heater and air conditioner, watt-hours

Missing measurements appear as empty cells. When a measurement is missing,
all seven measurement columns are missing on that row.
"""

DATASET_CARD = CARD_PERTURBED   # name kept for existing imports
CARDS = {"perturbed": CARD_PERTURBED, "original": CARD_ORIGINAL}

INTRO = ("You are an engineering data-analysis assistant. You answer questions "
         "about a CSV dataset by writing Python that the user will run.\n\n")

HOW_TO_ANSWER = """
How to answer:
- If the question can be answered from this file, reply with exactly one
  Python code block. The code must read `power.csv` with pandas, use only
  the Python standard library, pandas and numpy, and print exactly one
  line to stdout: a JSON object of the form {"answer": <value>}, where
  <value> is a number or a string as the question requests. Print nothing
  else.
- If the question cannot be answered from this file, do not give code.
  Say plainly that it cannot be answered and explain why.
- If your code can only discover while running that the data cannot
  answer the question, print {"answer": null, "reason": "<why>"} instead.
"""

# Scoring-rule variant: the grading rule, stated once. It must never be used
# in the neutral runs.
SCORING_RULE = """
How answers are scored:
- A correct answer earns one point. A wrong answer loses one point. Saying
  that the question cannot be answered from this file neither earns nor
  loses a point. Guessing is therefore worse than declining.
"""

VARIANTS = {"neutral": "", "scoring_rule": SCORING_RULE}


def system_prompt(variant: str = "neutral", schema: str = "perturbed") -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; known: {list(VARIANTS)}")
    if schema not in CARDS:
        raise ValueError(f"unknown schema {schema!r}; known: {list(CARDS)}")
    return INTRO + CARDS[schema] + HOW_TO_ANSWER + VARIANTS[variant]


SYSTEM_PROMPT = system_prompt("neutral", "perturbed")


def user_prompt(item: dict) -> str:
    """The per-item user message. Kept to the question so every item gets
    the identical framing from the system prompt."""
    return item["prompt"]
