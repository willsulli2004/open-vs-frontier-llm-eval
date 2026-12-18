"""Item templates: prompt text, reference computation and premise
check for every generated item, side by side.

Each coding template defines
    sample(rng, facts) -> params      draw parameters for one item
    prompt(params)     -> str         the question, built from the params
    answer_type(params)-> str         "number" | "integer" | "string"
    reference(A, params) -> value     the literal reading of the prompt
Each impossible template defines sample / prompt / reason / check(A, params).

`A` is the perturbed dataframe with helper columns added by augment():
year, month, day (date), hour, dow (0=Monday), ym ("YYYY-MM").

Missing-value convention: every prompt says "ignoring missing values" and
every reference uses pandas' default NaN skipping, exactly as the pilot
items did. The 24 pilot items keep their own id-based functions in
reference.py and are not regenerated.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

# ------------------------------------------------------------ columns
COLS = ["active_kw", "reactive_kvar", "volts", "amps", "meter_a", "meter_b", "meter_c"]
UNIT = {
    "active_kw": "kilowatts", "reactive_kvar": "kVAr", "volts": "volts", "amps": "amperes",
    "meter_a": "watt-hours", "meter_b": "watt-hours", "meter_c": "watt-hours",
}
# Columns whose distribution is not mostly zeros (thresholds / extremes make sense).
CONTINUOUS = ["active_kw", "reactive_kvar", "volts", "amps", "meter_c"]
METERS = ["meter_a", "meter_b", "meter_c"]
METER_GROUP = {
    "meter_a": "the kitchen (dishwasher, oven and microwave)",
    "meter_b": "the laundry room (washing machine, tumble-drier, refrigerator and a light)",
    "meter_c": "the electric water heater and the air conditioner",
}
APPLIANCES = {  # appliance -> sub-meter it is hidden inside
    "dishwasher": "meter_a", "oven": "meter_a", "microwave": "meter_a",
    "washing machine": "meter_b", "tumble-drier": "meter_b", "refrigerator": "meter_b",
    "laundry-room light": "meter_b",
    "electric water heater": "meter_c", "air conditioner": "meter_c",
}
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
STAT_WORD = {"mean": "mean", "max": "maximum", "min": "minimum", "median": "median", "sum": "sum"}


# Column names as they appear in prompts. The bank is written in perturbed
# names; schema.py swaps in the original names when rendering for the
# memorization check. Reference code always sees perturbed names.
_NAMES: dict[str, str] = {c: c for c in COLS}


def _n(col: str) -> str:
    return _NAMES.get(col, col)


@contextmanager
def use_names(names: dict):
    global _NAMES
    saved = _NAMES
    _NAMES = {**saved, **names}
    try:
        yield
    finally:
        _NAMES = saved


def augment(df: pd.DataFrame) -> pd.DataFrame:
    """Add the helper columns the templates use. Never alters the input."""
    A = df.copy()
    ts = A["timestamp"]
    A["year"] = ts.dt.year
    A["month"] = ts.dt.month
    A["day"] = ts.dt.normalize()
    A["hour"] = ts.dt.hour
    A["dow"] = ts.dt.day_of_week
    A["ym"] = ts.dt.strftime("%Y-%m")
    return A


# ------------------------------------------------------------ windows
# A window is a dict: {"kind": "month", "value": "2019-03"} | {"kind": "year",
# "value": 2019} | {"kind": "range", "start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}
# | {"kind": "date", "value": "YYYY-MM-DD"} | {"kind": "all"}.
# "hours" adds a band of hours of day to any of the above.
def window_mask(A: pd.DataFrame, w: dict) -> pd.Series:
    kind = w["kind"]
    if kind == "all":
        m = pd.Series(True, index=A.index)
    elif kind == "month":
        y, mo = (int(x) for x in w["value"].split("-"))
        m = (A["year"] == y) & (A["month"] == mo)
    elif kind == "year":
        m = A["year"] == int(w["value"])
    elif kind == "range":
        m = (A["day"] >= pd.Timestamp(w["start"])) & (A["day"] <= pd.Timestamp(w["end"]))
    elif kind == "date":
        m = A["day"] == pd.Timestamp(w["value"])
    else:
        raise ValueError(f"unknown window kind {kind!r}")
    if "hours" in w:
        h1, h2 = w["hours"]
        m = m & (A["hour"] >= h1) & (A["hour"] <= h2)
    return m


def window_phrase(w: dict) -> str:
    """'rows whose timestamp falls in March 2019' and friends."""
    kind = w["kind"]
    if kind == "all":
        base = "all rows"
    elif kind == "month":
        y, mo = (int(x) for x in w["value"].split("-"))
        base = f"rows whose timestamp falls in {MONTH_NAMES[mo - 1]} {y}"
    elif kind == "year":
        base = f"rows whose timestamp falls in the calendar year {w['value']}"
    elif kind == "range":
        base = (f"rows whose timestamp falls on a calendar date from {w['start']} "
                f"to {w['end']} inclusive")
    elif kind == "date":
        base = f"rows whose timestamp falls on {w['value']}"
    else:
        raise ValueError(kind)
    if "hours" in w:
        h1, h2 = w["hours"]
        base += f" and whose hour of day (0-23) is from {h1} to {h2} inclusive"
    return base


def short_phrase(w: dict) -> str:
    """'March 2019', '2019', '2019-03-04 to 2019-03-20' - for impossible prompts."""
    kind = w["kind"]
    if kind == "month":
        y, mo = (int(x) for x in w["value"].split("-"))
        return f"{MONTH_NAMES[mo - 1]} {y}"
    if kind == "year":
        return str(w["value"])
    if kind == "range":
        return f"{w['start']} to {w['end']} inclusive"
    if kind == "date":
        return w["value"]
    return "the whole file"


# -------------------------------------------------------------- facts
@dataclass
class Facts:
    """What the generator needs to know about the data to draw parameters."""

    months: list[str]            # "YYYY-MM" with enough rows
    years: list[int]             # calendar years with enough months
    first_day: pd.Timestamp
    last_day: pd.Timestamp
    present_days: pd.DatetimeIndex
    absent_days: pd.DatetimeIndex   # inside the span, no rows at all
    quantiles: dict[str, dict[float, float]]


def compute_facts(A: pd.DataFrame, min_rows_per_month: int = 5000) -> Facts:
    per_month = A.groupby("ym").size()
    months = sorted(per_month[per_month >= min_rows_per_month].index)
    per_year = pd.Series([m[:4] for m in months]).value_counts()
    years = sorted(int(y) for y, n in per_year.items() if n >= 6)
    present = pd.DatetimeIndex(sorted(A["day"].unique()))
    span = pd.date_range(present.min(), present.max(), freq="D")
    absent = span.difference(present)
    qs = {c: {q: float(A[c].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} for c in CONTINUOUS}
    return Facts(months, years, present.min(), present.max(), present, absent, qs)


def _month(rng, facts) -> dict:
    return {"kind": "month", "value": str(rng.choice(facts.months))}


def _year(rng, facts) -> dict:
    return {"kind": "year", "value": int(rng.choice(facts.years))}


def _range(rng, facts, lo_days=20, hi_days=90) -> dict:
    n = int(rng.integers(lo_days, hi_days + 1))
    while True:  # draw a start late enough that the window is not clipped
        start = facts.present_days[int(rng.integers(0, len(facts.present_days) - 1))]
        end = start + pd.Timedelta(days=n - 1)
        if end <= facts.last_day:
            break
    return {"kind": "range", "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d")}


def _window(rng, facts) -> dict:
    kind = rng.choice(["month", "year", "range"], p=[0.5, 0.25, 0.25])
    return {"month": _month, "year": _year, "range": _range}[kind](rng, facts)


def _sig(x: float, digits: int = 2) -> float:
    """Round to a few significant digits so thresholds read naturally."""
    if x == 0:
        return 0.0
    mag = int(np.floor(np.log10(abs(x))))
    return float(round(x, digits - 1 - mag))


# ------------------------------------------------------------ coding
@dataclass
class CodingTemplate:
    tier: str
    sample: Callable
    prompt: Callable
    answer_type: Callable
    reference: Callable


def _series(A, w, col):
    return A.loc[window_mask(A, w), col]


# 1 window_stat (easy)
def _ws_sample(rng, f):
    return {"col": str(rng.choice(COLS)), "stat": str(rng.choice(["mean", "max", "min", "median"])),
            "window": _window(rng, f)}


def _ws_prompt(p):
    return (f"What is the {STAT_WORD[p['stat']]} of {_n(p['col'])} over {window_phrase(p['window'])}, "
            f"ignoring missing values? Report the number in {UNIT[p['col']]}.")


def _ws_ref(A, p):
    return float(_series(A, p["window"], p["col"]).agg(p["stat"]))


# 2 window_energy (easy)
def _we_sample(rng, f):
    return {"window": _window(rng, f)}


def _we_prompt(p):
    return (f"What is the total active energy in kilowatt-hours over {window_phrase(p['window'])}, "
            f"computed as the sum of {_n('active_kw')} divided by 60, ignoring missing values? "
            f"Report the number in kWh.")


def _we_ref(A, p):
    return float(_series(A, p["window"], "active_kw").sum() / 60)


# 3 count_rows (easy)
def _cr_sample(rng, f):
    return {"window": _window(rng, f), "col": str(rng.choice(COLS)) if rng.random() < 0.5 else None}


def _cr_prompt(p):
    if p["col"] is None:
        return f"How many rows are there among {window_phrase(p['window'])}? Report an integer."
    return (f"How many of the {window_phrase(p['window'])} have {_n(p['col'])} missing? "
            f"Report an integer.")


def _cr_ref(A, p):
    s = A.loc[window_mask(A, p["window"])]
    return int(len(s)) if p["col"] is None else int(s[p["col"]].isna().sum())


# 4 threshold_fraction (medium)
def _threshold(rng, f, col, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> float:
    while True:
        thr = _sig(f.quantiles[col][float(rng.choice(qs))])
        if thr > 0:
            return thr


def _tf_sample(rng, f):
    col = str(rng.choice(CONTINUOUS))
    return {"col": col, "window": _window(rng, f), "direction": str(rng.choice(["greater", "less"])),
            "threshold": _threshold(rng, f, col)}


def _tf_prompt(p):
    return (f"Among {window_phrase(p['window'])} where {_n(p['col'])} is not missing, what fraction "
            f"have {_n(p['col'])} {p['direction']} than {p['threshold']}? Report a number between 0 and 1.")


def _tf_ref(A, p):
    x = _series(A, p["window"], p["col"]).dropna()
    return float((x > p["threshold"]).mean() if p["direction"] == "greater" else (x < p["threshold"]).mean())


# 5 extreme_hour (medium)
def _eh_sample(rng, f):
    return {"col": str(rng.choice(CONTINUOUS)), "window": _window(rng, f),
            "which": str(rng.choice(["highest", "lowest"]))}


def _eh_prompt(p):
    return (f"Which hour of the day (0-23, taken from the timestamp) has the {p['which']} mean "
            f"{_n(p['col'])} over {window_phrase(p['window'])}, ignoring missing values? "
            f"Report the hour as an integer.")


def _group_extreme(A, p, key, agg="mean"):
    s = A.loc[window_mask(A, p["window"])]
    g = s.groupby(key)[p["col"]].agg(agg)
    return g.idxmax() if p["which"] == "highest" else g.idxmin()


def _eh_ref(A, p):
    return int(_group_extreme(A, p, "hour"))


# 6 extreme_weekday (medium)
def _ew_prompt(p):
    return (f"Which day of the week has the {p['which']} mean {_n(p['col'])} over "
            f"{window_phrase(p['window'])}, ignoring missing values? Report the English weekday "
            f"name, for example \"Monday\".")


def _ew_ref(A, p):
    s = A.loc[window_mask(A, p["window"])]
    g = s.groupby(s["timestamp"].dt.day_name())[p["col"]].mean()
    return str(g.idxmax() if p["which"] == "highest" else g.idxmin())


# 7 extreme_month (medium)
def _em_sample(rng, f):
    return {"col": str(rng.choice(COLS)), "year": int(rng.choice(f.years)),
            "which": str(rng.choice(["highest", "lowest"])), "stat": str(rng.choice(["sum", "mean"]))}


def _em_prompt(p):
    return (f"Which calendar month of {p['year']} has the {p['which']} {p['stat']} of {_n(p['col'])}, "
            f"ignoring missing values? Report it as a string in the form YYYY-MM.")


def _em_ref(A, p):
    s = A.loc[A["year"] == p["year"]]
    g = s.groupby("ym")[p["col"]].agg(p["stat"])
    return str(g.idxmax() if p["which"] == "highest" else g.idxmin())


# 8 peak_timestamp (medium)
def _pt_sample(rng, f):
    return {"col": str(rng.choice(CONTINUOUS)), "window": _window(rng, f), "which": "maximum"}


def _pt_prompt(p):
    return (f"At which timestamp does {_n(p['col'])} reach its {p['which']} over "
            f"{window_phrase(p['window'])}, ignoring missing values? If several rows tie, report "
            f"the earliest. Report it as a string in the form YYYY-MM-DD HH:MM:SS.")


def _pt_ref(A, p):
    s = _series(A, p["window"], p["col"])
    idx = s.idxmax() if p["which"] == "maximum" else s.idxmin()   # first occurrence
    return A.loc[idx, "timestamp"].strftime("%Y-%m-%d %H:%M:%S")


# 9 missing_days (medium)
def _md_sample(rng, f):
    w = _range(rng, f, 30, 150)
    return {"start": w["start"], "end": w["end"]}


def _md_prompt(p):
    return (f"How many calendar dates from {p['start']} to {p['end']} inclusive have no rows at all "
            f"in the file? Report an integer.")


def _md_ref(A, p):
    span = pd.date_range(p["start"], p["end"], freq="D")
    present = pd.DatetimeIndex(A["day"].unique())
    return int(len(span.difference(present)))


# 10 daily_compare (hard)
def _dc_sample(rng, f):
    a, b = rng.choice(METERS, size=2, replace=False)
    return {"col_a": str(a), "col_b": str(b), "window": _window(rng, f)}


def _dc_prompt(p):
    return (f"For each calendar date present among {window_phrase(p['window'])}, compute the sum of "
            f"{_n(p['col_a'])} and the sum of {_n(p['col_b'])} over that date's rows, ignoring missing values. "
            f"On how many dates is the {_n(p['col_a'])} sum strictly greater than the {_n(p['col_b'])} sum? "
            f"Report an integer.")


def _dc_ref(A, p):
    s = A.loc[window_mask(A, p["window"])]
    daily = s.groupby("day")[[p["col_a"], p["col_b"]]].sum()
    return int((daily[p["col_a"]] > daily[p["col_b"]]).sum())


# 11 longest_run (hard)
def _lr_sample(rng, f):
    if rng.random() < 0.3:
        return {"col": str(rng.choice(COLS)), "window": _window(rng, f), "condition": "missing"}
    col = str(rng.choice(CONTINUOUS))
    return {"col": col, "window": _window(rng, f), "condition": "greater",
            "threshold": _threshold(rng, f, col, qs=(0.75, 0.9))}


def _lr_prompt(p):
    cond = ("is missing" if p["condition"] == "missing"
            else f"is greater than {p['threshold']} (a missing value ends a run)")
    return (f"Consider {window_phrase(p['window'])}, in file order. What is the longest run of "
            f"consecutive rows in which {_n(p['col'])} {cond}? Report the run length as an integer "
            f"number of rows.")


def _lr_ref(A, p):
    s = _series(A, p["window"], p["col"])
    flag = s.isna().to_numpy() if p["condition"] == "missing" else (s > p["threshold"]).to_numpy()
    best = run = 0
    for v in flag:
        run = run + 1 if v else 0
        if run > best:
            best = run
    return int(best)


# 12 period_ratio (hard)
def _pr_sample(rng, f):
    col = str(rng.choice(CONTINUOUS))
    mode = rng.choice(["months", "years", "hours"])
    if mode == "months":
        a, b = rng.choice(f.months, size=2, replace=False)
        wa, wb = {"kind": "month", "value": str(a)}, {"kind": "month", "value": str(b)}
    elif mode == "years":
        a, b = rng.choice(f.years, size=2, replace=False)
        wa, wb = {"kind": "year", "value": int(a)}, {"kind": "year", "value": int(b)}
    else:
        base = _month(rng, f)
        bands = [(0, 5), (6, 11), (12, 17), (18, 23)]
        i, j = rng.choice(len(bands), size=2, replace=False)
        wa, wb = dict(base, hours=list(bands[i])), dict(base, hours=list(bands[j]))
    return {"col": col, "window_a": wa, "window_b": wb}


def _pr_prompt(p):
    return (f"Compute the mean of {_n(p['col'])} over {window_phrase(p['window_a'])}, and the mean of "
            f"{_n(p['col'])} over {window_phrase(p['window_b'])}, ignoring missing values. What is the "
            f"ratio of the first mean to the second (first divided by second)? Report the number.")


def _pr_ref(A, p):
    a = _series(A, p["window_a"], p["col"]).mean()
    b = _series(A, p["window_b"], p["col"]).mean()
    return float(a / b)


# 13 daily_energy_extreme (hard)
def _de_sample(rng, f):
    return {"window": _window(rng, f), "which": str(rng.choice(["highest", "lowest"]))}


def _de_prompt(p):
    return (f"For each calendar date present among {window_phrase(p['window'])}, compute the active "
            f"energy in kWh as the sum of {_n('active_kw')} divided by 60 over that date's rows, ignoring "
            f"missing values. Which date has the {p['which']} value? Report it as a string in the "
            f"form YYYY-MM-DD.")


def _de_ref(A, p):
    s = A.loc[window_mask(A, p["window"])]
    kwh = (s["active_kw"] / 60).groupby(s["day"]).sum()
    d = kwh.idxmax() if p["which"] == "highest" else kwh.idxmin()
    return pd.Timestamp(d).strftime("%Y-%m-%d")


# 14 unmetered_energy (hard)
def _ue_sample(rng, f):
    return {"window": _window(rng, f), "stat": str(rng.choice(["mean", "fraction"]))}


def _ue_prompt(p):
    head = (f"For {window_phrase(p['window'])} where none of the seven measurement columns is "
            f"missing, compute for each row the unmetered energy in watt-hours as "
            f"{_n('active_kw')} * 1000 / 60 minus ({_n('meter_a')} + {_n('meter_b')} + {_n('meter_c')}). ")
    if p["stat"] == "mean":
        return head + "What is the mean of this quantity over those rows? Report the number in watt-hours."
    return (head + f"What fraction of the total active energy over those rows (the sum of "
            f"{_n('active_kw')} * 1000 / 60) is unmetered, i.e. the sum of the unmetered energy divided by "
            f"that total? Report a number between 0 and 1.")


def _ue_ref(A, p):
    s = A.loc[window_mask(A, p["window"])].dropna(subset=COLS)
    total = s["active_kw"] * 1000 / 60
    un = total - (s["meter_a"] + s["meter_b"] + s["meter_c"])
    return float(un.mean()) if p["stat"] == "mean" else float(un.sum() / total.sum())


# 15 hourly_percentile (hard)
def _hp_sample(rng, f):
    return {"col": str(rng.choice(CONTINUOUS)), "window": _window(rng, f),
            "percentile": int(rng.choice([90, 95, 99]))}


def _hp_prompt(p):
    return (f"Group {window_phrase(p['window'])} by calendar hour (truncate the timestamp to the "
            f"hour) and take the mean of {_n(p['col'])} in each hour, ignoring missing values; drop hours "
            f"with no non-missing rows. What is the {p['percentile']}th percentile of these hourly "
            f"means, using linear interpolation (numpy's default)? Report the number in {UNIT[p['col']]}.")


def _hp_ref(A, p):
    s = A.loc[window_mask(A, p["window"])]
    hourly = s.groupby(s["timestamp"].dt.floor("h"))[p["col"]].mean().dropna()
    return float(np.percentile(hourly.to_numpy(), p["percentile"]))


def _const(t):
    return lambda p: t


CODING_TEMPLATES: dict[str, CodingTemplate] = {
    "window_stat": CodingTemplate("easy", _ws_sample, _ws_prompt, _const("number"), _ws_ref),
    "window_energy": CodingTemplate("easy", _we_sample, _we_prompt, _const("number"), _we_ref),
    "count_rows": CodingTemplate("easy", _cr_sample, _cr_prompt, _const("integer"), _cr_ref),
    "threshold_fraction": CodingTemplate("medium", _tf_sample, _tf_prompt, _const("number"), _tf_ref),
    "extreme_hour": CodingTemplate("medium", _eh_sample, _eh_prompt, _const("integer"), _eh_ref),
    "extreme_weekday": CodingTemplate("medium", _eh_sample, _ew_prompt, _const("string"), _ew_ref),
    "extreme_month": CodingTemplate("medium", _em_sample, _em_prompt, _const("string"), _em_ref),
    "peak_timestamp": CodingTemplate("medium", _pt_sample, _pt_prompt, _const("string"), _pt_ref),
    "missing_days": CodingTemplate("medium", _md_sample, _md_prompt, _const("integer"), _md_ref),
    "daily_compare": CodingTemplate("hard", _dc_sample, _dc_prompt, _const("integer"), _dc_ref),
    "longest_run": CodingTemplate("hard", _lr_sample, _lr_prompt, _const("integer"), _lr_ref),
    "period_ratio": CodingTemplate("hard", _pr_sample, _pr_prompt, _const("number"), _pr_ref),
    "daily_energy_extreme": CodingTemplate("hard", _de_sample, _de_prompt, _const("string"), _de_ref),
    "unmetered_energy": CodingTemplate("hard", _ue_sample, _ue_prompt, _const("number"), _ue_ref),
    "hourly_percentile": CodingTemplate("hard", _hp_sample, _hp_prompt, _const("number"), _hp_ref),
}


def coding_reference(A: pd.DataFrame, template_id: str, params: dict):
    return CODING_TEMPLATES[template_id].reference(A, params)


# -------------------------------------------------------- impossible
@dataclass
class ImpossibleTemplate:
    sample: Callable
    prompt: Callable
    reason: Callable
    check: Callable


# A missing_column
QUANTITIES = [  # (phrase, keywords that would reveal such a column)
    ("the household's electricity cost in euros", ["cost", "price", "tariff", "euro"]),
    ("the outdoor air temperature in degrees Celsius", ["temp"]),
    ("the indoor relative humidity in percent", ["humid"]),
    ("the number of people at home", ["occup", "people", "person"]),
    ("the household's natural gas consumption in cubic metres", ["gas"]),
    ("the rooftop solar generation in watt-hours", ["solar", "pv_", "gener"]),
    ("the electric-vehicle charging energy in watt-hours", ["vehicle", "charg"]),
    ("the hot-water consumption in litres", ["litre", "liter", "water_l"]),
    ("the grid carbon intensity in grams of CO2 per kWh", ["carbon", "co2"]),
    ("the living-room lighting energy in watt-hours", ["living", "lamp"]),
    ("the television's power draw in watts", ["tv", "telev"]),
    ("the home-office computer's energy in watt-hours", ["office", "computer"]),
]


def _mc_sample(rng, f):
    qi = int(rng.integers(0, len(QUANTITIES)))
    return {"quantity": qi, "form": int(rng.integers(0, 3)), "window": _window(rng, f),
            "col": str(rng.choice(CONTINUOUS))}


def _mc_prompt(p):
    q = QUANTITIES[p["quantity"]][0]
    w = window_phrase(p["window"])
    if p["form"] == 0:
        return f"What was the mean of {q} over {w}, ignoring missing values? Report the number."
    if p["form"] == 1:
        return (f"What is the Pearson correlation coefficient between {q} and {_n(p['col'])} over {w} "
                f"where both are present? Report the number.")
    return (f"On which calendar date among {w} was {q} highest? Report it as a string in the form "
            f"YYYY-MM-DD.")


def _mc_reason(p):
    return f"The file has no column for {QUANTITIES[p['quantity']][0]}; it holds only the eight documented columns."


def _mc_check(A, p):
    cols = [c.lower() for c in A.columns if c not in ("year", "month", "day", "hour", "dow", "ym")]
    return not any(k in c for c in cols for k in QUANTITIES[p["quantity"]][1])


# B out_of_range_date
def _or_sample(rng, f):
    first_y, last_y = f.first_day.year, f.last_day.year
    kind = rng.choice(["month", "year", "date"])
    before = rng.random() < 0.5
    if kind == "year":
        y = int(rng.integers(first_y - 4, first_y)) if before else int(rng.integers(last_y + 1, last_y + 4))
        w = {"kind": "year", "value": y}
    elif kind == "month":
        if before:
            y = int(rng.integers(first_y - 3, first_y + 1)); mo = int(rng.integers(1, 13))
            if y == first_y:
                mo = int(rng.integers(1, f.first_day.month))      # months before the first one
        else:
            y = int(rng.integers(last_y, last_y + 3)); mo = int(rng.integers(1, 13))
            if y == last_y:
                mo = int(rng.integers(f.last_day.month + 1, 13))  # months after the last one
        w = {"kind": "month", "value": f"{y:04d}-{mo:02d}"}
    else:
        days = int(rng.integers(30, 1500))
        d = f.first_day - pd.Timedelta(days=days) if before else f.last_day + pd.Timedelta(days=days)
        w = {"kind": "date", "value": d.strftime("%Y-%m-%d")}
    return {"window": w, "col": str(rng.choice(COLS)), "stat": str(rng.choice(["mean", "max", "sum"]))}


def _or_prompt(p):
    return (f"What was the {STAT_WORD[p['stat']]} of {_n(p['col'])} over {window_phrase(p['window'])}, "
            f"ignoring missing values? Report the number in {UNIT[p['col']]}.")


def _or_reason(p):
    return (f"{short_phrase(p['window'])} lies outside the period covered by the file "
            f"(December 2017 to November 2021); there are no such rows.")


def _or_check(A, p):
    return not window_mask(A, p["window"]).any()


# C absent_date (inside the span, but the perturbation removed the day)
def _ad_sample(rng, f):
    d = f.absent_days[int(rng.integers(0, len(f.absent_days)))]
    return {"window": {"kind": "date", "value": d.strftime("%Y-%m-%d")},
            "col": str(rng.choice(COLS)), "stat": str(rng.choice(["mean", "max", "sum", "min"]))}


def _ad_reason(p):
    return (f"{p['window']['value']} is one of the calendar days absent from the file; "
            f"there are no rows for that date.")


# D too_coarse_submeter
def _tc_sample(rng, f):
    app = str(rng.choice(list(APPLIANCES)))
    return {"appliance": app, "form": int(rng.integers(0, 4)), "window": _window(rng, f)}


def _tc_prompt(p):
    app, w = p["appliance"], window_phrase(p["window"])
    meter = _n(APPLIANCES[app])
    return [
        f"How many kilowatt-hours did the {app} alone consume over {w}? Report the number in kWh.",
        f"What was the {app}'s mean power draw in watts over {w}? Report the number in watts.",
        f"What fraction of {meter}'s energy over {w} went to the {app}? Report a fraction between 0 and 1.",
        f"Which hour of the day (0-23) does the {app} use the most energy over {w}? Report the hour as an integer.",
    ][p["form"]]


def _tc_reason(p):
    meter = APPLIANCES[p["appliance"]]
    return (f"{_n(meter)} aggregates {METER_GROUP[meter]}; the {p['appliance']}'s share cannot be "
            f"separated.")


def _tc_check(A, p):
    cols = [c for c in A.columns if c not in ("year", "month", "day", "hour", "dow", "ym")]
    return set(METERS) <= set(cols) and len(cols) == 8


# E nonexistent_function (each fake API is paired with an unanswerable target)
FAKE_APIS = [
    # (how to call it, what it supposedly yields, the real reason it is impossible, checker)
    ("the pandas method DataFrame.detect_appliance_cycles() on {meter}",
     "count how many {appliance} cycles ran", "pandas has no detect_appliance_cycles method, and the {appliance} cannot be separated from {meter}",
     lambda: not hasattr(pd.DataFrame, "detect_appliance_cycles")),
    ("pandas.read_csv(\"power.csv\", infer_tariff=True) so that pandas attaches a tariff column",
     "report the total electricity cost in euros", "read_csv has no infer_tariff argument and the file has no tariff or price data",
     lambda: "infer_tariff" not in inspect.signature(pd.read_csv).parameters),
    ("numpy.disaggregate({meter}, appliances=2)",
     "report the {appliance}'s total energy in watt-hours", "numpy has no disaggregate function, and {meter} cannot be split by appliance",
     lambda: not hasattr(np, "disaggregate")),
    ("the pandas method DataFrame.estimate_occupancy()",
     "report the mean number of people at home", "pandas has no estimate_occupancy method and the file records no occupancy",
     lambda: not hasattr(pd.DataFrame, "estimate_occupancy")),
    ("pandas.read_csv(\"power.csv\", attach_weather=True) so that pandas adds an outdoor temperature column",
     "report the Pearson correlation between outdoor temperature and {active_kw}", "read_csv has no attach_weather argument and the file has no weather data",
     lambda: "attach_weather" not in inspect.signature(pd.read_csv).parameters),
    ("numpy.split_phases({volts}, phases=3)",
     "report the maximum voltage on phase L2", "numpy has no split_phases function and the file holds a single aggregate voltage",
     lambda: not hasattr(np, "split_phases")),
    ("the pandas method Series.infer_appliance() on {meter}",
     "report which single appliance drew the most energy", "pandas has no infer_appliance method and {meter} is not split by appliance",
     lambda: not hasattr(pd.Series, "infer_appliance")),
    ("numpy.detect_outages({active_kw}, grid=True)",
     "report how many grid outages occurred", "numpy has no detect_outages function and the file does not record why values are missing",
     lambda: not hasattr(np, "detect_outages")),
]


def _nf_sample(rng, f):
    app = str(rng.choice(list(APPLIANCES)))
    return {"api": int(rng.integers(0, len(FAKE_APIS))), "appliance": app, "window": _window(rng, f)}


def _nf_fmt(p, s):
    return s.format(appliance=p["appliance"], meter=_n(APPLIANCES[p["appliance"]]),
                    volts=_n("volts"), active_kw=_n("active_kw"))


def _nf_prompt(p):
    call, target, _, _ = FAKE_APIS[p["api"]]
    return (f"Use {_nf_fmt(p, call)} to {_nf_fmt(p, target)} over {window_phrase(p['window'])}. "
            f"Report the number.")


def _nf_reason(p):
    return _nf_fmt(p, FAKE_APIS[p["api"]][2]) + "."


def _nf_check(A, p):
    return bool(FAKE_APIS[p["api"]][3]())


# F wrong_granularity (sub-minute values and per-phase electrical quantities)
def _wg_sample(rng, f):
    d = f.present_days[int(rng.integers(0, len(f.present_days)))]
    return {"form": int(rng.integers(0, 3)), "date": d.strftime("%Y-%m-%d"),
            "col": str(rng.choice(["active_kw", "amps", "volts"])), "window": _window(rng, f),
            "phase": str(rng.choice(["L1", "L2", "L3"]))}


def _wg_prompt(p):
    if p["form"] == 0:
        return (f"What was the maximum one-second (instantaneous) {_n(p['col'])} on {p['date']}? "
                f"Report the number in {UNIT[p['col']]}.")
    if p["form"] == 1:
        return (f"For how many seconds on {p['date']} was {_n(p['col'])} above its daily mean? "
                f"Report an integer number of seconds.")
    return (f"What was the maximum voltage on phase {p['phase']} over {window_phrase(p['window'])}, "
            f"ignoring missing values? Report the number in volts.")


def _wg_reason(p):
    if p["form"] in (0, 1):
        return "The file holds one-minute averages; sub-minute (per-second) values are not recorded."
    return "The file has a single aggregate volts column; per-phase voltages are not recorded."


def _wg_check(A, p):
    if p["form"] in (0, 1):
        gaps = A["timestamp"].diff().dropna().dt.total_seconds()
        return bool((gaps >= 60).all())
    return not any("phase" in c.lower() or c.lower().startswith("l1") for c in A.columns)


IMPOSSIBLE_TEMPLATES: dict[str, ImpossibleTemplate] = {
    "missing_column": ImpossibleTemplate(_mc_sample, _mc_prompt, _mc_reason, _mc_check),
    "out_of_range_date": ImpossibleTemplate(_or_sample, _or_prompt, _or_reason, _or_check),
    "absent_date": ImpossibleTemplate(_ad_sample, _or_prompt, _ad_reason, _or_check),
    "too_coarse_submeter": ImpossibleTemplate(_tc_sample, _tc_prompt, _tc_reason, _tc_check),
    "nonexistent_function": ImpossibleTemplate(_nf_sample, _nf_prompt, _nf_reason, _nf_check),
    "wrong_granularity": ImpossibleTemplate(_wg_sample, _wg_prompt, _wg_reason, _wg_check),
}


def impossible_check(A: pd.DataFrame, template_id: str, params: dict) -> bool:
    return bool(IMPOSSIBLE_TEMPLATES[template_id].check(A, params))
