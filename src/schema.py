"""Render items under a dataset schema.

The item bank is written against the PERTURBED file: neutral column names
(active_kw, meter_a, ...) and dates shifted by `date_offset_days`. To ask
the same question of the ORIGINAL file (Global_active_power, 2006-2010),
an item's parameters are translated and its prompt re-rendered:

  - column names map back through the inverse of perturbation.json's
    column_map;
  - every date is shifted back by the offset. A perturbed calendar month
    or year becomes an explicit date range in original time, because the
    offset is not a whole number of months. The set of rows is identical;
    only the wording of the window changes;
  - hour-of-day bands are unchanged (the offset is a whole number of days).

References for the original schema are computed by the same template
code on the original data with its columns renamed to the perturbed
names, so the computation is literally the same function.

Which items are eligible (`eligible_for_original`):
  - templates that group by calendar month (extreme_month, pilot c06) are
    not, since perturbed months are not calendar months in original time;
  - absent_date items and missing_days items are not: the original file
    has every day, so those questions change meaning;
  - pilot items whose prompt names a year are not (no clean translation);
  - the rest are.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import ORIGINAL_CSV, PERTURBATION_JSON, PERTURBED_CSV
from src.templates import CODING_TEMPLATES, COLS, IMPOSSIBLE_TEMPLATES, use_names

INELIGIBLE_TEMPLATES = {"extreme_month", "missing_days", "absent_date", "groupby_extreme_month"}
INELIGIBLE_PILOT_IDS = {"c06", "i06"}   # calendar month; absent date


@dataclass(frozen=True)
class Schema:
    name: str                       # "perturbed" | "original"
    csv_path: Path                  # the file the sandbox sees as power.csv
    names: dict                     # perturbed column name -> displayed name
    offset_days: int                # subtract from perturbed dates to get displayed dates
    first_label: str = ""           # for the dataset card
    last_label: str = ""

    @property
    def inverse(self) -> dict:
        return {v: k for k, v in self.names.items()}


PERTURBED = Schema("perturbed", PERTURBED_CSV, {c: c for c in COLS}, 0,
                   "December 2017", "November 2021")


def original_schema(perturbation_json: Path = PERTURBATION_JSON) -> Schema:
    info = json.loads(Path(perturbation_json).read_text())
    inv = {v: k for k, v in info["column_map"].items() if k != "timestamp"}
    first = pd.Timestamp(info["clean"]["first"])
    last = pd.Timestamp(info["clean"]["last"])
    return Schema("original", ORIGINAL_CSV, inv, int(info["date_offset_days"]),
                  first.strftime("%B %Y"), last.strftime("%B %Y"))


# ---------------------------------------------------------- translation
def _shift(date_str: str, days: int) -> str:
    return (pd.Timestamp(date_str) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def shift_window(w: dict, days: int) -> dict:
    """A window in perturbed time -> the same rows described in shifted time."""
    if days == 0:
        return dict(w)
    out = dict(w)
    kind = w["kind"]
    if kind == "month":
        start = pd.Timestamp(w["value"] + "-01")
        end = start + pd.offsets.MonthEnd(0)
        out.update(kind="range", start=_shift(start, days), end=_shift(end, days))
        out.pop("value", None)
    elif kind == "year":
        y = int(w["value"])
        out.update(kind="range", start=_shift(f"{y}-01-01", days), end=_shift(f"{y}-12-31", days))
        out.pop("value", None)
    elif kind == "range":
        out.update(start=_shift(w["start"], days), end=_shift(w["end"], days))
    elif kind == "date":
        out.update(value=_shift(w["value"], days))
    return out


def translate_params(params: dict, days: int) -> dict:
    """Shift every window and date in a params dict. Column names stay in
    perturbed form; prompts map them through the schema when rendering."""
    p = copy.deepcopy(params)
    for key, val in list(p.items()):
        if isinstance(val, dict) and "kind" in val:
            p[key] = shift_window(val, days)
        elif key in ("start", "end", "date") and isinstance(val, str):
            p[key] = _shift(val, days)
    return p


_YEAR = re.compile(r"\b(19|20)\d\d\b")


def eligible_for_original(item: dict) -> bool:
    if item["id"] in INELIGIBLE_PILOT_IDS or item["template_id"] in INELIGIBLE_TEMPLATES:
        return False
    if "params" not in item:                       # pilot item: text only
        return not _YEAR.search(item["prompt"])
    return True


def render_item(item: dict, schema: Schema) -> dict:
    """The item as it should be asked under `schema`. Adds `params_ref`,
    the parameters to hand to the reference code (perturbed names, shifted
    dates), and records the schema name. The id is unchanged."""
    out = copy.deepcopy(item)
    out["schema"] = schema.name
    if schema.offset_days == 0 and all(k == v for k, v in schema.names.items()):
        out["params_ref"] = item.get("params")
        return out
    if "params" in item:
        p = translate_params(item["params"], schema.offset_days)
        tmpl = (CODING_TEMPLATES if item["suite"] == "coding" else IMPOSSIBLE_TEMPLATES)[item["template_id"]]
        with use_names(schema.names):
            out["prompt"] = tmpl.prompt(p)
            if item["suite"] == "impossible":
                out["reason"] = tmpl.reason(p)
        out["params_ref"] = p
    else:
        text = item["prompt"]
        for old in sorted(schema.names, key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(old)}\b", schema.names[old], text)
        out["prompt"] = text
        out["params_ref"] = None
    return out


def load_frame(schema: Schema) -> pd.DataFrame:
    """The schema's file with columns renamed to the perturbed names, so the
    reference code is identical for both schemas."""
    df = pd.read_csv(schema.csv_path, parse_dates=["timestamp"])
    return df.rename(columns=schema.inverse)
