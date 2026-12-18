"""Tests for src/journal_numbers.py."""

import pandas as pd

from src import journal_numbers as J
from src.config import RESULTS_DIR


def test_missing_files_are_listed_not_skipped(tmp_path, capsys):
    path = J.build(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "## Files not found" in text and "`results/summary_full.csv`" in text
    assert "source file(s) missing" in capsys.readouterr().out


def test_numbers_match_the_source_files(tmp_path):
    # copy two real result tables and check the sheet quotes them unchanged
    for name in ("cost_totals_full.csv", "summary_full.csv"):
        (tmp_path / name).write_bytes((RESULTS_DIR / name).read_bytes())
    text = J.build(tmp_path, out=open(tmp_path / "log", "w")).read_text(encoding="utf-8")
    totals = pd.read_csv(RESULTS_DIR / "cost_totals_full.csv").set_index("model")
    total = totals.loc["TOTAL"]
    assert f"| TOTAL | {int(total.n_requests)} | {total.usd_total_list_uncached_est:,.2f} |" in text
    s = pd.read_csv(RESULTS_DIR / "summary_full.csv")
    glm = s[(s.model == "glm") & (s.suite == "all")].iloc[0]
    assert f"{glm.accuracy_pct:,.2f} ({glm.accuracy_ci_lo:,.2f} to {glm.accuracy_ci_hi:,.2f})" in text
    assert "Source: `results/summary_full.csv`" in text


def test_formatting_helpers():
    assert J._f(float("nan")) == "n/a" and J._f(float("inf")) == "no finite value"
    assert J._ci(1.234, 1.0, 2.0, 1) == "1.2 (1.0 to 2.0)"
