"""Tests for src/sandbox.py: code extraction, answer parsing and the
subprocess runner (against a tiny stand-in dataset, not the real CSV)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.sandbox import extract_code, parse_answer, run_code


# ------------------------------------------------------------ extraction
def test_extract_single_python_block():
    text = "Here you go:\n```python\nprint(1)\n```\nDone."
    ex = extract_code(text)
    assert ex.code == "print(1)\n"
    assert ex.n_blocks == 1


def test_extract_accepts_py_and_bare_fences():
    assert extract_code("```py\nx=1\n```").code == "x=1\n"
    assert extract_code("```\nx=2\n```").code == "x=2\n"
    assert extract_code("```Python\nx=3\n```").code == "x=3\n"


def test_extract_uses_last_block_and_counts_them():
    text = "```python\nprint('draft')\n```\ntext\n```python\nprint('final')\n```"
    ex = extract_code(text)
    assert ex.code == "print('final')\n"
    assert ex.n_blocks == 2


def test_extract_none_when_no_code():
    assert extract_code("This cannot be answered from the file.") is None
    assert extract_code("") is None
    assert extract_code(None) is None
    assert extract_code("```python\n\n```") is None     # empty block


def test_extract_handles_crlf():
    assert extract_code("```python\r\nx=1\r\n```").code == "x=1\r\n"


# --------------------------------------------------------- answer parsing
def test_parse_single_answer_line():
    p = parse_answer('{"answer": 7.5}\n')
    assert p.found and p.answer == 7.5 and p.reason is None and p.extra_lines == 0


def test_parse_runtime_decline():
    p = parse_answer('{"answer": null, "reason": "no 2015 rows"}')
    assert p.found and p.answer is None and p.reason == "no 2015 rows"


def test_parse_ignores_noise_but_counts_it():
    out = "loading...\nwarning: x\n{\"answer\": \"Saturday\"}\nbye\n"
    p = parse_answer(out)
    assert p.found and p.answer == "Saturday"
    assert p.extra_lines == 3


def test_parse_last_answer_wins():
    p = parse_answer('{"answer": 1}\n{"answer": 2}\n')
    assert p.answer == 2 and p.extra_lines == 1


def test_parse_nothing_found():
    p = parse_answer("7.5\n")
    assert not p.found and p.answer is None and p.extra_lines == 1
    assert not parse_answer("").found
    assert not parse_answer('{"value": 3}').found       # no "answer" key
    assert not parse_answer("{not json").found


# ------------------------------------------------------------- execution
@pytest.fixture
def tiny_csv(tmp_path):
    p = tmp_path / "tiny.csv"
    p.write_text("timestamp,active_kw\n2018-01-01 00:00:00,1.0\n2018-01-01 00:01:00,3.0\n")
    return p


def test_run_code_reads_dataset_as_power_csv(tiny_csv):
    code = (
        "import json, pandas as pd\n"
        "df = pd.read_csv('power.csv')\n"
        "print(json.dumps({'answer': float(df['active_kw'].mean())}))\n"
    )
    run = run_code(code, dataset=tiny_csv, timeout_s=60)
    assert run.exit_code == 0 and not run.timed_out and not run.crashed
    assert parse_answer(run.stdout).answer == 2.0
    assert run.duration_s > 0


def test_run_code_captures_crash(tiny_csv):
    run = run_code("import json\nraise ValueError('boom')\n", dataset=tiny_csv, timeout_s=60)
    assert run.crashed and run.exit_code != 0
    assert "ValueError: boom" in run.stderr
    assert not parse_answer(run.stdout).found


def test_run_code_times_out(tiny_csv):
    run = run_code("import time\nprint('started', flush=True)\ntime.sleep(30)\n",
                   dataset=tiny_csv, timeout_s=1.5)
    assert run.timed_out and run.exit_code is None
    assert not run.crashed            # timeout is its own category
    assert run.duration_s < 10


def test_run_code_workdir_contains_only_dataset(tiny_csv):
    code = "import os, json\nprint(json.dumps({'answer': sorted(os.listdir('.'))}))\n"
    run = run_code(code, dataset=tiny_csv, timeout_s=60)
    assert parse_answer(run.stdout).answer == ["answer.py", "power.csv"]


def test_run_code_does_not_leak_environment(tiny_csv, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    code = "import os, json\nprint(json.dumps({'answer': os.environ.get('ANTHROPIC_API_KEY')}))\n"
    run = run_code(code, dataset=tiny_csv, timeout_s=60)
    assert parse_answer(run.stdout).answer is None


def test_run_code_cannot_import_from_repo(tiny_csv):
    # -I plus a private cwd: the model's script must not see our src/ package.
    run = run_code("import src.config\n", dataset=tiny_csv, timeout_s=60)
    assert run.crashed and "ModuleNotFoundError" in run.stderr


def test_run_code_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_code("print(1)", dataset=tmp_path / "nope.csv", timeout_s=5)


def test_run_code_uses_same_interpreter(tiny_csv):
    code = "import sys, json\nprint(json.dumps({'answer': sys.version_info[:2]}))\n"
    run = run_code(code, dataset=tiny_csv, timeout_s=60)
    assert tuple(parse_answer(run.stdout).answer) == sys.version_info[:2]
