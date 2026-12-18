"""Run model-written Python safely and read back its answer.

Model-generated code is untrusted. It is never imported, exec'd or eval'd
in this process. It runs as a separate interpreter in a fresh temporary
directory that contains only the dataset, with a timeout, and we capture
stdout, stderr and the exit code.

Answer contract (from src/prompts.py): the code prints exactly one line,
a JSON object {"answer": <value>}, or {"answer": null, "reason": "..."}
when it discovers at runtime that the data cannot answer the question.

Pipeline:
    code = extract_code(response_text)          # None if no code block
    run  = run_code(code)                       # SandboxRun
    ans  = parse_answer(run.stdout)             # ParsedAnswer

Limits: the subprocess has a wall-clock timeout and a private working
directory. It does not restrict memory or network (Windows has no cheap
equivalent of rlimits); the system prompt limits the model to the
standard library, pandas and numpy, and a single short script is low
risk. Note this in the paper's methods section.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import PERTURBED_CSV, SETTINGS

DATASET_NAME = "power.csv"   # the name the system prompt promises

# ```python ... ``` (also accepts ```py and a bare ``` fence). Lazy match,
# so each block is captured separately.
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------- extraction
@dataclass
class ExtractedCode:
    code: str
    n_blocks: int       # how many fenced blocks the response contained


def extract_code(text: str | None) -> ExtractedCode | None:
    """The Python code block in a response, or None if there is none.

    The contract asks for exactly one block. When a model sends several,
    the LAST one is used (models tend to put the final version last) and
    `n_blocks` lets the grader record that the contract was bent.
    """
    if not text:
        return None
    blocks = [b for b in _FENCE.findall(text) if b.strip()]
    if not blocks:
        return None
    return ExtractedCode(code=blocks[-1], n_blocks=len(blocks))


# ----------------------------------------------------------- execution
@dataclass
class SandboxRun:
    stdout: str
    stderr: str
    exit_code: int | None     # None when killed by the timeout
    timed_out: bool
    duration_s: float

    @property
    def crashed(self) -> bool:
        return not self.timed_out and self.exit_code != 0


def _place_dataset(workdir: Path, dataset: Path) -> None:
    """Make the dataset visible as power.csv inside workdir.

    A hard link avoids copying 67 MB per run; fall back to a copy when the
    temp dir is on another volume or linking is not permitted.
    """
    target = workdir / DATASET_NAME
    try:
        os.link(dataset, target)
    except OSError:
        shutil.copyfile(dataset, target)


def run_code(
    code: str,
    *,
    dataset: Path = PERTURBED_CSV,
    timeout_s: float = SETTINGS.sandbox_timeout_s,
    python: str = sys.executable,
) -> SandboxRun:
    """Execute `code` in a throwaway directory holding only the dataset."""
    if not dataset.exists():
        raise FileNotFoundError(
            f"{dataset} not found; run `python -m src.data_prep` first"
        )
    with tempfile.TemporaryDirectory(prefix="cpe486_sandbox_") as tmp:
        workdir = Path(tmp)
        _place_dataset(workdir, dataset)
        script = workdir / "answer.py"
        script.write_text(code, encoding="utf-8")

        # -I: isolated mode (ignore PYTHON* env vars, user site-packages
        # and the script directory on sys.path). A minimal environment so
        # the child cannot read our .env-derived variables.
        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),  # Windows needs it
            "TEMP": tmp,
            "TMP": tmp,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
        }
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [python, "-I", script.name],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                stdin=subprocess.DEVNULL,
            )
            duration = time.perf_counter() - start
            return SandboxRun(
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                timed_out=False,
                duration_s=duration,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.perf_counter() - start
            return SandboxRun(
                stdout=_as_text(exc.stdout),
                stderr=_as_text(exc.stderr),
                exit_code=None,
                timed_out=True,
                duration_s=duration,
            )


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


# ------------------------------------------------------- answer parsing
@dataclass
class ParsedAnswer:
    found: bool                 # a JSON object with an "answer" key was printed
    answer: object = None       # the value (may be None for a runtime decline)
    reason: str | None = None   # the "reason" field, if given
    extra_lines: int = 0        # non-answer lines printed (contract asks for 0)


def parse_answer(stdout: str) -> ParsedAnswer:
    """Find the {"answer": ...} line. Uses the LAST such line if several."""
    hit = None
    extra = 0
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = None
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = None
        if isinstance(obj, dict) and "answer" in obj:
            if hit is not None:
                extra += 1   # an earlier answer line counts as extra output
            hit = obj
        else:
            extra += 1
    if hit is None:
        return ParsedAnswer(found=False, extra_lines=extra)
    reason = hit.get("reason")
    return ParsedAnswer(
        found=True,
        answer=hit["answer"],
        reason=str(reason) if reason is not None else None,
        extra_lines=extra,
    )
