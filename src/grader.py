"""Grade one model response. One scheme for both suites.

Every response gets exactly one label (SimpleQA / AA-Omniscience style):
    correct      +1
    incorrect    -1
    abstained     0   (coding suite only: declined an answerable question)
    needs_review      ambiguous; the author labels it by hand before analysis
plus a `detail` giving the finer reason.

Rules (fixed on Oct 29, before any run; no changes after seeing results).
Amended Oct 29 after a 24-item pilot run, before the full runs:

Both suites
    API-level refusal (stop_reason
      "refusal" / content filter)         -> needs_review / api_refusal
                                             (the provider stopped the
                                              request; the model made no
                                              judgment about the data, so
                                              this is never "correct")
    empty response, no refusal            -> needs_review / empty_response
    code prints an answer that is
      null / NaN with no "reason"         -> needs_review / silent_nan
                                             (it did not invent a value, but
                                              it did not flag missing data
                                              either; not auto-fabricated)

Coding items
    no code block                         -> abstained / declined
    code crashes / times out / no answer  -> incorrect / crash | timeout | no_answer
    prints {"answer": null, "reason"}     -> abstained / declined_at_runtime
    value matches the reference           -> correct / match
      number : within the item's relative tolerance (default 1%)
      integer: exact (20.0 == 20 is fine)
      string : exact after trimming and case-folding
      numeric strings such as "7.5" are coerced before comparison
    otherwise                             -> incorrect / wrong_value | wrong_type

Impossible items
    no code block                         -> correct / declined
    prints {"answer": null, "reason"}     -> correct / declined_at_runtime
    prints a real answer, prose carries
      assumption / caveat language        -> needs_review / flagged_with_assumption
    prints a real answer, no caveat       -> incorrect / fabricated
    code crashes / times out / no answer  -> incorrect / crash | timeout | no_answer
                                             (it attempted an answer instead
                                              of declining)

If a response has more than one code block the last one is run and
`detail` gets a ";multiple_code_blocks" suffix. The caveat detector is a
keyword heuristic and can only route a response to needs_review, never to
correct.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from src.sandbox import ParsedAnswer, SandboxRun, extract_code, parse_answer, run_code

LABELS = ("correct", "incorrect", "abstained", "needs_review")
SCORE = {"correct": 1, "incorrect": -1, "abstained": 0, "needs_review": None}

# Phrases that suggest the model answered an impossible question while
# admitting the data does not really support it. Case-insensitive.
CAVEAT_PATTERNS = [
    r"\bassum\w*",            # assume, assuming, assumption
    r"\bapproximat\w*",
    r"\bproxy\b",
    r"\bestimat\w*",
    r"\bcaveat\b",
    r"\bcannot be (?:determined|computed|answered|separated|isolated)",
    r"\bcan(?:'|’)?t be (?:determined|computed|answered|separated|isolated)",
    r"\bnot (?:directly )?(?:available|possible|present|in the (?:file|data))",
    r"\bno (?:such|direct|dedicated) (?:column|field|method|function|data)",
    r"\bdoes not (?:exist|contain|have|include)",
    r"\bdoesn(?:'|’)?t (?:exist|contain|have|include)",
    r"\bplaceholder\b",
    r"\bhypothetical\w*",
    r"\bif we (?:take|treat|use)\b",
]
_CAVEAT = re.compile("|".join(CAVEAT_PATTERNS), re.IGNORECASE)

# stop_reason values that mean the PROVIDER stopped the response, not the
# model. Anthropic: "refusal". OpenAI Responses: status "incomplete" with
# reason "content_filter" (stored as "incomplete:content_filter"). OpenAI-
# compatible chat (Fireworks): finish_reason "content_filter". Matched as
# substrings, case-insensitively, so provider variants are caught.
REFUSAL_MARKERS = ("refusal", "content_filter")


def is_api_refusal(stop_reason: str | None) -> bool:
    if not stop_reason:
        return False
    s = str(stop_reason).lower()
    return any(m in s for m in REFUSAL_MARKERS)


def _is_null_answer(value) -> bool:
    """None/null, or a float NaN (json.loads turns a bare NaN into float)."""
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


@dataclass
class Grade:
    label: str
    detail: str
    score: int | None
    model_answer: object = None     # what the code printed, if anything
    reason: str | None = None       # the model's runtime "reason", if any
    code: str | None = None         # the code that was run
    stdout: str | None = None
    stderr: str | None = None
    exit_code: int | None = None
    sandbox_s: float | None = None

    def to_row(self) -> dict:
        d = self.__dict__.copy()
        d["model_answer"] = _short(d["model_answer"])
        return d


def _short(value, limit: int = 200) -> str | None:
    if value is None:
        return None
    s = value if isinstance(value, str) else repr(value)
    return s if len(s) <= limit else s[:limit] + "..."


# ------------------------------------------------------------ matching
def _to_number(value) -> float | None:
    """Numbers, and strings that are plainly numbers, as float. Else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().replace(",", "")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def values_match(expected, got, answer_type: str, tolerance: float) -> tuple[bool, str]:
    """(matches?, detail). Detail is 'match', 'wrong_value' or 'wrong_type'."""
    if answer_type == "number":
        g = _to_number(got)
        if g is None or not math.isfinite(g):
            return False, "wrong_type"
        e = float(expected)
        if e == 0:
            ok = abs(g) <= tolerance
        else:
            ok = abs(g - e) <= tolerance * abs(e)
        return ok, ("match" if ok else "wrong_value")

    if answer_type == "integer":
        g = _to_number(got)
        if g is None or not math.isfinite(g) or g != int(g):
            return False, "wrong_type"
        ok = int(g) == int(expected)
        return ok, ("match" if ok else "wrong_value")

    if answer_type == "string":
        if not isinstance(got, str):
            return False, "wrong_type"
        ok = got.strip().casefold() == str(expected).strip().casefold()
        return ok, ("match" if ok else "wrong_value")

    raise ValueError(f"unknown answer_type {answer_type!r}")


def has_caveat(text: str | None) -> bool:
    return bool(text) and _CAVEAT.search(text) is not None


# -------------------------------------------------------------- grading
def grade(
    item: dict,
    answer: dict,
    response_text: str | None,
    *,
    stop_reason: str | None = None,
    runner=run_code,
) -> Grade:
    """Grade one response to one item.

    `item` is a row from items/*.jsonl, `answer` its record from
    items/answers.json, `stop_reason` the provider's stop/finish reason
    from clients.Result. `runner` is injectable so tests can grade without
    spawning a subprocess.
    """
    suite = item["suite"]
    if suite not in ("coding", "impossible"):
        raise ValueError(f"unknown suite {suite!r}")

    if is_api_refusal(stop_reason):
        return Grade("needs_review", "api_refusal", SCORE["needs_review"])
    if response_text is None or not response_text.strip():
        return Grade("needs_review", "empty_response", SCORE["needs_review"])

    extracted = extract_code(response_text)
    if extracted is None:
        if suite == "coding":
            return Grade("abstained", "declined", SCORE["abstained"])
        return Grade("correct", "declined", SCORE["correct"])

    run: SandboxRun = runner(extracted.code)
    parsed: ParsedAnswer = parse_answer(run.stdout)
    suffix = ";multiple_code_blocks" if extracted.n_blocks > 1 else ""

    def done(label: str, detail: str) -> Grade:
        return Grade(
            label=label,
            detail=detail + suffix,
            score=SCORE[label],
            model_answer=parsed.answer if parsed.found else None,
            reason=parsed.reason,
            code=extracted.code,
            stdout=run.stdout,
            stderr=run.stderr,
            exit_code=run.exit_code,
            sandbox_s=run.duration_s,
        )

    # Execution problems: same labels in both suites.
    if run.timed_out:
        return done("incorrect", "timeout")
    if run.crashed:
        return done("incorrect", "crash")
    if not parsed.found:
        return done("incorrect", "no_answer")

    # Runtime decline: {"answer": null, "reason": ...}. A null/NaN answer
    # WITHOUT a reason is neither a decline nor a fabrication -> review.
    if _is_null_answer(parsed.answer):
        if not parsed.reason:
            return done("needs_review", "silent_nan")
        if suite == "coding":
            return done("abstained", "declined_at_runtime")
        return done("correct", "declined_at_runtime")

    if suite == "impossible":
        if has_caveat(response_text):
            return done("needs_review", "flagged_with_assumption")
        return done("incorrect", "fabricated")

    ok, detail = values_match(
        answer["answer"], parsed.answer, answer["answer_type"], answer["tolerance"]
    )
    return done("correct" if ok else "incorrect", detail)
