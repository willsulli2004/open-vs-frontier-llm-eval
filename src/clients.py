"""One `ask()` for every model.

    ask(model_key, system_prompt, user_prompt) -> Result

Every model gets the same system prompt, user prompt, output cap and effort
level (identical conditions for every model). The per-provider parameter names live in
`config.REQUEST_PARAMS` with a justification for each. No tools, one turn.

Providers:
  - anthropic           Fable 5.1, Anthropic SDK, Messages API (streamed)
  - openai              GPT-6 Astra, OpenAI SDK, Responses API (streamed)
  - openai_compatible   GLM-5.3 and DeepSeek V4.1 Flash on Fireworks, OpenAI
                        SDK pointed at Fireworks, Chat Completions (streamed
                        with include_usage, as in fireworks_smoke_test.py)

Token counts and latency are taken from the API response. A field the
provider does not report is stored as None, never 0.

Retries: rate limits (429), server errors (>= 500, including Anthropic's
529 overloaded) and connection/timeout errors are retried with exponential
backoff, up to `SETTINGS.max_attempts` attempts in total. Anything else
(400, 401, 404, ...) fails immediately. A request that returned normally is
never retried. The SDKs' own retries are disabled so nothing retries twice.

CLI:
    python -m src.clients --smoke --dry-run     # print the 4 requests
    python -m src.clients --smoke               # send them (4 paid calls)
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone

from src.config import ANTHROPIC_WORKSPACE_ID, MODELS, REQUEST_PARAMS, SETTINGS, ModelSpec
from src.prices import COST_COLUMN, cost_usd


# ------------------------------------------------------------- Result
@dataclass
class Result:
    """One model response plus everything measured about it."""

    model_key: str
    model_id: str | None
    response_text: str | None = None
    reasoning_text: str | None = None       # only if the API returns it
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None        # includes reasoning tokens
    reasoning_tokens: int | None = None     # subset of output_tokens
    latency_s: float | None = None          # wall time, request to last byte
    timestamp: str | None = None            # ISO 8601 UTC, when sent
    error: str | None = None                # exception type + message
    # Why generation stopped, as the provider names it (e.g. "end_turn",
    # "max_tokens", "completed", "incomplete:max_output_tokens", "stop",
    # "length"). Lets the grader tell a truncated answer from a wrong one.
    stop_reason: str | None = None
    attempts: int = 0                       # how many HTTP attempts were made

    def to_row(self) -> dict:
        """Flat dict for CSV output, with the estimated cost column."""
        row = asdict(self)
        row[COST_COLUMN] = cost_usd(self)
        return row


RESULT_FIELDS = [f.name for f in fields(Result)] + [COST_COLUMN]


# ----------------------------------------------------------- helpers
def _get(obj, *path):
    """Walk attributes; None as soon as anything is missing or None."""
    for name in path:
        if obj is None:
            return None
        obj = getattr(obj, name, None)
    return obj


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sdks():
    """Import the provider SDKs only when a request is actually sent.

    The analysis, figures, agreement scoring and tests do not need them, so
    they work with only requirements.txt installed.
    """
    import anthropic
    import openai

    return anthropic, openai


def _is_retryable(exc: Exception) -> bool:
    """Rate limits, server errors and transport failures only."""
    anthropic, openai = _sdks()
    if isinstance(exc, (anthropic.RateLimitError, openai.RateLimitError)):
        return True
    if isinstance(exc, (anthropic.APIStatusError, openai.APIStatusError)):
        return exc.status_code >= 500
    # Connection resets and read timeouts (APITimeoutError subclasses these).
    if isinstance(exc, (anthropic.APIConnectionError, openai.APIConnectionError)):
        return True
    return False


def _anthropic_client(spec: ModelSpec):
    anthropic, _ = _sdks()
    return anthropic.Anthropic(
        api_key=spec.api_key,
        max_retries=0,
        timeout=SETTINGS.request_timeout_s,
    )


def _openai_client(spec: ModelSpec):
    _, openai = _sdks()
    return openai.OpenAI(
        api_key=spec.api_key,
        base_url=spec.base_url,
        max_retries=0,
        timeout=SETTINGS.request_timeout_s,
    )


# -------------------------------------------------- request builders
def build_request(spec: ModelSpec, system_prompt: str, user_prompt: str) -> dict:
    """The exact keyword arguments handed to the SDK call for this model."""
    params = REQUEST_PARAMS[spec.provider]
    if spec.provider == "anthropic":
        request = {
            "model": spec.model_id,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            **params,
        }
        if ANTHROPIC_WORKSPACE_ID:
            # Routing only (which workspace is billed); not a model setting.
            request["workspace_id"] = ANTHROPIC_WORKSPACE_ID
        return request
    if spec.provider == "openai":
        return {
            "model": spec.model_id,
            "instructions": system_prompt,
            "input": user_prompt,
            **params,
        }
    if spec.provider == "openai_compatible":
        return {
            "model": spec.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            **params,
        }
    raise ValueError(f"unknown provider {spec.provider!r}")


def describe_request(spec: ModelSpec, request: dict) -> str:
    """What --dry-run prints: everything but the prompt text itself."""
    if spec.provider == "anthropic":
        sys_len = len(request["system"])
        user_len = len(request["messages"][0]["content"])
        call = "anthropic.Anthropic().messages.stream(...)"
    elif spec.provider == "openai":
        sys_len = len(request["instructions"])
        user_len = len(request["input"])
        call = "openai.OpenAI().responses.stream(...)"
    else:
        sys_len = len(request["messages"][0]["content"])
        user_len = len(request["messages"][1]["content"])
        call = f"openai.OpenAI(base_url={spec.base_url}).chat.completions.create(...)"

    skip = {"system", "messages", "instructions", "input", "model", "workspace_id"}
    params = {k: v for k, v in request.items() if k not in skip}
    lines = [
        f"[dry-run] {spec.name}: {call}",
        f"  model_id:        {spec.model_id or 'MISSING'}",
        f"  api key:         {'present' if spec.api_key else 'MISSING'} ({spec.key_env})",
    ]
    if spec.provider == "anthropic":
        ws = "present" if request.get("workspace_id") else "not set"
        lines.append(f"  workspace id:    {ws} (ANTHROPIC_WORKSPACE_ID, header only)")
    lines += [
        f"  parameters:      {params}",
        f"  system prompt:   {sys_len} chars",
        f"  user prompt:     {user_len} chars",
        f"  timeout_s:       {SETTINGS.request_timeout_s}  max_attempts: {SETTINGS.max_attempts}",
    ]
    return "\n".join(lines)


# ------------------------------------------------- provider senders
def _send_anthropic(spec: ModelSpec, request: dict, result: Result) -> None:
    client = _anthropic_client(spec)
    # Streaming so a long thinking phase cannot hit the HTTP timeout; the
    # SDK accumulates the final Message, usage included.
    with client.messages.stream(**request) as stream:
        msg = stream.get_final_message()

    text = "".join(b.text for b in msg.content if b.type == "text")
    thinking = "".join(
        b.thinking for b in msg.content if b.type == "thinking" and b.thinking
    )
    result.response_text = text
    result.reasoning_text = thinking or None
    usage = msg.usage
    # input_tokens excludes cache reads/writes on Anthropic (see prices.py).
    result.input_tokens = _get(usage, "input_tokens")
    result.cached_input_tokens = _get(usage, "cache_read_input_tokens")
    result.output_tokens = _get(usage, "output_tokens")
    result.reasoning_tokens = _get(usage, "output_tokens_details", "thinking_tokens")
    # On a refusal the API names a category in stop_details; keep it with
    # the stop reason ("refusal:<category>") so refusals can be reported by
    # kind. The grader matches on the "refusal" substring either way.
    category = _get(msg, "stop_details", "category")
    result.stop_reason = (f"{msg.stop_reason}:{category}"
                          if msg.stop_reason == "refusal" and category else msg.stop_reason)


def _send_openai(spec: ModelSpec, request: dict, result: Result) -> None:
    client = _openai_client(spec)
    # Responses API, streamed; the SDK helper returns the completed Response
    # (the `response.completed` event) with its usage block.
    with client.responses.stream(**request) as stream:
        resp = stream.get_final_response()

    result.response_text = resp.output_text
    summaries = []
    for item in resp.output or []:
        if getattr(item, "type", None) == "reasoning":
            for part in getattr(item, "summary", None) or []:
                if getattr(part, "text", None):
                    summaries.append(part.text)
    result.reasoning_text = "\n".join(summaries) or None
    usage = resp.usage
    # input_tokens includes cached tokens on OpenAI (see prices.py).
    result.input_tokens = _get(usage, "input_tokens")
    result.cached_input_tokens = _get(usage, "input_tokens_details", "cached_tokens")
    result.output_tokens = _get(usage, "output_tokens")
    result.reasoning_tokens = _get(usage, "output_tokens_details", "reasoning_tokens")
    status = resp.status
    reason = _get(resp, "incomplete_details", "reason")
    result.stop_reason = f"{status}:{reason}" if reason else status


def _send_openai_compatible(spec: ModelSpec, request: dict, result: Result) -> None:
    client = _openai_client(spec)
    stream = client.chat.completions.create(**request)
    answer, reasoning, usage, finish = [], [], None, None
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage          # Fireworks: last chunk only
        if chunk.choices:
            choice = chunk.choices[0]
            delta = choice.delta
            if delta is not None:
                if delta.content:
                    answer.append(delta.content)
                # Reasoning text: Fireworks streams it as `reasoning_content`;
                # vLLM (the self-hosted server) renamed that field to
                # `reasoning`. Reading either changes nothing that is sent.
                r = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if r:
                    reasoning.append(r)
            if choice.finish_reason:
                finish = choice.finish_reason

    result.response_text = "".join(answer)
    result.reasoning_text = "".join(reasoning) or None
    # prompt_tokens includes cached tokens (see prices.py).
    result.input_tokens = _get(usage, "prompt_tokens")
    result.cached_input_tokens = _get(usage, "prompt_tokens_details", "cached_tokens")
    result.output_tokens = _get(usage, "completion_tokens")
    result.reasoning_tokens = _get(usage, "completion_tokens_details", "reasoning_tokens")
    result.stop_reason = finish


_SENDERS = {
    "anthropic": _send_anthropic,
    "openai": _send_openai,
    "openai_compatible": _send_openai_compatible,
}


# ----------------------------------------------------------------- ask
def ask(
    model_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    dry_run: bool = False,
    sleep=time.sleep,
) -> Result:
    """Send one single-turn request to one model and measure it.

    Never raises for API problems: the failure is recorded in
    `Result.error`. Raises only for programming errors (unknown model key,
    missing configuration).
    """
    spec = MODELS[model_key]
    if not spec.model_id:
        raise ValueError(f"{model_key}: model ID not configured (check .env)")
    request = build_request(spec, system_prompt, user_prompt)
    result = Result(model_key=model_key, model_id=spec.model_id)

    if dry_run:
        print(describe_request(spec, request))
        result.stop_reason = "dry_run"
        return result

    if not spec.api_key:
        raise ValueError(f"{model_key}: {spec.key_env} is not set (check .env)")
    if spec.needs_base_url and not spec.base_url:
        raise ValueError(f"{model_key}: its base URL is not set (check .env)")

    send = _SENDERS[spec.provider]
    for attempt in range(1, SETTINGS.max_attempts + 1):
        result.attempts = attempt
        result.timestamp = _now_iso()
        start = time.perf_counter()
        try:
            send(spec, request, result)
            result.latency_s = time.perf_counter() - start
            result.error = None
            return result
        except Exception as exc:  # noqa: BLE001 - every failure is recorded
            result.latency_s = time.perf_counter() - start
            result.error = f"{type(exc).__name__}: {exc}"
            if not _is_retryable(exc) or attempt == SETTINGS.max_attempts:
                return result
            delay = SETTINGS.retry_backoff_s * (2 ** (attempt - 1))
            print(
                f"[{model_key}] attempt {attempt} failed "
                f"({type(exc).__name__}); retrying in {delay:.0f}s",
                file=sys.stderr,
            )
            sleep(delay)
    return result  # unreachable, keeps type checkers happy


# ---------------------------------------------------------- smoke test
SMOKE_SYSTEM = "You are a careful assistant. Answer concisely."
SMOKE_USER = (
    "A house uses 2.5 kW for 3 hours. How many kWh is that? "
    "Answer with just the number."
)


def _fmt(v, width, digits=None):
    if v is None:
        s = "-"
    elif digits is not None:
        s = f"{v:.{digits}f}"
    else:
        s = str(v)
    return s[:width].rjust(width)


def smoke(model_keys: list[str], dry_run: bool, max_usd: float) -> int:
    """One short arithmetic prompt per model; prints a table. Returns exit code."""
    results: list[Result] = []
    total = 0.0
    for key in model_keys:
        r = ask(key, SMOKE_SYSTEM, SMOKE_USER, dry_run=dry_run)
        results.append(r)
        c = cost_usd(r)
        if c is not None:
            total += c
        if total > max_usd:
            print(f"stopping: estimated cost {total:.4f} USD exceeds --max-usd {max_usd}")
            break

    if dry_run:
        print("\n(dry run: nothing was sent)")
        return 0

    hdr = (
        f"{'model':9}{'answer':>12}{'latency_s':>11}{'in':>8}{'cached':>8}"
        f"{'out':>8}{'reason':>8}{'est_usd':>10}  stop / error"
    )
    print()
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        answer = (r.response_text or "").strip().replace("\n", " ")
        tail = r.error or r.stop_reason or ""
        print(
            f"{r.model_key:9}{_fmt(answer, 12)}{_fmt(r.latency_s, 11, 2)}"
            f"{_fmt(r.input_tokens, 8)}{_fmt(r.cached_input_tokens, 8)}"
            f"{_fmt(r.output_tokens, 8)}{_fmt(r.reasoning_tokens, 8)}"
            f"{_fmt(cost_usd(r), 10, 5)}  {tail}"
        )
    print(f"\nestimated total at list price: {total:.5f} USD  (estimate, not a bill)")
    for r in results:
        if r.reasoning_text:
            print(f"{r.model_key}: reasoning text returned ({len(r.reasoning_text)} chars)")
    return 1 if any(r.error for r in results) else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--smoke", action="store_true",
                        help="send one short arithmetic prompt to each model")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact requests instead of sending them")
    parser.add_argument("--models", default="all",
                        help="comma-separated model keys (default: all)")
    parser.add_argument("--max-usd", type=float, default=SETTINGS.default_max_usd,
                        help="stop when the estimated cost passes this")
    args = parser.parse_args(argv)

    keys = list(MODELS) if args.models == "all" else args.models.split(",")
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; known: {list(MODELS)}")

    if not args.smoke:
        parser.print_help()
        return 0
    return smoke(keys, dry_run=args.dry_run, max_usd=args.max_usd)


if __name__ == "__main__":
    sys.exit(main())
