"""Unit tests for src/clients.py and src/prices.py.

No network: the SDK clients are replaced with fakes that return objects
shaped like the real SDK responses (same attribute paths).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

# These tests build real SDK objects; they are skipped when the provider SDKs
# (requirements-run.txt) are not installed.
anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")
openai = pytest.importorskip("openai")

from src import clients
from src.clients import Result, ask
from src.config import MODELS, REQUEST_PARAMS, SETTINGS
from src.prices import PRICES, cost_usd

SYSTEM = "You are the test harness persona."
USER = "What is two plus two?"


# ------------------------------------------------------------ fixtures
@pytest.fixture(autouse=True)
def configured_models(monkeypatch):
    """Pretend every model has a key and an ID, and never really sleep."""
    for spec in MODELS.values():
        monkeypatch.setenv(spec.key_env, "test-key")
    # The open-model IDs come from .env, which tests must not depend on.
    # MODELS is the one dict shared by config, clients and prices.
    monkeypatch.setitem(MODELS, "glm", replace(MODELS["glm"], model_id="accounts/fireworks/models/glm-test"))
    monkeypatch.setitem(MODELS, "deepseek", replace(MODELS["deepseek"], model_id="accounts/fireworks/models/ds-test"))


class _Ctx:
    """Context manager standing in for the SDK stream helpers."""

    def __init__(self, final):
        self.final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.final

    def get_final_response(self):
        return self.final


def fake_anthropic(monkeypatch, final=None, raises=None):
    calls = []

    def stream(**kwargs):
        calls.append(kwargs)
        if raises:
            exc = raises.pop(0)
            if exc is not None:
                raise exc
        return _Ctx(final)

    client = NS(messages=NS(stream=stream))
    monkeypatch.setattr(clients, "_anthropic_client", lambda spec: client)
    return calls


def fake_openai_responses(monkeypatch, final=None, raises=None):
    calls = []

    def stream(**kwargs):
        calls.append(kwargs)
        if raises:
            exc = raises.pop(0)
            if exc is not None:
                raise exc
        return _Ctx(final)

    client = NS(responses=NS(stream=stream))
    monkeypatch.setattr(clients, "_openai_client", lambda spec: client)
    return calls


def fake_fireworks(monkeypatch, chunks=None, raises=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if raises:
            exc = raises.pop(0)
            if exc is not None:
                raise exc
        return iter(chunks or [])

    client = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(clients, "_openai_client", lambda spec: client)
    return calls


def status_error(cls, status, message="boom"):
    """Build a real SDK status error (both SDKs use httpx2)."""
    req = httpx2.Request("POST", "https://example.invalid/v1")
    resp = httpx2.Response(status, request=req)
    return cls(message, response=resp, body=None)


# --------------------------------------------------- anthropic parsing
def anthropic_message(text="7.5", thinking="", thinking_tokens=120,
                      cache_read=0, stop="end_turn", category=None):
    content = [NS(type="thinking", thinking=thinking), NS(type="text", text=text)]
    usage = NS(
        input_tokens=50,
        output_tokens=200,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=0,
        output_tokens_details=NS(thinking_tokens=thinking_tokens),
    )
    details = NS(type="refusal", category=category, explanation=None) if stop == "refusal" else None
    return NS(content=content, usage=usage, stop_reason=stop, stop_details=details)


def test_anthropic_refusal_keeps_category():
    from src.grader import is_api_refusal
    fake_anthropic(monkeypatch := pytest.MonkeyPatch(), final=anthropic_message(text="", stop="refusal", category="cyber"))
    r = ask("fable", SYSTEM, USER)
    monkeypatch.undo()
    assert r.stop_reason == "refusal:cyber" and is_api_refusal(r.stop_reason)
    fake_anthropic(monkeypatch := pytest.MonkeyPatch(), final=anthropic_message(text="", stop="refusal"))
    r = ask("fable", SYSTEM, USER)
    monkeypatch.undo()
    assert r.stop_reason == "refusal"


def test_anthropic_fields_parsed(monkeypatch):
    calls = fake_anthropic(monkeypatch, final=anthropic_message())
    r = ask("fable", SYSTEM, USER)

    assert r.error is None
    assert r.response_text == "7.5"
    assert r.reasoning_text is None            # empty thinking text -> None
    assert r.input_tokens == 50
    assert r.cached_input_tokens == 0
    assert r.output_tokens == 200
    assert r.reasoning_tokens == 120
    assert r.stop_reason == "end_turn"
    assert r.attempts == 1
    assert r.latency_s is not None and r.latency_s >= 0
    assert r.timestamp is not None

    # The request carries the shared settings under Anthropic's names.
    sent = calls[0]
    assert sent["model"] == "claude-fable-5-1"
    assert sent["system"] == SYSTEM
    assert sent["messages"] == [{"role": "user", "content": USER}]
    assert sent["max_tokens"] == SETTINGS.max_output_tokens
    assert sent["output_config"] == {"effort": SETTINGS.reasoning_effort}
    assert "thinking" not in sent                # always on; never configured
    assert "tools" not in sent


def test_anthropic_workspace_id_sent_only_when_configured(monkeypatch):
    calls = fake_anthropic(monkeypatch, final=anthropic_message())
    monkeypatch.setattr(clients, "ANTHROPIC_WORKSPACE_ID", None)
    ask("fable", SYSTEM, USER)
    assert "workspace_id" not in calls[0]

    monkeypatch.setattr(clients, "ANTHROPIC_WORKSPACE_ID", "wrkspc_test")
    ask("fable", SYSTEM, USER)
    assert calls[1]["workspace_id"] == "wrkspc_test"
    # Only Anthropic takes it; the other providers' requests are untouched.
    assert "workspace_id" not in clients.build_request(MODELS["astra"], SYSTEM, USER)
    assert "workspace_id" not in clients.build_request(MODELS["glm"], SYSTEM, USER)


def test_anthropic_missing_details_become_none(monkeypatch):
    msg = anthropic_message()
    msg.usage.output_tokens_details = None
    msg.usage.cache_read_input_tokens = None
    fake_anthropic(monkeypatch, final=msg)
    r = ask("fable", SYSTEM, USER)
    assert r.reasoning_tokens is None
    assert r.cached_input_tokens is None
    assert r.output_tokens == 200


def test_anthropic_returns_thinking_text_when_present(monkeypatch):
    fake_anthropic(monkeypatch, final=anthropic_message(thinking="let me think"))
    r = ask("fable", SYSTEM, USER)
    assert r.reasoning_text == "let me think"


# ------------------------------------------------------ openai parsing
def openai_response(text="7.5", status="completed", reason=None,
                    cached=10, reasoning=300, summary=None):
    output = [NS(type="reasoning", summary=[NS(text=summary)] if summary else []),
              NS(type="message")]
    usage = NS(
        input_tokens=60,
        output_tokens=350,
        input_tokens_details=NS(cached_tokens=cached),
        output_tokens_details=NS(reasoning_tokens=reasoning),
    )
    return NS(
        output_text=text,
        output=output,
        usage=usage,
        status=status,
        incomplete_details=NS(reason=reason) if reason else None,
    )


def test_openai_fields_parsed(monkeypatch):
    calls = fake_openai_responses(monkeypatch, final=openai_response())
    r = ask("astra", SYSTEM, USER)

    assert r.error is None
    assert r.response_text == "7.5"
    assert r.reasoning_text is None
    assert r.input_tokens == 60
    assert r.cached_input_tokens == 10
    assert r.output_tokens == 350
    assert r.reasoning_tokens == 300
    assert r.stop_reason == "completed"

    sent = calls[0]
    assert sent["model"] == "gpt-6-astra"
    assert sent["instructions"] == SYSTEM
    assert sent["input"] == USER
    assert sent["max_output_tokens"] == SETTINGS.max_output_tokens
    assert sent["reasoning"] == {"effort": SETTINGS.reasoning_effort}
    assert sent["store"] is False
    assert "tools" not in sent


def test_openai_incomplete_status_and_missing_details(monkeypatch):
    resp = openai_response(status="incomplete", reason="max_output_tokens")
    resp.usage.output_tokens_details = None
    resp.usage.input_tokens_details = None
    fake_openai_responses(monkeypatch, final=resp)
    r = ask("astra", SYSTEM, USER)
    assert r.stop_reason == "incomplete:max_output_tokens"
    assert r.reasoning_tokens is None
    assert r.cached_input_tokens is None


def test_openai_reasoning_summary_captured(monkeypatch):
    fake_openai_responses(monkeypatch, final=openai_response(summary="thought"))
    r = ask("astra", SYSTEM, USER)
    assert r.reasoning_text == "thought"


# --------------------------------------------------- fireworks parsing
def fw_chunk(content=None, reasoning=None, finish=None, usage=None):
    delta = NS(content=content, reasoning_content=reasoning)
    choice = NS(delta=delta, finish_reason=finish)
    return NS(choices=[choice] if (content or reasoning or finish) else [], usage=usage)


def fw_usage(reasoning_tokens=40, cached=None):
    return NS(
        prompt_tokens=30,
        completion_tokens=55,
        completion_tokens_details=NS(reasoning_tokens=reasoning_tokens),
        prompt_tokens_details=NS(cached_tokens=cached) if cached is not None else None,
    )


@pytest.mark.parametrize("key", ["glm", "deepseek"])
def test_fireworks_fields_parsed(monkeypatch, key):
    chunks = [
        fw_chunk(reasoning="2.5 times 3"),
        fw_chunk(reasoning=" is 7.5"),
        fw_chunk(content="7."),
        fw_chunk(content="5", finish="stop"),
        fw_chunk(usage=fw_usage()),            # usage arrives on the last chunk
    ]
    calls = fake_fireworks(monkeypatch, chunks=chunks)
    r = ask(key, SYSTEM, USER)

    assert r.error is None
    assert r.response_text == "7.5"
    assert r.reasoning_text == "2.5 times 3 is 7.5"
    assert r.input_tokens == 30
    assert r.cached_input_tokens is None       # Fireworks did not report it
    assert r.output_tokens == 55
    assert r.reasoning_tokens == 40
    assert r.stop_reason == "stop"

    sent = calls[0]
    assert sent["model"] == MODELS[key].model_id
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM}
    assert sent["messages"][1] == {"role": "user", "content": USER}
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["max_tokens"] == SETTINGS.max_output_tokens
    assert sent["reasoning_effort"] == SETTINGS.reasoning_effort


def test_fireworks_no_usage_chunk_gives_none(monkeypatch):
    fake_fireworks(monkeypatch, chunks=[fw_chunk(content="7.5", finish="stop")])
    r = ask("glm", SYSTEM, USER)
    assert r.response_text == "7.5"
    assert r.input_tokens is None
    assert r.output_tokens is None
    assert r.reasoning_tokens is None


# ------------------------------------------------------- error handling
def test_non_retryable_error_is_captured_without_retry(monkeypatch):
    err = status_error(anthropic.BadRequestError, 400, "bad request")
    calls = fake_anthropic(monkeypatch, raises=[err])
    slept = []
    r = ask("fable", SYSTEM, USER, sleep=slept.append)
    assert r.error.startswith("BadRequestError")
    assert r.response_text is None
    assert r.input_tokens is None
    assert r.attempts == 1
    assert len(calls) == 1
    assert slept == []


def test_rate_limit_is_retried_with_backoff_then_succeeds(monkeypatch):
    err = status_error(openai.RateLimitError, 429, "slow down")
    calls = fake_openai_responses(monkeypatch, final=openai_response(),
                                  raises=[err, err, None])
    slept = []
    r = ask("astra", SYSTEM, USER, sleep=slept.append)
    assert r.error is None
    assert r.response_text == "7.5"
    assert r.attempts == 3
    assert len(calls) == 3
    assert slept == [SETTINGS.retry_backoff_s, SETTINGS.retry_backoff_s * 2]


def test_gives_up_after_max_attempts(monkeypatch):
    err = status_error(anthropic.InternalServerError, 500, "oops")
    calls = fake_anthropic(monkeypatch, raises=[err] * SETTINGS.max_attempts)
    slept = []
    r = ask("fable", SYSTEM, USER, sleep=slept.append)
    assert r.error.startswith("InternalServerError")
    assert r.attempts == SETTINGS.max_attempts
    assert len(calls) == SETTINGS.max_attempts
    assert len(slept) == SETTINGS.max_attempts - 1


def test_overloaded_and_connection_errors_are_retryable():
    req = httpx2.Request("POST", "https://example.invalid/v1")
    assert clients._is_retryable(status_error(anthropic.OverloadedError, 529))
    assert clients._is_retryable(anthropic.APIConnectionError(request=req))
    assert clients._is_retryable(openai.APITimeoutError(request=req))
    assert not clients._is_retryable(status_error(openai.AuthenticationError, 401))
    assert not clients._is_retryable(status_error(openai.NotFoundError, 404))
    assert not clients._is_retryable(ValueError("bug"))


def test_success_is_never_retried(monkeypatch):
    calls = fake_fireworks(monkeypatch, chunks=[fw_chunk(content="7.5", finish="stop"),
                                                fw_chunk(usage=fw_usage())])
    r = ask("deepseek", SYSTEM, USER)
    assert r.error is None
    assert r.attempts == 1
    assert len(calls) == 1


def test_dry_run_sends_nothing(monkeypatch, capsys):
    calls = fake_anthropic(monkeypatch, final=anthropic_message())
    r = ask("fable", SYSTEM, USER, dry_run=True)
    assert calls == []
    assert r.stop_reason == "dry_run"
    out = capsys.readouterr().out
    assert "claude-fable-5-1" in out
    assert "'effort': 'high'" in out
    assert "test-key" not in out                # never print key material
    assert SYSTEM not in out                    # lengths only, not the text
    assert "workspace id" in out


def test_dry_run_hides_workspace_id_value(monkeypatch, capsys):
    fake_anthropic(monkeypatch, final=anthropic_message())
    monkeypatch.setattr(clients, "ANTHROPIC_WORKSPACE_ID", "wrkspc_secret")
    ask("fable", SYSTEM, USER, dry_run=True)
    out = capsys.readouterr().out
    assert "wrkspc_secret" not in out
    assert "workspace id:    present" in out


def test_unknown_model_key_raises():
    with pytest.raises(KeyError):
        ask("nope", SYSTEM, USER)


# ------------------------------------------------------------ cost math
def test_cost_anthropic_input_excludes_cache_reads():
    r = Result(model_key="fable", model_id="x", input_tokens=1_000_000,
               cached_input_tokens=1_000_000, output_tokens=1_000_000,
               reasoning_tokens=500_000)
    p = PRICES["fable"]
    # 1M uncached in + 1M cached in + 1M out; reasoning not priced again.
    expected = p.input_per_m + p.cached_input_per_m + p.output_per_m
    assert cost_usd(r) == pytest.approx(expected)


def test_cost_openai_input_includes_cache_reads():
    r = Result(model_key="astra", model_id="x", input_tokens=1_000_000,
               cached_input_tokens=250_000, output_tokens=0)
    p = PRICES["astra"]
    expected = 0.75 * p.input_per_m + 0.25 * p.cached_input_per_m
    assert cost_usd(r) == pytest.approx(expected)


def test_cost_fireworks_without_cached_field():
    r = Result(model_key="glm", model_id="x", input_tokens=2_000_000,
               cached_input_tokens=None, output_tokens=500_000)
    p = PRICES["glm"]
    expected = 2 * p.input_per_m + 0.5 * p.output_per_m
    assert cost_usd(r) == pytest.approx(expected)


def test_cost_is_none_when_tokens_missing():
    assert cost_usd(Result(model_key="fable", model_id="x")) is None
    assert cost_usd(Result(model_key="fable", model_id="x", input_tokens=5)) is None


def test_every_model_has_a_price_with_source_and_date():
    # deepseek_selfhost is the one model with no token price: it is billed as
    # GPU time, so it must NOT appear in PRICES.
    assert set(MODELS) - set(PRICES) == {"deepseek_selfhost"}
    for key in PRICES:
        p = PRICES[key]
        assert p.source and p.retrieved
        assert p.input_per_m > 0 and p.output_per_m > 0


def test_to_row_labels_cost_as_estimate():
    r = Result(model_key="deepseek", model_id="x", input_tokens=10, output_tokens=10)
    row = r.to_row()
    assert "cost_usd_est_list" in row
    assert row["cost_usd_est_list"] == pytest.approx(cost_usd(r))


def test_request_params_identical_across_providers():
    """The shared settings must reach every provider unchanged."""
    caps = {REQUEST_PARAMS["anthropic"]["max_tokens"],
            REQUEST_PARAMS["openai"]["max_output_tokens"],
            REQUEST_PARAMS["openai_compatible"]["max_tokens"]}
    efforts = {REQUEST_PARAMS["anthropic"]["output_config"]["effort"],
               REQUEST_PARAMS["openai"]["reasoning"]["effort"],
               REQUEST_PARAMS["openai_compatible"]["reasoning_effort"]}
    assert caps == {SETTINGS.max_output_tokens}
    assert efforts == {SETTINGS.reasoning_effort}
    for params in REQUEST_PARAMS.values():
        assert "temperature" not in params
        assert "tools" not in params


def test_cost_uncached_vs_as_billed():
    from src.prices import cost_usd_tokens, cost_usd_uncached
    pg = PRICES["glm"]
    unc = cost_usd_tokens("glm", 450, 400, 100, as_billed=False)
    bil = cost_usd_tokens("glm", 450, 400, 100, as_billed=True)
    assert unc == pytest.approx((450 * pg.input_per_m + 100 * pg.output_per_m) / 1e6)
    assert bil == pytest.approx((50 * pg.input_per_m + 400 * pg.cached_input_per_m + 100 * pg.output_per_m) / 1e6)
    assert bil < unc
    # anthropic: input_tokens excludes cache reads, so total input = 600 + 400
    pf = PRICES["fable"]
    unc = cost_usd_tokens("fable", 600, 400, 100, as_billed=False)
    bil = cost_usd_tokens("fable", 600, 400, 100, as_billed=True)
    assert unc == pytest.approx((1000 * pf.input_per_m + 100 * pf.output_per_m) / 1e6)
    assert bil == pytest.approx((600 * pf.input_per_m + 400 * pf.cached_input_per_m + 100 * pf.output_per_m) / 1e6)
    # no cache hits: the two agree
    assert cost_usd_tokens("astra", 500, 0, 50, as_billed=True) == cost_usd_tokens("astra", 500, 0, 50, as_billed=False)
    assert cost_usd_tokens("astra", None, 0, 50, as_billed=True) is None
    r = Result(model_key="glm", model_id="x", input_tokens=450, cached_input_tokens=400, output_tokens=100)
    assert cost_usd_uncached(r) > cost_usd(r)
