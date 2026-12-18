"""The self-hosted model path end to end without a GPU: a local mock
OpenAI-compatible server that streams the way vLLM does (`reasoning` deltas,
usage on the last chunk), called through the real OpenAI SDK by clients.ask()."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src import clients
from src.config import MODELS, REQUEST_PARAMS, SETTINGS
from src.prices import cost_usd

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
SEEN: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):          # keep test output quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})

        def chunk(delta=None, finish=None, usage=None):
            d = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": MODEL_ID,
                 "choices": [] if delta is None and finish is None else
                 [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
            if usage:
                d["usage"] = usage
            return f"data: {json.dumps(d)}\n\n".encode()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part in (chunk({"role": "assistant", "content": ""}),
                     chunk({"reasoning": "No rows for "}), chunk({"reasoning": "that date."}),
                     chunk({"content": "This cannot be "}), chunk({"content": "answered."}),
                     chunk({}, finish="stop"),
                     chunk(usage={"prompt_tokens": 490, "completion_tokens": 60, "total_tokens": 550,
                                  "completion_tokens_details": {"reasoning_tokens": 45}}),
                     b"data: [DONE]\n\n"):
            self.wfile.write(part)
            self.wfile.flush()


@pytest.fixture
def server(monkeypatch):
    SEEN.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("SELFHOST_API_KEY", "pod-key")
    monkeypatch.setitem(MODELS, "deepseek_selfhost", replace(
        MODELS["deepseek_selfhost"], model_id=MODEL_ID,
        base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1"))
    yield srv
    srv.shutdown()


def test_selfhost_request_is_identical_to_fireworks_and_parsed(server):
    pytest.importorskip("openai")  # sends a real request through the OpenAI SDK
    r = clients.ask("deepseek_selfhost", "SYSTEM", "QUESTION")
    assert r.error is None and r.attempts == 1
    assert r.response_text == "This cannot be answered." and r.stop_reason == "stop"
    assert r.reasoning_text == "No rows for that date."           # vLLM's `reasoning` field
    assert (r.input_tokens, r.output_tokens, r.reasoning_tokens) == (490, 60, 45)
    assert r.latency_s is not None and r.latency_s > 0
    assert cost_usd(r) is None                                    # GPU time, not tokens

    sent = SEEN[0]
    assert sent["path"] == "/v1/chat/completions" and sent["auth"] == "Bearer pod-key"
    body = sent["body"]
    assert body["model"] == MODEL_ID and body["stream"] is True
    assert body["messages"] == [{"role": "system", "content": "SYSTEM"},
                                {"role": "user", "content": "QUESTION"}]
    # exactly the shared settings, nothing model-specific (identical conditions for every model)
    assert body["max_tokens"] == SETTINGS.max_output_tokens
    assert body["reasoning_effort"] == SETTINGS.reasoning_effort
    assert set(body) == {"model", "messages", "stream"} | set(REQUEST_PARAMS["openai_compatible"])
    fireworks = clients.build_request(replace(MODELS["deepseek"], model_id="x"), "SYSTEM", "QUESTION")
    selfhost = clients.build_request(MODELS["deepseek_selfhost"], "SYSTEM", "QUESTION")
    assert {k: v for k, v in fireworks.items() if k != "model"} == \
           {k: v for k, v in selfhost.items() if k != "model"}


def test_selfhost_needs_a_base_url(monkeypatch):
    monkeypatch.setenv("SELFHOST_API_KEY", "pod-key")
    spec = replace(MODELS["deepseek_selfhost"], model_id=MODEL_ID, base_url=None)
    monkeypatch.setitem(MODELS, "deepseek_selfhost", spec)
    assert not spec.is_configured                 # never falls back to api.openai.com
    with pytest.raises(ValueError, match="base URL"):
        clients.ask("deepseek_selfhost", "s", "u")
    assert replace(spec, base_url="http://x/v1").is_configured


def test_selfhost_is_not_in_the_default_model_list():
    from src.run import DEFAULT_MODEL_ORDER
    assert "deepseek_selfhost" not in DEFAULT_MODEL_ORDER
