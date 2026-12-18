"""Project settings: paths, model registry and run parameters.

Everything that could differ between models or runs lives here so the
paper can point at one file. Keys and the open-weight model IDs are read
from .env (see .env.example); they are never printed.

Run `python -m src.config` to check which models have credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PERTURBATION_JSON = DATA_DIR / "perturbation.json"
ITEMS_DIR = ROOT / "items"
RESULTS_DIR = ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
FIGURES_DIR = ROOT / "figures"

load_dotenv(ROOT / ".env")


# ------------------------------------------------------------- models
@dataclass(frozen=True)
class ModelSpec:
    """One model as the runner sees it."""

    name: str            # short label used in results and figures
    role: str            # "frontier" or "open"
    provider: str        # which SDK/endpoint clients.py uses:
                         #   "anthropic", "openai", "openai_compatible"
    model_id: str | None # API model identifier (None if not configured)
    key_env: str         # name of the .env variable holding the API key
    base_url: str | None = None  # custom endpoint (None = the SDK default)
    # True for endpoints that only exist at a URL we supply (a self-hosted
    # server). Without one the OpenAI SDK would fall back to api.openai.com,
    # so such a model counts as not configured until base_url is set.
    needs_base_url: bool = False

    @property
    def api_key(self) -> str | None:
        return os.getenv(self.key_env) or None

    @property
    def is_configured(self) -> bool:
        """True when everything needed to call this model is present."""
        if self.needs_base_url and not self.base_url:
            return False
        return bool(self.api_key) and bool(self.model_id)


# Anthropic: an organization-level API key (not scoped to one workspace)
# must name the workspace on every request via the anthropic-workspace-id
# header; the SDK sends it from the `workspace_id` argument. A key created
# inside a workspace does not need it. Optional, read from .env.
ANTHROPIC_WORKSPACE_ID = os.getenv("ANTHROPIC_WORKSPACE_ID") or None

# Frontier model IDs are fixed here. Open-weight IDs depend on the host,
# so they come from .env. Both open models run on Fireworks serverless
# through its OpenAI-compatible endpoint.
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

MODELS: dict[str, ModelSpec] = {
    "fable": ModelSpec(
        name="fable",
        role="frontier",
        provider="anthropic",
        model_id="claude-fable-5-1",
        key_env="ANTHROPIC_API_KEY",
    ),
    "astra": ModelSpec(
        name="astra",
        role="frontier",
        provider="openai",
        model_id="gpt-6-astra",
        key_env="OPENAI_API_KEY",
    ),
    "glm": ModelSpec(
        name="glm",
        role="open",
        provider="openai_compatible",
        model_id=os.getenv("GLM_MODEL_ID") or None,
        key_env="FIREWORKS_API_KEY",
        base_url=FIREWORKS_BASE_URL,
    ),
    "deepseek": ModelSpec(
        name="deepseek",
        role="open",
        provider="openai_compatible",
        model_id=os.getenv("DEEPSEEK_MODEL_ID") or None,
        key_env="FIREWORKS_API_KEY",
        base_url=FIREWORKS_BASE_URL,
    ),
    # the same DeepSeek V4.1 Flash release (1017) served by our own vLLM
    # on rented GPUs, so quality and cost compare like for like with the
    # Fireworks "deepseek" entry. Same provider path, so it gets exactly the
    # same request as the Fireworks models (REQUEST_PARAMS["openai_compatible"]):
    # same prompts, max_tokens and reasoning_effort. Endpoint, model id and
    # key come from .env and only exist during a rental session:
    #   SELFHOST_BASE_URL  e.g. https://<pod-host>/v1
    #   SELFHOST_MODEL_ID  the id vLLM serves (deepseek-ai/DeepSeek-V4.1-Flash-1017)
    #   SELFHOST_API_KEY   the value passed to `vllm serve --api-key`
    # Cost is GPU time, not tokens: there is no entry in prices.py, so the
    # per-request cost column stays empty and cost_model.py prices it from
    # the hourly rate. NOT part of `--models all`; name it explicitly.
    # Reasoning effort (decided Dec 16): "high" is
    # sent to both hosts. The model takes a number 1-100; the sources give 75
    # or 50 for "high" on vLLM and nothing for Fireworks, so the effective
    # effort may differ. The session records the number vLLM applies.
    "deepseek_selfhost": ModelSpec(
        name="deepseek_selfhost",
        role="open",
        provider="openai_compatible",
        model_id=os.getenv("SELFHOST_MODEL_ID") or None,
        key_env="SELFHOST_API_KEY",
        base_url=os.getenv("SELFHOST_BASE_URL") or None,
        needs_base_url=True,
    ),
}


# ------------------------------------------------------- run settings
@dataclass(frozen=True)
class RunSettings:
    """Identical for every model (identical conditions for every model).

    Any per-model deviation must be added here with a comment saying why.
    """

    # Hard cap on output tokens per response. On all four providers the
    # model's reasoning tokens count against this cap, so it is comparable.
    # 16000 was chosen (Oct 29) because the Anthropic effort guide says
    # to leave room for thinking at "high" effort; 4096 would truncate.
    max_output_tokens: int = 16000
    # Shared reasoning/effort level. REQUEST_PARAMS below maps it to each
    # provider's parameter name.
    reasoning_effort: str = "high"
    # None = do not send a temperature; the provider default applies. Many
    # reasoning models reject an explicit temperature, so sending none is the
    # only setting that is truly identical across providers.
    temperature: float | None = None
    # Per-request HTTP timeout. Streaming keeps the connection alive, so this
    # bounds a single stalled read rather than the whole response.
    request_timeout_s: float = 600.0
    # Total attempts per request in clients.py (1 original + 2 retries), on
    # rate limits and transient server errors only. SDK-internal retries are
    # turned off so nothing is retried twice.
    max_attempts: int = 3
    retry_backoff_s: float = 2.0  # sleeps 2 s, then 4 s

    # Sandbox
    sandbox_timeout_s: float = 120.0

    # Grading: fixed before any model is run; do not change after a
    # run without starting a new run_id.
    relative_tolerance: float = 0.01

    # Cost guard: default ceiling for --max-usd. Deliberately low.
    default_max_usd: float = 2.0


SETTINGS = RunSettings()

# How the shared settings are expressed in each provider's API. clients.py
# merges these into the request. Every model gets the same system prompt,
# user prompt, output cap and effort level; only the parameter *names*
# differ, and each difference is justified here (identical conditions for every model).
#
# Effort = "high" on every model:
# - anthropic: `output_config.effort`. Fable 5.1 has thinking always on
#   (no `thinking` parameter is sent; an explicit config returns HTTP 400)
#   and five effort levels low/medium/high/xhigh/max, default "high".
#   Source: platform.claude.com/docs/en/build-with-claude/effort (Oct 29,
#   2026) and the anthropic 2.3.0 SDK types.
# - openai: Responses API `reasoning.effort`. gpt-6-astra lists
#   low/medium/high/xhigh/max (official model page, Oct 29, 2026, via
#   search snippet; the docs host was unreachable from the build session)
#   and the openai 3.41.0 SDK types include "high". Confirmed against the SDK.
# - openai_compatible (Fireworks): Chat Completions `reasoning_effort` with
#   only low/medium/high, so "high" is the top level there but the middle
#   of five on the frontier models. Confirmed by the Oct 28 smoke test.
#   Report this asymmetry in the paper.
#
# Output cap: `max_tokens` (Anthropic, Fireworks) and `max_output_tokens`
# (OpenAI Responses) all include reasoning tokens.
#
# Other per-provider items:
# - openai `store=False`: do not keep the exchange on OpenAI's servers.
#   Anthropic and Fireworks have no equivalent request flag.
# - Fireworks `stream_options.include_usage`: required for the final chunk
#   to carry token counts. Anthropic and OpenAI streams always report usage.
REQUEST_PARAMS: dict[str, dict] = {
    "anthropic": {
        "max_tokens": SETTINGS.max_output_tokens,
        "output_config": {"effort": SETTINGS.reasoning_effort},
    },
    "openai": {
        "max_output_tokens": SETTINGS.max_output_tokens,
        "reasoning": {"effort": SETTINGS.reasoning_effort},
        "store": False,
    },
    "openai_compatible": {
        "max_tokens": SETTINGS.max_output_tokens,
        "reasoning_effort": SETTINGS.reasoning_effort,
        "stream_options": {"include_usage": True},
    },
}

# Dataset the models see inside the sandbox (built by data_prep.py).
PERTURBED_CSV = PROCESSED_DIR / "power_perturbed.csv"
CLEAN_PARQUET = PROCESSED_DIR / "household_clean.parquet"
# Original data (original column names and dates), CSV form for the sandbox;
# used only by the memorization check (`--dataset original`).
ORIGINAL_CSV = PROCESSED_DIR / "power_original.csv"


def describe() -> str:
    """Human-readable status of every model. Never includes key values."""
    lines = [f"{'model':17} {'role':9} {'provider':18} {'model_id':48} key      status"]
    for spec in MODELS.values():
        key = "present" if spec.api_key else "MISSING"
        model_id = spec.model_id or "MISSING"
        status = "ready" if spec.is_configured else "not configured"
        lines.append(
            f"{spec.name:17} {spec.role:9} {spec.provider:18} {model_id:48} "
            f"{key:8} {status}"
        )
    lines.append("")
    lines.append(f"settings: {SETTINGS}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
