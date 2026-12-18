"""List prices per model and an *estimated* cost per response.

Everything here is a published list price (USD per 1M tokens, standard
non-batch tier) copied by hand with its source and the date it was read.
Token counts are measured (they come from the API), but the dollar figure
is an estimate: it assumes list price, ignores free credits, discounts and
rounding on the provider's side. Column and function names say so.

Re-check every source on the day of a full run and update `retrieved`.
Each price records its source page and the date it was read.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import MODELS

# Name to use for the cost column in results CSVs, so the estimate is
# labeled as one wherever it appears (estimates are labeled as estimates).
COST_COLUMN = "cost_usd_est_list"

# Batch APIs (not used in this study) bill at half these rates on all three providers.
BATCH_DISCOUNT = 0.5


@dataclass(frozen=True)
class Price:
    """List price for one model, USD per 1M tokens."""

    input_per_m: float          # uncached input tokens
    cached_input_per_m: float   # input tokens served from the prompt cache
    output_per_m: float         # output tokens, reasoning included
    source: str                 # URL or description of where it was read
    retrieved: str              # ISO date the price was read
    # Anthropic charges a premium to *write* a prompt cache entry (5-minute
    # TTL). OpenAI and Fireworks do not. None = provider has no such charge.
    cache_write_per_m: float | None = None


PRICES: dict[str, Price] = {
    "fable": Price(
        input_per_m=10.00,
        cached_input_per_m=0.25,
        output_per_m=50.00,
        cache_write_per_m=12.50,
        source="https://platform.claude.com/docs/en/about-claude/pricing",
        retrieved="2026-10-29",
    ),
    "astra": Price(
        input_per_m=10.00,
        cached_input_per_m=1.00,
        output_per_m=50.00,
        source="https://developers.openai.com/api/docs/pricing",
        retrieved="2026-10-28",
    ),
    "glm": Price(
        input_per_m=1.40,
        cached_input_per_m=0.26,
        output_per_m=4.40,
        source="https://fireworks.ai/models/fireworks/glm-5p3",
        retrieved="2026-10-28",
    ),
    "deepseek": Price(
        input_per_m=0.30,
        cached_input_per_m=0.006,
        output_per_m=1.20,
        source="Fireworks model page for deepseek-v4p1-flash-1017, read Oct 28, 2026",
        retrieved="2026-10-28",
    ),
}


def _total_input_tokens(provider: str, input_tokens: int, cached: int) -> int:
    """All input tokens, cached or not. Providers report differently:
      - anthropic: `input_tokens` EXCLUDES cache reads (reported apart)
      - openai / openai_compatible: `input_tokens` INCLUDES cached tokens
    """
    return input_tokens + cached if provider == "anthropic" else input_tokens


def cost_usd_tokens(model_key: str, input_tokens, cached_input_tokens, output_tokens,
                    *, as_billed: bool) -> float | None:
    """Estimated cost at list price for one response's token counts.

    as_billed=True : cached input tokens at the cached-input price (what the
                     provider would bill, given its cache behaviour).
    as_billed=False: every input token at the uncached input price. Removes
                     the provider's automatic caching from the comparison
                     (Fireworks auto-cached some prompts, the frontier calls
                     had no cache hits), so this is the like-for-like figure.
    Reasoning tokens are a subset of output_tokens on every provider and are
    not priced again. Returns None when a needed count is missing.
    """
    price = PRICES.get(model_key)
    spec = MODELS.get(model_key)
    if price is None or spec is None or input_tokens is None or output_tokens is None:
        return None
    cached = int(cached_input_tokens or 0)
    total_in = _total_input_tokens(spec.provider, int(input_tokens), cached)
    if as_billed:
        input_usd = (total_in - cached) * price.input_per_m + cached * price.cached_input_per_m
    else:
        input_usd = total_in * price.input_per_m
    # Phase A sends no cache_control, so there are no cache writes to price.
    # Batch mode with caching would need to add Anthropic's cache-write tokens
    # here using `cache_write_per_m`.
    return (input_usd + int(output_tokens) * price.output_per_m) / 1_000_000


def cost_usd(result) -> float | None:
    """As-billed estimate for a `clients.Result` (see cost_usd_tokens)."""
    return cost_usd_tokens(result.model_key, result.input_tokens, result.cached_input_tokens,
                           result.output_tokens, as_billed=True)


def cost_usd_uncached(result) -> float | None:
    """Uncached-input estimate for a `clients.Result` (see cost_usd_tokens)."""
    return cost_usd_tokens(result.model_key, result.input_tokens, result.cached_input_tokens,
                           result.output_tokens, as_billed=False)


def describe() -> str:
    lines = [f"{'model':10}{'input':>8}{'cached':>8}{'output':>8}  retrieved   source"]
    for key, p in PRICES.items():
        lines.append(
            f"{key:10}{p.input_per_m:>8.2f}{p.cached_input_per_m:>8.3f}"
            f"{p.output_per_m:>8.2f}  {p.retrieved}  {p.source}"
        )
    lines.append("USD per 1M tokens, list price, standard tier. Costs computed from these are estimates.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
