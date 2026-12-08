"""Canonical, dependency-free provider capability map.

Single source of truth for each provider's default call type. All providers
speak the LLM *completions* shape (model/messages/max_tokens/...); agents do
their own research via those completions (e.g. OpenRouter ``:online`` models).

Imported by the sandbox provider factory (`agent/runner_entrypoint.py`), the
validator-local proxy (`gateway/local_proxy.py`), and available to the gateway
server, so the three cannot drift.
"""
from __future__ import annotations

_DEFAULT_CALL_TYPE: dict[str, str] = {
    "anthropic": "messages",
    "openrouter": "chat_completion",
    "openai": "chat_completion",
    "grok": "chat_completion",
    "gemini": "generate_content",
    "perplexity": "chat_completion",
}


# Model families that search the web on every call. Any OpenRouter model id
# with the `:online` suffix searches too (OpenRouter's web plugin, or the
# model's native engine). Surveyed from the OpenRouter catalog on 2026-11-30.
_ALWAYS_SEARCH_MODEL_PREFIXES = ("perplexity/sonar", "openrouter/fusion")
_ALWAYS_SEARCH_PROVIDERS = frozenset({"perplexity"})


def is_search_capable(provider_id: str | None, model: str | None) -> bool:
    """True when a call to this provider and model searches the web.

    Agents can select search only through the model id: the Sub41 gateway does
    not forward OpenRouter's `plugins` or `web_search_options`.
    """
    provider = (provider_id or "").strip().lower()
    if provider in _ALWAYS_SEARCH_PROVIDERS:
        return True
    name = (model or "").strip().lower()
    return name.endswith(":online") or name.startswith(_ALWAYS_SEARCH_MODEL_PREFIXES)


def provider_default_call_type(provider_id: str) -> str:
    """Default call type for a provider (fallback: chat_completion)."""
    return _DEFAULT_CALL_TYPE.get(provider_id, "chat_completion")
