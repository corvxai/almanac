"""Provider Gateway — the validator's proxy layer for all agent data access.

Every call an agent makes flows through here. The gateway:
1. Dispatches to the correct provider adapter
2. Hashes the raw response (SHA-256)
3. Runs the evidence extraction pipeline
4. Returns data to the agent
5. Logs the complete ProviderCall record

The agent cannot influence what gets recorded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from src.core import constants
from src.core.schemas import ProviderCall, ProviderTier, ResponseMeta, UsageMeta
from src.gateway.cost_estimator import estimate_cost_usd
from src.gateway.extractor import extract_evidence, extract_sources
from src.gateway.providers.base import BaseProvider

logger = logging.getLogger("almanac.gateway")


def default_summarise_params(call_type: str, params: dict[str, Any]) -> str:
    """Same default `BaseProvider.summarise_params` produces, but standalone.

    The validator-local proxy does not hold a `BaseProvider` instance — it only
    forwards POSTs to the central gateway — so it needs an off-provider
    fallback to fill `ProviderCall.query_params_summary`.
    """
    parts = [f"{k}={v}" for k, v in sorted(params.items())]
    return f"{call_type}({', '.join(parts)})"


# Per-call cap on text retained for the trace validity checks, so one agent
# cannot hold or make the validator tokenise an unbounded amount of text.
_CHECK_TEXT_MAX_CHARS = 200_000
# Response fields that describe the call rather than carry what the agent read.
_RESPONSE_METADATA_KEYS = frozenset(
    {
        "id", "model", "object", "role", "type", "name", "index", "status", "created",
        "provider", "service_tier", "system_fingerprint", "finish_reason",
        "native_finish_reason", "stop_reason", "stop_sequence", "signature",
        "encrypted_content", "encrypted_index", "tool_use_id", "tool_call_id", "call_id",
        # The Sub41 gateway's normalised completion: text is in `output`.
        "finishReason", "upstreamId", "costMicro", "providerCostMicro", "balanceAfterMicro",
        # Cited hostnames describe sources; the agent did not read them as text.
        "citationHosts",
    }
)


def _joined_strings(value: Any, skip_keys: frozenset[str] = frozenset()) -> str:
    """Every string in a JSON-like value, in order, joined and capped.

    Over the cap, the head and the tail are kept, so text at either end of a
    long prompt (context first, question last) is still seen. Iterative so a
    deeply nested agent-supplied payload cannot exhaust the stack.
    """
    parts: list[str] = []
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            stack.extend(v for k, v in reversed(list(item.items())) if k not in skip_keys)
        elif isinstance(item, list):
            stack.extend(reversed(item))
    if sum(len(p) + 1 for p in parts) <= _CHECK_TEXT_MAX_CHARS:
        return "\n".join(parts)
    half = _CHECK_TEXT_MAX_CHARS // 2
    head: list[str] = []
    size = 0
    for part in parts:
        head.append(part[: half - size])
        size += len(head[-1]) + 1
        if size >= half:
            break
    tail: list[str] = []
    size = 0
    for part in reversed(parts):
        tail.append(part[-(half - size):])
        size += len(tail[-1]) + 1
        if size >= half:
            break
    return ("\n".join(head))[:half] + "\n" + ("\n".join(reversed(tail)))[-(half - 1):]


# Request fields that name the call rather than say anything: a model id such
# as "openai/gpt-5:online" must not count as question words.
_PROMPT_METADATA_KEYS = frozenset({"provider", "model", "role"})

_SOURCE_URL_KEYS = frozenset({"url", "uri", "citations"})


def _source_url_count(raw_response: Any) -> int:
    """Distinct links a response returned in structured source fields
    (citation annotations, search results, grounding chunks). Links the model
    merely wrote in its prose are not counted, so a prompt cannot fake them."""
    # The Sub41 gateway strips the provider payload and reports the count itself.
    reported = raw_response.get("citationCount") if isinstance(raw_response, dict) else None
    if isinstance(reported, int) and not isinstance(reported, bool) and reported > 0:
        return reported
    urls: set[str] = set()
    stack: list[tuple[str, Any]] = [("", raw_response)]
    visited = 0
    while stack and visited < 100_000:
        key, item = stack.pop()
        visited += 1
        if isinstance(item, str):
            if key in _SOURCE_URL_KEYS and item.lower().startswith(("http://", "https://")):
                urls.add(item)
        elif isinstance(item, dict):
            stack.extend((str(k), v) for k, v in item.items())
        elif isinstance(item, list):
            stack.extend((key, v) for v in item)
    return len(urls)


def _web_search_requests(raw_response: Any) -> int:
    """Web searches the provider reported running for this call: the Sub41
    gateway's `webSearchRequests`, or OpenRouter's
    `usage.server_tool_use_details.web_search_requests` on a direct call."""
    if not isinstance(raw_response, dict):
        return 0
    reported = raw_response.get("webSearchRequests")
    if reported is None:
        usage = raw_response.get("usage")
        details = usage.get("server_tool_use_details") if isinstance(usage, dict) else None
        reported = details.get("web_search_requests") if isinstance(details, dict) else None
    if isinstance(reported, int) and not isinstance(reported, bool) and reported > 0:
        return reported
    return 0


def build_provider_call_record(
    *,
    call_index: int,
    provider_id: str,
    provider_tier: ProviderTier,
    call_type: str,
    params: dict[str, Any],
    query_params_summary: str,
    raw_response: dict[str, Any],
    latency_ms: int,
    prompt_source: Any = None,
) -> ProviderCall:
    """Build a fully-populated `ProviderCall` from a raw response.

    Pure function — does not mutate any caller state. Used by both
    `ProviderGateway.call_provider` (validator in-process path) and
    `local_proxy` (validator-side proxy path) so the trace shape is identical
    regardless of whether the agent ran in-process or in a sandbox.
    """
    raw_json = json.dumps(raw_response, sort_keys=True, default=str)
    _log_provider_response(
        provider_id=provider_id,
        call_type=call_type,
        raw_json=raw_json,
        latency_ms=latency_ms,
    )
    raw_hash = hashlib.sha256(raw_json.encode()).hexdigest()

    evidence = extract_evidence(provider_id, call_type, raw_response)
    sources_accessed = extract_sources(provider_id, raw_response)

    response_bytes = len(raw_json.encode())
    record_count = None
    if isinstance(raw_response.get("results"), list):
        record_count = len(raw_response["results"])
    elif isinstance(raw_response.get("price_history"), list):
        record_count = len(raw_response["price_history"])

    now = datetime.now(timezone.utc)
    meta = ResponseMeta(
        response_size_bytes=response_bytes,
        record_count=record_count,
        data_freshness=now,
    )
    usage_meta, provider_usage_raw = ProviderGateway._normalise_usage(raw_response)
    # What was actually sent upstream when the caller knows it; params otherwise.
    sent = params if prompt_source is None else prompt_source
    model = _extract_model(sent if isinstance(sent, dict) else params, raw_response)
    if usage_meta is not None and usage_meta.cost is None:
        est = estimate_cost_usd(provider_id, model, usage_meta, provider_usage_raw)
        if est is not None:
            usage_meta.cost = est
    cost_units = usage_meta.cost if usage_meta is not None and usage_meta.cost is not None else 0.0

    return ProviderCall(
        call_index=call_index,
        provider_id=provider_id,
        model=model,
        provider_tier=provider_tier,
        call_type=call_type,
        query_params_summary=query_params_summary,
        response_meta=meta,
        usage_meta=usage_meta,
        provider_usage_raw=provider_usage_raw,
        extracted_evidence=evidence,
        sources_accessed=sources_accessed,
        raw_response_hash=raw_hash,
        latency_ms=latency_ms,
        cost_units=cost_units,
        prompt_text=_joined_strings(sent, _PROMPT_METADATA_KEYS),
        # All text the agent received: every content block, tool or search
        # result, reasoning trace and citation, not just the first completion.
        response_text=_joined_strings(raw_response, _RESPONSE_METADATA_KEYS),
        source_url_count=_source_url_count(raw_response),
        web_search_requests=_web_search_requests(raw_response),
    )


def _raw_response_debug_enabled() -> bool:
    """Full payload dumps: off by default; ``GATEWAY_DEBUG_RAW_RESPONSE=1`` opts in."""
    v = os.environ.get("GATEWAY_DEBUG_RAW_RESPONSE", "").strip().lower()
    if v:
        return v in {"1", "true", "yes", "on"}
    return bool(constants.GATEWAY.debug_log_raw_response)


def _log_provider_response(
    *,
    provider_id: str,
    call_type: str,
    raw_json: str,
    latency_ms: int,
) -> None:
    """Always log a short success line; dump the raw payload only when debug is on."""
    size = len(raw_json)
    logger.info(
        "Provider call ok provider=%s call_type=%s latency_ms=%d size=%d",
        provider_id,
        call_type,
        latency_ms,
        size,
    )
    if not _raw_response_debug_enabled():
        return
    max_chars = max(0, int(constants.GATEWAY.debug_raw_response_max_chars))
    if max_chars > 0 and size > max_chars:
        logger.warning(
            "Gateway raw response debug provider=%s call_type=%s size=%d truncated=true payload=%s...(truncated %d chars)",
            provider_id,
            call_type,
            size,
            raw_json[:max_chars],
            size - max_chars,
        )
        return
    logger.warning(
        "Gateway raw response debug provider=%s call_type=%s size=%d truncated=false payload=%s",
        provider_id,
        call_type,
        size,
        raw_json,
    )


class ProviderGateway:
    """Central proxy that mediates all agent ↔ provider communication."""

    def __init__(self, providers: dict[str, BaseProvider] | None = None):
        self._providers: dict[str, BaseProvider] = providers or {}
        self._call_log: list[ProviderCall] = []
        self._call_counter: int = 0

    def register_provider(self, provider: BaseProvider) -> None:
        self._providers[provider.provider_id] = provider

    @property
    def call_log(self) -> list[ProviderCall]:
        """Read-only access to the accumulated call records."""
        return list(self._call_log)

    def reset(self) -> None:
        """Clear call log for a fresh execution."""
        self._call_log.clear()
        self._call_counter = 0

    def call_provider(
        self,
        provider_id: str,
        call_type: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a provider call, record everything, return data to caller.

        This is the ONLY way agents should access external data.
        """
        provider = self._providers.get(provider_id)
        if provider is None:
            raise ValueError(
                f"Unknown provider '{provider_id}'. "
                f"Available: {list(self._providers.keys())}"
            )

        call_index = self._call_counter
        self._call_counter += 1

        t0 = time.monotonic()
        raw_response = provider.call(call_type, params)
        latency_ms = int((time.monotonic() - t0) * 1000)

        provider_call = build_provider_call_record(
            call_index=call_index,
            provider_id=provider_id,
            provider_tier=provider.provider_tier,
            call_type=call_type,
            params=params,
            query_params_summary=provider.summarise_params(call_type, params),
            raw_response=raw_response,
            latency_ms=latency_ms,
        )
        self._call_log.append(provider_call)

        return raw_response

    @staticmethod
    def _normalise_usage(raw_response: dict[str, Any]) -> tuple[UsageMeta | None, dict[str, Any] | None]:
        usage = raw_response.get("usage")
        usage_meta = raw_response.get("usageMetadata")

        if isinstance(usage, dict):
            prompt_tokens = _safe_int(usage.get("prompt_tokens"))
            completion_tokens = _safe_int(usage.get("completion_tokens"))
            input_tokens = _safe_int(usage.get("input_tokens"))
            output_tokens = _safe_int(usage.get("output_tokens"))
            # OpenRouter/other providers often use camelCase usage keys.
            if prompt_tokens is None:
                prompt_tokens = _safe_int(usage.get("promptTokens"))
            if completion_tokens is None:
                completion_tokens = _safe_int(usage.get("completionTokens"))
            if input_tokens is None:
                input_tokens = _safe_int(usage.get("inputTokens"))
            if output_tokens is None:
                output_tokens = _safe_int(usage.get("outputTokens"))
            if prompt_tokens is None and input_tokens is not None:
                prompt_tokens = input_tokens
            if completion_tokens is None and output_tokens is not None:
                completion_tokens = output_tokens
            total_tokens = _safe_int(usage.get("total_tokens"))
            if total_tokens is None:
                total_tokens = _safe_int(usage.get("totalTokens"))
            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens

            prompt_details = usage.get("prompt_tokens_details")
            cost_details = usage.get("cost_details")
            completion_details = usage.get("completion_tokens_details")
            cached_tokens = None
            if isinstance(prompt_details, dict):
                cached_tokens = _safe_int(prompt_details.get("cached_tokens"))
            if cached_tokens is None:
                cached_tokens = _safe_int(usage.get("cache_read_input_tokens"))
            if cached_tokens is None:
                cached_tokens = _safe_int(usage.get("cacheReadInputTokens"))
            reasoning_tokens = None
            if isinstance(completion_details, dict):
                reasoning_tokens = _safe_int(completion_details.get("reasoning_tokens"))
            cost = _safe_float(usage.get("cost"))
            if cost is None:
                cost = _safe_float(usage.get("costUsd"))
            if cost is None and isinstance(cost_details, dict):
                cost = _safe_float(cost_details.get("upstream_inference_cost"))

            return UsageMeta(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
                cost=cost,
                is_byok=_safe_bool(usage.get("is_byok")),
            ), usage

        if isinstance(usage_meta, dict):
            prompt_tokens = _safe_int(usage_meta.get("promptTokenCount"))
            completion_tokens = _safe_int(usage_meta.get("candidatesTokenCount"))
            total_tokens = _safe_int(usage_meta.get("totalTokenCount"))
            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens

            return UsageMeta(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ), usage_meta

        return None, None


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes"}:
            return True
        if v in {"false", "0", "no"}:
            return False
    return None


def _extract_model(params: dict[str, Any], raw_response: dict[str, Any]) -> str | None:
    model = params.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    raw_model = raw_response.get("model")
    if isinstance(raw_model, str) and raw_model.strip():
        return raw_model.strip()
    raw_model_version = raw_response.get("modelVersion")
    if isinstance(raw_model_version, str) and raw_model_version.strip():
        return raw_model_version.strip()
    return None
