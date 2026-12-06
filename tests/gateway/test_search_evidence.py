"""Search capability and search evidence on provider calls (trace checks v2)."""

from __future__ import annotations

import pytest

from src.core.schemas import ProviderTier
from src.gateway.gateway import _web_search_requests, build_provider_call_record
from src.gateway.provider_capabilities import is_search_capable


@pytest.mark.parametrize(
    ("provider_id", "model", "expected"),
    [
        ("openrouter", "openai/gpt-4o-mini:online", True),
        ("openrouter", "x-ai/grok-4.3:online", True),
        ("openrouter", "OpenAI/GPT-6-Luna:Online", True),
        ("openrouter", "perplexity/sonar", True),
        ("openrouter", "perplexity/sonar-reasoning-pro", True),
        ("openrouter", "openrouter/fusion", True),
        ("perplexity", "sonar", True),
        ("openrouter", "openai/gpt-4o-mini", False),
        ("openrouter", "anthropic/claude-sonnet-4-6", False),
        ("openrouter", "relace/relace-search", False),
        ("openrouter", "nousresearch/hermes-4-405b", False),
        ("engy", "gpt-6-luna", False),
        ("grok", "grok-4.3", False),
        ("openrouter", None, False),
        (None, None, False),
    ],
)
def test_is_search_capable(provider_id, model, expected) -> None:
    assert is_search_capable(provider_id, model) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"webSearchRequests": 2}, 2),
        ({"usage": {"server_tool_use_details": {"web_search_requests": 1}}}, 1),
        # The gateway's own count wins over a raw usage block.
        ({"webSearchRequests": 0, "usage": {"server_tool_use_details": {"web_search_requests": 3}}}, 0),
        ({"webSearchRequests": True}, 0),
        ({"webSearchRequests": "2"}, 0),
        ({"webSearchRequests": -1}, 0),
        ({"usage": {"server_tool_use_details": None}}, 0),
        ({"usage": "x"}, 0),
        ({}, 0),
        ("not a dict", 0),
    ],
)
def test_web_search_requests(raw, expected) -> None:
    assert _web_search_requests(raw) == expected


def test_sub41_completion_record_keeps_search_evidence_and_drops_hostnames() -> None:
    # The body the validator's local proxy receives from /v1/gateway/validator/completions.
    raw = {
        "provider": "openrouter",
        "model": "openai/gpt-5.4-mini",
        "output": "NVIDIA closed at 150.49 on the most recent trading day.",
        "citationCount": 0,
        "citationHosts": ["finance.yahoo.com", "www.nasdaq.com"],
        "webSearchRequests": 1,
        "costMicro": "1200",
    }
    record = build_provider_call_record(
        call_index=0,
        provider_id="openrouter",
        provider_tier=ProviderTier.SEARCH,
        call_type="chat_completion",
        params={"model": "openai/gpt-5.4-mini:online"},
        query_params_summary="q",
        raw_response=raw,
        latency_ms=10,
    )
    assert record.web_search_requests == 1
    assert record.source_url_count == 0
    assert "NVIDIA closed at 150.49" in record.response_text
    assert "finance.yahoo.com" not in record.response_text
    assert "nasdaq" not in record.response_text
    # In-memory only: never in the stored trace or the submit payload.
    dumped = record.model_dump()
    assert "web_search_requests" not in dumped
    assert "response_text" not in dumped
