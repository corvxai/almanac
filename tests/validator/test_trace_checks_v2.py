"""checksVersion 2: research must come from a search-capable call, plus the
audit numbers sent beside the flags."""

from __future__ import annotations

from types import SimpleNamespace

from src.validator.forecasting.trace_validity import compute_trace_checks

QUESTION = "Will NVIDIA (NVDA) finish week of November 16 above $165?"
RESPONSE = "NVIDIA shares closed the week of November 16 at 171 dollars after strong data center sales."
REASONING = "NVIDIA shares closed the week of November 16 at 171 dollars, so above 165 looks likely."

# Every key the Release 1 gateway TraceChecksDto accepts for checksVersion 2.
# The gateway rejects unknown keys and nulls, so the validator must stay inside this.
GATEWAY_V2_KEYS = {
    "checksVersion", "researchCallMissing", "questionCoverage", "researchCoverage",
    "questionCoverageWithDescription", "coverageWords", "callCount", "emptyResponseCount",
    "searchCapableCallCount", "searchedCallCount", "writerCallIndex", "writerSourced",
    "writerSearchCapable", "reasoningUnsupported", "reasoningOverlap",
    "reasoningOverlapOtherCalls", "sourcedCallCount",
}


def _call(prompt, response=RESPONSE, model="perplexity/sonar", provider="openrouter", **extra):
    return SimpleNamespace(prompt_text=prompt, response_text=response, provider_id=provider, model=model, **extra)


def _checks(calls, reasoning=REASONING, description=""):
    return compute_trace_checks(
        question=QUESTION, provider_calls=calls, reasoning=reasoning, description=description
    )


def test_question_in_a_non_search_call_is_not_research() -> None:
    checks = _checks([_call(QUESTION, model="openai/gpt-4o-mini")])
    assert checks["questionCoverage"] == 1.0
    assert checks["researchCoverage"] == 0.0
    assert checks["researchCallMissing"] is True
    assert checks["searchCapableCallCount"] == 0


def test_question_in_an_online_call_is_research() -> None:
    for model in ("openai/gpt-4o-mini:online", "x-ai/grok-4.3:online", "perplexity/sonar-pro"):
        checks = _checks([_call(QUESTION, model=model)])
        assert checks["researchCallMissing"] is False, model
        assert checks["researchCoverage"] == 1.0


def test_research_coverage_uses_only_search_capable_calls() -> None:
    # The chat model saw the question; the search call only got a ticker.
    checks = _checks([_call(QUESTION, model="openai/gpt-4o-mini"), _call("NVDA stock price")])
    assert checks["questionCoverage"] == 1.0
    assert checks["researchCoverage"] == round(1 / 8, 4)
    assert checks["researchCallMissing"] is True


def test_coverage_words_classify_the_gate_call() -> None:
    # Content words: nvidia, nvda (ticker), finish, week, november, 16, above, 165.
    checks = _checks([_call("NVDA stock price")])
    assert checks["coverageWords"] == {
        "matched": {"alpha": 0, "numeric": 0, "ticker": 1},
        "unmatched": {"alpha": 5, "numeric": 2, "ticker": 0},
    }
    # Without a search-capable call, the best call overall is described.
    plain = _checks([_call("nvidia week november", model="openai/gpt-4o-mini")])
    assert plain["coverageWords"]["matched"] == {"alpha": 3, "numeric": 0, "ticker": 0}


def test_call_counts() -> None:
    calls = [
        _call(QUESTION, source_url_count=3),
        _call("background", model="openai/gpt-5.4-mini:online", web_search_requests=1),
        _call("summarise", response="", model="openai/gpt-4o-mini"),
    ]
    checks = _checks(calls)
    assert checks["callCount"] == 3
    assert checks["emptyResponseCount"] == 1
    assert checks["searchCapableCallCount"] == 2
    # Searched: citations returned, or the provider reported running a search.
    assert checks["searchedCallCount"] == 2
    assert checks["sourcedCallCount"] == 1


def test_writer_fields() -> None:
    research = _call(QUESTION, response="Data center sales were strong.", source_url_count=2)
    writer = _call("Write a forecast.", response=REASONING, model="openai/gpt-4o-mini")
    checks = _checks([research, writer])
    assert checks["writerCallIndex"] == 1
    assert checks["writerSearchCapable"] is False
    assert checks["writerSourced"] is False

    sourced_writer = _checks([_call(QUESTION, response=REASONING, source_url_count=4)])
    assert sourced_writer["writerCallIndex"] == 0
    assert sourced_writer["writerSearchCapable"] is True
    assert sourced_writer["writerSourced"] is True


def test_no_writer_when_nothing_matches_the_reasoning() -> None:
    checks = _checks([_call(QUESTION, response="Unrelated filler text about weather.")])
    assert checks["writerCallIndex"] is None
    assert checks["writerSourced"] is False
    assert checks["writerSearchCapable"] is False
    assert checks["reasoningOverlapOtherCalls"] == 0


def test_coverage_with_description() -> None:
    description = "Resolves on the official NASDAQ closing price on Friday November 20."
    covered = _checks([_call(f"{QUESTION} {description}")], description=description)
    assert covered["questionCoverageWithDescription"] == 1.0
    question_only = _checks([_call(QUESTION)], description=description)
    assert 0 < question_only["questionCoverageWithDescription"] < 1.0


def test_payload_fits_the_gateway_contract() -> None:
    scenarios = [
        _checks([]),
        _checks([SimpleNamespace(provider_id="anthropic")]),
        _checks([_call(QUESTION), _call("x", response="", model="openai/gpt-4o-mini")]),
        _checks([_call(QUESTION, response=REASONING, source_url_count=1, web_search_requests=2)]),
    ]
    for checks in scenarios:
        assert set(checks) <= GATEWAY_V2_KEYS
        assert {"checksVersion", "researchCallMissing"} <= set(checks)
        for key, value in checks.items():
            # The gateway rejects null everywhere except writerCallIndex.
            assert value is not None or key == "writerCallIndex", key
            if isinstance(value, bool) or key in {"coverageWords", "writerCallIndex"}:
                continue
            assert isinstance(value, (int, float)) and value >= 0, key
        for side in ("matched", "unmatched"):
            assert set(checks["coverageWords"][side]) == {"alpha", "numeric", "ticker"}


def test_many_large_prompts_cannot_stall_the_checks(monkeypatch) -> None:
    import time

    import pytest

    from src.validator.forecasting import trace_validity
    from src.validator.forecasting.trace_validity import TraceCheckBudgetExceeded

    monkeypatch.setattr(trace_validity, "CHECK_TIME_BUDGET_SECONDS", 0.2)
    big = "filler word " * 18_000  # ~200k chars, the per-call text cap
    # Short responses, huge prompts: the prompt passes are what must be budgeted.
    calls = [_call(big, response="ok") for _ in range(300)]
    started = time.monotonic()
    with pytest.raises(TraceCheckBudgetExceeded):
        _checks(calls)
    # Bounded by the budget plus one call's work, not by the number of calls.
    assert time.monotonic() - started < 2.0


def _record(params: dict, prompt_source: dict | None = None):
    from src.core.schemas import ProviderTier
    from src.gateway.gateway import build_provider_call_record

    return build_provider_call_record(
        call_index=0,
        provider_id="openrouter",
        provider_tier=ProviderTier.INFERENCE,
        call_type="chat_completion",
        params=params,
        query_params_summary="q",
        raw_response={"output": RESPONSE},
        latency_ms=5,
        prompt_source=prompt_source,
    )


def test_search_capability_comes_from_what_was_sent_upstream() -> None:
    sent = {
        "provider": "openrouter",
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": QUESTION}],
    }
    record = _record({"model": "openai/gpt-4o-mini:online"}, prompt_source=sent)
    assert record.model == "openai/gpt-4o-mini"
    assert _checks([record])["researchCallMissing"] is True


def test_model_and_provider_names_are_not_question_words() -> None:
    question = "Will OpenAI release GPT-5 online?"
    sent = {
        "provider": "openrouter",
        "model": "openai/gpt-5:online",
        "messages": [{"role": "user", "content": "hi"}],
    }
    record = _record({}, prompt_source=sent)
    assert "openai" not in record.prompt_text
    checks = compute_trace_checks(question=question, provider_calls=[record], reasoning=REASONING)
    assert checks["researchCoverage"] == 0.0
    assert checks["researchCallMissing"] is True


def test_coverage_words_count_every_content_word() -> None:
    from src.validator.forecasting.trace_validity import _content_words

    question = "Will İstanbul KİLO 5K run?"
    checks = compute_trace_checks(question=question, provider_calls=[], reasoning="")
    counted = sum(checks["coverageWords"]["unmatched"].values())
    assert counted == len(_content_words(question))
