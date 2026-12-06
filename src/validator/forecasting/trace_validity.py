"""Trace validity checks (Training-Grade Traces, Proposal 3).

Computed on the validator from the prompt and response text it holds in
memory for the duration of a run. Only the resulting flags and counts leave
this module; no prompt or response text does.

`researchCallMissing` feeds the skill-pool research gate in scoring; the other
values are logged for audit and do not change ``predictionIsInvalid``.
"""

from __future__ import annotations

import re
import time
from typing import Any, Iterable

from src.gateway.provider_capabilities import is_search_capable

# Bump whenever the same trace could produce different values: tokeniser,
# stopwords, thresholds, what counts as prompt/response text, or which calls
# count as research. The gateway accepts only the fields it knows, so a new
# field ships in the gateway first.
CHECKS_VERSION = 2

# A research call is "about the question" when its prompt contains at least
# this share of the question's distinct content words.
QUESTION_WORD_COVERAGE_MIN = 0.6
# Reasoning is supported when it shares at least this many distinct word
# 3-grams with the union of provider responses. Logging only.
REASONING_MIN_SHARED_TRIGRAMS = 8

_WORD_RE = re.compile(r"[a-z0-9]+")
# Ticker-like tokens in the question's original casing: (NVDA), MSFT, BTC.
_TICKER_RE = re.compile(r"^[A-Z]{2,5}$")

# Function words that carry nothing about which event a question is about.
_STOPWORDS = frozenset(
    """
    a an and any are as at be been before by can could did do does for from
    had has have how if in into is it its may might more most of on or over
    shall should than that the their then there these this those to under
    was were what when where which who whom whose why will with would
    """.split()
)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _STOPWORDS}


def _trigrams(text: str) -> set[tuple[str, str, str]]:
    words = _words(text)
    return set(zip(words, words[1:], words[2:]))


def _text(call: Any, name: str) -> str:
    value = getattr(call, name, "")
    return value if isinstance(value, str) else ""


def _coverage(question_words: set[str], prompt_words: set[str]) -> float:
    """Share of the question's content words found in one prompt."""
    if not question_words:
        return 1.0
    return len(question_words & prompt_words) / len(question_words)


def _best_coverage(
    question_words: set[str],
    prompt_words: list[set[str]],
    has_response: list[bool],
    indices: Iterable[int],
) -> tuple[float, int | None]:
    """Best coverage over the calls at `indices` that got a non-empty
    response, and the first call reaching it. (0.0, None) when none did."""
    best, best_i = 0.0, None
    for i in indices:
        if not has_response[i]:
            continue
        coverage = _coverage(question_words, prompt_words[i])
        if best_i is None or coverage > best:
            best, best_i = coverage, i
    return best, best_i


# Agent-controlled text decides how much work the checks do, so they run under
# a wall-clock budget.
CHECK_TIME_BUDGET_SECONDS = 5.0


class TraceCheckBudgetExceeded(Exception):
    """The checks ran out of time; the caller submits the error form."""


def _check_budget(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TraceCheckBudgetExceeded()


def _int(call: Any, name: str) -> int:
    value = getattr(call, name, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _search_capable(call: Any) -> bool:
    return is_search_capable(getattr(call, "provider_id", None), getattr(call, "model", None))


def _question_word_classes(question: str) -> dict[str, str]:
    """Class of each question content word (the words coverage counts),
    judged on the question's original casing: a ticker if any occurrence is
    written like one, numeric if it has a digit, alpha otherwise."""
    originals: dict[str, list[str]] = {}
    for original in re.findall(r"[A-Za-z0-9]+", question):
        originals.setdefault(original.lower(), []).append(original)
    classes: dict[str, str] = {}
    for word in _content_words(question):
        if any(_TICKER_RE.match(o) for o in originals.get(word, [])):
            classes[word] = "ticker"
        elif any(ch.isdigit() for ch in word):
            classes[word] = "numeric"
        else:
            classes[word] = "alpha"
    return classes


def _coverage_words(question: str, prompt_words: set[str]) -> dict[str, dict[str, int]]:
    counts = {
        "matched": {"alpha": 0, "numeric": 0, "ticker": 0},
        "unmatched": {"alpha": 0, "numeric": 0, "ticker": 0},
    }
    for word, cls in _question_word_classes(question).items():
        counts["matched" if word in prompt_words else "unmatched"][cls] += 1
    return counts


def compute_trace_checks(
    *,
    question: str,
    provider_calls: Iterable[Any],
    reasoning: str | None,
    description: str = "",
) -> dict[str, Any]:
    """Return the trace checks (checksVersion 2) in the submit payload's
    camelCase shape. No value is ever None except ``writerCallIndex``.

    ``description`` is the market description the validator gave the agent.
    Raises ``TraceCheckBudgetExceeded`` when the time budget runs out.
    """
    calls = list(provider_calls)
    deadline = time.monotonic() + CHECK_TIME_BUDGET_SECONDS

    reasoning_trigrams = _trigrams(reasoning or "")
    # One pass over the agent-controlled text, budget-checked per call: the
    # reasoning 3-grams each response shares, and each prompt's words.
    shared = []
    prompt_words: list[set[str]] = []
    has_response: list[bool] = []
    for call in calls:
        _check_budget(deadline)
        response = _text(call, "response_text")
        has_response.append(bool(response.strip()))
        shared.append(reasoning_trigrams & _trigrams(response))
        _check_budget(deadline)
        prompt_words.append(set(_words(_text(call, "prompt_text"))))
    overlap = len(set().union(*shared))
    # The call that shares most with the reasoning: the call that wrote it when
    # the reasoning is a model's own output. None when no call shares any.
    writer = max(range(len(shared)), key=lambda i: len(shared[i])) if shared else None
    if writer is not None and not shared[writer]:
        writer = None
    other_overlap = 0
    if writer is not None and len(shared) > 1:
        other_overlap = len(set().union(*(s for i, s in enumerate(shared) if i != writer)))

    _check_budget(deadline)
    search = [i for i, c in enumerate(calls) if _search_capable(c)]
    question_words = _content_words(question)
    coverage, best_i = _best_coverage(question_words, prompt_words, has_response, range(len(calls)))
    research_coverage, research_i = _best_coverage(question_words, prompt_words, has_response, search)
    with_description, _ = _best_coverage(
        _content_words(f"{question}\n{description}"), prompt_words, has_response, range(len(calls))
    )
    # Word classes of the call the gate looks at: the best search-capable call,
    # else the best call overall.
    word_i = research_i if research_i is not None else best_i
    coverage_words = _coverage_words(question, prompt_words[word_i] if word_i is not None else set())

    writer_call = calls[writer] if writer is not None else None
    return {
        "checksVersion": CHECKS_VERSION,
        "researchCallMissing": research_coverage < QUESTION_WORD_COVERAGE_MIN,
        "questionCoverage": round(coverage, 4),
        "researchCoverage": round(research_coverage, 4),
        "questionCoverageWithDescription": round(with_description, 4),
        "coverageWords": coverage_words,
        "callCount": len(calls),
        "emptyResponseCount": has_response.count(False),
        "searchCapableCallCount": len(search),
        "searchedCallCount": sum(
            1 for c in calls if _int(c, "web_search_requests") > 0 or _int(c, "source_url_count") > 0
        ),
        "writerCallIndex": writer,
        "writerSourced": writer_call is not None and _int(writer_call, "source_url_count") > 0,
        "writerSearchCapable": writer_call is not None and _search_capable(writer_call),
        "reasoningUnsupported": overlap < REASONING_MIN_SHARED_TRIGRAMS,
        "reasoningOverlap": overlap,
        "reasoningOverlapOtherCalls": other_overlap,
        "sourcedCallCount": sum(1 for c in calls if _int(c, "source_url_count") > 0),
    }
