"""No-research skill-pool gate in validator scoring (mirrors the gateway's scoring.ts)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.validator.forecasting.scoring import (
    RESEARCH_GATE_ENFORCED,
    RESEARCH_GATE_MAX_FLAGGED_SHARE,
    RESEARCH_GATE_MIN_CHECKED_ROWS,
    _research_eligible,
    _research_flagged,
    score_agent_predictions,
)
from tests.validator.test_forecasting_clusters import (
    NOW,
    _independent_rows,
    _metagraph,
    _skilled_rows,
)

CLEAN = {"checksVersion": 2, "researchCallMissing": False}
NO_RESEARCH = {"checksVersion": 2, "researchCallMissing": True}
V1_NO_RESEARCH = {"checksVersion": 1, "researchCallMissing": True, "marketLookup": False}


def _with_checks(rows, checks, *, as_dict: bool = False):
    """Attach trace checks the way the scored-predictions export carries them."""
    for row in rows:
        if checks is None:
            row.predictionValidation = None
        elif as_dict:
            row.predictionValidation = {"isValid": True, "traceChecks": checks}
        else:
            row.predictionValidation = SimpleNamespace(isValid=True, traceChecks=checks)
    return rows


def _score(rows, uids, **kwargs):
    _, _, pools, _, report = score_agent_predictions(
        metagraph=_metagraph(uids), scored_predictions=rows, now=NOW, return_pre_pareto=True, **kwargs
    )
    scores = score_agent_predictions(
        metagraph=_metagraph(uids), scored_predictions=rows, now=NOW, **kwargs
    )
    return scores, pools, report


def test_thresholds_match_the_gateway() -> None:
    # Reported only at launch; payouts ignore eligibility until switched on.
    assert RESEARCH_GATE_ENFORCED is False
    assert RESEARCH_GATE_MIN_CHECKED_ROWS == 30
    assert RESEARCH_GATE_MAX_FLAGGED_SHARE == 0.5
    assert _research_eligible(29, 29) is True
    assert _research_eligible(30, 15) is True
    assert _research_eligible(30, 16) is False


def test_flagged_rows() -> None:
    assert _research_flagged(NO_RESEARCH) is True
    assert _research_flagged(V1_NO_RESEARCH) is True
    assert _research_flagged({"checksVersion": 2, "error": "budget"}) is True
    assert _research_flagged(CLEAN) is False
    assert _research_flagged({"checksVersion": 2, "error": ""}) is False


def test_enforced_gate_drops_the_skill_claim_and_keeps_allowance() -> None:
    rows = _with_checks(_independent_rows(1, seed=1), CLEAN) + _with_checks(
        _independent_rows(2, seed=1), NO_RESEARCH, as_dict=True
    )
    reported, reported_pools, report_off = _score(rows, [1, 2], research_gate_enforce=False)
    enforced, enforced_pools, report_on = _score(rows, [1, 2], research_gate_enforce=True)

    assert list(report_on["research_eligible"]) == [True, False]
    assert report_off["research_enforced"] is False and report_on["research_enforced"] is True
    # Identical predictions: identical payouts while reported only.
    assert reported_pools == ["skill", "skill"]
    assert reported[0] == reported[1]
    # Enforced: the clean miner is untouched; the barred one keeps only allowance.
    assert enforced_pools == ["skill", "allow"]
    assert enforced[0] == reported[0]
    assert 0.0 < enforced[1] < enforced[0]


def test_error_rows_count_and_unchecked_rows_do_not() -> None:
    errored = _with_checks(_independent_rows(1, n=40, seed=2), {"checksVersion": 2, "error": "exception"})
    *_, report = _score(errored, [1])
    assert bool(report["research_eligible"][0]) is False

    # 29 flagged checked rows stay under the minimum; unchecked rows never count.
    rows = _with_checks(_independent_rows(1, n=29, seed=3), V1_NO_RESEARCH) + _with_checks(
        _independent_rows(1, n=100, seed=4)[29:], None
    )
    *_, report = _score(rows, [1])
    assert bool(report["research_eligible"][0]) is True


def test_barred_cluster_member_still_counts_in_the_split() -> None:
    # Two identical skilled agents form one cluster.
    both_research = _with_checks(_skilled_rows(1), CLEAN) + _with_checks(_skilled_rows(2), CLEAN)
    one_barred = _with_checks(_skilled_rows(1), CLEAN) + _with_checks(_skilled_rows(2), NO_RESEARCH)

    split, _, report = _score(both_research, [1, 2], cluster_enforce=True)
    assert report["cluster_id"][0] == report["cluster_id"][1] == 1

    gated, pools, _ = _score(one_barred, [1, 2], cluster_enforce=True, research_gate_enforce=True)
    # The clean member keeps its half of the one cluster claim, not the whole claim.
    assert np.isclose(gated[0], split[0])
    assert pools[1] == "allow"
    assert gated[1] < split[1]


def _table(caplog, rows, uids, **kwargs) -> str:
    import logging

    with caplog.at_level(logging.INFO, logger="forecasting.scoring"):
        score_agent_predictions(metagraph=_metagraph(uids), scored_predictions=rows, now=NOW, **kwargs)
    return next(r.getMessage() for r in caplog.records if "miner table" in r.getMessage())


def test_score_table_shows_no_research_counts_and_key(caplog) -> None:
    rows = _with_checks(_independent_rows(1, seed=1), CLEAN) + _with_checks(
        _independent_rows(2, n=60, seed=2)[:40], NO_RESEARCH
    ) + _with_checks(_independent_rows(2, n=60, seed=2)[40:], CLEAN)
    table = _table(caplog, rows, [1, 2], research_gate_enforce=True)
    assert "no_rsch" in table
    assert "0/100" in table  # uid 1: researched every prediction
    assert "40/60ʳ" in table  # uid 2: barred
    assert "no_rsch =" not in table
    assert "ʳ more than 50% of at least 30 checked predictions flagged" in table
    assert "No skill-pool claim; paid from the allowance pool only." in table


def test_score_table_key_says_reported_only_when_not_enforced(caplog) -> None:
    rows = _with_checks(_independent_rows(2, n=40, seed=2), NO_RESEARCH)
    table = _table(caplog, rows, [2], research_gate_enforce=False)
    assert "40/40ʳ" in table
    assert "Reported only: payouts are unchanged" in table


def test_score_table_without_trace_checks_has_no_research_key(caplog) -> None:
    table = _table(caplog, _independent_rows(1, n=40, seed=3), [1])
    assert "no_rsch" in table
    assert "no_rsch =" not in table
    assert "ʳ" not in table


def test_research_gate_uid_list_follows_the_table(caplog) -> None:
    import logging

    rows = _with_checks(_independent_rows(2, n=40, seed=2), NO_RESEARCH)
    with caplog.at_level(logging.INFO, logger="forecasting.scoring"):
        score_agent_predictions(
            metagraph=_metagraph([2]), scored_predictions=rows, now=NOW, research_gate_enforce=True
        )
    messages = [r.getMessage() for r in caplog.records]
    table_at = next(i for i, m in enumerate(messages) if "miner table" in m)
    gate_at = next(i for i, m in enumerate(messages) if "miner(s) without research" in m)
    assert gate_at > table_at
    assert messages[gate_at].endswith("[2]")
