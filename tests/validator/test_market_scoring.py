"""Trading-track scoring: each step of the rule against hand-worked numbers."""

from __future__ import annotations

import itertools
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.validator.market import scoring
from src.validator.market.constants import (
    BURN_MIN_WEIGHT,
    BURN_UID,
    CORE_CLAIM_MULTIPLE,
    DUST_MAX_MINER_SHARE,
    DUST_MIN_RATIO,
    DUST_RESERVE_SHARE,
    MINER_CAP_SHARE,
    OUTER_CLAIM_MULTIPLE,
    SKILL_DECAY,
    SKILL_MEMORY_DAYS,
)

AS_OF = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)
N_UIDS = 64
UIDS = list(range(N_UIDS))
HOTKEYS = [f"hk{uid}" for uid in UIDS]
SLICE = 5000.0

_ids = itertools.count(1)


@pytest.fixture(autouse=True)
def no_miner_cap(monkeypatch):
    """Most cases check one rule at a time on small slices, so the per-miner cap is off by default."""
    monkeypatch.setattr(scoring, "MINER_CAP_SHARE", 1.0)


@pytest.fixture
def miner_cap(monkeypatch, no_miner_cap):
    """Turn the per-miner cap back on at its real value."""
    monkeypatch.setattr(scoring, "MINER_CAP_SHARE", MINER_CAP_SHARE)


def fill(price, rate=0.05, notional=100.0, fee=None):
    return {
        "price": price,
        "notional": notional,
        "fee": notional * 0.01 if fee is None else fee,
        "taker_fee_rate": rate,
    }


def trade(uid, days_ago, fees, edge, fills=None, **extra):
    """A completed, eligible position: volume = 100 x fees, pnl = edge x volume."""
    volume = 100.0 * fees
    record = {
        "position_id": next(_ids),
        "account_id": 1000 + uid,
        "profile_id": f"0xp{uid}",
        "miner_id": uid,
        "miner_hotkey": HOTKEYS[uid],
        "is_general_pool": False,
        "is_completed": True,
        "is_reward_eligible": True,
        "completed_at": (AS_OF.replace(hour=0, minute=0) - timedelta(days=days_ago) + timedelta(hours=12)).isoformat(),
        "volume": volume,
        "expected_volume": volume,
        "actual_fees": fees,
        "expected_fees": fees,
        "pnl": edge * volume,
    }
    if fills is not None:
        record["buy_fills"] = fills
    record.update(extra)
    return record


def score(trades, slice_usd=SLICE):
    return scoring.score_trading(UIDS, HOTKEYS, trades, slice_usd, as_of=AS_OF)


def paid_by_uid(result):
    return dict(zip(result.uids, result.paid))


# ---------------------------------------------------------------------------
# Core share
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("price, expected", [
    (0.02, 0.10), (0.10, 0.50), (0.20, 1.0), (0.50, 1.0), (0.80, 1.0),
    (0.90, 0.50), (0.95, 0.25), (0.97, 0.15), (0.99, 0.05),
])
def test_core_share_at_rate_005(price, expected):
    assert scoring.core_share(price, 0.05) == pytest.approx(expected)


@pytest.mark.parametrize("price, expected", [(0.02, 0.02), (0.50, 0.50), (0.80, 0.20), (0.97, 0.03)])
def test_core_share_at_rate_001(price, expected):
    assert scoring.core_share(price, 0.01) == pytest.approx(expected)


def test_core_share_is_zero_in_a_fee_free_market():
    assert scoring.core_share(0.50, 0.0) == 0.0


def test_position_share_is_fee_weighted_over_fills_not_taken_at_the_average_price():
    fills = [fill(0.03, notional=3.0), fill(0.97, notional=97.0)]
    share, bad = scoring.position_core_share(fills)
    assert bad == 0
    assert share == pytest.approx(0.15)  # both fills are 15% core; the average price of 0.94 is irrelevant
    mixed = [fill(0.50, notional=100.0), fill(0.97, notional=300.0)]
    assert scoring.position_core_share(mixed)[0] == pytest.approx((1.0 * 1.0 + 0.15 * 3.0) / 4.0)


def test_fills_without_fees_are_weighted_by_notional():
    fills = [fill(0.50, notional=100.0, fee=0.0), fill(0.97, notional=300.0, fee=0.0)]
    assert scoring.position_core_share(fills)[0] == pytest.approx((1.0 * 100 + 0.15 * 300) / 400)


def test_a_fee_free_fill_has_no_weight_next_to_fills_that_paid_a_fee():
    fills = [fill(0.50, notional=1000.0, fee=0.0), fill(0.97, notional=100.0, fee=1.0)]
    assert scoring.position_core_share(fills)[0] == pytest.approx(0.15)


@pytest.mark.parametrize("fills", [None, [], "not a list", [{"price": 0.5}], [fill(0.0)], [fill(1.0)], [fill(0.5, notional=0)]])
def test_no_usable_fill_data_means_fully_outer(fills):
    assert scoring.position_core_share(fills)[0] == 0.0


def test_unknown_fee_rate_counts_as_outer_and_bad_fills_are_counted():
    fills = [fill(0.50, rate=None), fill(0.50, rate=-0.1), fill(0.50, rate="x"), "junk"]
    share, bad = scoring.position_core_share(fills)
    assert share == 0.0
    assert bad == 3
    half = [fill(0.50, rate=None), fill(0.50, rate=0.05)]
    assert scoring.position_core_share(half)[0] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Skill multiple and claims
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("edge, expected", [
    (-0.01, 0.0), (0.0, 0.0), (0.0025, 0.0), (0.00625, 0.5), (0.01, 1.0), (0.05, 1.0),
])
def test_skill_multiple_ramp(edge, expected):
    assert scoring.skill_multiple(np.array([edge]))[0] == pytest.approx(expected)


def test_claims_are_fees_times_multiple_per_tier():
    result = score([
        trade(1, 1, 10.0, 0.03, fills=[fill(0.50)]),      # fully core, full multiple
        trade(2, 1, 10.0, 0.00625, fills=[fill(0.50)]),   # fully core, half multiple
        trade(3, 1, 10.0, 0.03),                           # no fills: fully outer
        trade(4, 1, 10.0, -0.02, fills=[fill(0.50)]),     # losing: nothing
    ])
    paid = paid_by_uid(result)
    assert paid[1] == pytest.approx(CORE_CLAIM_MULTIPLE * 10.0)
    assert paid[2] == pytest.approx(CORE_CLAIM_MULTIPLE * 5.0)
    assert paid[3] == pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)
    assert paid[4] == 0.0
    j = result.uids.index(3)
    assert result.claim_core[j] == 0.0 and result.claim_outer[j] == pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)
    assert float(result.claim_core.sum()) == pytest.approx(CORE_CLAIM_MULTIPLE * 15.0)


def test_core_and_outer_edges_are_separate():
    # One miner: a core position that lost and an outer position that won.
    result = score([
        trade(1, 1, 10.0, -0.02, fills=[fill(0.50)]),
        trade(1, 1, 10.0, 0.03, fills=[fill(0.50, rate=0.0)]),
    ])
    assert result.edge_core[0] == pytest.approx(-0.02)
    assert result.edge_outer[0] == pytest.approx(0.03)
    assert result.paid_core[0] == 0.0
    assert result.paid_outer[0] == pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)


def test_a_mixed_position_splits_fees_pnl_and_volume_by_its_share():
    result = score([trade(1, 1, 10.0, 0.03, fills=[fill(0.90)])])  # 50% core
    h = result.history
    assert h.core_fees[-1, 0] == pytest.approx(5.0) and h.outer_fees[-1, 0] == pytest.approx(5.0)
    assert h.core_volume[-1, 0] == pytest.approx(500.0)
    assert h.core_pnl[-1, 0] == pytest.approx(15.0)
    assert result.paid_core[0] == pytest.approx(CORE_CLAIM_MULTIPLE * 5.0)
    assert result.paid_outer[0] == pytest.approx(OUTER_CLAIM_MULTIPLE * 5.0)


def test_no_counted_trade_yesterday_claims_nothing():
    result = score([trade(1, 2, 10.0, 0.03, fills=[fill(0.50)])])
    assert float(result.claim_core.sum()) == 0.0 and float(result.claim_outer.sum()) == 0.0


def test_edge_is_decayed_pnl_over_decayed_volume():
    result = score([trade(1, 1, 10.0, 0.04), trade(1, 2, 10.0, -0.02)])
    expected = (0.04 * 1000 + SKILL_DECAY * -0.02 * 1000) / (1000 + SKILL_DECAY * 1000)
    assert result.edge_outer[0] == pytest.approx(expected)


def test_edge_memory_is_thirty_days():
    inside = score([trade(1, 1, 10.0, 0.0), trade(1, SKILL_MEMORY_DAYS, 10.0, 0.10)])
    w = SKILL_DECAY ** (SKILL_MEMORY_DAYS - 1)
    assert inside.edge_outer[0] == pytest.approx(w * 0.10 * 1000 / (1000 + w * 1000))
    outside = score([trade(1, 1, 10.0, 0.0), trade(1, SKILL_MEMORY_DAYS + 1, 10.0, 0.10)])
    assert outside.edge_outer[0] == 0.0


def test_today_and_future_trades_are_ignored():
    result = score([trade(1, 0, 10.0, 0.03), trade(1, -1, 10.0, 0.03)])
    assert result.history.n == 0


# ---------------------------------------------------------------------------
# Settlement
# ---------------------------------------------------------------------------

def _settle_case(slice_usd):
    return score([
        trade(1, 1, 100.0, 0.03, fills=[fill(0.50)]),   # core claim on $100
        trade(2, 1, 1000.0, 0.00625),                    # half multiple: outer claim on $500
    ], slice_usd)


def test_core_is_paid_first_and_outer_shares_the_rest():
    result = _settle_case(500.0)
    paid = paid_by_uid(result)
    assert paid[1] == pytest.approx(CORE_CLAIM_MULTIPLE * 100.0)
    assert paid[2] == pytest.approx(500.0 - CORE_CLAIM_MULTIPLE * 100.0)
    assert result.burned_usd == pytest.approx(0.0)


def test_unclaimed_slice_is_burned():
    result = _settle_case(5000.0)
    paid = paid_by_uid(result)
    assert paid[1] == pytest.approx(CORE_CLAIM_MULTIPLE * 100.0)
    assert paid[2] == pytest.approx(OUTER_CLAIM_MULTIPLE * 500.0)
    assert result.burned_usd == pytest.approx(5000.0 - CORE_CLAIM_MULTIPLE * 100.0 - OUTER_CLAIM_MULTIPLE * 500.0)


def test_core_claims_above_the_slice_are_scaled_together_and_outer_gets_nothing():
    result = score([
        trade(1, 1, 2000.0, 0.03, fills=[fill(0.50)]),
        trade(2, 1, 2000.0, 0.03, fills=[fill(0.50)]),
        trade(3, 1, 1000.0, 0.03),
    ], 5000.0)
    paid = paid_by_uid(result)
    assert paid[1] == pytest.approx(2500.0) and paid[2] == pytest.approx(2500.0)
    assert paid[3] == 0.0


def test_no_miner_is_paid_more_than_the_claim_multiple_of_its_own_fees():
    # A tiny profitable miner next to large losing ones: it still only gets its own cap.
    result = score([
        trade(1, 1, 0.01, 6.0, fills=[fill(0.50)]),
        trade(2, 1, 4500.0, -0.015, fills=[fill(0.50)]),
    ])
    paid = paid_by_uid(result)
    assert paid[1] == pytest.approx(CORE_CLAIM_MULTIPLE * 0.01)
    assert paid[2] == 0.0


def test_total_paid_never_exceeds_the_slice():
    rng = random.Random(7)
    trades = [
        trade(uid, 1, rng.uniform(1, 400), rng.uniform(-0.02, 0.05), fills=[fill(rng.uniform(0.05, 0.95))])
        for uid in range(1, 40)
    ]
    for slice_usd in (50.0, 2000.0, 1e7):
        result = score(trades, slice_usd)
        assert float(result.paid.sum()) <= slice_usd + 1e-6
        assert np.all(result.paid_core <= CORE_CLAIM_MULTIPLE * result.history.core_fees[-1] + 1e-9)
        assert np.all(result.paid_outer <= OUTER_CLAIM_MULTIPLE * result.history.outer_fees[-1] + 1e-9)


def test_record_order_does_not_change_the_result():
    rng = random.Random(3)
    trades = [
        trade(uid, d, rng.uniform(1, 50), rng.uniform(-0.02, 0.05), fills=[fill(rng.uniform(0.05, 0.95))])
        for uid in range(1, 12) for d in (1, 2, 5, 30)
    ]
    first = paid_by_uid(score(trades))
    shuffled = trades[:]
    rng.shuffle(shuffled)
    second = paid_by_uid(score(shuffled))
    assert first.keys() == second.keys()
    for uid in first:
        assert first[uid] == pytest.approx(second[uid], rel=1e-12, abs=1e-12)


def test_without_fill_data_there_are_no_core_claims():
    result = score([trade(uid, 1, 20.0, 0.03) for uid in range(1, 10)])
    assert float(result.claim_core.sum()) == 0.0
    assert float(result.claim_outer.sum()) == pytest.approx(OUTER_CLAIM_MULTIPLE * 9 * 20.0)


# ---------------------------------------------------------------------------
# Dust
# ---------------------------------------------------------------------------

def _dust_case(days_since_last_trade):
    trades = [trade(1, d, 50.0, 0.03) for d in range(1, 30)]  # still trading: funds the reserve
    trades += [trade(2, d, 5.0, 0.03) for d in range(days_since_last_trade, days_since_last_trade + 20)]
    return score(trades)


def test_a_miner_who_stops_keeps_dust_while_inside_the_lookback():
    result = _dust_case(2)  # last trade two days ago: not yesterday
    dust = dict(zip(result.uids, result.dust))
    # The only recipient gets the per-miner maximum, not the whole reserve.
    assert dust[2] == pytest.approx(DUST_MAX_MINER_SHARE * DUST_RESERVE_SHARE * OUTER_CLAIM_MULTIPLE * 50.0)
    assert dust[1] == 0.0
    assert _dust_case(10).dust[result.uids.index(2)] > 0.0


def test_dust_ends_after_the_lookback():
    result = _dust_case(11)
    assert float(result.dust.sum()) == 0.0


def test_dust_needs_no_minimum_number_of_trades():
    result = score([trade(1, 1, 50.0, 0.03), trade(2, 3, 5.0, 0.03)])  # one trade ever
    assert dict(zip(result.uids, result.dust))[2] > 0.0


def test_dust_needs_a_positive_edge():
    result = score([trade(1, 1, 50.0, 0.03), trade(2, 3, 5.0, -0.01)])
    assert float(result.dust.sum()) == 0.0


def test_with_many_recipients_the_whole_reserve_is_shared():
    trades = [trade(1, 1, 100.0, 0.03)] + [trade(uid, 3, 5.0, 0.01 * uid) for uid in range(2, 32)]
    result = score(trades)
    reserve = DUST_RESERVE_SHARE * OUTER_CLAIM_MULTIPLE * 100.0
    assert int((result.dust > 0).sum()) == 30
    assert float(result.dust.sum()) == pytest.approx(reserve)
    assert float(result.dust.max()) < DUST_MAX_MINER_SHARE * reserve
    assert float(result.dust[result.dust > 0].min() / result.dust.max()) == pytest.approx(DUST_MIN_RATIO)


def test_no_number_of_recipients_pays_one_miner_more_than_the_maximum():
    reserve = DUST_RESERVE_SHARE * OUTER_CLAIM_MULTIPLE * 100.0
    for recipients in range(1, 25):
        trades = [trade(1, 1, 100.0, 0.03)] + [trade(uid, 3, 5.0, 0.01 * uid) for uid in range(2, 2 + recipients)]
        dust = score(trades).dust
        assert float(dust.max()) <= DUST_MAX_MINER_SHARE * reserve + 1e-12
        assert float(dust.sum()) <= reserve + 1e-12


def test_dust_ranks_by_profit_not_by_edge():
    trades = [trade(1, 1, 100.0, 0.03)]
    trades += [trade(2, 3, 1.0, 0.10), trade(3, 3, 50.0, 0.02)]  # $10 at 10% edge, $100 at 2% edge
    result = score(trades)
    dust = dict(zip(result.uids, result.dust))
    assert dust[3] > dust[2] > 0.0


def test_dust_comes_off_the_slice_before_core_claims():
    trades = [trade(1, 1, 1000.0, 0.03, fills=[fill(0.50)]), trade(2, 3, 5.0, 0.03)]
    result = score(trades, 500.0)
    assert float(result.dust.sum()) > 0.0
    assert float(result.paid_core.sum()) == pytest.approx(500.0 - float(result.dust.sum()))


def test_dust_is_ranked_by_decayed_pnl_from_the_minimum_ratio_to_one():
    trades = [trade(1, 1, 100.0, 0.03)]
    trades += [trade(2, 3, 5.0, 0.01), trade(3, 3, 5.0, 0.02), trade(4, 3, 5.0, 0.04)]
    dust = dict(zip(*(lambda r: (r.uids, r.dust))(score(trades))))
    assert dust[2] < dust[3] < dust[4]
    assert dust[2] / dust[4] == pytest.approx(DUST_MIN_RATIO)
    assert dust[4] == pytest.approx(DUST_MAX_MINER_SHARE * DUST_RESERVE_SHARE * OUTER_CLAIM_MULTIPLE * 100.0)


# ---------------------------------------------------------------------------
# Which positions count
# ---------------------------------------------------------------------------

def test_hygiene_flags_exclude_a_position():
    topped_up = trade(1, 1, 10.0, 0.03, expected_volume=1000.0 - 5.01)
    underpaid = trade(2, 1, 8.9, 0.03, expected_fees=10.0)
    within_buffers = trade(3, 1, 9.0, 0.03, expected_fees=10.0, expected_volume=900.0 - 5.0)
    paid = paid_by_uid(score([topped_up, underpaid, within_buffers]))
    assert paid[1] == 0.0 and paid[2] == 0.0
    assert paid[3] == pytest.approx(OUTER_CLAIM_MULTIPLE * 9.0)


def test_a_flagged_loss_still_lowers_edge_and_a_flagged_win_does_not_raise_it():
    good = trade(1, 1, 10.0, 0.01)  # edge exactly at the top of the ramp
    flagged_loss = trade(1, 1, 10.0, -0.01, expected_fees=100.0)
    flagged_win = trade(1, 1, 10.0, 0.50, expected_fees=100.0)
    assert score([good]).edge_outer[0] == pytest.approx(0.01)
    assert score([good, flagged_win]).edge_outer[0] == pytest.approx(0.01)
    assert score([good, flagged_loss]).edge_outer[0] == pytest.approx(0.0)  # +10 - 10 over 1000
    assert score([good, flagged_loss]).history.fees[-1, 0] == pytest.approx(10.0)


def test_edge_is_measured_against_the_full_amount_bought():
    # $1,000 bought for a $10 profit, then 90% sold early: the API reports $100 of volume.
    held = trade(1, 1, 10.0, 0.01, fills=[fill(0.50, notional=600.0), fill(0.50, notional=400.0)])
    sold_early = dict(held, volume=100.0)
    for position in (held, sold_early):
        result = score([position])
        assert result.edge_core[0] == pytest.approx(0.01)
        assert result.history.core_volume[-1, 0] == pytest.approx(1000.0)


def test_amount_bought_falls_back_to_the_reported_volume():
    assert scoring.amount_bought(100.0, None) == 100.0
    assert scoring.amount_bought(100.0, []) == 100.0
    assert scoring.amount_bought(100.0, [fill(0.50, notional=40.0)]) == 100.0  # never lower than reported
    assert scoring.amount_bought(100.0, ["bad", {"notional": "x"}, {"notional": -5.0}, {"notional": 150.0}]) == 150.0


def test_a_position_with_no_volume_earns_nothing_but_its_loss_counts():
    good = trade(1, 1, 10.0, 0.01)
    no_volume = dict(volume=0.0, expected_volume=10.0)
    win = score([good, trade(1, 1, 10.0, 0.0, pnl=500.0, **no_volume)])
    loss = score([good, trade(1, 1, 10.0, 0.0, pnl=-10.0, **no_volume)])
    assert win.edge_outer[0] == pytest.approx(0.01)
    assert win.history.fees[-1, 0] == pytest.approx(10.0)
    assert loss.edge_outer[0] == pytest.approx(0.0)
    assert loss.history.skipped == {"zero_volume": 1}


def test_ineligible_general_pool_incomplete_and_misaligned_trades_do_not_count():
    trades = [
        trade(1, 1, 10.0, 0.03, is_reward_eligible=False),
        trade(2, 1, 10.0, 0.03, is_general_pool=True),
        trade(3, 1, 10.0, 0.03, is_completed=False),
        trade(4, 1, 10.0, 0.03, miner_hotkey="someone-else"),
        trade(5, 1, 10.0, 0.03, miner_id=N_UIDS + 5),
        trade(6, 1, 10.0, 0.03, account_id=None),
        trade(7, 1, 0.0, 0.0, volume=100.0, pnl=50.0),          # no fee paid
        trade(8, 1, 10.0, 0.03, is_reward_eligible="true"),      # not a boolean
    ]
    result = score(trades)
    assert float(result.paid.sum()) == 0.0
    assert set(result.uids) == {1, 7, 8}  # aligned miners are tracked even when nothing counts


def score_without(trades, penalised, slice_usd=SLICE):
    return scoring.score_trading(
        UIDS, HOTKEYS, trades, slice_usd, as_of=AS_OF, find_penalised=lambda profiles: penalised
    )


def test_penalised_miners_are_paid_nothing_and_unclaimed_money_is_burned():
    trades = [trade(1, 1, 100.0, 0.03), trade(2, 1, 100.0, 0.03)]
    weights = scoring.calculate_weights(score_without(trades, [2]), UIDS)
    assert weights[1] == pytest.approx(OUTER_CLAIM_MULTIPLE * 100.0 / SLICE)
    assert weights[2] == 0.0
    assert weights[BURN_UID] == pytest.approx(1.0 - OUTER_CLAIM_MULTIPLE * 100.0 / SLICE)


@pytest.mark.parametrize("fills", [None, [fill(0.50)]])
def test_penalised_claims_do_not_take_money_from_other_miners(fills):
    trades = [trade(uid, 1, 100.0, 0.03, fills=fills) for uid in (1, 2)]
    # The slice covers one full claim. Both claims together would be scaled to half.
    claim = (CORE_CLAIM_MULTIPLE if fills else OUTER_CLAIM_MULTIPLE) * 100.0
    assert paid_by_uid(score(trades, claim))[1] == pytest.approx(claim / 2)
    paid = paid_by_uid(score_without(trades, [2], claim))
    assert paid[1] == pytest.approx(claim)
    assert paid[2] == 0.0


def test_penalised_miners_get_no_dust_and_do_not_fund_it():
    trades = [trade(1, 1, 50.0, 0.03), trade(2, 1, 50.0, 0.03), trade(3, 3, 5.0, 0.03), trade(4, 3, 5.0, 0.03)]
    result = score_without(trades, [2, 4])
    dust = dict(zip(result.uids, result.dust))
    assert dust[4] == 0.0
    assert dust[3] == pytest.approx(DUST_MAX_MINER_SHARE * DUST_RESERVE_SHARE * OUTER_CLAIM_MULTIPLE * 50.0)


def test_one_miner_cannot_claim_more_than_the_cap(miner_cap):
    cap = MINER_CAP_SHARE * SLICE
    result = score([
        trade(1, 1, 4000.0, 0.03, fills=[fill(0.50)]),   # core claim far above the cap
        trade(2, 1, 100.0, 0.03),                          # small outer claim
    ])
    paid = paid_by_uid(result)
    assert paid[1] == pytest.approx(cap)
    assert paid[2] == pytest.approx(OUTER_CLAIM_MULTIPLE * 100.0)
    assert result.burned_usd == pytest.approx(SLICE - cap - OUTER_CLAIM_MULTIPLE * 100.0)


def test_the_cap_covers_core_and_outer_together_with_core_first(miner_cap):
    cap = MINER_CAP_SHARE * SLICE
    core_fees = 0.75 * cap / CORE_CLAIM_MULTIPLE         # core claim is 75% of the cap
    result = score([
        trade(1, 1, core_fees, 0.03, fills=[fill(0.50)]),
        trade(1, 1, 4000.0, 0.03),                         # outer claim far above what is left
    ])
    assert result.paid_core[0] == pytest.approx(0.75 * cap)
    assert result.paid_outer[0] == pytest.approx(0.25 * cap)


def test_what_a_capped_miner_cannot_claim_goes_to_other_miners(miner_cap):
    # Uncapped, the core claim would take the whole slice and the outer miner would get nothing.
    trades = [trade(1, 1, 4000.0, 0.03, fills=[fill(0.50)]), trade(2, 1, 4000.0, 0.03)]
    cap = MINER_CAP_SHARE * SLICE
    paid = paid_by_uid(score(trades))
    assert paid[1] == pytest.approx(cap)
    assert paid[2] == pytest.approx(cap)


def test_a_miner_under_the_cap_is_unaffected(miner_cap):
    trades = [trade(1, 1, 100.0, 0.03, fills=[fill(0.50)]), trade(1, 1, 100.0, 0.03)]
    assert paid_by_uid(score(trades))[1] == pytest.approx((CORE_CLAIM_MULTIPLE + OUTER_CLAIM_MULTIPLE) * 100.0)


def test_core_and_outer_claims_use_their_own_multiple(monkeypatch):
    monkeypatch.setattr(scoring, "CORE_CLAIM_MULTIPLE", 2.0)
    monkeypatch.setattr(scoring, "OUTER_CLAIM_MULTIPLE", 1.5)
    # Core share at 90c and a 0.05 rate is 0.5: $50 of fees on each side.
    result = score([trade(1, 1, 100.0, 0.03, fills=[fill(0.90)])])
    assert result.paid_core[0] == pytest.approx(100.0)
    assert result.paid_outer[0] == pytest.approx(75.0)


def test_miner_profiles_are_collected_for_the_profile_check():
    result = score([
        trade(1, 1, 10.0, 0.03),
        trade(1, 2, 10.0, 0.03, profile_id="0xOTHER"),
        trade(2, 1, 10.0, 0.03, is_reward_eligible=False),
    ])
    assert result.history.miner_profiles == {1: "0xp1,0xother"}
    assert result.history.account_map == {1: 1001}


# ---------------------------------------------------------------------------
# Input hardening
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, reason", [
    ("actual_fees", "abc", "bad_fee"),
    ("actual_fees", float("nan"), "bad_fee"),
    ("actual_fees", float("inf"), "bad_fee"),
    ("actual_fees", -5.0, "bad_fee"),
    ("actual_fees", None, "bad_fee"),
    ("volume", "abc", "bad_volume"),
    ("volume", float("nan"), "bad_volume"),
    ("volume", -1.0, "bad_volume"),
    ("pnl", "abc", "bad_pnl"),
    ("pnl", float("inf"), "bad_pnl"),
    ("completed_at", "not a date", "bad_timestamp"),
    ("completed_at", 1796000000, "bad_timestamp"),
    ("completed_at", None, "bad_timestamp"),
])
def test_unreadable_records_are_skipped_and_counted(field, value, reason):
    good = trade(1, 1, 10.0, 0.03)
    bad = trade(2, 1, 10.0, 0.03, **{field: value})
    result = score([good, bad])
    assert result.history.skipped == {reason: 1}
    assert paid_by_uid(result) == {1: pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)}
    assert np.all(np.isfinite(result.paid))


def test_non_object_records_and_duplicates_are_dropped():
    first = trade(1, 1, 10.0, 0.03)
    replacement = dict(first, actual_fees=20.0, expected_fees=20.0, volume=2000.0, expected_volume=2000.0, pnl=60.0)
    result = score([first, None, "junk", 5, replacement])
    assert result.history.skipped == {"not_an_object": 3, "duplicate_position_id": 1}
    assert paid_by_uid(result) == {1: pytest.approx(OUTER_CLAIM_MULTIPLE * 20.0)}  # the last record for the id wins


def test_zero_volume_positions_do_not_count():
    result = score([trade(1, 1, 10.0, 0.0, volume=0.0, expected_volume=0.0, pnl=500.0), trade(1, 1, 10.0, 0.0)])
    assert result.history.skipped == {"zero_volume": 1}
    assert result.edge_outer[0] == 0.0


def test_a_missing_pnl_counts_as_zero():
    result = score([trade(1, 1, 10.0, 0.0, pnl=None)])
    assert result.history.skipped == {}
    assert result.history.fees[-1, 0] == pytest.approx(10.0)


def test_timestamps_are_bucketed_by_utc_day():
    midnight = AS_OF.replace(hour=0, minute=0)
    late_yesterday_utc = (midnight - timedelta(minutes=30)).astimezone(timezone(timedelta(hours=9))).isoformat()
    early_today_utc = (midnight + timedelta(minutes=30)).astimezone(timezone(timedelta(hours=-5))).isoformat()
    naive_yesterday = (midnight - timedelta(hours=1)).replace(tzinfo=None).isoformat()
    result = score([
        trade(1, 1, 10.0, 0.03, completed_at=late_yesterday_utc),
        trade(2, 1, 10.0, 0.03, completed_at=early_today_utc),
        trade(3, 1, 10.0, 0.03, completed_at=naive_yesterday),
        trade(4, 1, 10.0, 0.03, completed_at=(midnight - timedelta(seconds=1)).isoformat().replace("+00:00", "Z")),
    ])
    assert set(paid_by_uid(result)) == {1, 3, 4}


def test_the_burn_uid_hotkey_is_never_scored():
    result = score([trade(BURN_UID, 1, 10.0, 0.03), trade(1, 1, 10.0, 0.03)])
    assert BURN_UID not in result.uids
    assert result.history.skipped == {"burn_uid": 1}
    scoring.calculate_weights(result, UIDS)  # does not raise


def test_trading_history_may_be_a_wrapped_payload_and_must_be_a_list():
    wrapped = {"data": [trade(1, 1, 10.0, 0.03)]}
    assert paid_by_uid(score(wrapped)) == {1: pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)}
    with pytest.raises(ValueError):
        score({"rows": []})
    with pytest.raises(ValueError):
        score(None)


@pytest.mark.parametrize("slice_usd", [0.0, -1.0, float("nan"), float("inf"), None])
def test_an_unusable_slice_is_a_scoring_failure(slice_usd):
    with pytest.raises(ValueError):
        score([trade(1, 1, 10.0, 0.03)], slice_usd)


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def test_weight_is_paid_over_slice_and_the_burn_uid_holds_the_remainder():
    result = score([trade(1, 1, 100.0, 0.03), trade(2, 1, 200.0, 0.00625)])
    weights = scoring.calculate_weights(result, UIDS)
    assert len(weights) == N_UIDS
    assert sum(weights) == pytest.approx(1.0)
    assert weights[1] == pytest.approx(OUTER_CLAIM_MULTIPLE * 100.0 / SLICE)
    assert weights[2] == pytest.approx(OUTER_CLAIM_MULTIPLE * 100.0 / SLICE)
    assert weights[BURN_UID] == pytest.approx(1.0 - OUTER_CLAIM_MULTIPLE * 200.0 / SLICE)
    assert all(w == 0.0 for uid, w in enumerate(weights) if uid not in (1, 2, BURN_UID))


def test_no_trades_burns_everything():
    weights = scoring.calculate_weights(score([]), UIDS)
    assert weights[BURN_UID] == pytest.approx(1.0)
    assert sum(weights) == pytest.approx(1.0)


def test_a_fully_claimed_slice_still_leaves_the_burn_uid_its_minimum():
    result = score([trade(1, 1, 5000.0, 0.03)], 1000.0)
    weights = scoring.calculate_weights(result, UIDS)
    assert weights[BURN_UID] == pytest.approx(BURN_MIN_WEIGHT / (1.0 + BURN_MIN_WEIGHT))
    assert sum(weights) == pytest.approx(1.0)


def test_weights_follow_the_order_of_all_uids():
    result = score([trade(3, 1, 100.0, 0.03)])
    order = [BURN_UID, 7, 3]
    weights = scoring.calculate_weights(result, order)
    assert weights[2] == pytest.approx(OUTER_CLAIM_MULTIPLE * 100.0 / SLICE)
    assert weights[1] == 0.0


def test_a_metagraph_without_the_burn_uid_is_a_scoring_failure():
    result = score([trade(1, 1, 100.0, 0.03)])
    with pytest.raises(ValueError):
        scoring.calculate_weights(result, [uid for uid in UIDS if uid != BURN_UID])


def test_a_non_finite_paid_amount_is_a_scoring_failure():
    result = score([trade(1, 1, 100.0, 0.03)])
    result.paid_outer[0] = float("nan")
    with pytest.raises(ValueError):
        scoring.calculate_weights(result, UIDS)


def test_report_prints_without_error(capsys):
    scoring.print_report(score([trade(1, 1, 100.0, 0.03, fills=[fill(0.9)]), trade(2, 3, 5.0, 0.02)]))
    scoring.print_report(score([]))
    assert "TRADING SCORES" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# More malformed input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, reason", [
    ("actual_fees", 10 ** 400, "bad_fee"),
    ("volume", 10 ** 400, "bad_volume"),
    ("pnl", 10 ** 400, "bad_pnl"),
    ("expected_volume", 10 ** 400, "bad_expected_value"),
    ("expected_volume", "abc", "bad_expected_value"),
    ("expected_fees", "abc", "bad_expected_value"),
    ("completed_at", "0001-01-01T00:00:00+05:00", "bad_timestamp"),
    ("completed_at", "9999-12-31T23:59:59-05:00", "bad_timestamp"),
    ("position_id", [1, 2], "bad_position_id"),
    ("position_id", {"id": 1}, "bad_position_id"),
    ("position_id", True, "bad_position_id"),
])
def test_out_of_range_and_unhashable_values_are_skipped_and_counted(field, value, reason):
    good = trade(1, 1, 10.0, 0.03)
    bad = trade(2, 1, 10.0, 0.03, **{field: value})
    result = score([good, bad])
    assert result.history.skipped == {reason: 1}
    assert paid_by_uid(result) == {1: pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)}


def test_a_missing_expectation_counts_as_zero():
    # Missing expected_volume: any position over the buffer is flagged, as before.
    flagged = score([trade(1, 1, 10.0, 0.03, expected_volume=None)])
    assert flagged.history.skipped == {}
    assert float(flagged.paid.sum()) == 0.0
    # Missing expected_fees: the fee check cannot fire.
    counted = score([trade(1, 1, 10.0, 0.03, expected_fees=None)])
    assert paid_by_uid(counted) == {1: pytest.approx(OUTER_CLAIM_MULTIPLE * 10.0)}


def test_a_huge_number_inside_a_fill_makes_the_fill_unusable():
    share, bad = scoring.position_core_share([fill(0.5, notional=10 ** 400, fee=1.0), fill(0.5)])
    assert bad == 1 and share == pytest.approx(1.0)


def test_position_ids_are_compared_as_text():
    first = trade(1, 1, 10.0, 0.03, position_id=7)
    again = trade(1, 1, 10.0, 0.03, position_id="7")
    result = score([first, again])
    assert result.history.skipped == {"duplicate_position_id": 1}
    assert result.history.fees[-1, 0] == pytest.approx(10.0)


def test_profile_ids_come_from_the_scored_days_only():
    result = score([
        trade(1, 1, 10.0, 0.03),
        trade(1, 30, 10.0, 0.03, profile_id="0xInside"),
        trade(1, 31, 10.0, 0.03, profile_id="0xOutside"),
    ])
    assert result.history.miner_profiles == {1: "0xp1,0xinside"}
    assert result.history.trade_counts[:, 0].sum() == 2  # the 31-day-old trade is out of the window


def test_a_counted_trade_on_the_last_day_means_no_dust_however_small():
    result = score([
        trade(1, 1, 50.0, 0.03),
        trade(2, 1, 0.005, 0.03),   # a $0.50 position yesterday
        trade(2, 3, 5.0, 0.03),
    ])
    assert float(result.dust.sum()) == 0.0
    assert paid_by_uid(result)[2] == pytest.approx(OUTER_CLAIM_MULTIPLE * 0.005)


# ---------------------------------------------------------------------------
# End to end through score_market
# ---------------------------------------------------------------------------

def test_score_market_end_to_end_with_real_scoring(monkeypatch):
    from types import SimpleNamespace

    from src.validator.market import loop as market_loop
    from src.validator.market.storage import score_api

    now = datetime.now(timezone.utc)
    yesterday_noon = (now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(hours=12)).isoformat()
    history = [
        trade(1, 1, 100.0, 0.03, fills=[fill(0.50)], completed_at=yesterday_noon),
        trade(2, 1, 100.0, 0.03, completed_at=yesterday_noon),
        trade(3, 1, 100.0, -0.02, completed_at=yesterday_noon),
        {"not": "a trade"},
    ]
    monkeypatch.setattr(market_loop, "fetch_trading_history", lambda **kw: history)
    monkeypatch.setattr(market_loop, "fetch_tao_price", lambda: 100.0)
    monkeypatch.setattr(market_loop, "compute_epoch_budget", lambda metagraph, tao_price_usd: 10_000.0)

    posted = {}

    def fake_post(url, **kwargs):
        posted.update(url=url, **kwargs)
        return SimpleNamespace(ok=True, status_code=200, text="", json=lambda: {"success": True, "data": {"created": True, "trader_rows_inserted": 3}})

    monkeypatch.setattr(score_api.requests, "post", fake_post)

    class Manager:
        def get_miner_metadata(self, uid):
            return {1: "0xp1", 2: "0xmismatch", 3: "0xp3"}.get(uid)

    metagraph = SimpleNamespace(uids=SimpleNamespace(tolist=lambda: UIDS), hotkeys=HOTKEYS)
    keypair = SimpleNamespace(ss58_address="5Validator", sign=lambda message: b"\x01")

    weights = market_loop.score_market(
        network="finney",
        wallet=None,
        keypair=keypair,
        metagraph=metagraph,
        metadata_manager=Manager(),
        print_stats=False,
        db_score_logging=True,
        budget_share=0.5,
    )

    assert weights.shape == (N_UIDS,)
    assert float(weights.sum()) == pytest.approx(1.0)
    assert weights[1] == pytest.approx(CORE_CLAIM_MULTIPLE * 100.0 / 5000.0)   # core claim on a $5,000 slice
    assert weights[2] == 0.0                              # on-chain profile does not match: penalised
    assert weights[3] == 0.0                              # losing
    assert weights[BURN_UID] == pytest.approx(1.0 - CORE_CLAIM_MULTIPLE * 100.0 / 5000.0)
    assert posted["url"].endswith("/api/v1/trading/epoch-scores")
    assert {row["miner_uid"] for row in posted["json"]["traders"]} == {1, 2, 3}
    assert posted["json"]["epoch"]["mp_fees"] == 300.0


def test_score_market_pins_the_day_before_fetching(monkeypatch):
    from types import SimpleNamespace

    from src.validator.market import loop as market_loop

    class Clock(datetime):
        current = datetime(2026, 12, 14, 23, 59, 50, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current

    def fetch(**kwargs):
        Clock.current = datetime(2026, 12, 15, 0, 0, 10, tzinfo=timezone.utc)  # midnight passes mid-fetch
        return []

    seen = {}

    def fake_score_trading(*args, as_of=None, **kwargs):
        seen["as_of"] = as_of
        return scoring_result

    scoring_result = score([])
    monkeypatch.setattr(market_loop, "datetime", Clock)
    monkeypatch.setattr(market_loop, "fetch_trading_history", fetch)
    monkeypatch.setattr(market_loop, "fetch_tao_price", lambda: 100.0)
    monkeypatch.setattr(market_loop, "compute_epoch_budget", lambda metagraph, tao_price_usd: 1000.0)
    monkeypatch.setattr(scoring, "score_trading", fake_score_trading)
    market_loop.score_market(
        network="finney",
        wallet=None,
        keypair=None,
        metagraph=SimpleNamespace(uids=SimpleNamespace(tolist=lambda: UIDS), hotkeys=HOTKEYS),
        metadata_manager=None,
        print_stats=False,
    )
    assert seen["as_of"] == datetime(2026, 12, 14, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fetch and budget guards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moving_price", [0.0, -1.0, float("nan"), float("inf")])
def test_an_unusable_alpha_price_is_an_error(moving_price):
    from types import SimpleNamespace

    from src.validator.market.loop import compute_epoch_budget

    with pytest.raises(ValueError):
        compute_epoch_budget(SimpleNamespace(moving_price=moving_price), 100.0)


def test_a_stuck_cursor_is_an_error_not_a_short_history(monkeypatch):
    from types import SimpleNamespace

    from src.validator.market import loop as market_loop

    def fake_get(url, params, **kwargs):
        data = [] if "cursor" in params else [{"position_id": 1}]
        body = {"success": True, "data": data, "meta": {"pagination": {"next_cursor": "same"}}}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(market_loop.requests, "get", fake_get)
    monkeypatch.setattr(market_loop.time, "sleep", lambda seconds: None)
    keypair = SimpleNamespace(ss58_address="5Validator", sign=lambda message: b"\x01")
    with pytest.raises(RuntimeError):
        market_loop.fetch_trading_history(network="finney", keypair=keypair, metagraph=None)


# --- replay tool -----------------------------------------------------------

def test_replay_uses_the_latest_hotkey_of_a_uid_that_changed_hands():
    from src.validator.market.tests.sim_scoring import extract_miner_info

    new = {"miner_id": 3, "miner_hotkey": "new", "completed_at": "2026-12-14T10:00:00.000Z"}
    old = {"miner_id": 3, "miner_hotkey": "old", "completed_at": "2026-12-01T10:00:00.000Z"}
    for history in ([old, new], [new, old]):
        uids, hotkeys = extract_miner_info(history)
        assert 3 in uids
        assert hotkeys[3] == "new"
