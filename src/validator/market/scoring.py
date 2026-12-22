"""
Almanac Market scoring (trading track)

RULE
----
Every run recomputes from trade history and pays the last complete UTC day's
claims: core claims first, outer claims from what is left of the trading slice.

    s_f          = min(1, 100 * CORE_SHARE_M * rate_f * min(p_f, 1 - p_f))       per buy fill
    edge_t       = sum_k decay^k PnL_t[D-k] / sum_k decay^k Vol_t[D-k]           (k < SKILL_MEMORY_DAYS)
    multiple_t   = clip((edge_t - SKILL_RAMP_BOTTOM) / (SKILL_RAMP_TOP - SKILL_RAMP_BOTTOM), 0, 1)
    claim_t      = CLAIM_MULTIPLE_t * fees_t[D] * multiple_t

t is the tier (core or outer) and D the last complete UTC day. A position's
core share is the fee-weighted average of its buy fills' shares; its fees, PnL
and volume are split core / outer by that share. Volume is the full amount
bought, even if part of the position was sold early. A position without usable
fill data is fully outer.

Miners that fail the profile check are left out before anything is paid, so
their claims do not use up the slice. Each remaining miner's claims are limited
to MINER_CAP_SHARE of the slice, core first. Dust then comes off the slice first, for
miners with a positive record who traded recently but not on day D. Core claims
are then paid, scaled together if they exceed what remains; outer claims share
the rest. Anything unclaimed goes to BURN_UID.

STATELESS
---------
Nothing is stored between runs. The same API data, metagraph and slice give
every validator the same weights.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from .constants import (
    BURN_MIN_WEIGHT,
    BURN_UID,
    CORE_CLAIM_MULTIPLE,
    CORE_SHARE_M,
    DUST_MAX_MINER_SHARE,
    DUST_MIN_RATIO,
    DUST_RESERVE_SHARE,
    HYGIENE_MIN_FEE_RATIO,
    HYGIENE_VOLUME_BUFFER_USD,
    INACTIVITY_EPOCHS,
    MINER_CAP_SHARE,
    OUTER_CLAIM_MULTIPLE,
    SKILL_DECAY,
    SKILL_MEMORY_DAYS,
    SKILL_RAMP_BOTTOM,
    SKILL_RAMP_TOP,
    SKIP_METAGRAPH_MINER_ALIGNMENT,
    U16_QUANT_FLOOR,
)

logger = logging.getLogger(__name__)

AsOf = Optional[Union[datetime, date]]


def utc_epoch_boundary(as_of: AsOf = None) -> datetime:
    """Exclusive end of the scoring window, floored to 00:00 UTC.

    Epochs are calendar UTC days. Pass an explicit ``as_of`` so validators and
    historical replays share the same window; default is wall-clock now.
    """
    if as_of is None:
        as_of = datetime.now(timezone.utc)
    if isinstance(as_of, datetime):
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        else:
            as_of = as_of.astimezone(timezone.utc)
        return as_of.replace(hour=0, minute=0, second=0, microsecond=0)
    return datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _num(raw: Any) -> Optional[float]:
    """A finite float, or None when the value is missing or not a number."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _completed_day(raw: Any) -> Optional[date]:
    """UTC calendar day of a ``completed_at`` value, or None when it cannot be read."""
    if isinstance(raw, datetime):
        moment = raw
    elif isinstance(raw, str) and raw:
        try:
            moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    try:
        return moment.astimezone(timezone.utc).date()
    except (OverflowError, ValueError):
        return None


def core_share(price: float, rate: float) -> float:
    """Core share of one buy fill at ``price`` in a market with taker fee ``rate``."""
    return min(1.0, 100.0 * CORE_SHARE_M * rate * min(price, 1.0 - price))


def position_core_share(buy_fills: Any) -> Tuple[float, int]:
    """Fee-weighted core share of a position, and how many of its fills were unusable.

    Each fill is ``{price, notional, fee, taker_fee_rate}``. A fill needs a
    price strictly between 0 and 1 and a positive notional. A fill whose fee
    rate is unknown counts with a share of zero. Fills are weighted by fee, or
    by notional when no fill carries a fee. No usable fill means a share of 0.
    """
    if not isinstance(buy_fills, list) or not buy_fills:
        return 0.0, 0
    usable: List[Tuple[float, float, float]] = []  # share, fee, notional
    bad = 0
    for fill in buy_fills:
        if not isinstance(fill, dict):
            bad += 1
            continue
        price = _num(fill.get("price"))
        notional = _num(fill.get("notional"))
        if price is None or not 0.0 < price < 1.0 or notional is None or notional <= 0.0:
            bad += 1
            continue
        raw_rate = fill.get("taker_fee_rate")
        rate = _num(raw_rate)
        if raw_rate is not None and (rate is None or rate < 0.0):
            bad += 1
            continue
        fee = _num(fill.get("fee"))
        share = core_share(price, rate) if rate is not None else 0.0
        usable.append((share, fee if fee is not None and fee > 0.0 else 0.0, notional))
    if not usable:
        return 0.0, bad
    by_fee = any(fee > 0.0 for _, fee, _ in usable)
    total = sum(fee if by_fee else notional for _, fee, notional in usable)
    if total <= 0.0:
        return 0.0, bad
    weighted = sum(share * (fee if by_fee else notional) for share, fee, notional in usable)
    return min(max(weighted / total, 0.0), 1.0), bad


def amount_bought(volume: float, buy_fills: Any) -> float:
    """What a position cost in total, never less than the reported ``volume``.

    The API reports the cost of what is still held, which drops when part of a
    position is sold. The buy fills keep the full amount, so profit is measured
    against everything that was bought.
    """
    if not isinstance(buy_fills, list):
        return volume
    notionals = (_num(fill.get("notional")) for fill in buy_fills if isinstance(fill, dict))
    return max(volume, sum(n for n in notionals if n is not None and n > 0.0))


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

@dataclass
class DailyHistory:
    """Per-miner daily totals over SKILL_MEMORY_DAYS, oldest day first. Columns follow ``uids``."""

    uids: List[int]
    dates: List[date]
    core_fees: np.ndarray  # [days, n] counted fees x core share
    outer_fees: np.ndarray  # [days, n] counted fees x (1 - core share)
    core_pnl: np.ndarray  # [days, n]
    outer_pnl: np.ndarray  # [days, n]
    core_volume: np.ndarray  # [days, n]
    outer_volume: np.ndarray  # [days, n]
    all_fees: np.ndarray  # [days, n] fees on every aligned trade, counted or not
    trade_counts: np.ndarray  # [days, n] counted positions
    correct_trade_counts: np.ndarray  # [days, n]
    miner_profiles: Dict[int, str] = field(default_factory=dict)
    account_map: Dict[int, Any] = field(default_factory=dict)
    skipped: Dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.uids)

    @property
    def fees(self) -> np.ndarray:
        return self.core_fees + self.outer_fees

    @property
    def pnl(self) -> np.ndarray:
        return self.core_pnl + self.outer_pnl

    @property
    def volume(self) -> np.ndarray:
        return self.core_volume + self.outer_volume


def _normalise_trades(trading_history: Any) -> List[Any]:
    if trading_history is None:
        raise ValueError("trading_history is required")
    if isinstance(trading_history, dict):
        if "data" not in trading_history:
            raise ValueError(f"trading_history dict missing 'data': {list(trading_history.keys())}")
        trading_history = trading_history["data"]
    if not isinstance(trading_history, list):
        raise ValueError(f"trading_history must be a list, got {type(trading_history)}")
    return trading_history


def _dedupe(trades: Iterable[Any], skipped: Counter) -> List[Dict[str, Any]]:
    """Drop non-object records and repeated ``position_id`` values, keeping the last."""
    by_id: Dict[str, Dict[str, Any]] = {}
    without_id: List[Dict[str, Any]] = []
    for trade in trades:
        if not isinstance(trade, dict):
            skipped["not_an_object"] += 1
            continue
        position_id = trade.get("position_id")
        if position_id is None:
            without_id.append(trade)
            continue
        if isinstance(position_id, bool) or not isinstance(position_id, (int, str)):
            skipped["bad_position_id"] += 1
            continue
        key = str(position_id)  # 7 and "7" are the same position
        if key in by_id:
            skipped["duplicate_position_id"] += 1
        by_id[key] = trade
    return list(by_id.values()) + without_id


def build_daily_history(
    trading_history: Any,
    all_uids: List[int],
    all_hotkeys: List[str],
    as_of: AsOf = None,
) -> DailyHistory:
    """Bucket completed miner positions into per-UID daily core and outer totals.

    A position counts when its ``miner_id`` and ``miner_hotkey`` match the
    metagraph, the API marks it reward-eligible, it passes both hygiene flags
    and it has a positive fee and volume. A position flagged by hygiene, or
    reported with no volume, earns nothing, but a loss on it still counts
    against PnL so the loss cannot be removed from the skill signal.

    Records that cannot be read (bad numbers, bad timestamps, duplicates) are
    skipped and counted in ``skipped``.
    """
    skipped: Counter = Counter()
    trades = _dedupe(_normalise_trades(trading_history), skipped)

    boundary = utc_epoch_boundary(as_of)
    start = (boundary - timedelta(days=SKILL_MEMORY_DAYS)).date()
    dates = [start + timedelta(days=i) for i in range(SKILL_MEMORY_DAYS)]
    uid_set = set(all_uids)

    cells: Dict[int, Dict[int, List[float]]] = {}
    miner_profiles: Dict[int, str] = {}
    account_map: Dict[int, Any] = {}

    for trade in trades:
        if trade.get("account_id") is None or not trade.get("is_completed"):
            continue
        if trade.get("is_general_pool"):
            continue
        miner_id = trade.get("miner_id")
        miner_hotkey = trade.get("miner_hotkey")
        if not isinstance(miner_id, int) or isinstance(miner_id, bool) or miner_hotkey is None:
            continue

        day = _completed_day(trade.get("completed_at"))
        if day is None:
            skipped["bad_timestamp"] += 1
            continue
        idx = (day - start).days
        if not 0 <= idx < SKILL_MEMORY_DAYS:
            continue

        if not SKIP_METAGRAPH_MINER_ALIGNMENT and (
            miner_id not in uid_set
            or not 0 <= miner_id < len(all_hotkeys)
            or all_hotkeys[miner_id] != miner_hotkey
        ):
            continue
        if miner_id == BURN_UID:
            skipped["burn_uid"] += 1
            continue

        fees = _num(trade.get("actual_fees"))
        volume = _num(trade.get("volume"))
        raw_pnl = trade.get("pnl")
        pnl = 0.0 if raw_pnl is None else _num(raw_pnl)
        if fees is None or fees < 0.0:
            skipped["bad_fee"] += 1
            continue
        if volume is None or volume < 0.0:
            skipped["bad_volume"] += 1
            continue
        if pnl is None:
            skipped["bad_pnl"] += 1
            continue

        eligible = trade.get("is_reward_eligible") is True
        if eligible:
            pid = str(trade.get("profile_id", "")).lower()
            if miner_id not in miner_profiles:
                miner_profiles[miner_id] = pid
            elif pid not in miner_profiles[miner_id].split(","):
                miner_profiles[miner_id] += f",{pid}"
            account_map.setdefault(miner_id, trade["account_id"])

        flagged = False
        if eligible:
            # A missing expectation counts as 0, as it always has. One that is
            # present but unreadable makes the hygiene check meaningless.
            raw_expected = (trade.get("expected_volume"), trade.get("expected_fees"))
            expected = [0.0 if raw is None else _num(raw) for raw in raw_expected]
            if expected[0] is None or expected[1] is None:
                skipped["bad_expected_value"] += 1
                continue
            expected_volume, expected_fees = expected
            # Position was topped up outside Almanac.
            if volume - expected_volume > HYGIENE_VOLUME_BUFFER_USD:
                flagged = True
            # Underpaid fees.
            elif expected_fees > 0.0 and fees / expected_fees < HYGIENE_MIN_FEE_RATIO:
                flagged = True

        share, bad_fills = position_core_share(trade.get("buy_fills"))
        if bad_fills:
            skipped["unusable_fill"] += bad_fills

        # core_fees, outer_fees, core_pnl, outer_pnl, core_vol, outer_vol, all_fees, count, correct
        cell = cells.setdefault(miner_id, {}).setdefault(idx, [0.0] * 9)
        cell[6] += fees
        if eligible and not flagged and fees > 0.0 and volume <= 0.0:
            skipped["zero_volume"] += 1
            flagged = True
        if eligible and not flagged and fees > 0.0:
            cell[0] += share * fees
            cell[1] += (1.0 - share) * fees
            cell[2] += share * pnl
            cell[3] += (1.0 - share) * pnl
            bought = amount_bought(volume, trade.get("buy_fills"))
            cell[4] += share * bought
            cell[5] += (1.0 - share) * bought
            cell[7] += 1
            cell[8] += 1 if pnl > 0.0 else 0
        elif flagged:
            loss = min(pnl, 0.0)
            cell[2] += share * loss
            cell[3] += (1.0 - share) * loss

    uids = sorted(cells)
    mats = [np.zeros((SKILL_MEMORY_DAYS, len(uids))) for _ in range(9)]
    for j, uid in enumerate(uids):
        for idx, cell in cells[uid].items():
            for k in range(9):
                mats[k][idx, j] = cell[k]

    return DailyHistory(
        uids=uids,
        dates=dates,
        core_fees=mats[0],
        outer_fees=mats[1],
        core_pnl=mats[2],
        outer_pnl=mats[3],
        core_volume=mats[4],
        outer_volume=mats[5],
        all_fees=mats[6],
        trade_counts=mats[7],
        correct_trade_counts=mats[8],
        miner_profiles=miner_profiles,
        account_map=account_map,
        skipped=dict(skipped),
    )


# ---------------------------------------------------------------------------
# Rule
# ---------------------------------------------------------------------------

def _decay_weights() -> np.ndarray:
    return SKILL_DECAY ** np.arange(SKILL_MEMORY_DAYS - 1, -1, -1.0)


def compute_edge(pnl: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Decayed PnL / decayed volume on the last day, per miner. Zero where there is no volume."""
    w = _decay_weights()
    num, den = w @ pnl, w @ volume
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def skill_multiple(edge: np.ndarray) -> np.ndarray:
    """0 below SKILL_RAMP_BOTTOM, rising in a straight line to 1 at SKILL_RAMP_TOP."""
    return np.clip((edge - SKILL_RAMP_BOTTOM) / (SKILL_RAMP_TOP - SKILL_RAMP_BOTTOM), 0.0, 1.0)


def dust_allocations(history: DailyHistory, reserve: float, allowed: np.ndarray) -> np.ndarray:
    """Dust per miner for the last day.

    A miner receives dust when it is ``allowed``, has a counted trade within
    INACTIVITY_EPOCHS, did not trade on the last day, and has a positive decayed
    edge. Recipients are ranked by decayed PnL and paid a linear ramp from 1.0
    (best) down to DUST_MIN_RATIO (worst), so one outlier cannot flatten everyone
    else's dust. The best-ranked miner gets at most DUST_MAX_MINER_SHARE of the
    reserve: with few recipients the rest of the reserve is not paid out.
    """
    out = np.zeros(history.n)
    if history.n == 0 or reserve <= 0:
        return out
    lookback = max(1, INACTIVITY_EPOCHS)
    recent = np.any(history.trade_counts[-lookback:] > 0, axis=0)
    traded_now = history.trade_counts[-1] > 0
    edge = compute_edge(history.pnl, history.volume)
    idx = np.flatnonzero(allowed & recent & ~traded_now & (edge > 0))
    if idx.size == 0:
        return out
    quality = (_decay_weights() @ history.pnl)[idx]
    below_best = idx.size - 1 - np.argsort(np.argsort(quality, kind="stable"), kind="stable")  # 0 = best
    ramp = 1.0 - (1.0 - DUST_MIN_RATIO) * below_best / max(idx.size - 1, 1)
    out[idx] = reserve * ramp / max(ramp.sum(), 1.0 / DUST_MAX_MINER_SHARE)
    return out


def settle(
    claim_core: np.ndarray,
    claim_outer: np.ndarray,
    dust: np.ndarray,
    slice_usd: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dust first, then core claims, then outer claims from what remains. Returns the paid amounts."""
    dust_total = float(dust.sum())
    if dust_total > slice_usd > 0:
        dust = dust * (slice_usd / dust_total)
    elif slice_usd <= 0:
        dust = np.zeros_like(dust)
    remaining = max(slice_usd - float(dust.sum()), 0.0)

    core_total = float(claim_core.sum())
    paid_core = claim_core * (remaining / core_total) if core_total > remaining else claim_core.copy()
    remaining = max(remaining - float(paid_core.sum()), 0.0)

    outer_total = float(claim_outer.sum())
    paid_outer = claim_outer * (remaining / outer_total) if outer_total > remaining else claim_outer.copy()
    return dust, paid_core, paid_outer


@dataclass
class ScoringResult:
    history: DailyHistory
    day: date  # the day whose claims are paid
    edge_core: np.ndarray  # [n]
    edge_outer: np.ndarray  # [n]
    multiple_core: np.ndarray  # [n]
    multiple_outer: np.ndarray  # [n]
    claim_core: np.ndarray  # [n] dollars
    claim_outer: np.ndarray  # [n]
    dust: np.ndarray  # [n]
    paid_core: np.ndarray  # [n]
    paid_outer: np.ndarray  # [n]
    slice_usd: float

    @property
    def uids(self) -> List[int]:
        return self.history.uids

    @property
    def paid(self) -> np.ndarray:
        return self.paid_core + self.paid_outer + self.dust

    @property
    def burned_usd(self) -> float:
        return max(self.slice_usd - float(self.paid.sum()), 0.0)


def score_trading(
    all_uids: List[int],
    all_hotkeys: List[str],
    trading_history: Any,
    slice_usd: float,
    as_of: AsOf = None,
    find_penalised: Optional[Callable[[Dict[int, str]], Iterable[int]]] = None,
) -> ScoringResult:
    """Compute the dollars each miner is paid for the last complete UTC day.

    ``slice_usd`` is the trading slice of daily emission in dollars. Pass
    ``as_of`` so every step of one run shares the same UTC day boundary.
    ``find_penalised`` takes the profile ids seen per UID and returns the UIDs
    to leave out. They are paid nothing and their claims free up the slice.
    """
    if all_uids is None or all_hotkeys is None:
        raise ValueError("all_uids and all_hotkeys are required")
    slice_value = _num(slice_usd)
    if slice_value is None or slice_value <= 0.0:
        raise ValueError(f"slice_usd must be a positive finite number, got {slice_usd!r}")

    history = build_daily_history(trading_history, all_uids, all_hotkeys, as_of=as_of)
    penalised = set(find_penalised(history.miner_profiles)) if find_penalised else set()
    allowed = np.array([uid not in penalised for uid in history.uids], dtype=bool)
    edge_core = compute_edge(history.core_pnl, history.core_volume)
    edge_outer = compute_edge(history.outer_pnl, history.outer_volume)
    multiple_core = skill_multiple(edge_core)
    multiple_outer = skill_multiple(edge_outer)

    if history.n:
        max_core = CORE_CLAIM_MULTIPLE * history.core_fees[-1] * allowed
        max_outer = OUTER_CLAIM_MULTIPLE * history.outer_fees[-1] * allowed
        # No miner's claims may add up to more than the cap. Core counts first.
        cap = MINER_CAP_SHARE * slice_value
        claim_core = np.minimum(max_core * multiple_core, cap)
        claim_outer = np.minimum(max_outer * multiple_outer, cap - claim_core)
        reserve = DUST_RESERVE_SHARE * float((max_core + max_outer).sum())
    else:
        claim_core = np.zeros(0)
        claim_outer = np.zeros(0)
        reserve = 0.0
    dust = dust_allocations(history, reserve, allowed)
    dust, paid_core, paid_outer = settle(claim_core, claim_outer, dust, slice_value)

    if history.skipped:
        logger.warning("Trade records skipped while building history: %s", dict(sorted(history.skipped.items())))

    return ScoringResult(
        history=history,
        day=history.dates[-1],
        edge_core=edge_core,
        edge_outer=edge_outer,
        multiple_core=multiple_core,
        multiple_outer=multiple_outer,
        claim_core=claim_core,
        claim_outer=claim_outer,
        dust=dust,
        paid_core=paid_core,
        paid_outer=paid_outer,
        slice_usd=slice_value,
    )


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def calculate_weights(
    result: ScoringResult,
    all_uids: List[int],
    verbose: bool = False,
) -> List[float]:
    """Each miner's weight is dollars paid / slice dollars; the rest goes to BURN_UID.

    The vector covers the trading slice only. The blend step scales it by the
    market share, so the remainder reserved for other mechanisms is not
    BURN_UID.
    """
    if BURN_UID not in set(all_uids):
        raise ValueError(f"BURN_UID ({BURN_UID}) is not in the metagraph; refusing to drop the burn remainder")
    paid = result.paid
    if not np.all(np.isfinite(paid)) or np.any(paid < 0):
        raise ValueError("scoring produced a non-finite or negative paid amount")

    weights: Dict[int, float] = {}
    for uid, amount in zip(result.uids, paid):
        if uid == BURN_UID or amount <= 0:
            continue
        weights[uid] = float(amount) / result.slice_usd
    miner_weight = sum(weights.values())
    weights[BURN_UID] = max(1.0 - miner_weight, BURN_MIN_WEIGHT)

    vec = [weights.get(uid, 0.0) for uid in all_uids]
    total = sum(vec)
    vec = [w / total for w in vec]

    if verbose:
        nonzero = [w for w in vec if w > 0]
        peak, smallest = max(nonzero), min(nonzero)
        msg = (
            f"miner weight={miner_weight:.4f}  burn={weights[BURN_UID]:.4f}  "
            f"nonzero uids={len(nonzero)}  smallest/largest={smallest / peak:.2e} "
            f"(u16 floor {U16_QUANT_FLOOR:.2e})"
        )
        print(msg)
        logger.info(msg)
        if smallest / peak < U16_QUANT_FLOOR:
            warn = "WARNING: smallest emitted weight rounds to zero under u16 quantisation"
            print(f"  {warn}")
            logger.warning(warn)
    return vec


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(result: ScoringResult, top_n: Optional[int] = None) -> None:
    """Per-miner table for the paid day plus totals."""
    from tabulate import tabulate

    h = result.history
    rows = []
    for j, uid in enumerate(h.uids):
        fees = float(h.fees[-1, j])
        paid = float(result.paid[j])
        rows.append([
            uid,
            int(h.trade_counts[-1, j]),
            f"${float(h.volume[-1, j]):,.0f}",
            f"${float(h.core_fees[-1, j]):,.2f}",
            f"${float(h.outer_fees[-1, j]):,.2f}",
            f"{result.edge_core[j] * 100:.2f}%",
            f"{result.edge_outer[j] * 100:.2f}%",
            f"{result.multiple_core[j]:.2f}",
            f"{result.multiple_outer[j]:.2f}",
            f"${float(result.paid_core[j]):,.2f}",
            f"${float(result.paid_outer[j]):,.2f}",
            f"${float(result.dust[j]):,.2f}",
            f"{paid / fees:.2f}x" if fees > 0 else "-",
            paid,
        ])
    rows.sort(key=lambda r: -r[-1])
    rows = [r[:-1] for r in rows]
    if top_n:
        rows = rows[:top_n]

    print(f"\n--- TRADING SCORES (day {result.day}) ---")
    if rows:
        print(tabulate(rows, headers=[
            "UID", "Trades", "Volume", "Core fees", "Outer fees", "Core edge", "Outer edge",
            "Core x", "Outer x", "Core paid", "Outer paid", "Dust", "Paid/Fees",
        ], tablefmt="grid", stralign="right"))
    else:
        print("(no miners)")

    fees = float(h.fees[-1].sum()) if h.n else 0.0
    core_fees = float(h.core_fees[-1].sum()) if h.n else 0.0
    paid = float(result.paid.sum())
    msg = (
        f"Trading: counted fees=${fees:,.2f} (core ${core_fees:,.2f})  "
        f"core claims=${float(result.claim_core.sum()):,.2f} paid=${float(result.paid_core.sum()):,.2f}  "
        f"outer claims=${float(result.claim_outer.sum()):,.2f} paid=${float(result.paid_outer.sum()):,.2f}  "
        f"dust=${float(result.dust.sum()):,.2f}  slice=${result.slice_usd:,.2f}  paid=${paid:,.2f}  "
        f"burn share={result.burned_usd / result.slice_usd:.2%}  paid miners={int(np.sum(result.paid > 0))}"
    )
    print(msg)
    logger.info(msg)
