"""
Replay trading-track scoring against recorded (or mock) trading history.

1. Loads data/trading_history.json (as written by --write_trading_history)
2. Extracts miner UIDs / hotkeys
3. Scores the latest day with score_trading() and prints the report and weights
4. Replays earlier days, each as the validator would have scored it, and
   prints per-day totals: counted fees, core and outer claims, amounts paid,
   dust, burn and records skipped
5. Asserts the rule's invariants on every replayed day
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from tabulate import tabulate

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.core.constants import VALIDATOR_LOOP  # noqa: E402
from src.validator.market.constants import (  # noqa: E402
    BURN_UID,
    CORE_CLAIM_MULTIPLE,
    MINER_CAP_SHARE,
    OUTER_CLAIM_MULTIPLE,
    TOTAL_MINER_ALPHA_PER_DAY,
)
from src.validator.market.scoring import (  # noqa: E402
    calculate_weights,
    print_report,
    score_trading,
    utc_epoch_boundary,
)

FALLBACK_ALPHA_PRICE_USD = 5.0  # used with --offline

_TRADING_HISTORY_PATH = _REPO_ROOT / "data" / "trading_history.json"


def extract_miner_info(trading_history):
    """Return (all_uids, all_hotkeys) where all_hotkeys[uid] is that UID's hotkey.

    A UID that changed hands appears with several hotkeys. The one on its most
    recently completed trade is used, which is the closest to the metagraph.
    """
    miner_map = {}
    latest = {}
    changed = set()
    for trade in trading_history:
        if not isinstance(trade, dict) or trade.get("is_general_pool", False):
            continue
        miner_id = trade.get("miner_id")
        hotkey = trade.get("miner_hotkey")
        if miner_id is None or hotkey is None:
            continue
        completed_at = str(trade.get("completed_at") or "")
        if miner_map.get(miner_id, hotkey) != hotkey:
            changed.add(miner_id)
        if miner_id not in miner_map or completed_at >= latest[miner_id]:
            miner_map[miner_id] = hotkey
            latest[miner_id] = completed_at
    if changed:
        print(f"UIDs seen with more than one hotkey (using the latest): {sorted(changed)}")

    uids = sorted(set(miner_map) | {BURN_UID})
    all_hotkeys = [""] * (max(uids) + 1)
    for uid, hk in miner_map.items():
        all_hotkeys[uid] = hk
    return uids, all_hotkeys


def resolve_epoch_budget(offline: bool) -> float:
    """Subnet emission budget in USD for the epoch."""
    if offline:
        print(f"[offline] assuming alpha price ${FALLBACK_ALPHA_PRICE_USD:.2f}")
        return FALLBACK_ALPHA_PRICE_USD * TOTAL_MINER_ALPHA_PER_DAY

    import bittensor as bt

    from src.validator.market.loop import fetch_tao_price

    subtensor = bt.Subtensor(network="finney")
    metagraph = subtensor.subnets.metagraph(41)
    tao_price = fetch_tao_price()
    alpha_price = metagraph.moving_price * tao_price
    print(f"TAO price:   ${tao_price:,.2f}")
    print(f"Alpha price: ${alpha_price:,.4f}")
    return alpha_price * TOTAL_MINER_ALPHA_PER_DAY


def check_invariants(result, weights, all_uids) -> None:
    """The properties that must hold on any input."""
    history = result.history
    if history.n:
        for paid, fees, multiple in (
            (result.paid_core, history.core_fees[-1], CORE_CLAIM_MULTIPLE),
            (result.paid_outer, history.outer_fees[-1], OUTER_CLAIM_MULTIPLE),
        ):
            assert np.all(paid <= multiple * fees + 1e-6), "a miner was paid more than the claim multiple of its fees"
    assert float(result.paid.sum()) <= result.slice_usd + 1e-6, "total paid exceeds the slice"
    claimed = result.paid_core + result.paid_outer
    assert np.all(claimed <= MINER_CAP_SHARE * result.slice_usd + 1e-6), "a miner was paid more than the per-miner cap"
    assert np.all(np.isfinite(result.paid)) and np.all(result.paid >= 0), "non-finite or negative paid amount"
    assert abs(sum(weights) - 1.0) < 1e-9, "weights do not sum to 1"
    assert len(weights) == len(all_uids), "weight vector does not match the UID list"


def replay(trading_history, all_uids, all_hotkeys, slice_usd, latest_boundary, days):
    """Score each of the last ``days`` boundaries and return one row per day."""
    rows = []
    for back in range(days - 1, -1, -1):
        as_of = latest_boundary - timedelta(days=back)
        logging.disable(logging.WARNING)  # the skipped-records line repeats on every replayed day
        try:
            result = score_trading(all_uids, all_hotkeys, trading_history, slice_usd, as_of=as_of)
        finally:
            logging.disable(logging.NOTSET)
        weights = calculate_weights(result, all_uids)
        check_invariants(result, weights, all_uids)
        h = result.history
        fees = float(h.fees[-1].sum()) if h.n else 0.0
        core_fees = float(h.core_fees[-1].sum()) if h.n else 0.0
        rows.append([
            str(result.day),
            f"${fees:,.0f}",
            f"{core_fees / fees:.1%}" if fees > 0 else "-",
            f"${float(result.claim_core.sum()):,.0f}",
            f"${float(result.claim_outer.sum()):,.0f}",
            f"${float(result.paid_core.sum()):,.0f}",
            f"${float(result.paid_outer.sum()):,.0f}",
            f"${float(result.dust.sum()):,.2f}",
            f"{result.burned_usd / result.slice_usd:.1%}",
            int(np.sum(result.paid > 0)),
            sum(h.skipped.values()),
        ])
    return rows


def main():
    parser = argparse.ArgumentParser(description="Replay trading-track scoring against trading history")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--offline", action="store_true",
                        help="Skip subtensor and the live TAO price; use a fixed alpha price")
    parser.add_argument("--no-replay", action="store_true", help="Score the latest day only")
    parser.add_argument("--days", type=int, default=14, help="Days to replay (default 14)")
    parser.add_argument("--top", type=int, default=None, help="Limit the report to the top N by payout")
    parser.add_argument("--history", type=Path, default=_TRADING_HISTORY_PATH)
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )

    print(f"Loading trading history from {args.history}...")
    if not args.history.exists():
        raise FileNotFoundError(f"Trading history not found: {args.history}")
    with open(args.history) as f:
        raw = json.load(f)

    snapshot_at = exported_effective = exported_subnet = exported_share = None
    if isinstance(raw, dict):
        snapshot_at = raw.get("snapshot_at")
        exported_effective = raw.get("epoch_budget_usd")
        exported_subnet = raw.get("subnet_epoch_budget_usd")
        exported_share = raw.get("budget_share")
        trading_history = raw.get("data", raw)
    else:
        trading_history = raw
    print(f"Loaded {len(trading_history)} trades")

    all_uids, all_hotkeys = extract_miner_info(trading_history)
    print(f"Found {len(all_uids) - 1} unique miners")

    share = float(np.clip(VALIDATOR_LOOP.market_weight_share, 0.0, 1.0))
    if exported_subnet is not None:
        subnet_budget = float(exported_subnet)
    elif exported_effective is not None and exported_share:
        subnet_budget = float(exported_effective) / float(exported_share)
    elif exported_effective is not None:
        subnet_budget = float(exported_effective)
        print("WARNING: export has no subnet_epoch_budget_usd/budget_share; "
              "treating epoch_budget_usd as the full subnet emission")
    else:
        subnet_budget = resolve_epoch_budget(args.offline)
    slice_usd = subnet_budget * share
    print(f"Subnet epoch (24h) emission: ${subnet_budget:,.2f}   market slice (share {share:.2f}): ${slice_usd:,.2f}")

    as_of = datetime.fromisoformat(snapshot_at) if snapshot_at else datetime.now(timezone.utc)
    boundary = utc_epoch_boundary(as_of)

    result = score_trading(all_uids, all_hotkeys, trading_history, slice_usd, as_of=boundary)
    print_report(result, top_n=args.top)
    weights = calculate_weights(result, all_uids, verbose=True)
    check_invariants(result, weights, all_uids)
    with_fills = sum(1 for t in trading_history if isinstance(t, dict) and t.get("buy_fills"))
    print(f"Positions carrying buy_fills: {with_fills} of {len(trading_history)}")
    if result.history.skipped:
        print(f"Records skipped: {dict(sorted(result.history.skipped.items()))}")

    if not args.no_replay:
        rows = replay(trading_history, all_uids, all_hotkeys, slice_usd, boundary, max(1, args.days))
        print(f"\n--- REPLAY (last {len(rows)} days, slice ${slice_usd:,.0f}) ---")
        print(tabulate(rows, headers=[
            "Day", "Fees", "Core share", "Core claims", "Outer claims", "Core paid", "Outer paid",
            "Dust", "Burn", "Paid miners", "Skipped",
        ], tablefmt="grid", stralign="right"))
        print("Invariants held on every replayed day.")


if __name__ == "__main__":
    main()
