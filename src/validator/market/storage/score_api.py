"""
Submit the daily epoch scores to the Almanac Market API.

The API stores them in ``epoch_scores`` / ``epoch_trader_scores``. It only
accepts yesterday's (UTC) epoch and keeps the first submission for a day, so
calling this on every scoring run still results in one stored epoch per day.

Auth is the same hotkey-signed HTTP basic auth used for the trading-history
endpoint; the API additionally requires the hotkey to be an allowed score writer.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import requests
from requests.auth import HTTPBasicAuth

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 60


def build_epoch_scores_payload(result, all_hotkeys, weights) -> Dict[str, Any]:
    """
    Convert a scoring result into the epoch-scores API payload:
    ``{"epoch": {...epoch_scores row}, "traders": [...epoch_trader_scores rows]}``.

    The payload keeps the keys the API already stores. General-pool fields are
    sent as zero: the general pool is not scored.

    Args:
        result: ``ScoringResult`` from ``score_trading`` for the epoch
        all_hotkeys: List of all hotkeys, indexed by UID
        weights: Final trading weights for all UIDs in the subnet, indexed by UID
    """
    try:
        # The epoch is the day that was scored. The API only accepts yesterday's
        # (UTC) epoch, so a run that straddles midnight is rejected rather than
        # stored under the wrong day.
        epoch_date = f"{result.day.isoformat()}T00:00:00Z"

        history = result.history
        n = history.n
        volume = history.volume[-1] if n else np.array([])
        profit = history.pnl[-1] if n else np.array([])
        counted_fees = history.fees[-1] if n else np.array([])
        all_fees = history.all_fees[-1] if n else np.array([])
        trades = history.trade_counts[-1] if n else np.array([])
        correct = history.correct_trade_counts[-1] if n else np.array([])
        paid = result.paid

        mp_budget = round(float(np.sum(counted_fees)), 2)
        mp_volume = round(float(np.sum(volume)), 2)
        mp_fees = round(float(np.sum(all_fees)), 2)
        mp_payouts = round(float(np.sum(paid)), 2)

        epoch_data = {
            "epoch_date": epoch_date,
            "total_budget": mp_budget,
            "mp_budget": mp_budget,
            "gp_budget": 0.0,
            "total_volume": mp_volume,
            "mp_volume": mp_volume,
            "gp_volume": 0.0,
            "total_fees": mp_fees,
            "mp_fees": mp_fees,
            "gp_fees": 0.0,
            "total_payouts": mp_payouts,
            "mp_payouts": mp_payouts,
            "gp_payouts": 0.0,
            "mp_kappa": 0.0,
            "gp_kappa": 0.0,
            "mp_weight_percentage": 1.0 if mp_budget > 0 else 0.0,
            "gp_weight_percentage": 0.0,
        }

        traders = []
        for i, miner_uid in enumerate(history.uids):
            miner_uid = int(miner_uid)
            current_volume = float(volume[i])
            current_profit = float(profit[i])
            account_id = history.account_map.get(miner_uid)

            trader_data = {
                "epoch_date": epoch_date,
                "account_id": int(account_id) if account_id is not None else None,
                "miner_uid": miner_uid,
                "miner_hotkey": all_hotkeys[miner_uid] if 0 <= miner_uid < len(all_hotkeys) else None,
                "is_general_pool": False,
                "num_predictions": int(trades[i]),
                "num_correct_predictions": int(correct[i]),
                "volume": round(current_volume, 2),
                "qualified_volume": round(current_volume, 2),
                "fees": round(float(all_fees[i]), 2),
                "pnl": round(current_profit, 2),
                "roi": round(current_profit / current_volume, 6) if current_volume > 0 else 0.0,
                "payout": round(float(paid[i]), 2),
                "subnet_weight": round(float(weights[miner_uid]), 6) if 0 <= miner_uid < len(weights) else 0.0,
            }
            if account_id is not None:
                traders.append(trader_data)
            else:
                logger.warning(f"No account ID found for miner trader: {trader_data}")

        return {"epoch": epoch_data, "traders": traders}

    except Exception as e:
        logger.error(f"Failed to build epoch scores payload: {e}")
        raise


def log_scores_to_api(
    result,
    all_hotkeys,
    weights,
    *,
    keypair,
    endpoint: str,
    timeout: float = _REQUEST_TIMEOUT_SECONDS,
) -> Optional[Dict[str, Any]]:
    """
    Build the epoch scores payload and POST it to the Almanac Market API.

    Returns the API's ``data`` object (``created`` is False when the epoch was
    already stored). Raises on HTTP or API errors.
    """
    payload = build_epoch_scores_payload(result, all_hotkeys, weights)

    hotkey = keypair.ss58_address
    signature = f"0x{keypair.sign(hotkey).hex()}"

    response = requests.post(
        endpoint,
        json=payload,
        auth=HTTPBasicAuth(hotkey, signature),
        timeout=timeout,
    )
    if not response.ok:
        raise RuntimeError(
            f"Epoch scores API returned HTTP {response.status_code}: {response.text[:500]}"
        )

    api_response = response.json()
    if not isinstance(api_response, dict) or api_response.get("success") is not True:
        raise RuntimeError(f"Epoch scores API reported failure: {api_response!r}")

    data = api_response.get("data") or {}
    epoch_date = payload["epoch"]["epoch_date"]
    if data.get("created"):
        logger.info(
            "Stored epoch scores for %s (%s trader rows).",
            epoch_date,
            data.get("trader_rows_inserted"),
        )
        if data.get("trader_rows_inserted") != len(payload["traders"]):
            logger.warning(
                "Epoch scores for %s: sent %d trader rows but the API stored %s (duplicates are skipped).",
                epoch_date,
                len(payload["traders"]),
                data.get("trader_rows_inserted"),
            )
    else:
        logger.info("Epoch scores for %s were already stored; nothing written.", epoch_date)
    return data
