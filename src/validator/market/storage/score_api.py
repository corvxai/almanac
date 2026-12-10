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

from ..constants import MINER_WEIGHT_PERCENTAGE, GENERAL_POOL_WEIGHT_PERCENTAGE, ENABLE_STATIC_WEIGHTING


logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 60


def build_epoch_scores_payload(miner_history, general_pool_history, miners_scores, general_pool_scores, miner_budget, general_pool_budget, all_hotkeys, weights) -> Dict[str, Any]:
    """
    Convert scoring data into the epoch-scores API payload:
    ``{"epoch": {...epoch_scores row}, "traders": [...epoch_trader_scores rows]}``.
    
    Args:
        miner_history: History of miner performance data (epoch-based matrices)
        general_pool_history: History of general pool performance data (epoch-based matrices)
        miners_scores: Calculated scores for miners (from score_with_epochs)
        general_pool_scores: Calculated scores for general pools (from score_with_epochs)
        miner_budget: Budget allocated to miners
        general_pool_budget: Budget allocated to general pools
        all_hotkeys: List of all hotkeys for the miners
        weights: List of final weights for all UIDs in the subnet
    """
    try:
        # Get current date for epoch
        from datetime import timedelta, datetime, timezone
        # The epoch we're scoring should be yesterday timezone UTC with 00:00:00
        # (the API rejects any other date, so this must not follow the host timezone)
        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        epoch_date = datetime.combine(yesterday, datetime.min.time()).isoformat() + "Z"
        
        # Extract current epoch data from history matrices
        # Current epoch is the last row in the matrices (index -1)
        current_epoch_idx = miner_history["n_epochs"] - 1
        
        # Extract current epoch data for miners
        miner_current_volume = miner_history["volume_prev"][current_epoch_idx] if miner_history["n_entities"] > 0 else np.array([])
        miner_current_qualified = miner_history["qualified_prev"][current_epoch_idx] if miner_history["n_entities"] > 0 else np.array([])
        miner_current_profit = miner_history["profit_prev"][current_epoch_idx] if miner_history["n_entities"] > 0 else np.array([])
        miner_current_fees = miner_history["fees_prev"][current_epoch_idx] if miner_history["n_entities"] > 0 else np.array([])
        miner_current_trades = miner_history["trade_counts"][current_epoch_idx] if miner_history["n_entities"] > 0 else np.array([])
        miner_current_correct_trades = miner_history["correct_trade_counts"][current_epoch_idx] if miner_history["n_entities"] > 0 else np.array([])

        # Extract current epoch data for general pools
        gp_current_volume = general_pool_history["volume_prev"][current_epoch_idx] if general_pool_history["n_entities"] > 0 else np.array([])
        gp_current_qualified = general_pool_history["qualified_prev"][current_epoch_idx] if general_pool_history["n_entities"] > 0 else np.array([])
        gp_current_profit = general_pool_history["profit_prev"][current_epoch_idx] if general_pool_history["n_entities"] > 0 else np.array([])
        gp_current_fees = general_pool_history["fees_prev"][current_epoch_idx] if general_pool_history["n_entities"] > 0 else np.array([])
        gp_current_trades = general_pool_history["trade_counts"][current_epoch_idx] if general_pool_history["n_entities"] > 0 else np.array([])
        gp_current_correct_trades = general_pool_history["correct_trade_counts"][current_epoch_idx] if general_pool_history["n_entities"] > 0 else np.array([])
        
        # Calculate totals for current epoch (round to 2 decimal places for currency)
        total_budget = round(float(miner_budget + general_pool_budget), 2)
        total_volume = round(float(np.sum(miner_current_volume) + np.sum(gp_current_volume)), 2)
        total_fees = round(float(np.sum(miner_current_fees) + np.sum(gp_current_fees)), 2)
        total_payouts = round(float(np.sum(miners_scores.get('tokens', [])) + np.sum(general_pool_scores.get('tokens', []))), 2)
        
        # Calculate MP (Miner Pool) and GP (General Pool) breakdowns
        mp_budget = round(float(miner_budget), 2)
        gp_budget = round(float(general_pool_budget), 2)
        mp_volume = round(float(np.sum(miner_current_volume)), 2)
        gp_volume = round(float(np.sum(gp_current_volume)), 2)
        mp_fees = round(float(np.sum(miner_current_fees)), 2)
        gp_fees = round(float(np.sum(gp_current_fees)), 2)
        mp_payouts = round(float(np.sum(miners_scores.get('tokens', []))), 2)
        gp_payouts = round(float(np.sum(general_pool_scores.get('tokens', []))), 2)
        
        # Extract kappa values from the scoring results (round to 6 decimal places for ratios)
        mp_kappa = round(float(miners_scores.get('kappa_bar', 0.0)), 6)
        gp_kappa = round(float(general_pool_scores.get('kappa_bar', 0.0)), 6)

        if ENABLE_STATIC_WEIGHTING:
            mp_weight_percentage = MINER_WEIGHT_PERCENTAGE
            gp_weight_percentage = GENERAL_POOL_WEIGHT_PERCENTAGE
        else:
            mp_weight_percentage = round(float(miner_budget / total_budget), 6) if miner_budget > 0 and total_budget > 0 else 0.0
            gp_weight_percentage = round(float(general_pool_budget / total_budget), 6) if general_pool_budget > 0 and total_budget > 0 else 0.0
        
        # Epoch-level data
        epoch_data = {
            "epoch_date": epoch_date,
            "total_budget": total_budget,
            "mp_budget": mp_budget,
            "gp_budget": gp_budget,
            "total_volume": total_volume,
            "mp_volume": mp_volume,
            "gp_volume": gp_volume,
            "total_fees": total_fees,
            "mp_fees": mp_fees,
            "gp_fees": gp_fees,
            "total_payouts": total_payouts,
            "mp_payouts": mp_payouts,
            "gp_payouts": gp_payouts,
            "mp_kappa": mp_kappa,
            "gp_kappa": gp_kappa,
            "mp_weight_percentage": mp_weight_percentage,
            "gp_weight_percentage": gp_weight_percentage
        }
        traders = []

        # Trader-level data for miners
        miner_entity_ids = miners_scores.get('entity_ids', [])
        miner_tokens = miners_scores.get('tokens', [])
        miner_total_volume = miners_scores.get('total_volume', [])
        miner_total_profit = miners_scores.get('total_profit', [])
        miner_roi_trailing = miners_scores.get('roi_trailing', [])
        
        for i, miner_uid in enumerate(miner_entity_ids):
            # Get current epoch data for this miner
            current_volume = miner_current_volume[i] if i < len(miner_current_volume) else 0.0
            current_qualified = miner_current_qualified[i] if i < len(miner_current_qualified) else 0.0
            current_profit = miner_current_profit[i] if i < len(miner_current_profit) else 0.0
            current_fees = miner_current_fees[i] if i < len(miner_current_fees) else 0.0
            current_trades = int(miner_current_trades[i]) if i < len(miner_current_trades) else 0
            current_correct_trades = int(miner_current_correct_trades[i]) if i < len(miner_current_correct_trades) else 0

            # Calculate current epoch ROI
            current_roi = current_profit / current_qualified if current_qualified > 0 else 0.0
            
            # Get miner hotkey - all_hotkeys is a list where index = UID
            miner_hotkey = all_hotkeys[miner_uid] if miner_uid < len(all_hotkeys) else None

            # Get account ID from account map
            account_id = miner_history["account_map"][miner_uid] if miner_uid in miner_history["account_map"] else None

            subnet_weight = weights[miner_uid] if miner_uid < len(weights) else 0.0
            
            trader_data = {
                "epoch_date": epoch_date,
                "account_id": int(account_id) if account_id is not None else None,
                "miner_uid": int(miner_uid),
                "miner_hotkey": miner_hotkey,
                "is_general_pool": False,  # Miners are not general pool traders
                "num_predictions": current_trades,
                "num_correct_predictions": current_correct_trades,
                "volume": round(float(current_volume), 2),
                "qualified_volume": round(float(current_qualified), 2),
                "fees": round(float(current_fees), 2),
                "pnl": round(float(current_profit), 2),
                "roi": round(float(current_roi), 6),
                "payout": round(float(miner_tokens[i]) if i < len(miner_tokens) else 0.0, 2),
                "subnet_weight": round(float(subnet_weight), 6)
            }
            if account_id is not None:
                traders.append(trader_data)
            else:
                logger.warning(f"No account ID found for miner trader: {trader_data}")
                continue
        
        # Trader-level data for general pools
        gp_entity_ids = general_pool_scores.get('entity_ids', [])
        gp_tokens = general_pool_scores.get('tokens', [])
        gp_total_volume = general_pool_scores.get('total_volume', [])
        gp_total_profit = general_pool_scores.get('total_profit', [])
        gp_roi_trailing = general_pool_scores.get('roi_trailing', [])
        
        for i, pool_id in enumerate(gp_entity_ids):
            # Get current epoch data for this pool
            current_volume = gp_current_volume[i] if i < len(gp_current_volume) else 0.0
            current_qualified = gp_current_qualified[i] if i < len(gp_current_qualified) else 0.0
            current_profit = gp_current_profit[i] if i < len(gp_current_profit) else 0.0
            current_fees = gp_current_fees[i] if i < len(gp_current_fees) else 0.0
            current_trades = int(gp_current_trades[i]) if i < len(gp_current_trades) else 0
            current_correct_trades = int(gp_current_correct_trades[i]) if i < len(gp_current_correct_trades) else 0

            # Calculate current epoch ROI
            current_roi = current_profit / current_qualified if current_qualified > 0 else 0.0
            
            # Get account ID from account map
            account_id = general_pool_history["account_map"][pool_id] if pool_id in general_pool_history["account_map"] else None
            
            trader_data = {
                "epoch_date": epoch_date,
                "account_id": int(account_id) if account_id is not None else None,
                "miner_uid": None,  # General pools don't have miner UIDs
                "miner_hotkey": None,
                "is_general_pool": True,
                "num_predictions": current_trades,
                "num_correct_predictions": current_correct_trades,
                "volume": round(float(current_volume), 2),
                "qualified_volume": round(float(current_qualified), 2),
                "fees": round(float(current_fees), 2),
                "pnl": round(float(current_profit), 2),
                "roi": round(float(current_roi), 6),
                "payout": round(float(gp_tokens[i]) if i < len(gp_tokens) else 0.0, 2),
                "subnet_weight": 0.0 # always 0 for general pool
            }
            if account_id is not None:
                traders.append(trader_data)
            else:
                logger.warning(f"No account ID found for general pool trader: {trader_data}")
                continue
        
        return {"epoch": epoch_data, "traders": traders}

    except Exception as e:
        logger.error(f"Failed to build epoch scores payload: {e}")
        raise


def log_scores_to_api(
    miner_history,
    general_pool_history,
    miners_scores,
    general_pool_scores,
    miner_budget,
    general_pool_budget,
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
    payload = build_epoch_scores_payload(
        miner_history,
        general_pool_history,
        miners_scores,
        general_pool_scores,
        miner_budget,
        general_pool_budget,
        all_hotkeys,
        weights,
    )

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
