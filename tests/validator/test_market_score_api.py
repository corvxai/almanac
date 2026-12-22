"""Epoch score submission to the Almanac Market API (replaces direct Postgres writes)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import numpy as np
import pytest

pytest.importorskip("bittensor")

from src.validator.market import loop as market_loop  # noqa: E402
from src.validator.market.constants import OUTER_CLAIM_MULTIPLE  # noqa: E402
from src.validator.market.storage import score_api  # noqa: E402

ENDPOINT = "https://api.example.test/api/v1/trading/epoch-scores"


class _Keypair:
    ss58_address = "5FValidatorHotkey"

    def sign(self, message: str) -> bytes:
        assert message == self.ss58_address
        return b"\x01\x02"


class _Response:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body
        self.ok = 200 <= status_code < 300
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self._body


def _scoring_inputs() -> Dict[str, Any]:
    """A real scoring result for yesterday: uid 2 (profitable), uid 5 (losing), uid 3 (ineligible only)."""
    from src.validator.market import scoring

    as_of = datetime.now(timezone.utc)
    hotkeys = [f"hk{uid}" for uid in range(64)]
    yesterday_noon = (
        as_of.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(hours=12)
    ).isoformat()

    def trade(position_id: int, uid: int, fees: float, pnl: float, **extra: Any) -> Dict[str, Any]:
        record = {
            "position_id": position_id,
            "account_id": 100 + uid,
            "profile_id": f"0xp{uid}",
            "miner_id": uid,
            "miner_hotkey": hotkeys[uid],
            "is_general_pool": False,
            "is_completed": True,
            "is_reward_eligible": True,
            "completed_at": yesterday_noon,
            "volume": fees * 100.0,
            "expected_volume": fees * 100.0,
            "actual_fees": fees,
            "expected_fees": fees,
            "pnl": pnl,
        }
        record.update(extra)
        return record

    trades = [
        trade(1, 2, 6.0, 24.0),
        trade(2, 2, 4.0, 16.0),
        trade(3, 5, 5.0, -5.0),
        trade(4, 3, 2.0, 9.0, is_reward_eligible=False),  # fee collected, nothing counted, no account row
    ]
    result = scoring.score_trading(list(range(64)), hotkeys, trades, 1000.0, as_of=as_of)
    weights = np.asarray(scoring.calculate_weights(result, list(range(64))))
    return {"result": result, "all_hotkeys": hotkeys, "weights": weights}


def _call(monkeypatch: pytest.MonkeyPatch, response: _Response) -> Dict[str, Any]:
    captured: Dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        captured["url"] = url
        captured.update(kwargs)
        return response

    monkeypatch.setattr(score_api.requests, "post", fake_post)
    captured["result"] = score_api.log_scores_to_api(
        *_scoring_inputs().values(), keypair=_Keypair(), endpoint=ENDPOINT
    )
    return captured


def test_payload_matches_table_rows_and_is_json_serializable() -> None:
    payload = score_api.build_epoch_scores_payload(**_scoring_inputs())

    # numpy scalars must not leak into the request body
    json.dumps(payload)

    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    epoch = payload["epoch"]
    assert epoch["epoch_date"] == f"{yesterday.isoformat()}T00:00:00Z"
    assert epoch["total_budget"] == 15.0  # counted fees
    assert epoch["mp_budget"] == 15.0
    assert epoch["mp_volume"] == 1500.0
    assert epoch["total_fees"] == 17.0  # every aligned trade's fee, counted or not
    assert epoch["mp_payouts"] == OUTER_CLAIM_MULTIPLE * 10.0  # uid 2; uid 5 lost
    assert epoch["mp_weight_percentage"] == 1.0
    # The general pool is not scored; its fields stay in the payload as zero.
    assert epoch["gp_budget"] == 0.0 and epoch["gp_volume"] == 0.0 and epoch["gp_fees"] == 0.0
    assert epoch["gp_payouts"] == 0.0 and epoch["gp_weight_percentage"] == 0.0
    assert epoch["mp_kappa"] == 0.0 and epoch["gp_kappa"] == 0.0
    assert set(epoch) == {
        "epoch_date", "total_budget", "mp_budget", "gp_budget",
        "total_volume", "mp_volume", "gp_volume",
        "total_fees", "mp_fees", "gp_fees",
        "total_payouts", "mp_payouts", "gp_payouts",
        "mp_kappa", "gp_kappa", "mp_weight_percentage", "gp_weight_percentage",
    }

    winner, loser = payload["traders"]  # uid 3 has no account -> skipped
    assert winner == {
        "epoch_date": epoch["epoch_date"],
        "account_id": 102,
        "miner_uid": 2,
        "miner_hotkey": "hk2",
        "is_general_pool": False,
        "num_predictions": 2,
        "num_correct_predictions": 2,
        "volume": 1000.0,
        "qualified_volume": 1000.0,
        "fees": 10.0,
        "pnl": 40.0,
        "roi": 0.04,
        "payout": OUTER_CLAIM_MULTIPLE * 10.0,
        "subnet_weight": round(OUTER_CLAIM_MULTIPLE * 10.0 / 1000.0, 6),
    }
    assert loser["miner_uid"] == 5 and loser["account_id"] == 105
    assert loser["num_correct_predictions"] == 0
    assert loser["pnl"] == -5.0 and loser["payout"] == 0.0 and loser["subnet_weight"] == 0.0
    assert all(row["is_general_pool"] is False for row in payload["traders"])


def test_posts_once_with_hotkey_basic_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _call(
        monkeypatch,
        _Response(200, {"success": True, "data": {"created": True, "trader_rows_inserted": 2}}),
    )

    assert captured["url"] == ENDPOINT
    assert captured["auth"].username == "5FValidatorHotkey"
    assert captured["auth"].password == "0x0102"
    assert set(captured["json"]) == {"epoch", "traders"}
    assert len(captured["json"]["traders"]) == 2
    assert captured["timeout"] > 0
    assert captured["result"]["created"] is True


def test_already_stored_epoch_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _call(
        monkeypatch,
        _Response(200, {"success": True, "data": {"created": False, "trader_rows_inserted": 0}}),
    )
    assert captured["result"]["created"] is False


@pytest.mark.parametrize(
    "response",
    [
        _Response(403, {"success": False, "error": "Unauthorized"}),
        _Response(400, {"success": False, "error": "VALIDATION_ERROR"}),
        _Response(500, {"success": False}),
        _Response(200, {"success": False}),
    ],
)
def test_api_rejection_raises(monkeypatch: pytest.MonkeyPatch, response: _Response) -> None:
    with pytest.raises(RuntimeError):
        _call(monkeypatch, response)


def test_default_endpoint_per_network() -> None:
    assert market_loop.default_epoch_scores_endpoint("finney").endswith("/api/v1/trading/epoch-scores")
    assert market_loop.default_epoch_scores_endpoint("finney").startswith("https://api.almanac.market")
    assert market_loop.default_epoch_scores_endpoint("test") != market_loop.default_epoch_scores_endpoint("finney")


def test_epoch_date_is_utc_yesterday_regardless_of_host_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    expected = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    try:
        for tz in ("Pacific/Kiritimati", "Pacific/Pago_Pago"):  # UTC+14, UTC-11
            monkeypatch.setenv("TZ", tz)
            time.tzset()
            payload = score_api.build_epoch_scores_payload(**_scoring_inputs())
            assert payload["epoch"]["epoch_date"] == f"{expected}T00:00:00Z"
    finally:
        monkeypatch.undo()
        time.tzset()


def test_epoch_date_is_the_day_that_was_scored() -> None:
    inputs = _scoring_inputs()
    inputs["result"].day = datetime(2026, 11, 26).date()
    payload = score_api.build_epoch_scores_payload(**inputs)
    assert payload["epoch"]["epoch_date"] == "2026-11-26T00:00:00Z"
    assert all(row["epoch_date"] == "2026-11-26T00:00:00Z" for row in payload["traders"])
