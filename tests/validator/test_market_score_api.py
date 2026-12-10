"""Epoch score submission to the Almanac Market API (replaces direct Postgres writes)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import numpy as np
import pytest

pytest.importorskip("bittensor")

from src.validator.market import loop as market_loop  # noqa: E402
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


def _history(entity_values: Dict[str, list], account_map: Dict[Any, Any]) -> Dict[str, Any]:
    n_entities = len(entity_values["volume"])
    older = [0.0] * n_entities
    return {
        "n_epochs": 2,
        "n_entities": n_entities,
        "volume_prev": np.array([older, entity_values["volume"]]),
        "qualified_prev": np.array([older, entity_values["qualified"]]),
        "profit_prev": np.array([older, entity_values["profit"]]),
        "fees_prev": np.array([older, entity_values["fees"]]),
        "trade_counts": np.array([older, entity_values["trades"]]),
        "correct_trade_counts": np.array([older, entity_values["correct"]]),
        "account_map": account_map,
    }


def _scoring_inputs() -> Dict[str, Any]:
    miner_history = _history(
        {
            "volume": [1000.0, 500.0],
            "qualified": [800.0, 0.0],
            "profit": [40.0, -5.0],
            "fees": [10.0, 5.0],
            "trades": [4, 2],
            "correct": [3, 0],
        },
        # uid 2 has an account, uid 5 does not -> its row is skipped
        {np.int64(2): np.int64(101)},
    )
    general_pool_history = _history(
        {
            "volume": [300.0],
            "qualified": [300.0],
            "profit": [30.0],
            "fees": [3.0],
            "trades": [1],
            "correct": [1],
        },
        {"pool-a": 202},
    )
    return {
        "miner_history": miner_history,
        "general_pool_history": general_pool_history,
        "miners_scores": {
            "entity_ids": [np.int64(2), np.int64(5)],
            "tokens": np.array([12.345, 1.0]),
            "kappa_bar": 0.05,
        },
        "general_pool_scores": {
            "entity_ids": ["pool-a"],
            "tokens": np.array([7.5]),
            "kappa_bar": 0.04,
        },
        "miner_budget": 60.0,
        "general_pool_budget": 40.0,
        "all_hotkeys": ["hk0", "hk1", "hk2", "hk3", "hk4", "hk5"],
        "weights": np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.1]),
    }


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
    assert epoch["total_budget"] == 100.0
    assert epoch["mp_volume"] == 1500.0
    assert epoch["gp_volume"] == 300.0
    assert epoch["total_fees"] == 18.0
    assert epoch["mp_payouts"] == 13.35  # round(12.345 + 1.0, 2)
    assert epoch["gp_payouts"] == 7.5
    assert epoch["mp_kappa"] == 0.05
    assert set(epoch) == {
        "epoch_date", "total_budget", "mp_budget", "gp_budget",
        "total_volume", "mp_volume", "gp_volume",
        "total_fees", "mp_fees", "gp_fees",
        "total_payouts", "mp_payouts", "gp_payouts",
        "mp_kappa", "gp_kappa", "mp_weight_percentage", "gp_weight_percentage",
    }

    miner_row, gp_row = payload["traders"]  # uid 5 has no account -> skipped
    assert miner_row == {
        "epoch_date": epoch["epoch_date"],
        "account_id": 101,
        "miner_uid": 2,
        "miner_hotkey": "hk2",
        "is_general_pool": False,
        "num_predictions": 4,
        "num_correct_predictions": 3,
        "volume": 1000.0,
        "qualified_volume": 800.0,
        "fees": 10.0,
        "pnl": 40.0,
        "roi": 0.05,
        "payout": 12.35,
        "subnet_weight": 0.25,
    }
    assert gp_row["account_id"] == 202
    assert gp_row["is_general_pool"] is True
    assert gp_row["miner_uid"] is None and gp_row["miner_hotkey"] is None
    assert gp_row["payout"] == 7.5
    assert gp_row["subnet_weight"] == 0.0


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
