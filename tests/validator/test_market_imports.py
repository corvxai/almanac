"""Sanity test for the vendored sportstensor/sn41 quarantine.

This is a cheap regression net against bad relative-import edits during
re-vendoring. It only asserts that the modules import and the public symbols
exist; it does *not* exercise any logic.
"""

from __future__ import annotations

import pytest


def test_constants_module_loads_known_values() -> None:
    from src.validator.market import constants

    assert constants.VOLUME_FEE == 0.01
    assert constants.TOTAL_MINER_ALPHA_PER_DAY == 3600
    assert constants.BURN_UID == 46
    assert constants.BURN_MIN_WEIGHT == 2.0 * constants.U16_QUANT_FLOOR
    assert isinstance(constants.POLY_BUILDER_CODE, str)
    assert isinstance(constants.POLY_BUILDER_CODE_SELL, str)
    assert constants.CORE_CLAIM_MULTIPLE == 2.0
    assert constants.OUTER_CLAIM_MULTIPLE == 1.5
    assert constants.MINER_CAP_SHARE == 0.20
    assert constants.CORE_SHARE_M == 1.0
    assert constants.SKILL_MEMORY_DAYS == 30
    assert constants.SKILL_DECAY == 0.95
    assert constants.SKILL_RAMP_BOTTOM == 0.0025
    assert constants.SKILL_RAMP_TOP == 0.01
    assert constants.HISTORY_DAYS == 31
    assert constants.DUST_RESERVE_SHARE == 0.0025
    assert constants.DUST_MAX_MINER_SHARE == 0.10
    assert constants.INACTIVITY_EPOCHS == 10
    assert constants.SKIP_METAGRAPH_MINER_ALIGNMENT is False


def test_scoring_module_exposes_public_entries() -> None:
    pytest.importorskip("tabulate")
    pytest.importorskip("bittensor")

    from src.validator.market import scoring

    for name in ("score_trading", "calculate_weights", "print_report", "core_share", "utc_epoch_boundary"):
        assert callable(getattr(scoring, name)), f"missing {name}"


def test_metadata_manager_imports() -> None:
    pytest.importorskip("bittensor")

    from src.validator.market.metadata_manager import MetadataManager

    assert MetadataManager.__init__.__qualname__.startswith("MetadataManager")


def test_score_api_imports() -> None:
    pytest.importorskip("bittensor")

    from src.validator.market.storage import score_api  # noqa: F401
