# Constants for the scoring function
VOLUME_FEE = 0.01

# Price adjustment buffer for order placement
PRICE_BUFFER_ADJUSTMENT = 0.01

# Public Polymarket builder codes (bytes32) used for order attribution.
# BUY = 1% fee profile; SELL = zero-fee profile. Almanac rejects a buy code on SELL.
POLY_BUILDER_CODE = "0x196258757463baebc045d1adc1c9c0a55cad7ac5d09ab7b7e1eb31803d9bfbe0"
POLY_BUILDER_CODE_SELL = "0x830937f45b056a8664783d7d50e7b0f5f188547235a65416fc9367b1f3340b78"

# --- claims ----------------------------------------------------------------
# The most a miner can claim per dollar of Almanac fees (the 1% on buys), set
# separately for each tier. Polymarket's own fees are never part of a claim.
# Keep the core multiple at or below 2.0. Above that, a fully core taker buy can
# claim more than it costs in fees (1% to Almanac plus Polymarket's taker fee,
# which is at least another 1% of the trade at full core share). Resting orders
# pay no Polymarket fee, and trades that are partly outer pay less of it.
CORE_CLAIM_MULTIPLE = 2.0
OUTER_CLAIM_MULTIPLE = 1.5

# --- core share ------------------------------------------------------------
# Core share of a buy fill = min(1, 100 * CORE_SHARE_M * rate * min(p, 1 - p)),
# with p the fill price and rate the market's Polymarket taker fee rate.
CORE_SHARE_M = 1.0

# --- skill -----------------------------------------------------------------
# Edge is decayed PnL / decayed volume over SKILL_MEMORY_DAYS, each day back
# weighted SKILL_DECAY x the day after it (half-life about two weeks).
SKILL_MEMORY_DAYS = 30
SKILL_DECAY = 0.95
# Edge below this claims nothing.
SKILL_RAMP_BOTTOM = 0.0025
# Edge at which the skill multiple reaches 1. Launch value.
# Target is 0.0125. Raise it once core claims have averaged at least half of the
# trading slice for 14 days. Changing it changes weights: bump weights_version_key
# and announce the date in advance.
SKILL_RAMP_TOP = 0.01

# Days of trade history to request. One more than the skill memory: the API
# window is a rolling multiple of 24 hours, and the oldest scored UTC day must
# be complete.
HISTORY_DAYS = SKILL_MEMORY_DAYS + 1

# --- hygiene ---------------------------------------------------------------
# A position whose volume exceeds its expected volume by more than this was
# topped up outside Almanac.
HYGIENE_VOLUME_BUFFER_USD = 5.0
# A position that paid less than this share of its expected fees is flagged.
HYGIENE_MIN_FEE_RATIO = 0.9

# --- dust ------------------------------------------------------------------
# Total reserve for miners with a positive record who did not trade this epoch.
DUST_RESERVE_SHARE = 0.0025
# Worst-ranked dust recipient gets this fraction of the best-ranked one's dust.
DUST_MIN_RATIO = 0.25
# Dust is paid to miners who traded within this many epochs.
INACTIVITY_EPOCHS = 10
# Below ~1/65535 of the largest weight, u16 quantisation in set_weights rounds
# a weight to zero.
U16_QUANT_FLOOR = 1.0 / 65535.0

# Testing only: score trades even when miner_id/hotkey do not match this
# network's metagraph, and skip profile/metadata penalties. Use when replaying
# mainnet trade history against a testnet (or otherwise mismatched) validator.
# MUST be False in production.
SKIP_METAGRAPH_MINER_ALIGNMENT = False

TOTAL_MINER_ALPHA_PER_DAY = 3600  # 7200 alpha per day for entire subnet * 0.5 (50% for miners)

# Burn UID
BURN_UID = 46
# Two uint16 ticks: one tick is 1/65535, so UID won't be deregistered if applicable.
BURN_MIN_WEIGHT = 2.0 * U16_QUANT_FLOOR

# --- Fail-fast validation --------------------------------------------------
# These feed directly into on-chain weight setting. A bad value silently
# corrupts payouts rather than erroring, so validate them at import time.
if CORE_CLAIM_MULTIPLE <= 0 or OUTER_CLAIM_MULTIPLE <= 0:
    raise ValueError(
        f"claim multiples must be > 0, got core {CORE_CLAIM_MULTIPLE} and outer {OUTER_CLAIM_MULTIPLE}"
    )
if CORE_SHARE_M < 0:
    raise ValueError(f"CORE_SHARE_M must be >= 0, got {CORE_SHARE_M}")
if SKILL_MEMORY_DAYS < 1:
    raise ValueError(f"SKILL_MEMORY_DAYS must be >= 1, got {SKILL_MEMORY_DAYS}")
if not 0.0 < SKILL_DECAY <= 1.0:
    raise ValueError(f"SKILL_DECAY must be in (0, 1], got {SKILL_DECAY}")
if not 0.0 <= SKILL_RAMP_BOTTOM < SKILL_RAMP_TOP:
    raise ValueError(
        f"need 0 <= SKILL_RAMP_BOTTOM < SKILL_RAMP_TOP, got {SKILL_RAMP_BOTTOM} and {SKILL_RAMP_TOP}"
    )
if not 0.0 <= DUST_RESERVE_SHARE < 1.0:
    raise ValueError(f"DUST_RESERVE_SHARE must be in [0, 1), got {DUST_RESERVE_SHARE}")
if not 0.0 < DUST_MIN_RATIO <= 1.0:
    raise ValueError(f"DUST_MIN_RATIO must be in (0, 1], got {DUST_MIN_RATIO}")
if INACTIVITY_EPOCHS < 1:
    raise ValueError(f"INACTIVITY_EPOCHS must be >= 1, got {INACTIVITY_EPOCHS}")
if not 0.0 <= BURN_MIN_WEIGHT <= 1.0:
    raise ValueError(f"BURN_MIN_WEIGHT must be in [0, 1], got {BURN_MIN_WEIGHT}")
