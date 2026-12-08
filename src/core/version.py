"""Validator software version reported on every prediction submit.

Diagnostic only: it lets the gateway attribute trace-check results to the
build that produced them. Format: ``arcratio-<package version>+wvk<weights
version key>``, e.g. ``arcratio-0.1.0+wvk11``. The gateway accepts at most 64
characters of ``[A-Za-z0-9._+-]``.
"""

from __future__ import annotations

import re
import tomllib
from functools import lru_cache
from pathlib import Path

from src.core.constants import BITTENSOR

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
_UNSAFE = re.compile(r"[^A-Za-z0-9._+-]")


def _package_version() -> str:
    try:
        with _PYPROJECT.open("rb") as fh:
            version = tomllib.load(fh)["project"]["version"]
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError):
        return "unknown"
    return version if isinstance(version, str) and version else "unknown"


@lru_cache(maxsize=1)
def validator_version() -> str:
    raw = f"arcratio-{_package_version()}+wvk{BITTENSOR.weights_version_key}"
    return _UNSAFE.sub("", raw)[:64]
