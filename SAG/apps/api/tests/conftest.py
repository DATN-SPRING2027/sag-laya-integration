"""Pytest session bootstrap: neutralize third-party `litellm` import-time dotenv pollution.

`litellm` invokes `dotenv.load_dotenv()` on first import, injecting keys from a local
developer `.env` directly into `os.environ` mid-suite and breaking tests that assert
clean `Settings(_env_file=None)` defaults. Importing `litellm` once at pytest startup
and removing ONLY keys that were absent from `os.environ` beforehand preserves all
explicitly exported environment variables (such as `SAG_LIVE_TESTS=1`) while keeping
`sys.modules["litellm"]` initialized cleanly across the entire test session.
"""

from __future__ import annotations

import os
from typing import Any


def pytest_configure(config: Any) -> None:
    """Import litellm once before collection and strip only newly injected dotenv keys."""
    del config
    baseline_keys = frozenset(os.environ.keys())
    try:
        import litellm  # noqa: F401
        from litellm import acompletion  # noqa: F401
    except Exception:  # noqa: BLE001
        return
    for key in list(os.environ.keys()):
        if key not in baseline_keys:
            os.environ.pop(key, None)
