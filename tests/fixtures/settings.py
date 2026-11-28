"""Shared fixtures for ambient settings state."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest

import ser.config as config


@pytest.fixture(autouse=True, scope="session")
def private_compile_cache(tmp_path_factory: pytest.TempPathFactory) -> Generator[None]:
    """Analysis workers started by any suite, CLI runs included, share one private compile cache.

    Without it they use the user's real cache, which a shared parent makes unusable (a
    WARNING on stderr, and every start compiles from scratch).
    """
    if os.environ.get("NUMBA_CACHE_DIR"):
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(
            "NUMBA_CACHE_DIR", str(tmp_path_factory.getbasetemp().parent / "ser-numba-cache")
        )
        yield


@pytest.fixture
def reset_ambient_settings() -> Generator[None]:
    """Resets ambient settings before and after one test."""
    config.reload_settings()
    yield
    config.reload_settings()
