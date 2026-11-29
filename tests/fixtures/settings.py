"""Shared fixtures for ambient settings state."""

from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any, cast

import pytest

import ser.config as config

_EXPORTED_COMPILE_CACHE = "_ser_exported_numba_cache_dir"


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Every test session compiles into its own private cache, whatever the environment says.

    Set before collection, so code decorated at import uses it too. A test that needs
    another location sets ``NUMBA_CACHE_DIR`` for its own scope.
    """
    factory: pytest.TempPathFactory = cast(Any, config)._tmp_path_factory
    cache = factory.mktemp("compile-cache", numbered=False)
    cache.chmod(0o700)
    setattr(config, _EXPORTED_COMPILE_CACHE, os.environ.get("NUMBA_CACHE_DIR"))
    os.environ["NUMBA_CACHE_DIR"] = str(cache)


def pytest_unconfigure(config: pytest.Config) -> None:
    if not hasattr(config, _EXPORTED_COMPILE_CACHE):
        return
    exported = getattr(config, _EXPORTED_COMPILE_CACHE)
    if exported is None:
        os.environ.pop("NUMBA_CACHE_DIR", None)
    else:
        os.environ["NUMBA_CACHE_DIR"] = exported


@pytest.fixture
def reset_ambient_settings() -> Generator[None]:
    """Resets ambient settings before and after one test."""
    config.reload_settings()
    yield
    config.reload_settings()
