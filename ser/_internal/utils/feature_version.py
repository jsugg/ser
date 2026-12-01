"""Handcrafted feature versions shared by extraction and model formats."""

from __future__ import annotations

import re

LEGACY_FEATURE_VERSION = 1
CURRENT_FEATURE_VERSION = 2
PORTABLE_FEATURE_VERSION = 3
DEFAULT_TRAINING_FEATURE_VERSION = PORTABLE_FEATURE_VERSION
_REVISION_VERSION = re.compile(r"^handcrafted-v([0-9]+)(?:-|$)")


class UnsupportedFeatureVersionError(ValueError):
    """The artifact requires an unsupported handcrafted computation."""


def require_feature_version(version: object) -> int:
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("Invalid handcrafted feature version.")
    if version not in (LEGACY_FEATURE_VERSION, CURRENT_FEATURE_VERSION, PORTABLE_FEATURE_VERSION):
        raise UnsupportedFeatureVersionError(
            f"Unsupported handcrafted feature version {version} in fast feature contract."
        )
    return version


def feature_version_from_revision(revision: object) -> int:
    match = _REVISION_VERSION.match(revision) if isinstance(revision, str) else None
    return require_feature_version(int(match[1])) if match else LEGACY_FEATURE_VERSION
