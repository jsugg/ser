#!/usr/bin/env python3
"""Builds a benchmark bundle (docs/benchmark-protocol.md, sections 2 to 5) from dataset roots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ser._internal.bench.build import (
    BuildError,
    DatasetSource,
    build_bundle,
    crema_d,
    hash_sources,
    load_source_policy,
    mesd,
    ravdess,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ravdess", type=Path, help="RAVDESS root (the Actor_* folders)")
    parser.add_argument("--crema-d", type=Path, help="CREMA-D root (holds AudioWAV/)")
    parser.add_argument("--mesd", type=Path, help="MESD extracted release root")
    parser.add_argument("--mesd-record", type=Path, help="MESD qualification record file")
    parser.add_argument(
        "--source-policy", type=Path, required=True, help="the source policy file (protocol 3)"
    )
    parser.add_argument("--bundle-id", default="bench-v1")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="new bundle directory")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    sources: list[DatasetSource] = []
    if args.ravdess is not None:
        sources.append(ravdess(args.ravdess))
    if args.crema_d is not None:
        sources.append(crema_d(args.crema_d))
    if args.mesd is not None:
        sources.append(mesd(args.mesd, args.mesd_record))
    if not sources:
        print("error: name at least one dataset", file=sys.stderr)
        return 2
    try:
        policy = load_source_policy(args.source_policy)
        result = build_bundle(
            hash_sources(sources), args.out, args.bundle_id, policy, args.workers
        )
    except BuildError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"manifest_sha256={result.manifest_sha256}")
    print(f"split_ledger_sha256={result.split_ledger_sha256}")
    print(f"identity_ledger_sha256={result.identity_ledger_sha256}")
    print(f"not_admitted={','.join(result.not_admitted) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
