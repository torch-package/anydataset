"""Convenience wrapper for the public ``anydataset-store`` CLI."""

from __future__ import annotations

import sys

from anydataset.store.maintenance import main as store_main


def main() -> int:
    return store_main(["pack-materialization", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
