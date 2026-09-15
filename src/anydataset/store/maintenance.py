from __future__ import annotations

import argparse
from collections.abc import Sequence

from ..permissions import WritePermissions
from .indexes import rebuild_store_payload_indexes
from .payload.files import cleanup_store_files
from .migration import migrate_store
from .materialize.pack import (
    pack_materialization_segments,
    pack_materializer_fragments,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anydataset-store")
    commands = parser.add_subparsers(dest="command", required=True)

    migrate = commands.add_parser("migrate", help="migrate a schema-v1 store to v3")
    migrate.add_argument("source")
    migrate.add_argument("output")
    _add_permissions(migrate)
    _add_cache_permissions(migrate)

    cleanup = commands.add_parser(
        "cleanup-files",
        help="remove extracted AudioView.FILE payloads for one store",
    )
    cleanup.add_argument("store")
    _add_cache_permissions(cleanup)

    reindex = commands.add_parser(
        "reindex-payloads",
        help="rebuild seekable tar indexes for one store",
    )
    reindex.add_argument("store")
    _add_permissions(reindex)
    _add_cache_permissions(reindex)

    pack = commands.add_parser(
        "pack-materialization",
        help="merge materialization fragments or segments into a new root",
        description=(
            "Merge into a new root. Segment packing acquires the source producer "
            "lock; fragment packing requires quiescent staging."
        ),
    )
    pack.add_argument("kind", choices=("fragments", "segments"))
    pack.add_argument("source")
    pack.add_argument("output")
    pack.add_argument(
        "--base",
        default=None,
        help=(
            "earlier packed segment root to reuse; only source entries after "
            "its watermark are packed"
        ),
    )
    pack.add_argument(
        "--cleanup-source",
        action="store_true",
        help=(
            "remove the source after the packed root is atomically published; "
            "cleanup failures are reported"
        ),
    )
    pack.add_argument(
        "-k",
        "--group-size",
        type=_positive_int,
        default=8,
        help="maximum consecutive source entries merged into one output (default: 8)",
    )
    pack.add_argument(
        "--target-segment-samples",
        type=_positive_int,
        default=None,
        help="soft sample-count cap for each packed segment",
    )
    pack.add_argument(
        "--payload-mode",
        choices=("repack", "reuse"),
        default="repack",
        help="re-shard raw payload bytes or reuse immutable shards (default: repack)",
    )
    pack.add_argument(
        "--layout",
        choices=("auto", "variable", "fixed"),
        default="auto",
        help="fragment layout mode (default: auto)",
    )
    pack.add_argument(
        "--fragment-samples",
        type=_positive_int,
        default=None,
        help="fixed fragment sample count; required for --layout fixed",
    )
    pack.add_argument("--max-shard-samples", type=_positive_int, default=None)
    pack.add_argument("--max-shard-bytes", type=_positive_int, default=None)
    _add_permissions(pack)
    _add_cache_permissions(pack)

    args = parser.parse_args(argv)
    if args.command == "migrate":
        permissions = _permissions(parser, args)
        cache_permissions = _cache_permissions(parser, args)
        print(
            migrate_store(
                args.source,
                args.output,
                permissions=permissions,
                cache_permissions=cache_permissions,
            )
        )
        return 0
    if args.command == "reindex-payloads":
        permissions = _permissions(parser, args)
        cache_permissions = _cache_permissions(parser, args)
        indexes = rebuild_store_payload_indexes(
            args.store,
            permissions=permissions,
            cache_permissions=cache_permissions,
        )
        print(len(indexes))
        return 0
    if args.command == "pack-materialization":
        permissions = _permissions(parser, args)
        cache_permissions = _cache_permissions(parser, args)
        if args.kind == "fragments":
            if args.target_segment_samples is not None:
                parser.error("--target-segment-samples applies only to segment packing")
            if args.base is not None:
                parser.error("--base applies only to segment packing")
            output = pack_materializer_fragments(
                args.source,
                args.output,
                group_size=args.group_size,
                layout=args.layout,
                fragment_samples=args.fragment_samples,
                max_shard_samples=args.max_shard_samples,
                max_shard_bytes=args.max_shard_bytes,
                payload_mode=args.payload_mode,
                permissions=permissions,
                cache_permissions=cache_permissions,
                cleanup_source=args.cleanup_source,
            )
        else:
            if args.layout != "auto" or args.fragment_samples is not None:
                parser.error(
                    "--layout and --fragment-samples apply only to fragment packing"
                )
            pack_kwargs = {
                "group_size": args.group_size,
                "target_segment_samples": args.target_segment_samples,
                "max_shard_samples": args.max_shard_samples,
                "max_shard_bytes": args.max_shard_bytes,
                "payload_mode": args.payload_mode,
                "permissions": permissions,
                "cache_permissions": cache_permissions,
                "cleanup_source": args.cleanup_source,
            }
            if args.base is not None:
                pack_kwargs["base"] = args.base
            output = pack_materialization_segments(
                args.source,
                args.output,
                **pack_kwargs,
            )
        print(output)
        return 0
    cache_permissions = _cache_permissions(parser, args)
    removed = cleanup_store_files(
        args.store,
        cache_permissions=cache_permissions,
    )
    print("removed" if removed else "absent")
    return 0


def _add_permissions(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--file-mode",
        type=lambda value: _octal_mode(
            "file mode",
            value,
            maximum=0o777,
            required=0o600,
        ),
        help="requested octal mode for new files (subject to umask)",
    )
    parser.add_argument(
        "--directory-mode",
        type=lambda value: _octal_mode(
            "directory mode",
            value,
            maximum=0o7777,
            required=0o700,
        ),
        help="requested octal mode for new directories (subject to umask)",
    )


def _add_cache_permissions(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-file-mode",
        type=lambda value: _octal_mode(
            "cache file mode",
            value,
            maximum=0o777,
            required=0o600,
        ),
        help="requested octal mode for new cache files (subject to umask)",
    )
    parser.add_argument(
        "--cache-directory-mode",
        type=lambda value: _octal_mode(
            "cache directory mode",
            value,
            maximum=0o7777,
            required=0o700,
        ),
        help="requested octal mode for new cache directories (subject to umask)",
    )


def _permissions(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> WritePermissions | None:
    file_mode = args.file_mode
    directory_mode = args.directory_mode
    if (file_mode is None) != (directory_mode is None):
        parser.error("--file-mode and --directory-mode must be provided together")
    if file_mode is None:
        return None
    return WritePermissions(file=file_mode, directory=directory_mode)


def _cache_permissions(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> WritePermissions | None:
    file_mode = args.cache_file_mode
    directory_mode = args.cache_directory_mode
    if (file_mode is None) != (directory_mode is None):
        parser.error(
            "--cache-file-mode and --cache-directory-mode must be provided together"
        )
    if file_mode is None:
        return None
    return WritePermissions(file=file_mode, directory=directory_mode)


def _octal_mode(
    name: str,
    value: str,
    *,
    maximum: int,
    required: int,
) -> int:
    digits = value[2:] if value.lower().startswith("0o") else value
    if not digits or any(character not in "01234567" for character in digits):
        raise argparse.ArgumentTypeError(f"{name} must be an octal integer")
    mode = int(digits, 8)
    if mode > maximum:
        raise argparse.ArgumentTypeError(f"{name} must be between 0 and {maximum:#o}")
    if mode & required != required:
        raise argparse.ArgumentTypeError(
            f"{name} must include owner permissions {required:#o}"
        )
    return mode


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
