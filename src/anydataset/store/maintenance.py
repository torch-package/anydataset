from __future__ import annotations

import argparse
from collections.abc import Sequence

from ..permissions import WritePermissions
from .indexes import rebuild_store_payload_indexes
from .payload.files import cleanup_store_files
from .migration import migrate_store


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
        raise argparse.ArgumentTypeError(
            f"{name} must be between 0 and {maximum:#o}"
        )
    if mode & required != required:
        raise argparse.ArgumentTypeError(
            f"{name} must include owner permissions {required:#o}"
        )
    return mode


if __name__ == "__main__":
    raise SystemExit(main())
