"""Run one rank-local cost producer process to completion.

This is the training-process-free producer entry point. Use it before or
alongside training so the training process only ever holds read-only
``CostReader`` handles and a ``fork`` multiprocessing context stays valid:

.. code-block:: shell

    python -m anydataset.dataset.cost.produce \
        --manifest "$ANYDATASET_HOME/cache/costs/my-signature" \
        --signature my-tokenizer-cost-v1 \
        --rank 0 --world-size 1 --sample-count 100000 \
        --cost-fn my_training.costs:token_length \
        --cost-row my_training.costs:load_row \
        --sample-id my_training.costs:sample_id

Callbacks are resolved by dotted import path (``module:attribute`` or
``module.attribute``) inside this process and never cross a pickle boundary.
The exit code is ``0`` when the producer reached ``COMPLETED`` and nonzero
otherwise; the durable session marker keeps the typed terminal reason.
"""

from __future__ import annotations

import argparse
import importlib
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any

from .producer_process import _run_cost_producer, _run_cost_producer_follow
from .types import (
    CostContext,
    CostIdentity,
    CostProducerCancelled,
    CostProducerError,
    CostReuse,
    CostScopeError,
    LocalShardScope,
    cost_reuse,
)


def _import_target(spec: str, *, option: str) -> Callable[..., Any]:
    """Import one callable by ``module:attribute`` or ``module.attribute``."""

    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"{option} requires a dotted import path.")
    spec = spec.strip()
    if ":" in spec:
        module_name, _, attribute_path = spec.partition(":")
        if not module_name or not attribute_path:
            raise ValueError(f"{option} expects 'module:attribute', got {spec!r}.")
    else:
        module_name, _, attribute_path = spec.rpartition(".")
        if not module_name or not attribute_path:
            raise ValueError(
                f"{option} expects 'package.module.attribute', got {spec!r}."
            )
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(
            f"{option} module {module_name!r} could not be imported: {error}"
        ) from error
    resolved: Any = module
    for attribute in attribute_path.split("."):
        try:
            resolved = getattr(resolved, attribute)
        except AttributeError as error:
            raise ValueError(
                f"{option} path {spec!r} does not resolve to a callable."
            ) from error
    if not callable(resolved):
        raise ValueError(f"{option} path {spec!r} does not resolve to a callable.")
    return resolved


def _build_scope(
    args: argparse.Namespace,
    *,
    rank: int,
    world_size: int,
) -> LocalShardScope:
    if args.sample_count is not None and args.scope_indexes is not None:
        raise ValueError("pass only one of --sample-count and --scope-indexes.")
    if args.sample_count is None and args.scope_indexes is None:
        raise ValueError(
            "one of --sample-count (canonical contiguous ownership) or "
            "--scope-indexes (explicit complete local shard) is required."
        )
    if args.sample_count is not None:
        return LocalShardScope.contiguous(
            args.sample_count,
            rank_id=rank,
            world_size=world_size,
            dataset_revision=args.dataset_revision,
        )
    scope_indexes = args.scope_indexes
    if scope_indexes is None:
        # Unreachable when the combined validation above passed; kept so the
        # narrowing below does not depend on cross-branch inference.
        raise ValueError(
            "one of --sample-count (canonical contiguous ownership) or "
            "--scope-indexes (explicit complete local shard) is required."
        )
    raw = scope_indexes.strip()
    if not raw:
        raise ValueError("--scope-indexes requires a comma-separated index list.")
    try:
        indexes = [int(piece) for piece in raw.split(",") if piece.strip()]
    except ValueError as error:
        raise ValueError(
            f"--scope-indexes must contain integers only, got {raw!r}."
        ) from error
    if not indexes:
        raise ValueError("--scope-indexes requires at least one index.")
    return LocalShardScope(
        indexes,
        dataset_revision=args.dataset_revision,
        rank_id=rank,
        world_size=world_size,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m anydataset.dataset.cost.produce",
        description=(
            "Compute and durably publish every cost row for one rank-local "
            "whole-shard scope in this process."
        ),
    )
    parser.add_argument("--manifest", required=True, help="cost manifest directory")
    parser.add_argument(
        "--signature",
        required=True,
        help="CostContext signature naming the cost universe",
    )
    parser.add_argument(
        "--universe-id",
        default=None,
        help="optional CostContext universe_id separating dataset revisions",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="rank shard to own (default: torch.distributed RANK, else 0)",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="world size for scope ownership (default: torch.distributed, else 1)",
    )
    scope_group = parser.add_mutually_exclusive_group()
    scope_group.add_argument(
        "--sample-count",
        type=int,
        default=None,
        help="build the canonical contiguous rank-local scope for N samples",
    )
    scope_group.add_argument(
        "--scope-indexes",
        default=None,
        help="explicit complete local shard as a comma-separated index list",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help=(
            "keep the manifest current as the source grows: re-derive the "
            "scope from --sample-count-fn and publish the new suffix each cycle"
        ),
    )
    parser.add_argument(
        "--sample-count-fn",
        default=None,
        help=(
            "dotted import path of a callable returning the current committed "
            "sample count, or None when the source is sealed (follow mode)"
        ),
    )
    parser.add_argument(
        "--follow-interval",
        type=float,
        default=30.0,
        help="seconds between follow cycles (default 30)",
    )
    parser.add_argument(
        "--dataset-revision",
        default="default",
        help="dataset revision recorded in the scope and cost identity",
    )
    parser.add_argument(
        "--cost-row-version",
        default=None,
        help="optional durable cost_row version recorded in the identity",
    )
    parser.add_argument(
        "--cost-fn-version",
        default=None,
        help="optional durable cost_fn version recorded in the identity",
    )
    parser.add_argument(
        "--cost-fn",
        required=True,
        help="dotted import path of the cost callback (module:attribute)",
    )
    parser.add_argument(
        "--cost-row",
        required=True,
        help="dotted import path of the producer-side row loader",
    )
    parser.add_argument(
        "--cost-rows",
        default=None,
        help=(
            "optional dotted import path of a batch row loader "
            "(indexes -> rows in request order; serial producer only)"
        ),
    )
    parser.add_argument(
        "--sample-id",
        required=True,
        help="dotted import path of the stable sample identity callable",
    )
    parser.add_argument(
        "--sample-ids",
        default=None,
        help=(
            "optional dotted import path of a batch identity resolver "
            "(indexes -> ids in request order; serial producer only)"
        ),
    )
    parser.add_argument(
        "--compute-workers",
        type=int,
        default=1,
        help="bounded callback thread pool size inside this producer process",
    )
    parser.add_argument(
        "--publish-batch-size",
        type=int,
        default=256,
        help="maximum rows per durable publication (default 256)",
    )
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=0.25,
        help=(
            "maximum seconds before publishing a partial batch; "
            "0 disables time-based flush (default 0.25)"
        ),
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.1,
        help="producer poll interval in seconds (default 0.1)",
    )
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="accept a sparse shard when per-index failures occur",
    )
    parser.add_argument(
        "--reuse",
        choices=[member.value for member in CostReuse],
        default=None,
        help=(
            "identity policy: 'strict' rejects any drift; 'sample-identity' "
            "reuses rows by stable sample_id while tolerating soft provenance "
            "drift (default: strict, or sample-identity with --follow)"
        ),
    )
    return parser


def _follow_scope(
    count: object,
    *,
    rank: int,
    world_size: int,
    dataset_revision: str,
) -> LocalShardScope | None:
    """Build the current contiguous scope; ``None`` means the source sealed."""

    if count is None:
        return None
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(
            "--sample-count-fn must return a non-negative integer or None."
        )
    return LocalShardScope.contiguous(
        count,
        rank_id=rank,
        world_size=world_size,
        dataset_revision=dataset_revision,
    )


def _install_cancel_handlers(cancel_event: threading.Event) -> None:
    """Turn SIGTERM/SIGINT into a cooperative follow shutdown."""

    def _handle(_signum: int, _frame: object) -> None:
        cancel_event.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(signum, _handle)
        except ValueError:  # pragma: no cover - non-main thread
            continue


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    from ._storage import _rank, _world_size

    rank = _rank() if args.rank is None else args.rank
    world_size = _world_size() if args.world_size is None else args.world_size
    if args.reuse is None:
        # A growing scope must reuse the published prefix, so follow defaults
        # to sample-identity; a one-shot producer stays strict.
        reuse = CostReuse.SAMPLE_IDENTITY if args.follow else CostReuse.STRICT
    else:
        reuse = cost_reuse(args.reuse)
    reported_scope: LocalShardScope | None = None
    try:
        cost_fn = _import_target(args.cost_fn, option="--cost-fn")
        cost_row = _import_target(args.cost_row, option="--cost-row")
        cost_rows = (
            None
            if args.cost_rows is None
            else _import_target(args.cost_rows, option="--cost-rows")
        )
        sample_id = _import_target(args.sample_id, option="--sample-id")
        sample_ids = (
            None
            if args.sample_ids is None
            else _import_target(args.sample_ids, option="--sample-ids")
        )
        context = CostContext(
            signature=args.signature,
            universe_id=args.universe_id,
        )
        if args.follow:
            if args.scope_indexes is not None:
                raise ValueError("--follow cannot be combined with --scope-indexes.")
            if args.sample_count_fn is None:
                raise ValueError("--follow requires --sample-count-fn.")
            if args.follow_interval < 0.0:
                raise ValueError("--follow-interval must be non-negative.")
            count_fn = _import_target(args.sample_count_fn, option="--sample-count-fn")

            def scope_provider() -> LocalShardScope | None:
                return _follow_scope(
                    count_fn(),
                    rank=rank,
                    world_size=world_size,
                    dataset_revision=args.dataset_revision,
                )

            def identity_factory(scope: LocalShardScope) -> CostIdentity | None:
                if args.cost_row_version is None and args.cost_fn_version is None:
                    return None
                return CostIdentity(
                    signature=context.signature,
                    universe_id=context.universe_id,
                    rank_id=rank,
                    world_size=world_size,
                    dataset_revision=scope.dataset_revision,
                    scope_digest=scope.digest,
                    cost_row_version=args.cost_row_version,
                    cost_fn_version=args.cost_fn_version,
                )

            cancel_event = threading.Event()
            _install_cancel_handlers(cancel_event)
            status = _run_cost_producer_follow(
                args.manifest,
                context,
                rank,
                cost_fn,
                sample_id,
                cost_row,
                scope_provider=scope_provider,
                follow_interval=args.follow_interval,
                cancel_event=cancel_event,
                identity_factory=identity_factory,
                compute_workers=args.compute_workers,
                publish_batch_size=args.publish_batch_size,
                publish_interval=args.publish_interval,
                poll_interval=args.poll_interval,
                allow_degraded=args.allow_degraded,
                cost_rows=cost_rows,
                sample_ids=sample_ids,
                reuse=reuse,
            )
            reported_scope = scope_provider()
        else:
            scope = _build_scope(args, rank=rank, world_size=world_size)
            identity: CostIdentity | None = None
            if args.cost_row_version is not None or args.cost_fn_version is not None:
                identity = CostIdentity(
                    signature=context.signature,
                    universe_id=context.universe_id,
                    rank_id=rank,
                    world_size=world_size,
                    dataset_revision=scope.dataset_revision,
                    scope_digest=scope.digest,
                    cost_row_version=args.cost_row_version,
                    cost_fn_version=args.cost_fn_version,
                )
            status = _run_cost_producer(
                args.manifest,
                context,
                rank,
                cost_fn,
                sample_id,
                cost_row,
                scope=scope,
                identity=identity,
                compute_workers=args.compute_workers,
                publish_batch_size=args.publish_batch_size,
                publish_interval=args.publish_interval,
                poll_interval=args.poll_interval,
                allow_degraded=args.allow_degraded,
                cost_rows=cost_rows,
                sample_ids=sample_ids,
                reuse=reuse,
            )
            reported_scope = scope
    except CostProducerCancelled as error:
        print(f"cost producer cancelled: {error}", file=sys.stderr)
        return 130 if args.follow else 1
    except CostProducerError as error:
        print(f"cost producer did not complete: {error}", file=sys.stderr)
        return 1
    except (TypeError, ValueError, CostScopeError, ImportError) as error:
        print(f"cost producer setup failed: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("cost producer interrupted; durable rows remain", file=sys.stderr)
        return 130
    digest = "none" if reported_scope is None else reported_scope.digest
    print(
        f"cost producer completed: rank={rank} "
        f"published={status.published_count}/{status.total_count} "
        f"failed={status.failed_count} scope_digest={digest}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess tests
    raise SystemExit(main())
