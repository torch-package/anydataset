# Provider Services

`ProviderServer` keeps one provider or filter predicate in a dedicated process.
Materializer and filter workers communicate with that process through
`RemoteProviderFactory` or `RemoteFilterFactory` instead of loading the model
themselves.

The public boundary is:

| API | Responsibility |
| --- | --- |
| `ProviderServer` | Start a process, construct one provider on one device, serve calls, and stop the process. |
| `RemoteProviderFactory` | Route a materializer device string to a server and create a view-provider proxy. |
| `RemoteFilterFactory` | Route the current filter device to a server and create a predicate proxy. |
| `Runtime` | Configure process start methods and declare whether device state is local or server-owned. |

`Runtime(server_start_method=...)` does not create, start, discover, or stop a
server. The caller must manage every `ProviderServer` explicitly. A non-`None`
`server_start_method` tells the materializer or filter that the remote server
owns device state, so the local scan process does not set the torch device. It
does not change worker start-method defaults: `reader_start_method="auto"` and
`writer_start_method="auto"` always resolve to `spawn`. Explicit reader or
writer settings override `auto`; select `fork` only after validating the target
platform and objects involved. AnyDataset rejects an explicit `fork` context when
the calling process has more than one active Python thread, because Python 3.12
warns that forking such a process can deadlock. Use `spawn` or `forkserver` in
that case.

Built-in background writers currently use threads by default, so
`writer_start_method` matters only when a process-backed writer is selected.

## Process Topology

The server process and the dataset-wide outer workers are separate concerns:

- `ProviderServer.start_method` starts the server process. Its default is
  `spawn`.
- One resolved materializer or filter device runs in the calling process; it
  does not start an outer device worker.
- Multiple resolved devices start one outer worker per device using
  `Runtime.process_start_method`, which defaults to `spawn`.
- A CUDA provider server inherits only its assigned physical device and receives
  process-local `cuda:0`; its original device string remains the remote routing
  key.
- `num_workers` controls the DataLoader readers inside the calling process or
  each outer device worker. Their `auto` start method is `spawn` with or without
  a server declaration.

Set `Runtime.server_start_method` to the method used by the separately managed
server. The value records the topology; it is not a server launcher.

## Remote Materializer

This example keeps a LongCat provider on `cuda:0` while two spawned DataLoader
workers read a canonical map-style store. Because only one materializer device
is selected, the materializer itself remains in the calling process.

```python
from __future__ import annotations

import os
from pathlib import Path

from anydataset import AnyDataset, Source, Spec
from anydataset.provider import LongCatProvider
from anydataset.provider_service import ProviderServer, RemoteProviderFactory
from anydataset.runtime import Runtime
from anydataset.store import (
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.types import AudioReq, AudioView, Modality, Role


BASE_STORE = Path("/data/audio")
DEVICE = "cuda:0"
AUTHKEY = b"replace-this-local-example-key"


def dataset_factory() -> AnyDataset:
    return AnyDataset(Spec(source=Source.STORE, path=str(BASE_STORE)))


def longcat_factory(device: str) -> LongCatProvider:
    return LongCatProvider(device=device)


def main() -> None:
    address = Path("/tmp") / f"anydataset-longcat-{os.getpid()}.sock"
    server = ProviderServer(
        address=address,
        provider_factory=longcat_factory,
        device=DEVICE,
        authkey=AUTHKEY,
        start_method="spawn",
    )

    with server:
        MaterializedViewBinding(
            output_dir="/data/audio-longcat",
            access=MaterializedViewAccess.WRITE,
            dataset_factory=dataset_factory,
            provider_factory=RemoteProviderFactory(
                output=AudioView.LONGCAT,
                addresses={DEVICE: address},
                authkey=AUTHKEY,
            ),
            provider_id="longcat-server-v1",
            output=AudioView.LONGCAT,
            schema={(Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.LONGCAT}),
            )},
        ).write(
            ViewMaterializationOptions(
                batch_size=8,
                num_workers=2,
                runtime=Runtime(server_start_method=server.start_method),
            ),
            devices=DEVICE,
        )


if __name__ == "__main__":
    main()
```

`RemoteProviderFactory.output` is the local materializer contract. It must
match the output view produced by the provider in the server. Device keys in
`addresses` must exactly match the strings passed through `devices`.

Set `request_timeout` to bound socket I/O with one monotonic deadline covering
connection establishment, authentication, sending and the complete response
frame. Timeout closes the client connection immediately, including after a
partial frame, and leaves no client worker thread running. It does not cancel
provider work already executing on the server; the server can accept another
request once that work returns. `None` retains the ordinary blocking transport.
Timed requests support TCP and Unix sockets; Windows named pipes reject this
option explicitly. Python payload serialization/deserialization and system DNS
resolution are synchronous and cannot be interrupted by the socket deadline;
use numeric addresses for a bounded connection wait.

## Remote Filter

Filters require a map-style dataset. This example assumes WMT19 has already
been materialized as a canonical store, then keeps the translation predicate in
its own CPU process while one spawned DataLoader worker reads the store.

```python
from __future__ import annotations

import os
from pathlib import Path

from anydataset import AnyDataset, FilterRule, Lang, Preset, Source, Spec
from anydataset.provider_service import (
    ProviderServer,
    RemoteFilterFactory,
)
from anydataset.quality.translation import TranslationQuality
from anydataset.runtime import Runtime


BASE_STORE = Path("/data/wmt19-zh-en")
DEVICE = "cpu"
AUTHKEY = b"replace-this-local-example-key"


def dataset_factory() -> AnyDataset:
    return AnyDataset(Spec(source=Source.STORE, path=str(BASE_STORE)))


def translation_factory(_device: str) -> TranslationQuality:
    return TranslationQuality.from_preset(
        Preset.WMT19,
        source_lang=Lang.ZH,
        target_lang=Lang.EN,
    )


def main() -> None:
    address = Path("/tmp") / f"anydataset-filter-{os.getpid()}.sock"
    server = ProviderServer(
        address=address,
        provider_factory=translation_factory,
        device=DEVICE,
        authkey=AUTHKEY,
        start_method="spawn",
    )

    with server:
        filtered = FilterRule(
            "wmt19-quality-v1-zh-en",
            RemoteFilterFactory(
                addresses={DEVICE: address},
                authkey=AUTHKEY,
            ),
        ).apply(
            dataset_factory=dataset_factory,
            device=DEVICE,
            batch_size=16,
            num_workers=1,
            metrics=True,
            runtime=Runtime(server_start_method=server.start_method),
        )

    print(filtered.counts)


if __name__ == "__main__":
    main()
```

`RemoteFilterFactory` is a zero-argument filter factory. Managed filter workers
set `ANYDATASET_FILTER_DEVICE`, which the factory uses to select an address. A
single-address factory also works when that environment variable is absent. A
multi-address factory used outside the managed filter environment must set the
device variable explicitly or it raises an error.

## Routing And Authentication

`ProviderServer.address` accepts a string, a `Path`, or a `(host, port)` tuple.
Use a unique Unix socket path for each live local server and ensure its parent
directory exists. String socket paths are removed before the server binds and
again when it exits. A TCP address can be used when filesystem sockets are not
appropriate.

When `authkey` is omitted, `ProviderServer`, `RemoteProviderFactory`,
`RemoteProvider`, `RemoteFilterFactory`, and `RemoteFilterPredicate` default
to `bytes(multiprocessing.current_process().authkey)`. That default gives
callers in the same process tree an authenticated transport without manually
threading a key through every local proxy. Raw
`multiprocessing.connection.Client` does not apply this anydataset default;
pass `bytes(multiprocessing.current_process().authkey)` when probing a default
local provider directly. Use explicit shared non-empty bytes when the server and
clients are not created under the same process tree or run on different
machines.

The `multiprocessing` authentication handshake runs before the service receives
and unpickles a request. A mismatched key raises
`multiprocessing.AuthenticationError` and the server ignores that connection.
Passing `authkey=None` explicitly is different from omitting `authkey`: it
disables the `multiprocessing` authentication handshake for that server or
proxy. Raw `multiprocessing.connection.Client` callers must also pass
`authkey=None` when talking to a no-auth server. No-auth mode should be limited
to trusted local boundaries. Authentication does not encrypt IPC payloads, so
expose TCP listeners only on a trusted network or add an external secure
transport boundary.

For multiple devices, start one server per device and provide every exact
device-to-address mapping to the remote factory. `RemoteProviderFactory`
receives the device directly. `RemoteFilterFactory` obtains it from
`ANYDATASET_FILTER_DEVICE`. These routing keys use the caller's logical device
names even though each CUDA server loads its provider on local `cuda:0`.

## Serialization Boundary

The following values must be picklable:

- `ProviderServer.provider_factory` when the server uses `spawn`.
- Dataset, provider, and predicate factories sent to multi-device outer workers.
- Every IPC request and response, including canonical `Sample` mappings,
  provider view mappings, `SchemaBatch` objects, filter decisions, and provider
  outputs.

Define factories as module-level functions or callable classes. Do not use
lambdas, nested functions, open file handles, or process-local model objects as
spawned factory state. Construct the heavyweight model inside the server's
provider factory.

The service handles one request per connection. It does not provide persistent
connections, retries, shared-memory transfer, or an exactly-once side-effect
protocol. Providers and predicates should therefore be deterministic for a
given request, or own any retry-sensitive state explicitly.

## Lifecycle And Errors

Use `ProviderServer` as a context manager when possible. `start()` spawns the
process and waits for a successful readiness ping until `startup_timeout`,
which defaults to 20 minutes.
`stop()` sends the close command asynchronously, waits up to `shutdown_timeout`,
and terminates the process if it does not exit. The timeout therefore still
applies when another client has a blocked or long-running provider call.
Calling `start()` twice is an error; calling `stop()` on a stopped server is
harmless.

The server constructs one provider instance and reuses it until shutdown. The
remote provider and filter proxies do not own that service lifecycle: closing a
bounded materializer or filter request cannot stop the caller-managed server.
`ProviderServer.stop()` sends the service-wide close command, and graceful
server shutdown closes the underlying provider exactly once when it exposes
`close()`. Forced termination after the timeout cannot guarantee provider-level
cleanup, so providers must not rely on `close()` as their only durable commit
boundary.

Provider and predicate exceptions are returned as `RemoteProviderError` with
the remote exception type, message, and traceback. The server remains available
after an ordinary request failure. Address, connection, EOF, and authentication
failures remain transport exceptions. Pickling failures can occur locally while
sending a request or remotely while sending a result; there is no automatic
retry or fallback to a local provider.
