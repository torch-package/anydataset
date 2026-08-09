"""Low-overhead framework allocator telemetry for owned runtime devices."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class TorchCudaMemoryTracker:
    """Measure one local CUDA provider lifetime through Torch allocator counters."""

    device: str
    _device_index: int | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        """Reset Torch peak counters when this process owns a CUDA device."""

        if self.device != "cuda" and not self.device.startswith("cuda:"):
            return
        resolved = torch.device(self.device)
        if resolved.type != "cuda" or not torch.cuda.is_available():
            return
        index = resolved.index
        if index is None:
            index = torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(index)
        self._device_index = index

    def fields(self) -> dict[str, object]:
        """Return current and peak allocator bytes, or no fields for non-CUDA."""

        index = self._device_index
        if index is None:
            return {}
        return {
            "torch_cuda_memory_scope": "provider_lifetime",
            "torch_cuda_memory_allocated_bytes": torch.cuda.memory_allocated(index),
            "torch_cuda_memory_reserved_bytes": torch.cuda.memory_reserved(index),
            "torch_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
            "torch_cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(index),
        }


__all__ = ["TorchCudaMemoryTracker"]
