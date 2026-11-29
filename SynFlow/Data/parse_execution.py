"""Shared CPU/GPU execution settings for parser scripts and notebooks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionConfig:
    """Choose worker devices and independent batch/thread limits.

    CPU fallback covers unavailable CUDA, GPU initialization failures and GPU file errors.
    A missing gpu_batch_size uses the parser's existing batch-size argument.
    """

    mode: str = "only_GPU"
    fallback_to_cpu: bool = True
    gpu_batch_size: int | None = None
    cpu_workers: int = 1
    cpu_threads_per_worker: int = 8
    cpu_batch_size: int = 4

    def __post_init__(self) -> None:
        if self.mode not in {"only_GPU", "only_CPU", "GPU_CPU"}:
            raise ValueError("mode must be only_GPU, only_CPU or GPU_CPU")
        for name in ("cpu_workers", "cpu_threads_per_worker", "cpu_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.gpu_batch_size is not None and self.gpu_batch_size < 1:
            raise ValueError("gpu_batch_size must be at least 1")


@dataclass(frozen=True)
class WorkerSpec:
    """One model process; device -1 denotes CPU."""

    device: int
    batch_size: int
    threads: int | None = None


def cuda_device_count() -> int:
    """Return the number of visible usable CUDA devices."""
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def build_worker_specs(
    gpu_ids: list[int], batch_size: int, execution: ExecutionConfig | None,
) -> list[WorkerSpec]:
    """Resolve worker slots, using the shared defaults when execution is omitted."""
    execution = execution or ExecutionConfig()
    specs: list[WorkerSpec] = []
    mode = execution.mode
    if mode != "only_CPU":
        count = cuda_device_count()
        if count == 0:
            if not execution.fallback_to_cpu:
                raise RuntimeError("CUDA is unavailable; select only_CPU or enable fallback_to_cpu")
            print("CUDA unavailable: using CPU workers (fallback_to_cpu=True)", flush=True)
            mode = "only_CPU"
        else:
            if not gpu_ids or any(gpu < 0 or gpu >= count for gpu in gpu_ids):
                raise ValueError(f"Requested GPU IDs {gpu_ids}; visible CUDA device count is {count}")
            specs.extend(WorkerSpec(gpu, execution.gpu_batch_size or batch_size) for gpu in gpu_ids)
    if mode in {"only_CPU", "GPU_CPU"}:
        specs.extend(
            WorkerSpec(-1, execution.cpu_batch_size, execution.cpu_threads_per_worker)
            for _ in range(execution.cpu_workers)
        )
    return specs


def add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    """Add mutually exclusive execution modes and per-device controls."""
    modes = parser.add_mutually_exclusive_group()
    descriptions = {
        "only_GPU": "Prefer GPU workers (default); use CPU if GPU fails and fallback is enabled.",
        "only_CPU": "Use CPU workers only, regardless of CUDA availability.",
        "GPU_CPU": "GPU takes larger files; CPU takes smaller files from a shared queue.",
    }
    for mode, description in descriptions.items():
        modes.add_argument(f"--{mode}", dest="execution_mode", action="store_const",
                           const=mode, help=description)
    parser.set_defaults(execution_mode="only_GPU")
    parser.add_argument("--fallback-to-cpu", action=argparse.BooleanOptionalAction, default=True,
                        help="Fall back to CPU when CUDA is unavailable or GPU workers fail (default: enabled).")
    parser.add_argument("--gpu-batch-size", type=_positive_int, default=None)
    parser.add_argument("--gpu-workers-per-device", type=_positive_int, default=None)
    parser.add_argument("--cpu-workers", type=_positive_int, default=1)
    parser.add_argument("--cpu-threads-per-worker", type=_positive_int, default=8)
    parser.add_argument("--cpu-batch-size", type=_positive_int, default=4)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def execution_from_args(args: argparse.Namespace) -> ExecutionConfig:
    """Create the same settings object used by notebook API calls."""
    return ExecutionConfig(
        mode=args.execution_mode, fallback_to_cpu=args.fallback_to_cpu,
        gpu_batch_size=args.gpu_batch_size, cpu_workers=args.cpu_workers,
        cpu_threads_per_worker=args.cpu_threads_per_worker,
        cpu_batch_size=args.cpu_batch_size,
    )
