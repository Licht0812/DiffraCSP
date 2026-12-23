"""Shared training, evaluation and structure utilities."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_relative(path):
    return os.path.relpath(path, PROJECT_ROOT)


def load_checkpoint(path):
    import torch

    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def visible_gpu_ids(devices):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [str(device) for device in devices]
    mask = [token.strip() for token in visible.split(",")]
    if all(0 <= device < len(mask) for device in devices):
        return [mask[device] for device in devices]
    if all(str(device) in mask for device in devices):
        return [str(device) for device in devices]
    raise ValueError(f"Requested GPUs {devices} are outside CUDA_VISIBLE_DEVICES={visible}")


def physical_cpus(count):
    # Siblings share one physical core, including across disjoint scheduler CPU sets.
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
        physical.setdefault(siblings, cpu)
        if len(physical) == count:
            return tuple(physical.values())
    raise ValueError(f"Requested {count} physical CPU cores, scheduler allows {len(physical)}")


def bind_cpus(cpus):
    for thread in Path("/proc/self/task").iterdir():
        try:
            os.sched_setaffinity(int(thread.name), cpus)
        except ProcessLookupError:
            continue  # A native library may have retired this thread.
