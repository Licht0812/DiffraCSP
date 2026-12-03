"""Shared training, evaluation and structure utilities."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_relative(path):
    return os.path.relpath(path, PROJECT_ROOT)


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
