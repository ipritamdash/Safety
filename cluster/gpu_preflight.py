"""Check the allocated GPUs before a job does any work, and record what it ran on.

Run by the Slurm templates inside the job's environment. Exits non-zero when torch cannot use
the GPUs, which on these clusters usually means the node's NVIDIA driver is older than the CUDA
runtime the locked torch wheel ships (torch 2.13.0 from PyPI uses CUDA 13 and needs driver 580+).
Writes one JSON line to stdout so the job log records the hardware next to the results.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

# FlashAttention-4 (used by SGLang on H100) has kernels for Hopper (sm90) and Blackwell (sm100)
# only; L40S is Ada (sm89) and needs another attention backend.
FA4_MIN_CAPABILITY = (9, 0)


def _driver_version() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.splitlines()[0].strip() if out.strip() else None


def main() -> int:
    import torch

    record: dict[str, object] = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "driver": _driver_version(),
        "cluster": os.environ.get("CC_CLUSTER"),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if not torch.cuda.is_available():
        record["ok"] = False
        print(json.dumps(record))
        print(
            f"torch {torch.__version__} (CUDA {torch.version.cuda}) cannot use the GPUs with "
            f"driver {record['driver']}. CUDA 13 wheels need driver 580 or newer; "
            "see docs/alliance-clusters.md.",
            file=sys.stderr,
        )
        return 1

    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            {
                "name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "memory_gib": round(props.total_memory / 2**30, 1),
            }
        )
    record["gpus"] = gpus
    capability = torch.cuda.get_device_capability(0)
    record["fa4_supported"] = capability >= FA4_MIN_CAPABILITY
    record["ok"] = True
    print(json.dumps(record))
    if not record["fa4_supported"]:
        print(
            f"note: sm{capability[0]}{capability[1]} has no FlashAttention-4 kernels; pass an "
            "explicit --attention-backend to SGLang and record it with the run.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
