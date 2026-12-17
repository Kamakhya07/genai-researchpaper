"""Print a JSON report of Python, PyTorch, CUDA, GPU, and Ultralytics availability."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from typing import Any


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def inspect_torch() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # Keep the diagnostic useful even when torch is absent/broken.
        return {"import_ok": False, "error": f"{type(exc).__name__}: {exc}"}

    report: dict[str, Any] = {
        "import_ok": True,
        "version": torch.__version__,
        "compiled_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
    }
    if report["cuda_available"]:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            report["devices"].append({
                "index": index,
                "name": props.name,
                "total_memory_gib": round(props.total_memory / (1024 ** 3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            })
    return report


def inspect_nvidia_smi() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "message": "nvidia-smi was not found on PATH"}
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            check=False, capture_output=True, text=True, timeout=15,
        )
        return {
            "available": result.returncode == 0,
            "output": result.stdout.strip(),
            "error": result.stderr.strip() or None,
        }
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def build_report() -> dict[str, Any]:
    return {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "packages": {
            "torch": package_version("torch"),
            "ultralytics": package_version("ultralytics"),
        },
        "torch_runtime": inspect_torch(),
        "nvidia_smi": inspect_nvidia_smi(),
    }


if __name__ == "__main__":
    print(json.dumps(build_report(), indent=2))
