"""Print a compact CUDA/PyTorch diagnostic for Slurm logs and local checks."""

from __future__ import annotations

import shutil
import subprocess
import sys


def _run(command: list[str]) -> str:
    try:
        return subprocess.check_output(
            command, stderr=subprocess.STDOUT, text=True
        ).strip()
    except Exception as exc:  # pragma: no cover - diagnostic script
        return f"{type(exc).__name__}: {exc}"


def main() -> int:
    print(f"python={sys.executable}")
    print(f"python_version={sys.version.split()[0]}")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        print("nvidia_smi:")
        print(_run([nvidia_smi]))
    else:
        print("nvidia_smi=not found")

    try:
        import torch
    except Exception as exc:
        print(f"torch_import_error={type(exc).__name__}: {exc}")
        return 1

    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"cuda_device_count={torch.cuda.device_count()}")

    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            print(f"cuda_device_{index}={torch.cuda.get_device_name(index)}")
        return 0

    print("ERROR: CUDA is not available to PyTorch.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
