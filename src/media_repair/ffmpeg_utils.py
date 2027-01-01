from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def find_binary(name: str) -> Optional[str]:
    """Locate a binary on PATH or common Windows install locations."""
    found = shutil.which(name)
    if found:
        return found

    if os.name == "nt":
        winget_base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        if winget_base.exists():
            for exe in winget_base.rglob(f"{name}.exe"):
                return str(exe)
    return None


def run_cmd(
    args: list[str],
    timeout: Optional[int] = 600,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run an external command with UTF-8 decoding and captured output."""
    proc = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(args)}\n{proc.stderr[-1500:]}"
        )
    return proc


def check_nvenc_available(ffmpeg_bin: str) -> bool:
    """Check if h264_nvenc encoder is available and NVIDIA GPU is accessible."""
    try:
        enc_proc = run_cmd([ffmpeg_bin, "-hide_banner", "-encoders"], timeout=10)
        if "h264_nvenc" not in enc_proc.stdout:
            return False
        nvidia_smi = find_binary("nvidia-smi")
        if not nvidia_smi:
            return False
        gpu_proc = run_cmd([nvidia_smi, "-L"], timeout=10)
        return gpu_proc.returncode == 0 and "GPU" in gpu_proc.stdout
    except Exception:
        return False


def check_deepfilternet_available() -> bool:
    """Check if optional deepfilternet Python package is installed."""
    try:
        import df  # noqa: F401
        return True
    except ImportError:
        return False
