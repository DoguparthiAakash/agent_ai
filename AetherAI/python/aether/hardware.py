"""Hardware detection and backend selection.

Only report a backend as available when it is actually detected at runtime.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any


def _run(cmd: list[str], timeout: int = 10) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def cpu_flags() -> list[str]:
    flags: list[str] = []
    try:
        import torch

        cap = torch.backends.cpu.get_cpu_capability()  # e.g. AVX2, AVX512
        flags.append(cap.lower())
    except Exception:
        pass
    if platform.system() == "Linux" and os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("flags") or line.startswith("Features"):
                        for f_ in ("avx2", "avx512f", "fma", "neon", "sse4_2"):
                            if f_ in line and f_ not in flags:
                                flags.append(f_)
                        break
        except Exception:
            pass
    if platform.system() == "Darwin":
        for f_ in ("neon", "avx2"):
            if f_ not in flags:
                flags.append(f_ if f_ == "neon" else "apple_silicon")
    if not flags:
        flags.append("baseline")
    return sorted(set(flags))


def total_ram_bytes() -> int:
    try:
        import psutil

        return psutil.virtual_memory().total
    except Exception:
        pass
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        if out and out.isdigit():
            return int(out)
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys)
        except Exception:
            return 0
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


def disk_free_bytes(path: str = ".") -> int:
    try:
        return shutil.disk_usage(path).free
    except Exception:
        return 0


@dataclass
class HardwareInfo:
    os: str
    os_version: str
    arch: str
    cpu: str
    physical_cores: int
    logical_cores: int
    ram_bytes: int
    disk_free_bytes: int
    cpu_flags: list[str] = field(default_factory=list)
    cuda_available: bool = False
    cuda_devices: list[dict[str, Any]] = field(default_factory=list)
    cuda_version: str | None = None
    rocm_available: bool = False
    amd_devices: list[dict[str, Any]] = field(default_factory=list)
    metal_available: bool = False
    torch_version: str | None = None
    selected_backend: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _physical_cores() -> int:
    try:
        import psutil

        return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except Exception:
        return os.cpu_count() or 1


def _cpu_name() -> str:
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor).Name"])
        if out:
            return out.splitlines()[0].strip()
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def detect_hardware(path: str = ".") -> HardwareInfo:
    info = HardwareInfo(
        os=platform.system(),
        os_version=platform.version(),
        arch=platform.machine(),
        cpu=_cpu_name(),
        physical_cores=_physical_cores(),
        logical_cores=os.cpu_count() or 1,
        ram_bytes=total_ram_bytes(),
        disk_free_bytes=disk_free_bytes(path),
        cpu_flags=cpu_flags(),
    )
    try:
        import torch

        info.torch_version = torch.__version__
        info.cuda_available = torch.cuda.is_available()
        if info.cuda_available:
            info.cuda_version = torch.version.cuda
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                entry = {
                    "index": i,
                    "name": props.name,
                    "vram_bytes": int(props.total_memory),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
                info.cuda_devices.append(entry)
                if getattr(torch.version, "hip", None):
                    info.rocm_available = True
                    info.amd_devices.append(entry)
        info.metal_available = bool(getattr(torch.backends, "mps", None)
                                    and torch.backends.mps.is_available())
    except Exception:
        pass

    if info.cuda_available and not info.rocm_available:
        info.selected_backend = "cuda"
    elif info.rocm_available:
        info.selected_backend = "rocm"
    elif info.metal_available:
        info.selected_backend = "metal"
    else:
        info.selected_backend = "cpu"
    return info


def resolve_device(requested: str = "auto") -> str:
    """Map a requested device to a torch device string.

    'auto' picks the best available backend, 'cpu'/'cuda'/'mps' force one,
    and unsupported requests fall back to CPU with no silent claim of support.
    """
    import torch

    req = (requested or "auto").lower()
    if req in ("auto", "default"):
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            return "cpu"
        return req if ":" in req else "cuda"
    if req in ("mps", "metal"):
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req == "rocm":
        return "cuda" if torch.cuda.is_available() and getattr(torch.version, "hip", None) else "cpu"
    return "cpu"


def describe(hw: HardwareInfo) -> str:
    from .utils import human_bytes

    lines = [
        f"OS           : {hw.os} {hw.os_version} ({hw.arch})",
        f"CPU          : {hw.cpu}",
        f"Cores        : {hw.physical_cores} physical / {hw.logical_cores} logical",
        f"RAM          : {human_bytes(hw.ram_bytes)}",
        f"Disk free    : {human_bytes(hw.disk_free_bytes)}",
        f"CPU features : {', '.join(hw.cpu_flags)}",
        f"PyTorch      : {hw.torch_version}",
        f"CUDA         : {'yes, ' + str(len(hw.cuda_devices)) + ' device(s)' if hw.cuda_available else 'no'}",
    ]
    for d in hw.cuda_devices:
        lines.append(f"  GPU {d['index']}      : {d['name']} ({human_bytes(d['vram_bytes'])} VRAM, sm_{d['compute_capability'].replace('.', '')})")
    lines.append(f"ROCm         : {'yes' if hw.rocm_available else 'no'}")
    lines.append(f"Metal        : {'yes' if hw.metal_available else 'no'}")
    lines.append(f"Backend      : {hw.selected_backend}")
    return "\n".join(lines)
