"""Local inventory and process resource sampling for the EXP-001 diagnostic."""
from __future__ import annotations

import csv
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


LIBRARIES = (
    "numpy", "scipy", "torch", "transformers", "datasets", "accelerate",
    "qiskit", "qiskit-aer", "pennylane", "quimb", "cotengra", "psutil",
)


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _probe(command: list[str]) -> dict:
    binary = shutil.which(command[0])
    if binary is None:
        return {"command": command, "exit_code": None, "error": "Executable not found."}
    try:
        result = subprocess.run(
            [binary, *command[1:]], capture_output=True, text=True,
            errors="replace", timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "exit_code": None, "error": str(exc)}
    return {
        "command": command, "exit_code": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
    }


def _cpu_model() -> str | None:
    if sys.platform == "win32":
        import winreg

        try:
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as processor:
                return winreg.QueryValueEx(processor, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or None


def environment() -> dict:
    cpu = {
        "model": _cpu_model(), "logical_processors": os.cpu_count(),
        "physical_cores": None, "physical_memory_bytes": None,
        "topology_probe": "psutil optional inventory only",
    }
    libraries = {name: _version(name) for name in LIBRARIES}
    if libraries["psutil"] is not None:
        try:
            import psutil

            cpu["physical_cores"] = psutil.cpu_count(logical=False)
            cpu["physical_memory_bytes"] = psutil.virtual_memory().total
        except (ImportError, OSError, RuntimeError) as exc:
            cpu["topology_probe_error"] = str(exc)

    nvidia = _probe([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ])
    nvidia["devices"] = []
    if nvidia["exit_code"] == 0:
        for row in csv.reader(nvidia["stdout"].splitlines(), skipinitialspace=True):
            if len(row) == 3:
                name, driver, memory = row
                nvidia["devices"].append({
                    "name": name.strip(), "driver_version": driver.strip(),
                    "memory_mib": int(memory) if memory.strip().isdigit() else None,
                })
    fpga = {"status": "unknown", "matches": [], "probe": None}
    display = None
    if sys.platform == "win32":
        display = _probe(["pnputil", "/enum-devices", "/connected", "/class", "Display"])
        probe = _probe(["pnputil", "/enum-devices", "/connected"])
        descriptions = [
            line.split(":", 1)[1].strip()
            for line in probe.pop("stdout", "").splitlines()
            if line.lstrip().startswith("Device Description:")
        ]
        terms = ("fpga", "field programmable", "programmable acceleration", "xilinx", "altera")
        fpga["probe"] = probe
        fpga["matches"] = [name for name in descriptions if any(term in name.lower() for term in terms)]
        if descriptions:
            fpga["status"] = "matching_device_names" if fpga["matches"] else "none_detected_by_name"
        if display.get("stdout") is not None:
            # Device instance identifiers are unnecessary for this inventory.
            display["device_descriptions"] = [
                line.split(":", 1)[1].strip()
                for line in display.pop("stdout").splitlines()
                if line.lstrip().startswith("Device Description:")
            ]
    return {
        "platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
        "gpu": {"nvidia_smi": nvidia, "windows_display_inventory": display,
                "framework_compute_access": "untested; CPU-only diagnostic"},
        "fpga": fpga,
        "python": {
            "executable": str(Path(sys.executable).resolve()), "version": sys.version,
            "implementation": platform.python_implementation(),
            "float_mantissa_bits": sys.float_info.mant_dig, "utf8_mode": sys.flags.utf8_mode,
        },
        "library_distribution_versions": libraries,
        "library_inventory_scope": "Selected distributions visible to this interpreter. A version does not verify an import or accelerator support.",
        "workload_dependencies": "Python standard library only",
        "lockfile": None,
    }


def _windows_peak_working_set_bytes() -> int:
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory = kernel.K32GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def peak_process_memory() -> dict:
    """Return the child-only lifetime resident memory high-water mark at sampling."""
    if sys.platform == "win32":
        method = "K32GetProcessMemoryInfo.PeakWorkingSetSize"
        try:
            return {"bytes": _windows_peak_working_set_bytes(), "method": method}
        except (AttributeError, OSError) as exc:
            return {"bytes": None, "method": method, "error": str(exc)}
    if sys.platform.startswith("linux"):
        import resource

        kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"bytes": kib * 1024, "method": "getrusage(RUSAGE_SELF).ru_maxrss (KiB converted to bytes)"}
    return {"bytes": None, "method": None, "error": "Peak memory collection unavailable on this platform."}
