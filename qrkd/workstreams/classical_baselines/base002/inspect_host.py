"""Read relevant Windows physical-core affinity and memory counters."""

import argparse
import ctypes as C
import ctypes.wintypes as W
import json
import os


class CoreRecord(C.Structure):
    _fields_ = [("mask", C.c_size_t), ("relationship", C.c_int), ("information", C.c_uint64 * 2)]


class Memory(C.Structure):
    _fields_ = [("length", W.DWORD), ("used_percent", W.DWORD),
                *[(item, C.c_uint64) for item in ("physical_total", "physical_available",
                    "page_total", "page_available", "virtual_total", "virtual_available", "extended_available")]]


def topology(kernel):
    query = kernel.GetLogicalProcessorInformation
    query.argtypes = [C.c_void_p, C.POINTER(W.DWORD)]
    size = W.DWORD()
    query(None, C.byref(size))
    if size.value % C.sizeof(CoreRecord) or size.value == 0:
        raise RuntimeError("Cannot parse the Windows topology buffer")
    records = (CoreRecord * (size.value // C.sizeof(CoreRecord)))()
    if not query(records, C.byref(size)):
        raise C.WinError(C.get_last_error())
    cores = [bits(r.mask) for r in records if r.relationship == 0]
    return cores


def bits(mask):
    return [i for i in range(64) if mask & (1 << i)]


def affinities(kernel, pids):
    kernel.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    kernel.OpenProcess.restype = W.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [W.HANDLE, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    kernel.CloseHandle.argtypes = [W.HANDLE]
    result = {}
    for pid in pids:
        opened = kernel.OpenProcess(0x1000, False, pid)
        if opened:
            allowed, system = C.c_size_t(), C.c_size_t()
            try:
                if kernel.GetProcessAffinityMask(opened, C.byref(allowed), C.byref(system)):
                    result[str(pid)] = bits(allowed.value)
                else:
                    result[str(pid)] = {"error": C.get_last_error()}
            finally:
                kernel.CloseHandle(opened)
        else:
            result[str(pid)] = {"error": C.get_last_error()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", nargs="*", type=int)
    args = parser.parse_args()
    kernel = C.WinDLL("kernel32", use_last_error=True)
    cores = topology(kernel)
    memory = Memory()
    memory.length = C.sizeof(memory)
    if not kernel.GlobalMemoryStatusEx(C.byref(memory)):
        raise C.WinError(C.get_last_error())
    print(json.dumps({"processor_model": os.environ.get("PROCESSOR_IDENTIFIER"),
                      "physical_core_logical_affinity": cores, "physical_cores": len(cores),
                      "logical_processors": sum(map(len, cores)),
                      "study_affinity": affinities(kernel, args.pid),
                      "host_physical_total_bytes": memory.physical_total,
                      "host_physical_available_bytes": memory.physical_available,
                      "host_physical_used_percent": memory.used_percent,
                      "cpu3_cpu4_share_physical_core": any(3 in group and 4 in group for group in cores)}, indent=2))


if __name__ == "__main__":
    main()
