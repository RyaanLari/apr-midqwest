"""Supervise only the experiment's Windows process tree, including venv launchers."""

from contextlib import ExitStack
import ctypes
from ctypes import wintypes as wt
import math
import msvcrt
import os
import subprocess
import time
import _winapi


def kernel_function(name, result_type, *argtypes):
    fn = getattr(ctypes.WinDLL("kernel32", use_last_error=True), name)
    fn.restype = result_type
    fn.argtypes = argtypes
    return fn


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wt.DWORD),
        ("minimum_working_set", ctypes.c_size_t), ("maximum_working_set", ctypes.c_size_t),
        ("active_limit", wt.DWORD), ("affinity", ctypes.c_size_t), ("priority", wt.DWORD),
        ("scheduling_class", wt.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
                ("memory_limits_and_peaks", ctypes.c_size_t * 4)]


class Accounting(ctypes.Structure):
    _fields_ = [("time_counters", ctypes.c_int64 * 4), ("page_faults", wt.DWORD),
                ("total", wt.DWORD), ("active", wt.DWORD), ("terminated", wt.DWORD)]


create_job = kernel_function("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)
set_info = kernel_function("SetInformationJobObject", wt.BOOL, wt.HANDLE, wt.INT, wt.LPVOID, wt.DWORD)
query_info = kernel_function("QueryInformationJobObject", wt.BOOL, wt.HANDLE, wt.INT, wt.LPVOID,
                             wt.DWORD, ctypes.POINTER(wt.DWORD))
assign = kernel_function("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
resume = kernel_function("ResumeThread", wt.DWORD, wt.HANDLE)
terminate = kernel_function("TerminateJobObject", wt.BOOL, wt.HANDLE, wt.UINT)


def checked(value):
    if not value:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


class WindowsJobProcess:
    """Assign a suspended process to a private job before it can create children."""

    def __init__(self, command, *, cwd, stdout, stderr):
        self.command = command
        with ExitStack() as retained, ExitStack() as setup:
            self.job = checked(create_job(None, None))
            retained.callback(_winapi.CloseHandle, self.job)
            limits = ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            checked(set_info(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
            current = _winapi.GetCurrentProcess()
            stdin = _winapi.GetStdHandle(_winapi.STD_INPUT_HANDLE)
            if not stdin or stdin == -1:
                stdin = msvcrt.get_osfhandle(setup.enter_context(open(os.devnull, "rb")).fileno())
            handles = []
            for original in (stdin, msvcrt.get_osfhandle(stdout.fileno()), msvcrt.get_osfhandle(stderr.fileno())):
                handle = _winapi.DuplicateHandle(current, original, current, 0, True, _winapi.DUPLICATE_SAME_ACCESS)
                setup.callback(_winapi.CloseHandle, handle)
                handles.append(handle)
            info = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESTDHANDLES,
                                          hStdInput=handles[0], hStdOutput=handles[1], hStdError=handles[2],
                                          lpAttributeList={"handle_list": handles})
            # Keep the native primary thread handle until assignment completes.
            # subprocess.Popen closes it, so a separate post-spawn assignment races.
            self.handle, thread, self.pid, _ = _winapi.CreateProcess(
                None, subprocess.list2cmdline(command), None, None, True, 0x4, None, str(cwd), info,
            )
            retained.callback(_winapi.CloseHandle, self.handle)
            setup.callback(_winapi.CloseHandle, thread)
            try:
                checked(assign(self.job, self.handle))
                if resume(thread) == 0xFFFFFFFF:
                    raise ctypes.WinError(ctypes.get_last_error())
            except BaseException:
                _winapi.TerminateProcess(self.handle, 1)
                _winapi.WaitForSingleObject(self.handle, _winapi.INFINITE)
                raise
            self.handles = retained.pop_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.handles.close()

    def wait(self, timeout=None):
        ms = _winapi.INFINITE if timeout is None else max(0, math.ceil(1000 * timeout))
        if _winapi.WaitForSingleObject(self.handle, ms) == _winapi.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(self.command, timeout)
        return _winapi.GetExitCodeProcess(self.handle)

    def stop_tree(self):
        checked(terminate(self.job, 1))
        deadline = time.monotonic() + 10
        counts = Accounting()
        while True:
            checked(query_info(self.job, 1, ctypes.byref(counts), ctypes.sizeof(counts), None))
            if counts.active == 0:
                return {"method": "TerminateJobObject", "total_processes": counts.total, "remaining_processes": 0}
            if time.monotonic() >= deadline:
                raise TimeoutError("The owned job still has active processes after termination")
            time.sleep(0.01)
