import ctypes
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

VALID_CONFINEMENT_MODES = ("auto", "none", "required")


def _unique_existing_ro_binds(package_root: str) -> list[str]:
    """
    Return read-only bind arguments needed under masked ``/home`` or ``/tmp``.

    Args:
        package_root: Directory containing the ``pycodemode`` package.

    Returns:
        Flat list of ``--ro-bind <path> <path>`` arguments.
    """
    args: list[str] = []
    seen: set[str] = set()
    for raw_path in (sys.prefix, package_root):
        resolved = str(Path(raw_path).resolve())
        if resolved in seen:
            continue
        if resolved.startswith(("/home/", "/tmp/")) and Path(resolved).exists():
            seen.add(resolved)
            args.extend(["--ro-bind", resolved, resolved])
    return args


def build_bwrap_command(
    worker_cmd: list[str],
    cwd: str,
    env: dict[str, str],
    package_root: str,
) -> list[str] | None:
    """
    Wrap ``worker_cmd`` in a bubblewrap sandbox when ``bwrap`` is on ``PATH``.

    Isolates network, PID and IPC namespaces, mounts the host filesystem
    read-only, masks ``/home`` and ``/tmp`` with empty tmpfs mounts, exposes
    only ``cwd`` as writable, and terminates the child if the parent dies.

    Args:
        worker_cmd: Python command invoking the isolated worker module.
        cwd: Temporary working directory mounted read-write.
        env: Minimal environment passed via ``--clearenv`` and ``--setenv``.
        package_root: Root directory containing the ``pycodemode`` package.

    Returns:
        Full ``bwrap`` command list, or ``None`` if ``bwrap`` is unavailable.
    """
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None

    cmd: list[str] = [
        bwrap,
        "--ro-bind",
        "/",
        "/",
        "--tmpfs",
        "/home",
        "--tmpfs",
        "/tmp",
        *_unique_existing_ro_binds(package_root),
        "--bind",
        cwd,
        cwd,
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--die-with-parent",
        "--new-session",
        "--chdir",
        cwd,
        "--clearenv",
    ]
    for key, value in sorted(env.items()):
        cmd.extend(["--setenv", key, value])
    cmd.extend(["--", *worker_cmd])
    return cmd


def build_seatbelt_profile(cwd: str, package_root: str) -> str:
    """
    Build a macOS Seatbelt profile for ``sandbox-exec``.

    Note that Apple marks ``sandbox-exec`` deprecated even though it remains
    available on macOS. Denies network access, denies writes outside ``cwd``,
    and denies reads of common sensitive home directories.

    Args:
        cwd: Temporary writable working directory.
        package_root: Root directory containing the ``pycodemode`` package.

    Returns:
        Seatbelt profile string.
    """
    home = str(Path.home())
    escaped_cwd = cwd.replace('"', '\\"')
    escaped_pkg = package_root.replace('"', '\\"')
    sensitive_rules = "\n".join(
        f'(deny file-read* (subpath "{home}/{sub}"))'
        for sub in (".ssh", ".aws", ".gnupg")
    )
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{escaped_cwd}"))\n'
        f'(allow file-read* (subpath "{escaped_pkg}"))\n'
        f"{sensitive_rules}\n"
    )


def build_seatbelt_command(
    worker_cmd: list[str],
    cwd: str,
    package_root: str,
) -> list[str] | None:
    """
    Wrap ``worker_cmd`` with macOS ``sandbox-exec`` when available on ``PATH``.

    Args:
        worker_cmd: Python command invoking the isolated worker module.
        cwd: Temporary writable working directory.
        package_root: Root directory containing the ``pycodemode`` package.

    Returns:
        Full ``sandbox-exec`` command list, or ``None`` if unavailable.
    """
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        return None
    profile = build_seatbelt_profile(cwd, package_root)
    return [sandbox_exec, "-p", profile, *worker_cmd]


def prepare_confinement(
    mode: str,
    worker_cmd: list[str],
    cwd: str,
    env: dict[str, str],
    package_root: str,
) -> tuple[list[str], str] | None:
    """
    Select and build the platform confinement wrapper for a worker launch.

    Args:
        mode: Confinement mode (``"auto"``, ``"none"`` or ``"required"``).
        worker_cmd: Base Python command launching the worker.
        cwd: Temporary working directory path.
        env: Minimal child environment dictionary.
        package_root: Root directory containing the ``pycodemode`` package.

    Returns:
        Tuple of ``(command, effective_confinement)``, or ``None`` when
        ``mode == "required"`` and no platform mechanism is available.
    """
    if mode == "none":
        return worker_cmd, "none"

    if sys.platform.startswith("linux"):
        wrapped = build_bwrap_command(worker_cmd, cwd, env, package_root)
        if wrapped is not None:
            return wrapped, "bubblewrap"
    elif sys.platform == "darwin":
        wrapped = build_seatbelt_command(worker_cmd, cwd, package_root)
        if wrapped is not None:
            return wrapped, "sandbox-exec"
    elif os.name == "nt":
        return worker_cmd, "windows-job"

    if mode == "required":
        return None
    return worker_cmd, "none"


def _configure_kernel32(kernel32: Any) -> None:
    """
    Declare explicit 64-bit-safe ``argtypes`` and ``restype`` for Win32 calls.

    Args:
        kernel32: ``ctypes.windll.kernel32`` library handle.
    """
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.OpenProcess.argtypes = [
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.AssignProcessToJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int


def create_and_assign_windows_job(
    pid: int,
    max_memory_bytes: int,
    timeout: float,
) -> Any | None:
    """
    Create a Windows Job Object with memory, CPU and kill-on-close limits.

    Configures explicit 64-bit-safe ``ctypes`` prototypes before invoking any
    Win32 API so ``HANDLE`` values are never truncated to ``c_int``.

    Args:
        pid: Process ID of the spawned worker subprocess.
        max_memory_bytes: Process memory limit in bytes.
        timeout: CPU time limit in seconds.

    Returns:
        Job Object handle when successfully created and assigned, else ``None``.
    """
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is None:
        return None
    _configure_kernel32(kernel32)

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _BasicLimitInfo(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _ExtendedLimitInfo(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimitInfo),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    limit_flags = 0x2000 | 0x0100 | 0x0002
    info = _ExtendedLimitInfo()
    info.BasicLimitInformation.LimitFlags = limit_flags
    info.BasicLimitInformation.PerProcessUserTimeLimit = (
        max(1, math.ceil(timeout)) * 10_000_000
    )
    info.ProcessMemoryLimit = max_memory_bytes

    ok = kernel32.SetInformationJobObject(
        job,
        9,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        kernel32.CloseHandle(job)
        return None

    process_handle = kernel32.OpenProcess(0x0100 | 0x0001, False, pid)
    if not process_handle:
        kernel32.CloseHandle(job)
        return None

    assigned = kernel32.AssignProcessToJobObject(job, process_handle)
    kernel32.CloseHandle(process_handle)
    if not assigned:
        kernel32.CloseHandle(job)
        return None
    return job


def close_windows_job(job: Any) -> None:
    """
    Close a previously created Windows Job Object handle.

    Args:
        job: Job Object handle returned by ``create_and_assign_windows_job``.
    """
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is not None and job:
        _configure_kernel32(kernel32)
        kernel32.CloseHandle(job)
