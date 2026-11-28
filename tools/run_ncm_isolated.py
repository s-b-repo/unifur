#!/usr/bin/env python3
"""Run one native NCM turn with read-only inputs and a syscall-level network deny."""

import argparse
import ctypes
import errno
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import monotonic, sleep


def export_network_filter(fd):
    library = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    library.seccomp_rule_add.restype = ctypes.c_int
    library.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.seccomp_export_bpf.restype = ctypes.c_int
    allow = 0x7FFF0000
    deny = 0x00050000 | errno.EPERM
    rules = library.seccomp_init(allow)
    if not rules:
        raise OSError("initialize the seccomp filter")
    try:
        blocked = [b"socket", b"socketpair", b"connect", b"bind", b"listen",
                   b"accept", b"accept4", b"sendto", b"sendmsg", b"sendmmsg",
                   b"recvfrom", b"recvmsg", b"recvmmsg", b"io_uring_setup",
                   b"io_uring_enter", b"io_uring_register"]
        for name in blocked:
            number = library.seccomp_syscall_resolve_name(name)
            if number < 0:
                raise OSError(f"resolve the seccomp rule for {name.decode()}")
            status = library.seccomp_rule_add(rules, deny, number, 0)
            if status != 0:
                raise OSError(-status, f"install the seccomp rule for {name.decode()}")
        status = library.seccomp_export_bpf(rules, fd)
        if status != 0:
            raise OSError(-status, "export the seccomp filter")
    finally:
        library.seccomp_release(rules)


def checkpoint_mounts(checkpoint, name):
    checkpoint = checkpoint.resolve(strict=True)
    state = checkpoint.with_suffix(".state")
    if not checkpoint.is_file() or not state.is_dir():
        raise ValueError("each checkpoint needs its adjacent .state directory")
    target = f"/inputs/{name}/{checkpoint.name}"
    return ["--ro-bind", checkpoint, target,
            "--ro-bind", state, f"/inputs/{name}/{state.name}"], target


def running(stop_file):
    try:
        stop_file.lstat()
    except FileNotFoundError:
        return True
    return False


def run(args):
    if not 0 < args.timeout <= 300 or len(args.prompt.encode()) > 16_384:
        raise ValueError("timeout or prompt exceeds the inference budget")
    if not running(args.stop_file):
        raise RuntimeError("the operator stopped this run")
    binary = args.binary.resolve(strict=True)
    tokenizer_mounts, tokenizer = checkpoint_mounts(args.tokenizer, "tokenizer")
    generator_mounts, generator = checkpoint_mounts(args.generator, "generator")
    libs = ["--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib"]
    if Path("/usr/lib64").exists():
        libs += ["--ro-bind", "/usr/lib64", "/usr/lib64", "--symlink", "usr/lib64", "/lib64"]

    with tempfile.TemporaryFile() as filter_file:
        export_network_filter(filter_file.fileno())
        filter_file.seek(0)
        process = subprocess.Popen([
            "/usr/bin/bwrap", "--unshare-user", "--unshare-pid", "--unshare-ipc",
            "--unshare-uts", "--die-with-parent", "--clearenv",
            "--setenv", "RAYON_NUM_THREADS", "2", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--chdir", "/tmp", *libs,
            "--ro-bind", binary, "/inputs/dblocks",
            *tokenizer_mounts, *generator_mounts,
            "--seccomp", str(filter_file.fileno()), "--", "/inputs/dblocks", "ncm", "generate",
            "--tokenizer", tokenizer, "--generator", generator,
            "--temperature", "0", "--token-temperature", "0", "--seed", str(args.seed),
            f"--prompt={args.prompt}",
        ], env={}, stdin=subprocess.DEVNULL, pass_fds=(filter_file.fileno(),), start_new_session=True)
        deadline = monotonic() + args.timeout
        try:
            while process.poll() is None:
                if not running(args.stop_file):
                    raise RuntimeError("the operator stopped this run")
                if monotonic() >= deadline:
                    raise RuntimeError("inference reached its deadline")
                sleep(0.02)
            return process.returncode
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "tokenizer", "generator", "stop-file"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=30)
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"inference stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
