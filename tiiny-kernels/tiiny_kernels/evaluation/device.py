"""Explicit SSH transport for a verified, self-contained experiment on an XH2 ASIC."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from .. import testing
from ..xh2.bundle import sha
from .benchmark import Benchmark, Protocol


# Keep the same inode across invocations. A surviving device process retains the lock if the SSH shell dies.
_REMOTE = """
set -eu
limit=$1
shift
for tool in flock fuser timeout; do
    command -v "$tool" >/dev/null || { echo "missing device tool: $tool" >&2; exit 1; }
done
exec 9>>/tmp/tiiny-kernels-ipu0.flock
flock -n 9 || { echo "cannot acquire the XH2 experiment lock" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
trap 'exit 1' HUP INT TERM
cd "$work"
tar -xf -
if fuser /dev/xh2a_ipu0 >/dev/null 2>fuser.log; then
    echo "XH2 device is busy" >&2
    exit 1
elif [ "$?" -ne 1 ] || [ -s fuser.log ]; then
    echo "cannot check XH2 device usage" >&2
    cat fuser.log >&2
    exit 1
fi
timeout -k 10 "$limit" "$@" >&2
cat report.json
"""


def measure(
    benchmark: Benchmark,
    device: str,
    *,
    python: str = "python3",
    runtime: str | None = None,
    cpu: int | None = None,
) -> dict:
    """Send only manifest files to an explicitly chosen SSH host and return its raw timing evidence."""
    doc = benchmark.read()
    protocol = Protocol(**doc["protocol"])
    if device != protocol.target:
        raise ValueError("device must match the declared SSH target")
    if doc["files"]["testing.py"] != sha(Path(testing.__file__)):
        raise ValueError("the portable evaluator has changed, prepare a new benchmark")
    return run_device_python(
        {name: benchmark.path / name for name in ("experiment.json", *doc["files"])},
        device,
        ["testing.py", ".", "--op", "experiment", "--target", device, "--report", "report.json"],
        timeout_s=protocol.timeout_s,
        python=python,
        runtime=runtime,
        cpu=cpu,
    )


def run_device_python(
    files: Mapping[str, Path],
    device: str,
    args: Sequence[str],
    *,
    timeout_s: int,
    python: str = "python3",
    runtime: str | None = None,
    cpu: int | None = None,
    tmpdir: str | None = None,
) -> dict:
    """Run a portable evaluator under the shared device lock and retrieve its report.json."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", device):
        raise ValueError("invalid SSH target")
    if type(timeout_s) is not int or timeout_s <= 0:
        raise ValueError("expected a positive timeout in seconds")
    command = []
    if cpu is not None:
        if type(cpu) is not int or cpu < 0:
            raise ValueError("expected a nonnegative CPU index")
        command.extend(["taskset", "-c", str(cpu)])
    if runtime:
        command.extend(["env", f"PYTHONPATH={runtime}/python", f"LD_LIBRARY_PATH={runtime}/lib"])
    command.extend([python, *args])
    prefix = ["env", f"TMPDIR={tmpdir}"] if tmpdir else []
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", device]
    with tempfile.TemporaryFile() as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, path in files.items():
                if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink() or not path.is_file():
                    raise ValueError(f"invalid transfer path {name}")
                archive.add(path, arcname=name, recursive=False)
        stream.seek(0)
        remote = shlex.join([*prefix, "sh", "-c", _REMOTE, "tk", str(timeout_s), *command])
        try:
            process = subprocess.run(
                [*ssh, remote],
                stdin=stream,
                capture_output=True,
                timeout=timeout_s + 120,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"SSH to {device} timed out after {exc.timeout}s") from exc
    if process.returncode == 124:
        raise TimeoutError(f"ASIC measurement on {device} exceeded {timeout_s}s")
    if process.returncode:
        raise RuntimeError(f"ASIC measurement failed: {process.stderr.decode(errors='replace')[-4096:]}")
    return json.loads(process.stdout)
