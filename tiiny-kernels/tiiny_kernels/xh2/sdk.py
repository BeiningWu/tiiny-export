"""Single adapter module isolating private ``tiiny_ir`` SDK internals."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def preprocess_env() -> dict[str, str]:
    """Match the toolchain runner's environment (including macOS SDKROOT) for `-E` discovery."""
    env = dict(os.environ)
    if sys.platform == "darwin" and "SDKROOT" not in env:
        try:
            from tiiny_ir.xh2.infra.toolchain import _darwin_sdkroot

            sdkroot = _darwin_sdkroot()
            if sdkroot:
                env["SDKROOT"] = sdkroot
        except ImportError:
            pass
    return env


def cc_flags(*, intrinsic_mode: bool = False) -> list[str]:
    """Use C++20 for kernel translation units and their ISIM launcher only."""
    from tiiny_ir import BuildOptions
    from tiiny_ir.xh2.infra.toolchain import _cc

    flags = _cc(BuildOptions(intrinsic_mode=intrinsic_mode))
    return [flag for flag in flags if not flag.startswith("-std=")] + ["-std=c++20"]


def device_arch(flags: Sequence[str]) -> str:
    """Extract the target offload arch from compiler flags, defaulting to ``xh2``."""
    it = iter(flags)
    for flag in it:
        if flag.startswith("--offload-arch="):
            value = flag.split("=", 1)[1].strip()
            if value:
                return value
        elif flag == "--offload-arch":
            value = next(it, "").strip()
            if value:
                return value
    return "xh2"


def tools_fingerprint() -> Any:
    """Return the active Tiiny IR toolchain cache fingerprint."""
    from tiiny_ir.xh2.infra.cache import _tools

    return _tools()


def hdpl_root() -> Path:
    """Return the root directory of the active HDPL installation."""
    from tiiny_ir.xh2.infra.toolchain import hdpl_root as _hdpl_root

    return _hdpl_root()


def run_tool(cmd: Sequence[str], cwd: Path) -> None:
    """Execute one toolchain command via Tiiny IR's runner."""
    from tiiny_ir.xh2.infra.toolchain import _run

    _run(list(cmd), cwd)


def tool_path(name: str) -> str:
    """Resolve one toolchain executable path."""
    from tiiny_ir.xh2.infra.toolchain import tool_path as _tool_path

    return _tool_path(name)


def storage_layout(port: dict) -> Any:
    """Normalize a compiled port for physical layout comparisons on V1 and V2 SDKs."""
    try:
        from tiiny_ir import StorageLayout
    except ImportError:
        # Older V1 SDKs expose the same type only in the backend.
        from tiiny_ir.xh2.infra.port_abi import StorageLayout

    return StorageLayout.from_port(port)


def hmfp8_axis(value: Any) -> int:
    """Read the HMFP8 packing axis from an MLIR tensor value."""
    from tiiny_ir.xh2.ops.kv_cache import _hmfp8_axis

    return _hmfp8_axis(value)
