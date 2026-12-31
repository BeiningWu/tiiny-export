"""XH2 RVV disassembly rules and the audit policy recorded with a compiled archive."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from . import include_dir, sdk


if TYPE_CHECKING:
    from ..recipe import Kernel, TranslationUnit
    from .dependencies import UnitDependencies


_UNSAFE_RVV = re.compile(
    r"\b(?:vfwcvt\.|vfncvt\.|vfsgnjx\.vv|vs[1248]r\.v|vl[1248]r\.v|vl[1248]re\d+\.v|vlse16\.v|vle32\.v|vse32\.v)"
)
_VECTOR_WIDTH = re.compile(r"\bvseti?vli\s+\w+,\s*\w+,\s*e(\d+)\b(?:,\s*(m\w+)\b)?")
_UNSAFE_E32 = re.compile(r"\bvf(?:add|mul|macc|div|mv)\.")
_FUNCTION_LABEL = re.compile(r"^\s*[0-9a-fA-F]+\s+<((?!\.L).+)>:$")
_RVV_CHECK_VERSION = 3
STRICT = f"strict-v{_RVV_CHECK_VERSION}"
QKV_TRANSPOSE = f"qkv-transpose-v{_RVV_CHECK_VERSION}"
_QKV_ROOT = Path(__file__).resolve().parents[1] / "ops/qkv"
_PUBLIC_RVV_INCLUDE = re.compile(
    r'^\s*#\s*include\s*[<"]tiiny/(?:(?:kernel|tile|row)\.h|xh2/tile/[^>"]+\.h)[>"]',
    re.MULTILINE,
)


def _uses_public_rvv_header(resolved: dict[str, UnitDependencies] | None) -> bool:
    if not resolved:
        return False
    inc_root = include_dir().resolve()
    public_roots = {"tiiny/kernel.h", "tiiny/tile.h", "tiiny/row.h"}
    for dep in resolved.values():
        for path_str in dep.files:
            try:
                rel = Path(path_str).resolve().relative_to(inc_root).as_posix()
            except ValueError:
                continue
            if rel in public_roots or (rel.startswith("tiiny/xh2/tile/") and rel.endswith(".h")):
                return True
    return False


def _should_check_rvv(
    kernel: Kernel,
    units: tuple[TranslationUnit, ...] | None = None,
    resolved: dict[str, UnitDependencies] | None = None,
) -> bool:
    if kernel.check_rvv is not None:
        return bool(kernel.check_rvv)
    if kernel.op_kind in {"map", "row_reduce"}:
        return True
    if resolved is not None:
        return _uses_public_rvv_header(resolved)
    return any(
        _PUBLIC_RVV_INCLUDE.search(unit.source)
        or any(_PUBLIC_RVV_INCLUDE.search(text) for _, text in unit.generated_headers)
        for unit in (kernel.translation_units if units is None else units)
    )


def _stock_qkv_entry(kernel: Kernel) -> bool:
    # Only the shipped, standalone PackedQKV entry owns the ECO2 strided V transpose.
    return (
        kernel.op_kind == "packed_qkv"
        and kernel.dependency is None
        and not kernel.units
        and not kernel.defines
        and kernel.include_dirs == (_QKV_ROOT,)
        and kernel.source == (_QKV_ROOT / "packed_qkv.cpp").read_text()
        and tuple(name for name, _ in kernel.generated_headers) == ("qkv_config_gen.h",)
    )


def audit_policy(
    kernel: Kernel, units: tuple[TranslationUnit, ...], resolved: dict[str, UnitDependencies]
) -> str | None:
    """Select the policy from the actual HDPL dependencies and explicit recipe overrides."""
    if not _should_check_rvv(kernel, units, resolved):
        return "disabled" if kernel.check_rvv is not None else None
    if (
        kernel.check_rvv is None
        and _stock_qkv_entry(kernel)
        and str(_QKV_ROOT / "packed_qkv.h") in resolved[units[0].name].files
    ):
        return QKV_TRANSPOSE
    return STRICT


def verify_audit(kernel: Kernel, audit: str | None) -> None:
    """Auto accepts legacy bundles. An explicitly requested audit needs current, strict evidence."""
    if kernel.check_rvv is False or audit == STRICT:
        return
    if kernel.check_rvv is None and (audit is None or (audit == QKV_TRANSPOSE and _stock_qkv_entry(kernel))):
        return
    raise ValueError(f"{kernel.name}: incompatible RVV audit, recompile the bundle")


def _qkv_transpose_callers(entry_symbol: str | None) -> tuple[str, ...]:
    # The stock entry qualifies Config with its exact linker symbol. A standalone
    # legacy dump without an entry symbol has the original unqualified Config.
    scope = f"{entry_symbol}::" if entry_symbol is not None else ""
    kernel = f"tiiny::qkv::PackedQKV<tiiny::qkv::gen::{scope}Config>"
    return (f"{kernel}::run(", f"{kernel}::VOutput::finish_head_b(", "tiiny::qkv::detail::transpose_v_32x1024_hart(")


def check_rvv(assembly: str, *, qkv_transpose: bool = False, entry_symbol: str | None = None) -> None:
    """Reject known XH2 hazards in disassembled code with a visible vector setup."""
    width = group = None
    in_transpose = False
    callers = _qkv_transpose_callers(entry_symbol) if qkv_transpose else ()
    for line in assembly.splitlines():
        if "file format" in line or line.startswith("Disassembly of section "):
            width = group = None
            in_transpose = False
            continue
        if line.endswith(">:") and (label := _FUNCTION_LABEL.match(line)):
            width = group = None
            in_transpose = label[1].startswith(callers)
            continue
        # The FP32 arithmetic below disagrees with scalar FP32 on ECO2.
        # Integer comparisons, bit transport and scalar fmadd.s remain valid.
        if "vset" in line:
            if match := _VECTOR_WIDTH.search(line):
                width, group = match.groups()
            elif re.search(r"\bvsetvl\b", line):
                width = group = None
        unsafe = _UNSAFE_RVV.search(line)
        if unsafe and unsafe[0] == "vlse16.v" and in_transpose and (width, group) == ("16", "m4"):
            continue
        if unsafe or (width == "32" and _UNSAFE_E32.search(line)):
            raise ValueError(f"unsupported XH2 RVV instruction or vector spill: {line.strip()}")


def audit_archive(archive: Path, policy: str | None, *, entry_symbol: str | None = None) -> None:
    """Check every member, including objects extracted from the kernel's dependency."""
    if policy is None or policy == "disabled":
        return
    if policy not in (STRICT, QKV_TRANSPOSE):
        raise ValueError(f"Unknown XH2 RVV audit policy: {policy!r}")
    dump = subprocess.check_output([sdk.tool_path("llvm-objdump"), "-drC", archive], text=True)
    check_rvv(dump, qkv_transpose=policy == QKV_TRANSPOSE, entry_symbol=entry_symbol)
