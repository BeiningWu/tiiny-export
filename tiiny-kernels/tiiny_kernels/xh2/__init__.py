"""XH2 device ABI, include tree, multi-TU compiler, bundles, ISIM runner, debug tools and Craft adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .execution import CommandBarrier, Drain, ExecutionPlan, Issue, SignalRoute, Wait
from .resources import SmAllocation, SmLayout, SmRegion, sm_sequence
from .target import COMPAT_VERSION


if TYPE_CHECKING:
    from .debug import (
        MacroEvent,
        MacroTraceReport,
        SymbolInfo,
        annotate_diagnostics,
        build_debug_symbols,
        find_macro_log_tool,
        parse_macro_trace,
        run_macro_log_tool,
        symbolize_pc,
    )
    from .hw_profile import (
        build_macro_trace_from_intervals,
        compare_macro_traces,
        export_perfetto_trace,
        format_macro_trace_summary,
        format_trace_comparison,
        parse_hw_macro_trace,
        sim_trace_to_macro_trace,
        wrap_hw_macro_trace,
    )
    from .isim import (
        DeviceBuffer,
        PipeStat,
        SimDiagnostic,
        SimOptions,
        SimResult,
        SimSession,
        SimTraceEvent,
        find_isim_lib,
        link_bundle,
        run_linked,
        simulate,
        simulate_bundle,
    )

_ISIM_EXPORTS = {
    "DeviceBuffer",
    "PipeStat",
    "SimDiagnostic",
    "SimOptions",
    "SimResult",
    "SimSession",
    "SimTraceEvent",
    "find_isim_lib",
    "link_bundle",
    "run_linked",
    "simulate",
    "simulate_bundle",
}
_DEBUG_EXPORTS = {
    "MacroEvent",
    "MacroTraceReport",
    "SymbolInfo",
    "annotate_diagnostics",
    "build_debug_symbols",
    "find_macro_log_tool",
    "parse_macro_trace",
    "run_macro_log_tool",
    "symbolize_pc",
}
_HW_PROFILE_EXPORTS = {
    "build_macro_trace_from_intervals",
    "compare_macro_traces",
    "export_perfetto_trace",
    "format_macro_trace_summary",
    "format_trace_comparison",
    "parse_hw_macro_trace",
    "sim_trace_to_macro_trace",
    "wrap_hw_macro_trace",
}


def include_dir() -> Path:
    """Return the canonical C++ include root for `#include <tiiny/xh2/...>`."""
    return Path(__file__).resolve().parent / "include"


def __getattr__(name: str):
    """Keep simulator and debugging imports out of the compiler and worker startup paths."""
    if name in _ISIM_EXPORTS:
        from . import isim as module
    elif name in _DEBUG_EXPORTS:
        from . import debug as module
    elif name in _HW_PROFILE_EXPORTS:
        from . import hw_profile as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "COMPAT_VERSION",
    "CommandBarrier",
    "DeviceBuffer",
    "Drain",
    "ExecutionPlan",
    "Issue",
    "MacroEvent",
    "MacroTraceReport",
    "PipeStat",
    "SignalRoute",
    "SimDiagnostic",
    "SimOptions",
    "SimResult",
    "SimSession",
    "SimTraceEvent",
    "SmAllocation",
    "SmLayout",
    "SmRegion",
    "sm_sequence",
    "SymbolInfo",
    "Wait",
    "annotate_diagnostics",
    "build_debug_symbols",
    "build_macro_trace_from_intervals",
    "compare_macro_traces",
    "export_perfetto_trace",
    "find_isim_lib",
    "find_macro_log_tool",
    "format_macro_trace_summary",
    "format_trace_comparison",
    "include_dir",
    "link_bundle",
    "parse_hw_macro_trace",
    "parse_macro_trace",
    "run_linked",
    "run_macro_log_tool",
    "sim_trace_to_macro_trace",
    "simulate",
    "simulate_bundle",
    "symbolize_pc",
    "wrap_hw_macro_trace",
]
