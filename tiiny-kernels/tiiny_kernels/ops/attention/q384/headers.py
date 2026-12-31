"""Minimal include-directive helpers for legacy Q384 experiment scripts."""

from pathlib import Path


_ROOT = Path(__file__).resolve().parent


def include_dirs() -> tuple[Path, ...]:
    """Return include roots needed to compile Q384/Q128 translation units."""
    attn_root = _ROOT.parent
    return (_ROOT, attn_root / "q128", attn_root / "tiled", attn_root)


def score_headers() -> str:
    return (
        "#include <tiiny/xh2/core/vector.h>\n"
        "#include <tiiny/xh2/core/vector512.h>\n"
        "#include <tiiny/xh2/isa/tensor_layout.h>\n"
        "#include <tiiny/xh2/isa/vector_cmd.h>\n"
        "#include <tiiny/xh2/core/barrier.h>\n"
        "#include <tiiny/xh2/mem/transpose_issue.h>\n"
        "#include <tiiny/xh2/core/notify.h>\n"
        '#include "tile_sync.h"\n'
        '#include "row_max.h"\n'
        '#include "score_dma.h"\n'
        '#include "score_mask.h"\n'
    )


def device_headers(*, callbacks: bool, role: str = "solo") -> str:
    if role not in ("solo", "left", "right"):
        raise ValueError(f"Unknown query window role {role}")
    lines = [f"#define Q384_ROLE {role}"]
    if not callbacks:
        lines.append("#define Q384_NO_CALLBACKS 1")
    lines.append('#include "common.h"')
    return "\n".join(lines) + "\n"


def mask_scanner() -> str:
    return '\n#include "device/DCacheUtil.h"\n#include "../zero_mask.h"\n'
