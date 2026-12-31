"""Handwritten FP16 counterpart of pointwise.fused_add_mul using only public C++ primitives."""

from pathlib import Path

import tiiny_kernels as tk


def fused_add_mul(shape: tuple[int, int, int], *, stripes: int | None = None) -> tk.Kernel:
    """Build the public RVV map or the VP pipeline for the same FP16 ports."""
    batch, rows, width = shape
    if batch != 1 or rows < 1 or width < 1 or width % 64:
        raise ValueError("expected [1, rows, 64-aligned width]")
    block = 128 if width % 128 == 0 else 64
    x = tk.Port(shape, f"{block}C", (1, 1, block))
    elements = rows * width
    if stripes is None:
        tile = ("TK_CHUNK", str(tk.RvvSchedule().elements(elements)))
    else:
        tile = ("TK_STRIPES", str(tk.VpPipelineSchedule(stripes).stripes))
    return tk.Kernel.from_file(
        "cpp_add_mul",
        Path(__file__).with_name("fused_add_mul.cpp"),
        inputs=(x, x),
        output=x,
        defines=(("TK_ELEMENTS", str(elements)), tile),
    )
