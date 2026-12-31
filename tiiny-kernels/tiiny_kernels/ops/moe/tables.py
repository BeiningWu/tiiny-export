"""Qwen4 MoE weight layouts, FP16 ports and lookup tables in the order used by the device stage."""

import math
import struct

from ...spec import KernelSpecV2, Port
from ...weights import SSFP
from ...xh2.lut import interpolation_payload, silu_payload, table_blob
from ...xh2.weights import WeightLayout
from ..attention.exp_table import payload as exp_payload
from .layout import HIDDEN, LOGITS


# Round each sample location, keeping the interval endpoints at their original precision.
_SIGMOID_CUTS = (-65504, -18.484, -8.875, -6.6641, -5.7109, -4.7617, -4.043, 0.98535, 3.2148, 8.7734, 65504)


def _sigmoid(x: float) -> float:
    # The XH2 sigmoid table samples the FP16 argument before rounding the function value.
    (half,) = struct.unpack("<e", struct.pack("<e", x))
    factor = math.exp(-abs(half))
    return (1 if half >= 0 else factor) / (1 + factor)


def packed_tables() -> tuple[bytes, dict]:
    """Return one NPY constant and descriptor for SiLU, softmax exp and shared sigmoid at byte offsets 0, 768, 1536."""
    sigmoid = interpolation_payload(_SIGMOID_CUTS, _sigmoid)
    return table_blob(silu_payload() + exp_payload() + sigmoid)


def moe_layouts(
    wb_order: bool, *, routed_quant: SSFP = SSFP(4), shared_quant: SSFP = SSFP(8)
) -> tuple[WeightLayout, ...]:
    for name, quant in (("routed_quant", routed_quant), ("shared_quant", shared_quant)):
        if not isinstance(quant, SSFP) or quant.bits not in (4, 8):
            raise ValueError(f"Qwen4 MoE requires SSFP(4) or SSFP(8) for {name}")
    return (
        WeightLayout.expert("gate", quant=routed_quant),
        WeightLayout.expert("up", quant=routed_quant),
        WeightLayout.expert("down", wb_order=wb_order, quant=routed_quant),
        WeightLayout.shared("gate", quant=shared_quant),
        WeightLayout.shared("up", quant=shared_quant),
        WeightLayout.shared("down", quant=shared_quant),
    )


def moe_spec(
    name: str, rows: int, layouts: tuple[WeightLayout, ...], workspace_bytes: int, descriptor: dict
) -> KernelSpecV2:
    hidden = Port((1, rows, HIDDEN), "128C", (1, 1, 128))
    logits = Port((1, rows, LOGITS), "128C", (1, 1, 128))
    workspace = Port((1, 1, workspace_bytes // 2), "NativeLayout", (1, 1, 1))
    return KernelSpecV2(
        name=name,
        ncore=2,
        inputs=(hidden, logits),
        outputs=(hidden,),
        weights=tuple((w.role, w.port) for w in layouts),
        weight_layouts=tuple((w.role, w.fingerprint) for w in layouts),
        workspaces=(workspace,),
        lut_header=descriptor,
    )
