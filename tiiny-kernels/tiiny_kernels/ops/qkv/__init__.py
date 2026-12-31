"""Fused 1024-row two-core PackedQKV operator with HMFP8 K/V packing."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader, SmLayout, sm_sequence
from ...xh2.linear import BLOCK_COLUMNS, RING_SLOTS, SLOT_BYTES, STAGING_ROWS, STEP_DEPTH, TILES_PER_CORE, field_bytes
from ...xh2.weights import WeightLayout


_ROOT = Path(__file__).resolve().parent


def _build_qkv_plan(op: PackedQKVOp) -> KernelPlan:
    inner = op.heads * op.head_dim
    shard = inner // 2
    steps = (op.hidden_size + STEP_DEPTH - 1) // STEP_DEPTH
    blocks = shard // BLOCK_COLUMNS
    if steps != 6 or blocks < 2:
        raise ValueError(
            f"PackedQKVOp overlapped schedule requires steps == 6 and blocks >= 2 "
            f"(got steps={steps} for hidden_size={op.hidden_size}, blocks={blocks} for heads={op.heads})"
        )

    tile_row_bytes = op.hidden_size // TILES_PER_CORE * 2
    tile_rows = op.rows // TILES_PER_CORE
    block_bytes = tile_rows * BLOCK_COLUMNS * 2
    head_bytes = tile_rows * op.head_dim * 2

    # QProj initializes the ring once before all windows. Packed input is live from
    # normalize_and_pack through V. The projection epilogues pipeline with GEMM.
    window = ("normalize", "project")
    inputs = sm_sequence(
        0,
        window,
        ("PackedInput", op.rows * op.hidden_size // TILES_PER_CORE),
        ("QkvSlots", RING_SLOTS * SLOT_BYTES),
    )
    projection = sm_sequence(
        inputs[-1].end,
        ("project",),
        ("QkvTemp", op.rows * BLOCK_COLUMNS),
        ("QkvFields", field_bytes(op.hidden_size, shard)),
        ("EpBase", 0),
    )
    ep_base = projection[-1].end
    epilogue = sm_sequence(
        ep_base,
        ("project",),
        ("BlockOut0", block_bytes),
        ("BlockOut1", block_bytes),
        ("HeadContig0", 2 * head_bytes),
        ("HeadContig1", 2 * head_bytes),
        ("RopeTmp0", head_bytes // 2),
        ("RopeTmp1", head_bytes // 2),
        ("KvPack0", head_bytes),
        ("KvPack1", head_bytes),
        ("KvRecv", head_bytes),
        ("KvTrans", head_bytes),
        ("QkStripe", head_bytes),
        ("QkTrans", head_bytes),
        ("QkSq", 16384),
        ("QkInv", 2048),
        ("MeanLocal", 2048),
        ("MeanRecv", 8192),
        ("MeanOut0", 2048),
        ("MeanOut1", 2048),
    )
    norm = sm_sequence(
        ep_base,
        ("normalize",),
        ("Norm1Scratch", STAGING_ROWS * tile_row_bytes),
        ("Norm1Partial", TILES_PER_CORE * STAGING_ROWS * 64),
    )
    persistent = sm_sequence(
        epilogue[-1].end,
        window,
        ("ArenaBase", 0),
        ("CosAddr", head_bytes),
        ("SinAddr", head_bytes),
        ("KeepAddr", head_bytes),
        ("RowsAddr", 256),
        ("Norm1WAddr", tile_row_bytes),
        ("Scale1Addr", op.mod_rows * tile_row_bytes),
        ("Shift1Addr", op.mod_rows * tile_row_bytes),
        ("NormQAddr", 256),
        ("NormKAddr", 256),
    )
    # normalize_and_pack waits for the last pack before reusing the same bytes
    # for the epilogue. The window ends with rvWaitForAllCmd.
    sm = SmLayout(
        (*inputs, *projection, *epilogue, *norm, *persistent),
        completed_before=(("normalize", "project"),),
    )
    layout_tuple = op._weight_layouts()
    layouts = dict(layout_tuple)
    spec = op._make_spec(layouts)
    out_names = ("QOut", "KOut", "VOut", "QMeanOut", "KMeanOut") if op.emit_means else ("QOut", "KOut", "VOut")
    q_scale_bits = struct.unpack("<H", struct.pack("<e", op.head_dim**-0.5))[0]
    weight_bytes = layouts["to_q"].nbytes
    header = ConfigHeader.from_spec(
        spec,
        filename="qkv_config_gen.h",
        namespace="tiiny::qkv::gen",
        input_names=("Hidden", "Cos", "Sin", "Keep", "Rows", "Shift1", "Scale1", "Active"),
        output_names=out_names,
        weight_names={
            "norm1_weight": "Norm1Weight",
            "norm_q_weight": "NormQWeight",
            "norm_k_weight": "NormKWeight",
            "to_q": "ToQ",
            "to_k": "ToK",
            "to_v": "ToV",
        },
        constants=(
            ("unsigned", "Rows", f"{op.rows}u"),
            ("unsigned", "Capacity", f"{op.capacity}u"),
            ("unsigned", "Hidden", f"{op.hidden_size}u"),
            ("unsigned", "Heads", f"{op.heads}u"),
            ("unsigned", "HeadDim", f"{op.head_dim}u"),
            ("unsigned", "ModRows", f"{op.mod_rows}u"),
            ("unsigned", "GroupTokens", f"{op.group_tokens}u"),
            ("uint16_t", "QScaleBits", f"0x{q_scale_bits:04x}u"),
            ("float", "NormEps", f"{float(op.norm_eps)}f"),
            ("float", "QkEps", f"{float(op.qk_norm_eps)}f"),
            ("unsigned", "WeightBytes", f"{weight_bytes}u"),
            ("bool", "EmitMeans", "true" if op.emit_means else "false"),
        ),
        sm=sm,
        extra_constants=(
            ("unsigned", "Norm1End", f"{sm.end('Norm1Partial')}u"),
            ("unsigned", "ArenaEnd", f"{sm.end('NormKAddr')}u"),
        ),
    )
    return KernelPlan(
        spec=spec,
        config=header,
        weight_layouts=layout_tuple,
        variant="hmfp8_vp4_mean" if op.emit_means else "hmfp8_vp4",
    )


@dataclass(frozen=True)
class PackedQKVOp(PlannedKernelOp):
    """Fused RMSNorm1 + AdaLN + Q/K/V projections + QKNorm + RoPE + HMFP8 K/V pack."""

    capacity: int
    hidden_size: int = 5376
    heads: int = 56
    head_dim: int = 128
    norm_eps: float = 1e-5 / (1024.0**2)
    qk_norm_eps: float = 1e-5
    mod_rows: int = 4
    group_tokens: int = 64
    rows: int = 1024
    emit_means: bool = False

    def build_plan(self) -> KernelPlan:
        if type(self.emit_means) is not bool:
            raise ValueError("emit_means must be a bool")
        if type(self.rows) is not int or self.rows != 1024:
            raise ValueError("PackedQKVOp requires rows == 1024")
        if type(self.capacity) is not int or self.capacity <= 0 or self.capacity % self.rows:
            raise ValueError("capacity must be a positive multiple of rows")
        # KStore and VStore use capacity as the GM pitch in 64-byte units.
        if self.capacity // 64 >= 1 << 20:
            raise ValueError("capacity exceeds the 20-bit K/V DMA pitch")
        if type(self.head_dim) is not int or self.head_dim != 128:
            raise ValueError("PackedQKVOp requires head_dim == 128")
        if type(self.heads) is not int or self.heads <= 0 or self.heads % 4:
            raise ValueError("PackedQKVOp requires a positive head count divisible by 4")
        if (
            type(self.hidden_size) is not int
            or not 1024 < self.hidden_size <= 8192
            or self.hidden_size % 1024 not in (0, 256)
        ):
            raise ValueError("Unsupported PackedQKV hidden_size")
        if type(self.mod_rows) is not int or self.mod_rows <= 0:
            raise ValueError("mod_rows must be a positive integer")
        if type(self.group_tokens) is not int or self.group_tokens != 64:
            raise ValueError("group_tokens must be 64")
        for label, value in (("norm_eps", self.norm_eps), ("qk_norm_eps", self.qk_norm_eps)):
            if not math.isfinite(value) or not 1e-30 <= value <= 1.0:
                raise ValueError(f"{label} must be finite and in [1e-30, 1]")

        return _build_qkv_plan(self)

    @property
    def name(self) -> str:
        return "mean_packed_qkv" if self.emit_means else "packed_qkv"

    def _weight_layouts(self) -> tuple[tuple[str, WeightLayout], ...]:
        lin = WeightLayout.linear(self.hidden_size, self.heads * self.head_dim)
        return (("to_q", lin), ("to_k", lin), ("to_v", lin))

    def _make_spec(self, layouts: dict[str, WeightLayout]) -> KernelSpecV2:
        hidden = Port((1, self.capacity, self.hidden_size), "256C", (1, 1, 256))
        head_in = Port((self.capacity, self.head_dim), "128C", (1, 128))
        rows_port = Port((self.capacity // self.rows * 64,), "64C", (64,), "int32")
        mod_port = Port((self.mod_rows, self.hidden_size), "128C", (1, 128))
        active_port = Port((1,), "64C", (64,), "int32")
        norm1_port = Port((self.hidden_size,), "128C", (128,))
        norm_qk_port = Port((self.head_dim,), "128C", (128,))
        kv_shape = (1, self.heads, self.capacity, self.head_dim)
        kv_strides = (0, self.capacity * self.head_dim, 1, self.capacity)
        q_out = Port(kv_shape, "16W32C", (1, 1, 16, 32))
        k_out = Port(kv_shape, "256W", (1, 1, 256, 1), dtype="int8", axis=3, strides=kv_strides)
        v_out = Port(kv_shape, "256W", (1, 1, 256, 1), dtype="int8", axis=2, strides=kv_strides)
        outputs: tuple[Port, ...] = (q_out, k_out, v_out)
        if self.emit_means:
            q_mean_out = Port((self.capacity // 128 * self.heads * self.head_dim,), "128C", (128,))
            k_mean_out = Port((self.capacity // 1024 * self.heads * self.head_dim,), "128C", (128,))
            outputs = (*outputs, q_mean_out, k_mean_out)
        return KernelSpecV2(
            name=self.name,
            inputs=(hidden, head_in, head_in, head_in, rows_port, mod_port, mod_port, active_port),
            outputs=outputs,
            weights=(
                ("norm1_weight", norm1_port),
                ("norm_q_weight", norm_qk_port),
                ("norm_k_weight", norm_qk_port),
                ("to_q", layouts["to_q"].port),
                ("to_k", layouts["to_k"].port),
                ("to_v", layouts["to_v"].port),
            ),
            weight_layouts=tuple((role, layouts[role].fingerprint) for role in ("to_q", "to_k", "to_v")),
        )

    def build(self, *, name: str | None = None) -> Kernel:
        return self.from_file(_ROOT / "packed_qkv.cpp", name=name, op_kind="packed_qkv")


from .w4 import GenericW4QkvRopeOp, W4QkvRopeProblem, W4QkvRopeSchedule  # noqa: E402, F401
