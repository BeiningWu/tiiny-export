"""Four 64-token chunks of the gated delta rule, with in-place recurrent state."""

from dataclasses import dataclass

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.lut import TABLE_BYTES, gated_sigmoid_payload, silu_payload, table_blob
from ...xh2.resources import SmAllocation, SmLayout
from .common import CONV_HISTORY, CSRC, STATE, exp_payload
from .layout import HEADS, TOKENS, WIDTH


def _layout(*, gated: bool, convolution: bool) -> SmLayout:
    # Bank placement matters for concurrent VP, DMA and TE accesses. Q/K normalization
    # retires on all four tiles before the first distributed matrix product.
    bank = 64 * 1024
    heads = TOKENS * WIDTH * 2 * 4
    scores = heads // 2
    norm, gemm = ("normalize",), ("products",)
    scratch = (
        SmAllocation("sum", 4 * bank, bank, phases=norm),
        SmAllocation("factor", 5 * bank, bank, phases=norm),
        SmAllocation("maximum", 7 * bank, 64, phases=norm),
    )
    # Scores retire beta * K before the scan reuses its first bank for the distributed inverse.
    beta_key = 45 * bank
    phases = (("normalize", "products"), ("scores", "inverse_products"))
    readout = ()
    if gated:
        # K in macro order and the causal mask are dead once scores are ready.
        # The next LOADs overlap the solve. RMS scratch is reusable only after the last TE.
        phases += (("scores", "gate_load"), ("gate_load", "readout"), ("products", "readout"))
        readout = (
            SmAllocation("gate", 28 * bank, heads, phases=("gate_load", "readout")),
            SmAllocation("weight", 34 * bank + 12288, WIDTH * 2, phases=("gate_load", "readout")),
            *(SmAllocation(f"out_{r.name}", r.offset, r.size, phases=("readout",)) for r in scratch),
        )
    # Convolution products retire before Q/K normalization. SiLU on the
    # value heads may still read mixed until the score pass begins.
    conv = ()
    mask = ("scores",)
    after_filter = after_silu = ("kernel",)
    if convolution:
        phases += (("filter", "normalize"), ("filter", "after_filter"), ("filter", "after_silu"))
        phases += (("activation", "after_silu"), ("filter", "scores"))
        mask = ("filter", "scores")
        after_filter = ("after_filter",)
        after_silu = ("after_silu",)
        row_bytes = 8 * WIDTH * 2
        conv = (
            SmAllocation("tap", 8 * bank, 4 * heads, phases=("filter",)),
            SmAllocation("stream", 41 * bank, (TOKENS + 3) * row_bytes, phases=("filter",)),
            SmAllocation("filter", 50 * bank, 4 * row_bytes, phases=("filter",)),
            SmAllocation("mixed", 51 * bank, 2 * heads, phases=("filter", "activation")),
        )
    return SmLayout(
        (
            SmAllocation("raw", 0, heads, phases=("filter", "normalize") if convolution else norm),
            *scratch,
            SmAllocation("scaled", 8 * bank, heads, phases=norm),
            SmAllocation("lhs", 0, 32 * 1024, phases=gemm),
            SmAllocation("values", bank, 16 * 1024, phases=gemm),
            SmAllocation("cross", 2 * bank, 48 * 1024, phases=gemm),
            SmAllocation("packed_rhs", 3 * bank, 16 * 1024, phases=gemm),
            SmAllocation("transposed_rhs", 4 * bank, 16 * 1024, phases=gemm),
            SmAllocation("macro_weights", 5 * bank, 16 * 1024, phases=gemm),
            SmAllocation("zero", 6 * bank, 256),
            SmAllocation("previous", 7 * bank, 32 * 1024, phases=gemm),
            SmAllocation("packed_lhs", 8 * bank, 16 * 1024, phases=gemm),
            SmAllocation("distributed", 10 * bank, 16 * 1024, phases=gemm),
            SmAllocation("rhs", 12 * bank, 32 * 1024, phases=after_filter),
            SmAllocation("product", 14 * bank, 48 * 1024, phases=after_filter),
            SmAllocation("query", 16 * bank, heads, phases=after_filter),
            SmAllocation("key", 20 * bank, heads, phases=after_filter),
            SmAllocation("value", 24 * bank, heads),
            SmAllocation("key_rhs", 28 * bank, heads, phases=("scores",)),
            SmAllocation("decay", 32 * bank, scores),
            SmAllocation("beta", 34 * bank, 2048),
            SmAllocation("cumulative", 34 * bank + 2048, 2048),
            SmAllocation("strict", 34 * bank + 4096, 8192),
            SmAllocation("inclusive", 34 * bank + 12288, 8192, phases=mask),
            SmAllocation("state", 34 * bank + 32768, 4 * WIDTH * WIDTH * 2),
            SmAllocation("result", 36 * bank + 32768, heads),
            SmAllocation("lower", 41 * bank, scores, phases=after_silu),
            SmAllocation("intra", 43 * bank, scores, phases=after_silu),
            SmAllocation("beta_key", beta_key, heads, phases=("scores",)),
            SmAllocation("distributed_inverse", beta_key, WIDTH * WIDTH, phases=("inverse_products",)),
            # One 128x128 FP16 matrix per chunk: beta * V followed by decayed beta * K.
            SmAllocation("inverse_rhs", 49 * bank, 2 * heads, phases=after_silu),
            SmAllocation("gate_rows", 57 * bank, bank, phases=after_silu),
            SmAllocation("beta_rows", 58 * bank, bank, phases=after_silu),
            SmAllocation("last_row", 59 * bank, 4096),
            SmAllocation("decayed_state", 63 * bank, WIDTH * WIDTH * 2),
            *readout,
            *conv,
        ),
        completed_before=phases,
    )


@dataclass(frozen=True, kw_only=True)
class GatedDeltaPrefillOp(PlannedKernelOp):
    """Consume token-major convolved QKV (16/16/32 heads) and update 32 FP16 states.

    Masks are the inclusive lower triangle and the negated strict lower triangle
    of a 64x64 matrix, each viewed as 32x128. Beta and cumulative log decay are
    head-major, with the prefix sum reset at every chunk. The recurrent state is writable.
    With gated=True, also consume token-major Z and one shared 128-channel RMS
    weight. Apply RMSNorm and sigmoid gating before writing the head outputs.
    With convolution=True, consume raw QKV and append a writable three-row
    history and four tap-major FP16 convolution weights after the RMS weight.
    """

    gated: bool = False
    convolution: bool = False

    def _tables(self):
        tables = exp_payload() + (gated_sigmoid_payload() if self.gated else b"")
        return table_blob(tables + (silu_payload() if self.convolution else b""))

    @property
    def name(self) -> str:
        return "gdr_prefill"

    def build_plan(self) -> KernelPlan:
        if type(self.gated) is not bool:
            raise TypeError("gated must be a boolean")
        if type(self.convolution) is not bool:
            raise TypeError("convolution must be a boolean")
        if self.convolution and not self.gated:
            raise ValueError("convolution requires gated=True")
        hidden = Port((TOKENS, 2 * HEADS * WIDTH), "128C", (1, 128))
        mask = Port((32, 128), "128C", (1, 128))
        gates = Port((HEADS, TOKENS), "128C", (1, 128))
        data = Port((TOKENS, HEADS * WIDTH), "128C", (1, 128))
        inputs = (hidden, mask, gates, gates, mask, STATE)
        names = ("Hidden", "Inclusive", "Beta", "LogDecay", "NegativeStrict", "State")
        if self.gated:
            inputs += (data, Port((WIDTH,), "128C", (128,)))
            names += ("Gate", "Weight")
        if self.convolution:
            inputs += (CONV_HISTORY, Port((4, 2 * HEADS * WIDTH), "128C", (1, 128)))
            names += ("History", "Filter")
        _, header = self._tables()
        spec = KernelSpecV2(
            name=self.name,
            inputs=inputs,
            outputs=(data,),
            writable_inputs=(5, 8) if self.convolution else (5,),
            lut_header=header,
        )
        sm = _layout(gated=self.gated, convolution=self.convolution)
        config = ConfigHeader.from_spec(
            spec,
            filename="gdr_prefill_config_gen.h",
            namespace="tiiny::gdr::gen",
            input_names=names,
            constants=(
                ("bool", "Gated", str(self.gated).lower()),
                ("bool", "Convolution", str(self.convolution).lower()),
                ("unsigned", "TableBytes", f"{TABLE_BYTES}u"),
            ),
            sm=sm,
            extra_constants=(
                ("unsigned", "distributed_inverse_end", f"{sm.end('distributed_inverse')}u"),
                ("unsigned", "inverse_rhs_end", f"{sm.end('inverse_rhs')}u"),
            ),
        )
        variant = "chunk64_gated" if self.gated else "chunk64"
        return KernelPlan(spec, config=config, variant=f"{variant}_conv" if self.convolution else variant)

    def build(self) -> Kernel:
        return self.from_file(
            CSRC / "gdr_prefill.cpp",
            lut=self._tables()[0],
            op_kind="recurrent",
            check_rvv=True,
            rv0_safe=False,
        )
