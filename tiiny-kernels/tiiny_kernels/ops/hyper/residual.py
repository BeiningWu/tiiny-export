"""Four-stream FP16 residual updates for XH2 decode and 256-token prefill."""

from dataclasses import dataclass
from pathlib import Path

from ...kernel_op import KernelPlan, PlannedKernelOp
from ...recipe import Kernel
from ...spec import KernelSpecV2, Port
from ...xh2.config_gen import ConfigHeader
from ...xh2.resources import SmAllocation, SmLayout


_CSRC = Path(__file__).resolve().parent / "csrc"
_ROWS = 256
_TILE_ROWS = _ROWS // 8
_WIDTH = 2048
_STREAMS = 4
_CARRIER = _STREAMS * _WIDTH
_LINE = _WIDTH * 2
_GATE_BYTES = 128 * 2


def _port(width: int, rows: int = _ROWS) -> Port:
    return Port((1, rows, width), "128C", (1, 1, 128))


def _config(spec, sm, inputs, outputs=("Output",)):
    tile_rows = 1 if spec.inputs[0].shape[1] == 1 else _TILE_ROWS
    return ConfigHeader.from_spec(
        spec,
        filename="hyper_config_gen.h",
        namespace="tiiny::hyper::gen",
        sm=sm,
        input_names=inputs,
        output_names=outputs,
        constants=(
            ("unsigned", "Rows", str(tile_rows)),
            ("unsigned", "Width", str(_WIDTH)),
            ("unsigned", "Stripe", str(min(8, tile_rows))),
        ),
    )


@dataclass(frozen=True)
class HyperExpandOp(PlannedKernelOp):
    """Write four copies of each embedding from a single tile-local stripe."""

    @property
    def name(self) -> str:
        return "hyper_expand"

    def build_plan(self) -> KernelPlan:
        spec = KernelSpecV2(name=self.name, inputs=(_port(_WIDTH),), outputs=(_port(_CARRIER),))
        sm = SmLayout((SmAllocation("Input", 0, _TILE_ROWS * _LINE),))
        return KernelPlan(spec, config=_config(spec, sm, ("Input",)))

    def build(self) -> Kernel:
        return self.from_file(_CSRC / "expand.cpp", op_kind="hyper", rv0_safe=True)


@dataclass(frozen=True)
class HyperInjectOp(PlannedKernelOp):
    """Inject delta in four streams, optionally emitting a separate RMS-normalized copy.

    The first four gate entries index the streams. Decode assigns one stream per
    tile. Prefill can also apply a pre-shifted FP16 gain to each normalized stream.
    """

    normalize: bool = False
    rows: int = _ROWS

    @property
    def name(self) -> str:
        if self.rows == 1:
            return "hyper_inject_decode"
        return "hyper_norm" if self.normalize else "hyper_inject"

    def build_plan(self) -> KernelPlan:
        if type(self.normalize) is not bool:
            raise TypeError("normalize must be a boolean")
        if type(self.rows) is not int or self.rows not in (1, _ROWS):
            raise ValueError(f"Hyper inject supports 1 or {_ROWS} rows")
        if self.rows == 1 and self.normalize:
            raise ValueError("Hyper normalization is only available for prefill")
        carrier = _port(_CARRIER, self.rows)
        spec = KernelSpecV2(
            name=self.name,
            inputs=(carrier, _port(128, self.rows), _port(_WIDTH, self.rows)),
            weights=(("weight", Port((_CARRIER,), "128C", (128,))),) if self.normalize else (),
            outputs=(carrier, carrier) if self.normalize else (carrier,),
        )
        inputs = ("Residual", "Gates", "Delta")
        if self.rows == 1:
            sm = SmLayout(
                (
                    SmAllocation("Residual", 0, _LINE),
                    SmAllocation("Delta", _LINE, _LINE),
                    SmAllocation("Gates", 2 * _LINE, 64),
                )
            )
            return KernelPlan(spec, config=_config(spec, sm, inputs))
        token_bytes = _TILE_ROWS * _LINE
        gate_bytes = _TILE_ROWS * _GATE_BYTES
        regions = [
            SmAllocation("Residual", 0, _STREAMS * token_bytes),
            SmAllocation("Delta", _STREAMS * token_bytes, token_bytes),
            SmAllocation("Gates", (_STREAMS + 1) * token_bytes, gate_bytes),
            SmAllocation("Scales", (_STREAMS + 1) * token_bytes + gate_bytes, gate_bytes),
            SmAllocation("Buffer", 2 * _STREAMS * token_bytes, _STREAMS * token_bytes),
        ]
        if self.normalize:
            # Separate the four VP streams from the DMA staging banks.
            regions.extend(
                (
                    SmAllocation("Weight", 672 * 1024, _STREAMS * _LINE),
                    SmAllocation("Sum", 704 * 1024, _TILE_ROWS * _STREAMS * 64),
                    SmAllocation("Factors", 720 * 1024, _TILE_ROWS * _STREAMS * 64),
                )
            )
        outputs = ("Output", "Weighted") if self.normalize else ("Output",)
        return KernelPlan(spec, config=_config(spec, SmLayout(tuple(regions)), inputs, outputs))

    def build(self) -> Kernel:
        if self.rows == 1:
            return self.from_file(_CSRC / "inject_decode.cpp", op_kind="hyper", rv0_safe=True, check_rvv=True)
        return self.from_file(_CSRC / "inject.cpp", op_kind="hyper")
