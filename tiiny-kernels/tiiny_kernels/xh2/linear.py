"""Static XH2 geometry for W4–W8 projections and W8 in-place epilogues."""

from dataclasses import dataclass, field
from itertools import pairwise

from . import signals
from .execution import Drain, ExecutionPlan, Issue, Wait
from .lut import ACTIVATION_PRESETS
from .resources import SM_LIMIT, SmAllocation, SmLayout, SmRegion
from .stream_gemm import BLOCK_COLUMNS, STEP_DEPTH, GemmStream


CORES = 2
TILES_PER_CORE = 4
STAGING_ROWS = 256
# PackInput stages whole 256-row tiles. RowOutput encodes rows / 4 - 1 in eight bits on even tiles.
SUPPORTED_ROWS = (256, 512, 768, 1024)
MACROS = 4
MACRO_FIELDS = 1152
# After W4 expansion, both formats use the same four-macro mantissa page in SM.
MANTISSA_PAGE_BYTES = MACROS * 18432
SLOT_BYTES = MANTISSA_PAGE_BYTES + MACROS * MACRO_FIELDS
ZERO_PAGE_BYTES = MANTISSA_PAGE_BYTES
RING_SLOTS = 3
FIELD_DMA_LIMIT = 1024 * 1024
# Odd tiles need a 32-byte offset inside the 14-bit row-copy buffer descriptor.
ROW_TRANSFER_LIMIT = 16380 * 16


def validate_w4_projection(name: str, depth: int) -> None:
    """Mirror the K steps of project_w4 for the two-macro W4–W8 kernels."""
    if type(depth) is not int or depth <= 0 or depth % 64:
        raise ValueError(f"{name} must be a positive multiple of 64, got {depth!r}")
    if depth > 4096:
        raise ValueError(f"{name}={depth} exceeds 4096 (four TE steps of 16 K-groups)")
    groups = depth // 64
    tail = groups % 16
    # step_groups() splits a 16+8 tail into 12+12. The scale-copy code has
    # a full 16-group layout and short layouts for at most two WB bands.
    if tail not in (0, 10, 11, 12) and not (tail == 8 and groups >= 24):
        raise ValueError(f"{name}={depth} (K-groups % 16 == {tail}) is unsupported by 64B-aligned 2-macro TE")


def validate_w4_hidden_size(hidden_size: int) -> None:
    if type(hidden_size) is not int or hidden_size <= 1024 or hidden_size % 256:
        raise ValueError(f"hidden_size must be a multiple of 256 > 1024, got {hidden_size!r}")
    validate_w4_projection("hidden_size", hidden_size)


def field_bytes(depth: int, columns: int) -> int:
    steps = (depth + STEP_DEPTH - 1) // STEP_DEPTH
    return (columns // BLOCK_COLUMNS) * steps * MACROS * MACRO_FIELDS


def weight_segments(depth: int, columns: int) -> tuple[tuple[str, int, int], ...]:
    """GM ranges for PackedWeights. Columns are per core, including for fused FFN projections."""
    mantissa = CORES * depth * columns
    fields = CORES * TILES_PER_CORE * field_bytes(depth, columns)
    return (
        ("mantissa", 0, mantissa),
        ("macro_fields", mantissa, fields),
        ("zero_page", mantissa + fields, ZERO_PAGE_BYTES),
    )


def weight_bytes(depth: int, columns: int) -> int:
    """Size of both cores' weight table in bytes, independent of the input row count."""
    _, offset, size = weight_segments(depth, columns)[-1]
    return offset + size


@dataclass(frozen=True)
class LinearLayout:
    """One tile's SM allocation and transfer geometry, given global input/output dimensions."""

    rows: int
    in_features: int
    out_features: int
    activation: str | None = None
    residual: bool = False
    drain_receiver: bool = False
    row_parts: int = field(init=False)
    sm: SmLayout = field(init=False)
    execution: ExecutionPlan = field(init=False, repr=False, compare=False)

    @property
    def output_phases(self) -> tuple[str, ...]:
        return (
            "project",
            *((self.activation,) if self.activation else ()),
            *(("residual",) if self.residual else ()),
            "store",
        )

    @property
    def completed_before(self) -> tuple[tuple[str, str], ...]:
        # PackInput::load ends in feature::sync. RowOutput waits for each incoming part.
        return tuple(pairwise(("pack", *self.output_phases)))

    @staticmethod
    def check_geometry(rows: int, in_features: int, out_features: int) -> None:
        """Validate the XH2 pack, projection and row-transfer geometries."""
        if type(rows) is not int or rows not in SUPPORTED_ROWS:
            raise ValueError("Linear requires 256, 512, 768 or 1024 rows")
        if (
            type(in_features) is not int
            or not STEP_DEPTH < in_features <= 7936
            or in_features % STEP_DEPTH not in (0, 256)
        ):
            raise ValueError("Expected a full or four-group initial K step within the input DMA limit")
        if type(out_features) is not int or out_features <= 0 or out_features % (CORES * BLOCK_COLUMNS):
            raise ValueError("Output width must be a positive multiple of 512")

    def __post_init__(self) -> None:
        self.check_geometry(self.rows, self.in_features, self.out_features)
        if self.activation not in (None, *ACTIVATION_PRESETS):
            raise ValueError(f"Unsupported Linear activation {self.activation!r}")
        if type(self.residual) is not bool:
            raise TypeError("residual must be a bool")
        if type(self.drain_receiver) is not bool or ((self.activation or self.residual) and not self.drain_receiver):
            raise ValueError("Linear activation or residual requires a receiving tile drain")
        columns = self.out_features // CORES
        output = self.rows * columns * 2 // TILES_PER_CORE
        parts = next((n for n in (2, 4, 8) if output // n <= ROW_TRANSFER_LIMIT), None)
        if parts is None:
            raise ValueError("Output exceeds the row transfer limit")

        # At M=256 the FP16 staging buffer is twice the size of the packed matrix.
        # RowOutput can reclaim the staging prefix after the last input chunk is packed.
        staging = STAGING_ROWS * self.in_features * 2 // TILES_PER_CORE
        packed = self.rows * self.in_features // TILES_PER_CORE
        input_base = max(staging, output)
        slots = input_base + packed
        temp = slots + RING_SLOTS * SLOT_BYTES
        temp_bytes = self.rows * BLOCK_COLUMNS
        fields = field_bytes(self.in_features, columns)
        if fields > FIELD_DMA_LIMIT or temp + temp_bytes + fields > SM_LIMIT:
            raise ValueError("Projection exceeds SM or field DMA capacity")
        regions = (
            SmAllocation("input_staging", 0, staging, phases=("pack",)),
            SmAllocation("output", 0, output, phases=self.output_phases),
            SmAllocation("packed_input", input_base, packed, phases=("pack", "project")),
            *(
                SmAllocation(f"slot{i}", slots + i * SLOT_BYTES, SLOT_BYTES, phases=("project",))
                for i in range(RING_SLOTS)
            ),
            SmAllocation("temp", temp, temp_bytes, phases=("project",)),
            SmAllocation("fields", temp + temp_bytes, fields, phases=("project",)),
        )
        if self.residual:
            regions += (SmAllocation("residual", input_base, output, phases=("residual",)),)
        sm = SmLayout(regions, completed_before=self.completed_before)
        object.__setattr__(self, "row_parts", parts)
        object.__setattr__(self, "sm", sm)
        stream = GemmStream("output", self.in_features, columns, parts)
        epilogue: tuple[Issue | Wait, ...] = ()
        if self.activation:
            epilogue += (
                Issue(self.activation, "nl", (signals.NL_ACTIVATE_DONE,), reads=("output",), writes=("output",)),
                Wait(self.activation),
            )
        if self.residual:
            epilogue += (
                Issue("load_residual", "load", (signals.REDUCE_LOAD_DONE,), writes=("residual",)),
                Wait("load_residual"),
                Issue(
                    "add_residual",
                    "vp",
                    tuple(range(signals.VECTOR_REDUCE_BASE, signals.VECTOR_REDUCE_BASE + 4)),
                    reads=("output", "residual"),
                    writes=("output",),
                ),
                Wait("add_residual"),
            )
        events = (
            *stream.prime(),
            *stream.compute(),
            *stream.drain(),
            *((Drain(),) if self.drain_receiver else ()),
            *epilogue,
            Issue("store", "store", (signals.STORE_DONE,), reads=("output",)),
            Wait("store"),
        )
        scope = f"linear.{'_'.join(self.output_phases)}.tile3"
        object.__setattr__(self, "execution", ExecutionPlan.from_layout(sm, events, scope=scope))

    @property
    def sm_regions(self) -> tuple[SmRegion, ...]:
        return self.execution.regions

    @property
    def packed_input_offset(self) -> int:
        return self.sm.offset("packed_input")

    @property
    def sm_bytes_per_tile(self) -> int:
        return self.sm.high_water

    @property
    def weight_bytes(self) -> int:
        return weight_bytes(self.in_features, self.out_features // CORES)

    def describe(self) -> dict:
        return dict(
            weight_bytes=self.weight_bytes,
            **self.sm.describe(),
            execution=self.execution.summary(),
            drain_receiver=self.drain_receiver,
            row_parts=self.row_parts,
            tile_count=CORES * TILES_PER_CORE,
            instructions=None,
            signals=None,
        )
