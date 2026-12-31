"""Typed XH2 schedules and compatibility conversion for DSL lowering."""

from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields


class ScheduleError(ValueError):
    """A rejected hardware schedule with a machine-readable explanation."""

    def __init__(self, code: str, message: str, constraint: str, next_action: str, **actual: object) -> None:
        super().__init__(message)
        self.code = code
        self.constraint = constraint
        self.next_action = next_action
        self.actual = actual

    def describe(self) -> dict:
        return dict(code=self.code, constraint=self.constraint, actual=self.actual, next_action=self.next_action)


def _validate(schedule: object) -> None:
    """Validate Python and JSON proposals against the same parameter domains."""
    for item in fields(schedule):
        value = getattr(schedule, item.name)
        if value is None and item.default is None:
            continue
        domain = item.metadata
        if "choices" in domain:
            valid = any(type(value) is type(option) and value == option for option in domain["choices"])
        else:
            valid = type(value) is int and domain["min"] <= value <= domain["max"] and value % domain["step"] == 0
        if not valid:
            raise ScheduleError(
                "PARAMETER_DOMAIN",
                f"{item.name}={value!r} is outside the allowed domain {dict(domain)}",
                item.name,
                "choose_allowed_value",
                value=value,
                domain=dict(domain),
            )


@dataclass(frozen=True)
class RvvSchedule:
    """Explicit RVV tile-chunk schedule for elementwise kernels."""

    chunk: int | None = field(default=None, metadata={"min": 32, "max": 32768, "step": 32})

    def __post_init__(self) -> None:
        _validate(self)

    def elements(self, total: int) -> int:
        """Number of FP16 elements staged per RVV tile iteration."""
        return self.chunk or min(32768, ((total + 255) // 256) * 32)


@dataclass(frozen=True)
class VpPipelineSchedule:
    """Use four VPs per tile and one or two SM buffers per tensor."""

    stripes: int = field(metadata={"min": 1, "max": 256, "step": 1, "multiple_of": "stages"})
    stages: int = field(default=2, metadata={"choices": (1, 2)})

    def __post_init__(self) -> None:
        _validate(self)
        if self.stripes % self.stages:
            raise ScheduleError(
                "PARAMETER_DOMAIN",
                f"stripes={self.stripes} is outside the allowed domain for stages={self.stages}",
                "stripes % stages == 0",
                "use_one_stage_or_even_stripes",
                stripes=self.stripes,
                stages=self.stages,
            )


@dataclass(frozen=True)
class RowSchedule:
    """Explicit schedule for row-reduction and normalization kernels."""

    batch: int | None = field(default=None, metadata={"choices": (4, 8, 16, 32)})
    force_rvv: bool = field(default=False, metadata={"choices": (False, True)})

    def __post_init__(self) -> None:
        _validate(self)
        if self.batch is not None and self.force_rvv:
            raise ValueError("batch and force_rvv cannot be combined")

    def resolve_batch(self, rows: int, width: int) -> int:
        """Mirror row::detail::batch_rows and validate explicit overrides."""
        if self.force_rvv:
            return 1
        for batch in (32, 16, 8, 4):
            if self.batch in (None, batch) and rows % (8 * batch) == 0 and width * 2 * batch <= 65536:
                return batch
        if self.batch is not None:
            raise ScheduleError(
                "ROW_BATCH",
                f"batch={self.batch} is invalid for shape {(1, rows, width)}",
                "rows % (8 * batch) == 0 and width * 2 * batch <= 65536",
                "reduce_batch_or_force_rvv",
                rows=rows,
                width=width,
                batch=self.batch,
            )
        return 1


@dataclass(frozen=True)
class ProjectionSchedule:
    """Explicit hardware packing VP count for two-core TE projections."""

    pack_vps: int | None = field(default=None, metadata={"choices": (2, 4)})

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class FfnSchedule:
    """Explicit scheduling knobs for two-core fused gated FFN kernels."""

    stripe: int | None = field(default=None, metadata={"min": 256, "max": 8192, "step": 256})
    gate_parts: int | None = field(default=None, metadata={"choices": (2, 4, 8)})
    down_parts: int | None = field(default=None, metadata={"choices": (2, 4, 8)})
    exchange: str = field(default="SM", metadata={"choices": ("SM", "GM")})
    prefetch: str | None = field(default=None, metadata={"choices": ("AfterGather", "BeforeGather", "BeforePack")})
    slots: str | None = field(default=None, metadata={"choices": ("Separate", "Reset", "Reuse")})
    pack_vps: int | None = field(default=None, metadata={"choices": (2, 4)})
    down_stripe: int | None = field(default=None, metadata={"min": 256, "max": 8192, "step": 256})

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class Schedule:
    """Unified compatibility schedule; choose an RVV chunk, VP4 stripe count, or TE packing VP count."""

    chunk: int | None = None
    pack_vps: int | None = None
    stripes: int | None = None

    def __post_init__(self) -> None:
        self.resolve()
        if sum(n is not None for n in (self.chunk, self.pack_vps, self.stripes)) > 1:
            raise ValueError("chunk, stripes and pack_vps cannot be combined")

    def resolve(self) -> RvvSchedule | VpPipelineSchedule | ProjectionSchedule | None:
        """Convert a non-empty compatibility schedule into its typed counterpart."""
        if self.chunk is not None:
            return RvvSchedule(self.chunk)
        if self.stripes is not None:
            return VpPipelineSchedule(self.stripes)
        if self.pack_vps is not None:
            return ProjectionSchedule(self.pack_vps)
        return None

    def elements(self, total: int) -> int:
        """Number of FP16 elements staged per RVV tile iteration."""
        return RvvSchedule(self.chunk).elements(total)


ScheduleSpec = Schedule | RvvSchedule | VpPipelineSchedule | RowSchedule | ProjectionSchedule | FfnSchedule


def normalize_schedule(schedule: object) -> ScheduleSpec:
    """Accept the legacy LinearSchedule without loading the operator catalog for ordinary schedules."""
    if isinstance(schedule, ScheduleSpec):
        return schedule

    from ..ops.linear import LinearSchedule

    if isinstance(schedule, LinearSchedule):
        return ProjectionSchedule(schedule.pack_vps)
    raise TypeError("expected a Schedule")


_ENGINES = {
    "vp4": VpPipelineSchedule,
    "rvv": RvvSchedule,
    "row": RowSchedule,
    "te": ProjectionSchedule,
    "ffn": FfnSchedule,
}


def schedule_dict(schedule: ScheduleSpec) -> dict:
    """Encode a schedule in a form accepted by both Plan.edit and the CLI."""
    if isinstance(schedule, Schedule):
        schedule = schedule.resolve()
        if schedule is None:
            return {"engine": "auto"}
    engine = next(name for name, cls in _ENGINES.items() if isinstance(schedule, cls))
    return dict(engine=engine, **asdict(schedule))


def schedule_schema(engines: tuple[str, ...]) -> dict:
    """List editable fields without implying they work for every shape."""
    return {
        engine: {
            item.name: dict(item.metadata) if item.default is MISSING else dict(item.metadata, default=item.default)
            for item in fields(_ENGINES[engine])
        }
        for engine in engines
    }


def parse_schedule(parameters: Mapping[str, object]) -> ScheduleSpec:
    """Decode an explicit schedule. Unknown fields never change an automatic choice silently."""
    if not isinstance(parameters, Mapping):
        raise ValueError("schedule must be a mapping")
    values = dict(parameters)
    engine = values.pop("engine", "auto")
    if engine == "auto" and not values:
        return Schedule()
    if not isinstance(engine, str) or engine not in _ENGINES:
        raise ValueError("use an explicit engine (vp4, rvv, row, te) with schedule parameters")
    try:
        return _ENGINES[engine](**values)
    except TypeError as exc:
        raise ValueError(f"invalid {engine} schedule: {exc}") from exc
