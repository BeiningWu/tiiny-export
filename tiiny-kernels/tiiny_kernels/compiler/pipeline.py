"""Plan the disjoint tensor slots, VP instructions and synchronization in tiiny/pipeline.h."""

from dataclasses import asdict, dataclass, field

from ..xh2 import signals
from ..xh2.execution import ExecutionPlan, Issue, Wait
from ..xh2.resources import SM_LIMIT, SmAllocation, SmLayout
from .frontend import Program
from .schedules import ScheduleError, VpPipelineSchedule


@dataclass(frozen=True)
class VpInstruction:
    """One instruction per VP, with local tensor slots as operands."""

    node: int
    op: str
    dst: int
    src: tuple[int, ...]
    scalar: float | None = None


@dataclass(frozen=True)
class Pipeline:
    elements: int
    inputs: int
    slots: int
    schedule: VpPipelineSchedule
    instructions: tuple[VpInstruction, ...]
    sm: SmLayout = field(init=False, repr=False, compare=False)
    execution: ExecutionPlan = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.stripe_bytes > 448 * 1024 or self.sm_bytes > SM_LIMIT:
            raise ScheduleError(
                "VP_CAPACITY",
                "VP pipeline exceeds stripe or SM capacity. Increase stripes",
                "stripe_bytes <= 458752 and sm_bytes_per_tile <= 4194304",
                "increase_stripes_or_use_rvv",
                stripe_bytes=self.stripe_bytes,
                sm_bytes_per_tile=self.sm_bytes,
            )
        banks = tuple(tuple(f"bank{b}.slot{i}" for i in range(self.slots)) for b in range(self.schedule.stages))
        sm = SmLayout(
            tuple(
                SmAllocation(name, (bank * self.slots + i) * self.stripe_bytes, self.stripe_bytes)
                for bank, slots in enumerate(banks)
                for i, name in enumerate(slots)
            )
        )
        object.__setattr__(self, "sm", sm)
        object.__setattr__(self, "execution", self._execution(banks))

    @property
    def stripe_bytes(self) -> int:
        return self.elements // (4 * self.schedule.stripes)

    @property
    def sm_bytes(self) -> int:
        return self.schedule.stages * self.slots * self.stripe_bytes

    def _execution(self, banks: tuple[tuple[str, ...], ...]) -> ExecutionPlan:
        """Mirror Pipeline::run and step, including the input refill before the store wait."""
        stages, stripes = self.schedule.stages, self.schedule.stripes

        def load(i: int) -> Issue:
            bank = i % stages
            base = signals.PIPELINE_LOAD_BASE + bank * self.inputs
            return Issue(f"load{i}", "load", tuple(range(base, base + self.inputs)), writes=banks[bank][: self.inputs])

        vp_done = tuple(signals.VECTOR_REDUCE_BASE + lane for lane in range(4))
        events: list[Issue | Wait] = [load(0)]
        for i in range(stripes):
            bank = i % stages
            slots = banks[bank]
            if stages == 1 and i:
                events.append(load(i))
            events.append(Wait(f"load{i}"))
            if stages == 2 and i + 1 < stripes:
                events.append(load(i + 1))
            if i >= stages:
                events.append(Wait(f"store{i - stages}"))
            events.append(Issue(f"vp{i}", "vp", vp_done, reads=slots[: self.inputs], writes=slots[self.inputs :]))
            events.append(Wait(f"vp{i}"))
            events.append(Issue(f"store{i}", "store", (signals.PIPELINE_STORE_BASE + bank,), reads=(slots[-1],)))
        events.extend(Wait(f"store{i}") for i in range(stripes - stages, stripes))
        return ExecutionPlan.from_layout(self.sm, events, scope="vp.pipeline.tile")

    def describe(self) -> dict:
        stripes = self.schedule.stripes
        stages = self.schedule.stages
        return dict(
            stripe_bytes=self.stripe_bytes,
            slots_per_stage=self.slots,
            sm_bytes_per_tile=self.sm.high_water,
            sm_limit_bytes=self.sm.limit_bytes,
            execution=self.execution.summary(),
            sm_offsets_bytes=[
                [self.sm.offset(f"bank{stage}.slot{i}") for i in range(self.slots)] for stage in range(stages)
            ],
            input_slots=list(range(self.inputs)),
            output_slot=self.slots - 1,
            tile_count=8,
            load_commands=8 * stripes * self.inputs,
            store_commands=8 * stripes,
            instructions=[asdict(op) for op in self.instructions],
            waits=dict(
                before_compute=["load", "previous_store_on_bank_reuse"], before_store=["vp0", "vp1", "vp2", "vp3"]
            ),
            prefetch=stages == 2,
        )


def plan_pipeline(program: Program, total: int, schedule: VpPipelineSchedule) -> Pipeline:
    """Assign each live tensor a private slot, with the final result in the last slot."""
    if len(program.results) != 1:
        raise ScheduleError(
            "VP_OUTPUT_COUNT",
            "VP pipeline requires one result",
            "outputs == 1",
            "use_rvv",
            outputs=len(program.results),
        )
    divisor = 1024 * schedule.stripes
    if total % divisor:
        raise ScheduleError(
            "VP_STRIPE_ALIGNMENT",
            "VP pipeline requires a whole 256-byte stripe per tile",
            "elements % (1024 * stripes) == 0",
            "reduce_stripes_or_use_rvv",
            elements=total,
            stripes=schedule.stripes,
            divisor=divisor,
        )
    arity = len(program.names)
    slots = {i: i for i in range(arity)}
    instructions = []
    for i in program.live():
        expr = program.nodes[i]
        if expr.op in ("input", "splat"):
            continue
        if expr.op not in ("add", "sub", "mul"):
            raise ScheduleError(
                "VP_OPERATION",
                f"VP pipeline does not support {expr.op}. Omit stripes to use the RVV schedule",
                "op in (add, sub, mul)",
                "use_rvv",
                node=i,
                op=expr.op,
                line=expr.line,
            )
        a, b = expr.args
        dst = len(slots)
        if a in slots and b in slots:
            instructions.append(VpInstruction(i, expr.op, dst, (slots[a], slots[b])))
        elif a not in slots and b in slots and expr.op == "sub":
            value = program.nodes[a].value
            instructions.append(VpInstruction(i, "scale", dst, (slots[b],), -1.0))
            if value != 0.0:
                instructions.append(VpInstruction(i, "shift", dst, (dst,), value))
        else:
            if a not in slots and expr.op != "sub":
                a, b = b, a
            if a not in slots:
                raise ValueError("VP pipeline requires a tensor operand")
            op = "scale" if expr.op == "mul" else "shift"
            value = program.nodes[b].value
            if expr.op == "sub":
                value = -value
            instructions.append(VpInstruction(i, op, dst, (slots[a],), value))
        slots[i] = dst
    if not instructions:
        raise ValueError("VP pipeline requires at least one vector operation")
    return Pipeline(total, arity, len(slots), schedule, tuple(instructions))
