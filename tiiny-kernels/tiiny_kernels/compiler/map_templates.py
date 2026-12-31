"""XH2 entry templates for register maps, tiled RVV kernels and VP pipelines."""

from . import cpp
from .frontend import Program
from .pipeline import Pipeline, VpInstruction


def rvv_map(program: Program, total: int, chunk: int) -> cpp.KernelSource:
    (result,) = program.results
    body = cpp.template(
        """
        tiiny::map<$total, $chunk>(ctx, []($args) {
            $compute
            return v$result;
        });
        """,
        total=total,
        chunk=chunk,
        args=", ".join(f"auto v{i}" for i in range(len(program.names))),
        compute=cpp.vectors(program, program.results),
        result=result,
    )
    return cpp.KernelSource("kernel.h", body)


def rvv_tiles(program: Program, total: int, chunk: int, lookup: int | None) -> cpp.KernelSource:
    """Compute all results before their stores overwrite any input bank."""
    prepare = load = ()
    available = ()
    if lookup is not None:
        (operand,) = program.nodes[lookup].args
        inputs = cpp.vectors(program, (operand,), load_inputs=True)
        prepare = cpp.template(
            """
            constexpr size_t TEMP_BANK = 4 * tiiny::bank_bytes;
            $fill
            $apply
            """,
            fill=cpp.fill_bank("bytes", "TEMP_BANK", inputs, operand),
            apply=cpp.statement("tiiny::nl::apply(ctx, TEMP_BANK, bytes);", node=lookup),
        )
        load = cpp.statement(f"const tiiny::vec::Half v{lookup} = tiiny::vec::read(TEMP_BANK + offset);")
        available = (lookup,)

    compute = cpp.vectors(program, program.results, load_inputs=True, available=available)
    stores = tuple(
        (f"tiiny::vec::write({bank} * tiiny::bank_bytes + offset, v{result});", None)
        for bank, result in enumerate(program.results)
    )
    body = cpp.template(
        """
        tiiny::tiles<$total, $chunk, $inputs, $outputs, $table>(ctx, [&](size_t bytes) {
            $prepare
            $evaluate
        });
        """,
        total=total,
        chunk=chunk,
        inputs=len(program.names),
        outputs=len(program.results),
        table="true" if lookup is not None else "false",
        prepare=prepare,
        evaluate=cpp.vector_loop("bytes", load + compute + stores),
    )
    return cpp.KernelSource("tile.h", body)


def _vp_instruction(op: VpInstruction) -> cpp.Line:
    slots = ", ".join(map(str, (op.dst, *op.src)))
    scalar = "" if op.scalar is None else f"{op.scalar}f"
    return f"vp.template {op.op}<{slots}>({scalar});", op.node


def vp_pipeline(plan: Pipeline) -> cpp.KernelSource:
    body = cpp.template(
        """
        using Pipeline = tiiny::vp::Pipeline<{
            .elements = $elements,
            .stripes = $stripes,
            .inputs = $inputs,
            .slots = $slots,
            .stages = $stages,
        }>;
        Pipeline::run(ctx, [](auto vp) {
            $instructions
        });
        """,
        elements=plan.elements,
        stripes=plan.schedule.stripes,
        inputs=plan.inputs,
        slots=plan.slots,
        stages=plan.schedule.stages,
        instructions=tuple(_vp_instruction(op) for op in plan.instructions),
    )
    return cpp.KernelSource("pipeline.h", body)
