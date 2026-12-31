"""Compose a two-core streaming projection and an optional SM epilogue in Python."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ...recipe import Kernel
from ...spec import KernelSpecV2
from ...xh2.lut import preset_table
from .projection import Projection


if TYPE_CHECKING:
    from .plan import LinearPlan


def build_base(
    op: Projection,
    spec: KernelSpecV2,
    *,
    projection_node: int | None = None,
    activation_node: int | None = None,
    residual_node: int | None = None,
    input_index: int = 0,
    residual_index: int | None = None,
) -> Kernel:
    """Validate a caller-supplied ABI before composing the projection."""
    from .plan import LinearPlan

    if op.implementation != "base" or len(spec.weights) != 1:
        raise ValueError("Linear entry and planned ABI disagree")
    plan = LinearPlan(op, spec.name, spec.weights[0][0], input_index, residual_index)
    if plan.spec() != spec:
        raise ValueError("Linear entry and planned ABI disagree")
    return emit_base(
        plan, projection_node=projection_node, activation_node=activation_node, residual_node=residual_node
    )


def emit_base(
    linear: LinearPlan, *, projection_node: int | None, activation_node: int | None, residual_node: int | None
) -> Kernel:
    """Render only the selected stages. All geometry and slots come from the plan header."""
    from ...compiler import cpp

    op = linear.op
    lut = None
    headers = prepare = epilogue = residual_stmt = ()
    if op.activation:
        lut = preset_table(op.activation)[0]
        headers = cpp.template(
            """
            #include <tiiny/xh2/core/lookup.h>
            #include <tiiny/xh2/core/nl_table.h>
            """
        )
        # NL table load reuses the first pack VP's signal after Input::load has drained.
        prepare = cpp.template(
            """
            tiiny::nl::loadTable(ctx);
            tiiny::sync::wait(tiiny::signals::kNlTableDone);
            """
        )
        epilogue = cpp.statement(
            "tiiny::nl::applyInPlace(Sm::output / 16, Tile::OUTPUT_LINES, tiiny::signals::kNlActivateDone);",
            node=activation_node,
        ) + cpp.statement("tiiny::sync::wait(tiiny::signals::kNlActivateDone);")
    if op.residual:
        residual_stmt = cpp.statement(
            "Tile::add_residual(ctx, ctx.variableMemSpaces[Slots::Residual]);", node=residual_node
        )

    entry = cpp.template(
        """
        #include "linear_config_gen.h"
        #include "linear_tile.h"
        $headers

        TK_KERNEL() {
            if (ctx.hartId % 4 || !tiiny::feature::packSupported(ctx)) {
                return;
            }
            using Config = tiiny::linear::gen::Config;
            using Slots = Config::PortSlots;
            using Sm = Config::Sm;
            using Tile = tiiny::linear::Tile<Config>;
            static_assert(TIINY_NCORE == 2 && TIINY_NUM_WEIGHTS == 1 && TIINY_NUM_OUTPUTS == 1);
            const uint64_t weights = ctx.variableMemSpaces[Slots::Weight];
            Tile::Input::load<Config::Rows>(ctx, ctx.variableMemSpaces[Slots::Hidden]);
            Tile::Projection::initialize(ctx, Tile::Weights::zeros(weights));
            $prepare
            $project
            // Peer row transfers signal their senders. Drain the receiving tile before consuming output.
            barrier::rvWaitForAllCmd(ctx);
            $epilogue
            $residual
            Tile::store(ctx, ctx.variableMemSpaces[Slots::Output]);
        }
        """,
        headers=headers,
        prepare=prepare,
        project=cpp.statement(
            "Tile::Projection::project(ctx, Tile::Weights::at(ctx, weights), Sm::output / 16);", node=projection_node
        ),
        epilogue=epilogue,
        residual=residual_stmt,
    )
    source, locations = cpp.render(entry)
    return linear.plan.from_source(
        source,
        op_kind="linear",
        lut=lut,
        include_dirs=(Path(__file__).with_name("csrc"),),
        rv0_safe=True,
        source_map=locations,
    )
