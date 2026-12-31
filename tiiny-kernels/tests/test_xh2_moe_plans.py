"""Check dynamic MoE storage, the static ABI and the handoff between routing and shared experts."""

from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture
def moe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tiiny_kernels.ops import moe

    return moe


def test_named_moe_abi_and_generated_entry(moe):
    from tiiny_kernels.kernel_op import PlannedKernelOp, as_kernel

    for op in (
        moe.SmallExpertOp(9, 128),
        moe.ExpertOp(128, 255, full_k=True),
        moe.SmallBatchMoEOp(4, wb_order=True),
        moe.PrefillMoEOp(4096, schedule="grouped"),
    ):
        assert isinstance(op, PlannedKernelOp)
        kernel = as_kernel(op)
        plan = op.plan
        assert plan is op.plan and plan.spec is op.spec()
        assert kernel.sm_layout is op.sm_layout is plan.config.sm
        assert kernel.generated_headers == (plan.config.as_tuple(),)
        assert not kernel.defines
        assert plan.weight_layouts == tuple((w.role, w) for w in op.weight_layouts)
        assert plan.slots.slot("Output") == plan.spec.output_slot
        assert plan.slots.slot("Gate") == len(plan.spec.inputs)
        if plan.spec.workspaces:
            assert plan.slots.slot("SharedGate") == 5
            assert plan.slots.slot("Workspace") == 8
            assert any("TIINY_WORKSPACE_SLOT" in check for check in plan.config.abi_checks)
        assert "TK_KERNEL()" in kernel.source


def test_expert_retires_inputs_before_down(moe):
    from tiiny_kernels.xh2.resources import SmConflict

    sm = moe.ExpertOp(256, 0).sm_layout
    assert sm.high_water == 704 * 1024
    assert sm.offset("w4.output") < sm.offset("w4.input") < sm.end("w4.output")
    assert sm.offset("w4.up") == sm.offset("w4.product")
    with pytest.raises(SmConflict):
        sm.validate_lifetimes(completed_before=(("input", "project"), ("project", "pack")))


@pytest.mark.parametrize("live", ("w4.bias", "w4.input"))
def test_standalone_packing_requires_disjoint_fp16_input(moe, live):
    from tiiny_kernels.xh2.resources import SmConflict

    sm = moe.SmallExpertOp(1, 0).sm_layout
    moved = tuple(replace(r, offset=sm.offset(live)) if r.name == "raw" else r for r in sm.regions)
    with pytest.raises(SmConflict, match=f"raw and {live}"):
        replace(sm, regions=moved).validate_lifetimes()


@pytest.mark.parametrize("rows", (1, 2, 4, 8, 16))
def test_decode_keeps_packed_input_until_shared_product(moe, rows):
    from tiiny_kernels.xh2.resources import SmConflict

    sm = moe.SmallBatchMoEOp(rows).sm_layout
    assert sm.high_water == sm.end("peer") == 2 * 1024 * 1024 + 1536 * rows
    assert sm.offset("packed") == sm.offset("product")
    assert sm.end("packed") == sm.offset("peer")
    assert "w4.input_fields" not in sm.to_dict()
    wb = moe.SmallBatchMoEOp(rows, wb_order=True).sm_layout
    plain = moe.SmallBatchMoEOp(rows, wb_order=True, prefetch=False).sm_layout
    assert plain.high_water == plain.end("w4.input_fields") == 4018 * 1024
    assert wb.end("w4.input_fields") == wb.offset("w4.up_fields")
    assert wb.end("w4.up_fields") == wb.offset("w4.input_exponents")
    assert wb.end("w4.input_exponents") == wb.offset("w4.input_significands")
    assert wb.high_water == wb.end("w4.input_significands") == 4060 * 1024 + 256
    slots = 2 if rows == 1 else 4
    slot_bytes = wb.end("w4.slot0") - wb.offset("w4.slot0")
    assert wb.end("shared.down_weights") - wb.offset("shared.down_weights") == slots * slot_bytes
    assert plain.end("shared.down_weights") - plain.offset("shared.down_weights") == 4 * slot_bytes
    assert wb.end("w4.params") == wb.offset("w4.down_fields")
    assert wb.end("w4.down_fields") == wb.offset("w4.gate")
    with pytest.raises(SmConflict):
        wb.validate_lifetimes(completed_before=wb.completed_before[:-1])


def test_decode_protects_down_output_during_scale_prefetch(moe):
    from tiiny_kernels.xh2.resources import SmConflict

    sm = moe.SmallBatchMoEOp(1, wb_order=True).sm_layout
    # While Down runs, the next Gate/Up scales are already being loaded.
    moved = tuple(
        replace(r, offset=sm.offset("w4.output")) if r.name == "w4.input_exponents" else r for r in sm.regions
    )
    with pytest.raises(SmConflict, match="w4.input_exponents and w4.output"):
        replace(sm, regions=moved).validate_lifetimes()


@pytest.mark.parametrize(("stripes", "kib"), [(1, 1636.5), (2, 1636.5), (4, 2496), (8, 3840), (16, 4000)])
def test_prefill_window_and_shared_weights(moe, stripes, kib):
    sm = moe.PrefillMoEOp(4096, stripes).sm_layout
    assert sm.high_water == kib * 1024
    assert sm.offset("window.input") == sm.end("w4.output")
    assert sm.offset("window.accum") == sm.end("window.input")
    assert sm.offset("window.probs") == sm.end("window.accum")
    assert sm.offset("shared.product") == sm.offset("shared.down")
    assert sm.end("shared.down_weights") - sm.offset("shared.gate_weights") == 612 * 1024


def test_grouped_prefill_protects_the_last_page_and_score_lines(moe):
    from tiiny_kernels.xh2.resources import SmConflict

    sm = moe.PrefillMoEOp(4096, schedule="grouped").sm_layout
    assert sm.end("w4.params") == sm.offset("w4.down_fields")
    assert sm.end("w4.slot2") <= sm.offset("scores") < sm.end("scores") == sm.offset("w4.bias")
    assert sm.end("window.probs") == sm.offset("w4.input_fields")
    changed = tuple(replace(r, size=r.size + 64) if r.name == "window.probs" else r for r in sm.regions)
    with pytest.raises(SmConflict, match="window.probs and w4.input_fields"):
        replace(sm, regions=changed).validate_lifetimes()
