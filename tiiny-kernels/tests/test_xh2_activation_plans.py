"""Static plans for the direct RVV add and double-buffered gated activation."""

from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def kernel_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_add_respects_bank_boundary_and_in_place_output():
    from tiiny_kernels.ops.add import AddOp

    op = AddOp(2048, 128)
    kernel = op.build()
    assert not kernel.defines and kernel.generated_headers == (op.plan.config.as_tuple(),)
    assert kernel.sm_layout is op.sm_layout
    assert op.sm_layout.offset("left") == 0
    assert op.sm_layout.end("left") == op.sm_layout.offset("right") == 65536
    assert op.sm_layout.high_water == 2 * 65536
    assert not AddOp.supports(2050, 128)


@pytest.mark.parametrize(("rows", "blocks"), [(512, 4), (1024, 8)])
def test_swiglu_reuses_inputs_during_store_and_waits_before_product(rows, blocks):
    from tiiny_kernels.ops.ffn import SwiGLUOp
    from tiiny_kernels.xh2.execution import Issue, Wait

    op = SwiGLUOp(rows)
    kernel = op.build()
    assert not kernel.defines and kernel.generated_headers == (op.plan.config.as_tuple(),)
    assert kernel.execution is op.execution
    assert op.sm_layout.high_water == 6 * 448 * 1024
    assert op.execution.regions == op.sm_layout.to_resource_regions()
    events = op.execution.events
    issues = {event.name: i for i, event in enumerate(events) if isinstance(event, Issue)}
    assert len(issues) == 5 * blocks
    assert issues["store0"] < issues["gate2"] < events.index(Wait("store0")) < issues["multiply2"]
    with pytest.raises(ValueError, match="wait for store0 before issuing multiply2"):
        replace(op.execution, events=tuple(e for e in events if e != Wait("store0")))


def test_swiglu_samples_custom_table_once_for_descriptor_and_payload():
    from tiiny_kernels.ops.ffn import ActivationTable, SwiGLUOp

    samples = []

    def sample(x):
        samples.append(x)
        return x

    activation = ActivationTable("identity", tuple(range(-5, 6)), sample)
    op = SwiGLUOp(32, 128, activation)
    count = len(samples)
    assert count > 0
    first = op.build()
    assert first.lut == op.build().lut and first.spec == op.spec()
    assert len(samples) == count


def test_swiglu_checks_gm_extent_before_expanding_stripes():
    from tiiny_kernels.ops.ffn import SwiGLUOp

    with pytest.raises(ValueError, match="GM address range"):
        SwiGLUOp(1 << 32, 128)
