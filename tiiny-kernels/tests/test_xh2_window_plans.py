"""Window storage lifetimes, ABI isolation and support-object specialization."""

from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def kernel_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_window_lifetimes_and_paired_residency():
    from tiiny_kernels.ops.attention.window_plan import window_layout
    from tiiny_kernels.xh2.resources import SmConflict

    layout = window_layout(split_kv=True, scan_capacity=4096)
    assert layout.offset("Matrix") == layout.offset("ZeroTail") == layout.offset("MaskScan") == 0
    assert ("tail_zero", "scan_mask") in layout.completed_before
    assert ("scan_mask", "probability") in layout.completed_before
    assert layout.offset("FirstKey") == layout.offset("GatheredValue") == 0x280000
    assert layout.end("StagedValue") == layout.offset("StagedKeyTail")
    assert layout.end("StagedKeyTail") == layout.offset("PairedMask")
    assert layout.end("FirstOutput") == layout.offset("Query") == 0x338000
    assert layout.end("Query") == layout.offset("FirstQuery")
    assert layout.high_water == 0x3B8000
    layout.validate_lifetimes()
    for edge in layout.completed_before:
        missing = tuple(e for e in layout.completed_before if e != edge)
        with pytest.raises(SmConflict):
            replace(layout, completed_before=missing).validate_lifetimes()

    # The left output DMA can still be pending when the right output is produced.
    regions = tuple(
        replace(r, offset=layout.offset("FirstOutput")) if r.name == "SecondOutput" else r for r in layout.regions
    )
    with pytest.raises(SmConflict, match="FirstOutput.*SecondOutput"):
        replace(layout, regions=regions).validate_lifetimes()


def test_window_mask_scan_uses_the_largest_live_segment():
    from tiiny_kernels.ops.attention.sparse import SparseAttentionOp, SplitKvSparseAttentionOp
    from tiiny_kernels.ops.attention.tiled import TiledAttentionOp

    single = TiledAttentionOp(heads=8, single=True, short_tail=False)
    assert "MaskScan" not in {r.name for r in single.sm_layout.regions}
    for op, rows in (
        (TiledAttentionOp(capacity=2048, q_capacity=128), 2048),
        (TiledAttentionOp(capacity=131072), 131072),
        (SparseAttentionOp(capacity=3072), 3072),
        (TiledAttentionOp(q_capacity=128, prefix_capacity=4096, capacity=1024), 4096),
        (SplitKvSparseAttentionOp(prefix_capacity=1024, cur_capacity=4096), 4096),
    ):
        assert op.sm_layout.offset("MaskScan") == 0
        assert op.sm_layout.end("MaskScan") == 2 * rows
        assert ("scan_mask", "probability") in op.sm_layout.completed_before


def test_window_entry_does_not_specialize_shared_blocks():
    from tiiny_kernels.ops.attention.sparse import SparseAttentionOp, SplitKvSparseAttentionOp
    from tiiny_kernels.ops.attention.tiled import TiledAttentionOp
    from tiiny_kernels.ops.attention.tiled.archive import tiled_units

    dense = TiledAttentionOp(heads=8, capacity=2048).build()
    sparse = SparseAttentionOp(heads=16, capacity=2048, score_scale=0.5).build()
    rect = TiledAttentionOp(heads=32, capacity=2048, q_capacity=128, short_tail=False).build()
    assert dense.translation_units[1:] == sparse.translation_units[1:] == rect.translation_units[1:]
    assert dense.translation_units[1:] == tiled_units(capacity=2048)
    assert dense.translation_units[1:] != tiled_units(capacity=4096)

    split = TiledAttentionOp(heads=16, kv_heads=4, q_capacity=128, prefix_capacity=2048, capacity=4096).build()
    routed = SplitKvSparseAttentionOp(heads=32, kv_heads=8, q_capacity=1024, prefix_capacity=4096, cur_capacity=1024)
    assert split.translation_units[1:] == routed.build().translation_units[1:]
    assert split.translation_units[1:] != tiled_units(capacity=4096, split_kv=True, gqa_group=1)
    for kernel in (dense, sparse, rect, split, routed.build()):
        entry, *blocks = kernel.translation_units
        assert len(blocks) == 15
        assert all(not name.startswith("ATTENTION_") for name, _ in entry.defines)
        assert "PortSlots" in dict(entry.generated_headers)["window_config_gen.h"]
        for block in blocks:
            header = dict(block.generated_headers)["window_config_gen.h"]
            assert "PortSlots" not in header and "TIINY_ENTRY" not in header
            assert "QueryLength" not in header and "ScoreScale" not in header
            assert set(dict(block.defines)) <= {"SPLIT_KV"}


@pytest.mark.parametrize("score_scale", [None, 0, -1, True, 1e-100, 1e100, float("nan"), float("inf")])
def test_sparse_score_scale_must_be_a_finite_positive_constant(score_scale):
    from tiiny_kernels.ops.attention.sparse import SparseAttentionOp, SplitKvSparseAttentionOp

    for op in (SparseAttentionOp, SplitKvSparseAttentionOp):
        with pytest.raises(ValueError, match="score_scale"):
            op(score_scale=score_scale)


def test_split_windows_require_complete_per_core_groups_only_for_sparse_and_gqa4():
    from tiiny_kernels.ops.attention.sparse import SparseAttentionOp, SplitKvSparseAttentionOp
    from tiiny_kernels.ops.attention.tiled import TiledAttentionOp

    with pytest.raises(ValueError, match="multiple of 8"):
        SplitKvSparseAttentionOp(heads=12)
    with pytest.raises(ValueError, match="multiple of 8"):
        SparseAttentionOp(heads=12)
    with pytest.raises(ValueError, match="multiple of 8"):
        TiledAttentionOp(heads=12, kv_heads=3, q_capacity=128, capacity=1024, prefix_capacity=1024)
    for heads in range(8, 57, 2):
        for shape in ({}, {"q_capacity": 128}, {"q_capacity": 128, "prefix_capacity": 1024}):
            op = TiledAttentionOp(heads=heads, capacity=1024, **shape)
            assert op.spec().output.shape[1] == heads
