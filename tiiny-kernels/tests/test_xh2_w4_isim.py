"""Exercise W4 cache appends, VP synchronization and short-step MoE on diagnostic ISIM."""

import ctypes
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import tiiny_kernels as tk
from tiiny_kernels.ops.attention.fused_w4 import FusedW4AttentionOp, FusedW4AttnProblem
from tiiny_kernels.ops.ffn.w4 import GenericW4MlpOp, W4MlpProblem
from tiiny_kernels.xh2 import SimOptions, find_isim_lib, sdk, simulate
from tiiny_kernels.xh2.isim_runtime import library_info
from tiiny_kernels.xh2.weights import pack_logical_weight


@pytest.fixture(scope="module")
def strict_isim():
    try:
        _, features = library_info(ctypes.CDLL(str(find_isim_lib())))
        compiler = Path(sdk.tool_path("hdplc++"))
    except (OSError, RuntimeError, ImportError):
        pytest.skip("Requires HDPL and diagnostic ISIM")
    if not compiler.is_file() or "check_sm_hazard" not in features:
        pytest.skip("Requires HDPL and diagnostic ISIM")
    return SimOptions(check_sm_hazard=2)


@pytest.mark.parametrize("rows", [5, 6, 7, 8, 13])
def test_w4_norm_drains_all_vps_before_partial_exchange(tmp_path, strict_isim, rows):
    op = GenericW4MlpOp(W4MlpProblem(rows, 2048, 2048, fuse_norm=True, add_residual=True))
    spec = op.spec()
    # Zero projections leave only the residual, but every tile still runs
    # the dot products, SM2SM partial exchange and the WB staging ring.
    x = np.random.default_rng(rows).normal(size=spec.inputs[0].shape).astype(np.float16)
    weights = {name: np.zeros(port.shape, port.dtype) for name, port in spec.weights}
    weights["norm_weight"].fill(1)
    result = simulate(op, (x,), weights=weights, cache=tmp_path, options=strict_isim)
    assert result.returncode == 0, result.format_report()
    np.testing.assert_array_equal(result.outputs[0], x)


def test_decode_softmax_preserves_selected_probabilities_under_shifts(tmp_path, strict_isim):
    # Test the actual selected-logit routine without materializing the expert weights.
    source = """
#include "small_softmax.h"

TK_KERNEL() {
    using namespace tiiny;
    if (ctx.tileId || ctx.hartId % 4) {
        return;
    }
    constexpr unsigned ROWS = 64;
    constexpr unsigned BYTES = ROWS * 64;
    dma::load(ctx, 0, 0, 0, BYTES, signals::kInputLoadDone);
    sync::wait(signals::kInputLoadDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    for (unsigned i = 0; i < ROWS; ++i) {
        const auto p = moe::small::probabilities(vec::read(i * 64));
        __riscv_vse16_v_f16m1(reinterpret_cast<float16_t *>(i * 64), p, moe::RoutingLayout::TOP_K);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    dma::store_blocking(ctx, TIINY_OUTPUT_SLOT, 0, 0, BYTES, signals::kStoreDone);
}
"""
    port = tk.Port((1, 64, 32), "32C", (1, 1, 32))
    spec = tk.KernelSpecV2(name="decode_probs", inputs=(port,), outputs=(port,), ncore=1)
    moe = Path(tk.__file__).parent / "ops" / "moe"
    probe = tk.Kernel.from_spec(spec, source, include_dirs=(moe / "csrc", moe), check_rvv=True)
    x = np.zeros(port.shape, np.float16)
    selected = x[0, :, :8]
    selected[:] = np.random.default_rng(37).uniform(-20, 20, selected.shape)
    selected[0] = -np.arange(1, 9) * 0.25
    selected[1] = selected[0] + 11
    selected[2] = selected[0] - 32
    selected[3] = 65504
    selected[4] = -65504
    selected[5] = [-65504, 65504, -1, 2, 5, -6, -8, -10]
    selected[6] = [0, -1, -10, -12, -15, -16, -17, -18]
    result = simulate(probe, (x,), cache=tmp_path, options=strict_isim)
    assert result.returncode == 0, result.format_report()
    got = result.outputs[0][0, :, :8].astype(np.float32)
    logits = selected.astype(np.float32)
    expected = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.isfinite(got).all() and (got >= 0).all()
    np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=0.0015)
    np.testing.assert_allclose(got, expected, rtol=0.005, atol=2e-6)
    np.testing.assert_array_equal(got[0], got[1])
    np.testing.assert_array_equal(got[0], got[2])


# Feed the production append path distinct per-core and per-tile K/V values without running projections.
_APPEND = """
#include <tiiny/kernel.h>
#include "fused_w4_attn_config_gen.h"
#include "kv_cache.h"

TK_KERNEL() {
    using namespace tiiny;
    using namespace tiiny::attn::fused_w4;
    using Config = gen::Config;
    using A      = AttnGeom<Config>;
    using Slots  = Config::PortSlots;
    if (ctx.hartId % 4) {
        return;
    }
    const auto *ports      = ctx.variableMemSpaces;
    const unsigned valid   = readScalarInGm(ctx, device::GM_MEMSPACE_START + Slots::Valid, 4, 0, false);
    const unsigned current = readScalarInGm(ctx, device::GM_MEMSPACE_START + Slots::Current, 4, 0, false);
    constexpr unsigned SIZE = A::ROWS * A::KV_ROW_W * 16;
    static_assert(16 * SIZE <= A::ROWS * A::HIDDEN * 2);
    using Load = cmd::LoadCmd<cmd::LinearDma<SIZE>>;
    const uint64_t src = ports[Slots::Hidden] + SIZE * (4 * ctx.coreId + ctx.tileId);
    Load::issue(ctx, src, Config::Sm::k_buf / 16, done::KV_IO);
    sync::wait(done::KV_IO);
    Load::issue(ctx, src + 8 * SIZE, Config::Sm::v_buf / 16, done::KV_IO);
    sync::wait(done::KV_IO);
    fence4(ctx);
    append_kv_dispatch<Config>(ctx, ports[Slots::KCache], ports[Slots::VCache], valid, current);
}
"""


@pytest.mark.parametrize(("depth", "packed"), [(128, True), (128, False), (256, False)])
def test_attention_appends_match_original_fp16_history(tmp_path, strict_isim, depth, packed):
    if packed:
        pack = pytest.importorskip("tcim.test_utils.bfp").cast_fp_data_to_act_hmfp_data
    kv = np.random.default_rng(21).standard_normal((2, 4, 512, depth)).astype(np.float16)
    kv[:, :, 23:39] *= 0.001
    kv[:, :, 40:42] *= 27
    caches = list(np.full((2, 1, 4, 512, depth), -22, "i1" if packed else "f2"))
    if packed:
        caches.append(np.full((1, 4, 64, depth), np.nan, "f2"))
    past = 0
    for bucket, count in ((256, 17), (1, 1), (1, 1), (256, 44), (1, 1), (1, 1), (256, 256), (256, 190), (1, 1)):
        problem = FusedW4AttnProblem(
            bucket, 512, 2048, 4096 // depth, 4, depth, cache_hmfp=packed, sliding_window=256 if depth == 256 else 0
        )
        kernel = replace(FusedW4AttentionOp(problem).build(), source=_APPEND)
        spec = kernel.spec
        args = [np.zeros(p.shape, p.dtype) for p in spec.inputs]
        end = past + count
        # The unused input rows and the stale FP16 suffix must never participate in the new group's exponent.
        chunk = np.full((2, 4, bucket, depth), np.nan, "f2")
        chunk[:, :, :count] = kv[:, :, past:end]
        tiles = chunk.reshape(2, 2, 2, bucket, depth // 128, 4, 32).transpose(0, 1, 5, 3, 2, 4, 6)
        args[0].reshape(-1)[: tiles.size] = tiles.ravel()
        args[1 : 1 + len(caches)] = caches
        args[len(caches) + 1].fill(past)
        args[len(caches) + 2].fill(count)
        weights = {key: np.zeros(p.shape, p.dtype) for key, p in spec.weights}
        result = simulate(kernel, args, weights=weights, cache=tmp_path, options=strict_isim)
        assert result.returncode == 0, result.format_report()
        updated = [result.input_readbacks[i] for i in spec.writable_inputs]
        if packed:
            base = past // 64 * 64
            stop = (end + 63) // 64 * 64
            np.testing.assert_array_equal(updated[0][:, :, :past], caches[0][:, :, :past])
            np.testing.assert_array_equal(updated[1][:, :, :base], caches[1][:, :, :base])
            np.testing.assert_array_equal(updated[0][0, :, past:end], pack(kv[0, :, past:end], "g32e8", 2))
            values = kv[1, :, base:stop].copy()
            values[:, end - base :] = 0
            np.testing.assert_array_equal(updated[1][0, :, base:stop], pack(values, "g32e8", 1))
            assert np.all(updated[1][:, :, stop:] == -22)
            live = end % 64
            np.testing.assert_array_equal(updated[2][0, :, :live], kv[1, :, end - live : end])
            updated[2][:, :, live:] = np.nan
        else:
            for index, data in enumerate(updated):
                np.testing.assert_array_equal(data[0, :, :end], kv[index, :, :end])
                assert np.all(data[:, :, end:] == -22)
        assert np.all(updated[0][:, :, end:] == -22)
        past, caches = end, updated


def test_partial_prefill_at_capacity_runs_full_attention(tmp_path, strict_isim):
    prefill = FusedW4AttentionOp(FusedW4AttnProblem(256, 512, 2048, 32, 4, 128, cache_hmfp=True))
    decode = FusedW4AttentionOp(replace(prefill.problem, rows=1))
    spec = prefill.spec()
    weights = {name: np.zeros(p.shape, p.dtype) for name, p in spec.weights}
    for key in ("input_norm", "q_norm", "k_norm", "cos_table"):
        weights[key].fill(1)
    # Zero Q/K gives a uniform causal mean. V selects four heads from the input.
    # O selects the first four copies of each head from its group of eight queries.
    for name in ("v_proj", "o_proj"):
        layout = dict(prefill.weight_layouts)[name]
        matrix = np.zeros(layout.logical_shape, np.float16)
        row = np.arange(matrix.shape[0])
        matrix[row, row if name == "v_proj" else row // 512 * 1024 + row % 512] = 1
        weights[name] = pack_logical_weight(layout, matrix).reshape(weights[name].shape)

    history = np.random.default_rng(51).choice(np.array([-1, 1], "f2"), (512, 2048))
    history[:64] = 1
    history[64:128] = -1
    sums = np.cumsum(history[:, :512], axis=0, dtype=np.float32)
    mean = sums / np.arange(1, 513)[:, None]
    expected = history + mean.reshape(512, 4, 128).repeat(4, axis=1).reshape(512, 2048)
    caches = [np.zeros(p.shape, p.dtype) for p in spec.inputs[1:4]]
    past = 0
    for op, count in ((prefill, 63), (decode, 1), (prefill, 256), (prefill, 175), (prefill, 17)):
        hidden = np.zeros(op.spec().inputs[0].shape, np.float16)
        end = past + count
        hidden[0, :count] = history[past:end]
        caches[2][:, :, past % 64 :] = np.nan
        args = [hidden, *caches, np.array([past], "i4"), np.array([count], "i4")]
        result = simulate(op, args, weights=weights, cache=tmp_path, options=strict_isim)
        assert result.returncode == 0, result.format_report()
        np.testing.assert_allclose(result.outputs[0][0, :count], expected[past:end], atol=0.025, rtol=0)
        caches = [result.input_readbacks[i] for i in spec.writable_inputs]
        past = end
