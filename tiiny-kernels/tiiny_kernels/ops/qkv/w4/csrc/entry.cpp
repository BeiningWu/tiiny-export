#include <tiiny/kernel.h>
#include "generic_w4_qkv_rope_config_gen.h"
#include "w4_qkv_rope.h"

namespace tiiny::qkv::w4 {
inline namespace TIINY_ENTRY {

using Config = gen::Config;
using Q      = QkvGeom<Config>;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;

} // namespace TIINY_ENTRY
} // namespace tiiny::qkv::w4

TK_KERNEL() {
    if (ctx.compatVersion < 2) {
        if (ctx.hartId % 4 == 0) {
            ctx.unsupported("Generic W4 QKV+RoPE requires XH2 ECO2 or later");
        }
        return;
    }
    using namespace tiiny;
    using namespace tiiny::qkv::w4;
    const unsigned rv = ctx.hartId % 4;
    const auto *ports = ctx.variableMemSpaces;

    // Read dynamic valid offset from immutable graph input.
    const unsigned valid = readScalarInGm(ctx, device::GM_MEMSPACE_START + Slots::Valid, 4, 0, false);

    // Load persistent per-tile norm weights + zero W4 record prefixes/tail slack once.
    if (rv == 0) {
        using QA            = ProjAdapter<Config, Q::CORE_HQ * Q::D>;
        using InputNormLoad = mg::TileShard<QA, 256, 1>;
        using HeadNormLoad  = cmd::LocalDma<{.rows = Q::D / 128, .row_bytes = 64, .pitch_bytes = 256}>;
        mg::zero_weight_arena<QA>(ctx);
        cmd::LoadCmd<typename InputNormLoad::Transfer>::issue(
            ctx, ports[Slots::InputNorm] + ctx.tileId * InputNormLoad::FRAGMENT, Sm::input_norm_w / Q::SM_WORD,
            signals::kInputLoadDone);
        wait(signals::kInputLoadDone);
        cmd::LoadCmd<HeadNormLoad>::issue(ctx, ports[Slots::QNorm] + ctx.tileId * 64, Sm::q_norm_w / Q::SM_WORD,
                                          signals::kInputLoadDone);
        wait(signals::kInputLoadDone);
        cmd::LoadCmd<HeadNormLoad>::issue(ctx, ports[Slots::KNorm] + ctx.tileId * 64, Sm::k_norm_w / Q::SM_WORD,
                                          signals::kInputLoadDone);
        wait(signals::kInputLoadDone);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    device::barrierForRVsInThisTile(ctx);

    using RopeSlice =
        cmd::LocalDma<{.rows = Q::TILE_ROWS * (Q::D / 128), .row_bytes = 64, .pitch_bytes = 256}>;
    using QA             = ProjAdapter<Config, Q::CORE_HQ * Q::D>;
    using KA             = ProjAdapter<Config, Q::CORE_HKV * Q::D>;
    using InputLoad      = mg::TileShard<QA, 256>;
    unsigned slot_cursor = 0;

    for (unsigned row0 = 0; row0 < Q::ROWS; row0 += Q::TILE_ROWS) {
        // 1. Load hidden row tile + cos/sin slices for [valid + row0, valid + row0 + TILE_ROWS).
        if (rv == 0) {
            const uint64_t h_src =
                ports[Slots::Hidden] + uint64_t(row0) * Q::HIDDEN * 2 + ctx.tileId * InputLoad::FRAGMENT;
            cmd::LoadCmd<typename InputLoad::Transfer>::issue(ctx, h_src, Sm::raw / Q::SM_WORD,
                                                              signals::kInputLoadDone);
            wait(signals::kInputLoadDone);
            const uint64_t cs_off = uint64_t(valid + row0) * Q::D_STRIDE_B + ctx.tileId * 64;
            cmd::LoadCmd<RopeSlice>::issue(ctx, ports[Slots::CosTable] + cs_off, Sm::cos_buf / Q::SM_WORD,
                                           signals::kInputLoadDone);
            wait(signals::kInputLoadDone);
            cmd::LoadCmd<RopeSlice>::issue(ctx, ports[Slots::SinTable] + cs_off, Sm::sin_buf / Q::SM_WORD,
                                           signals::kInputLoadDone);
            wait(signals::kInputLoadDone);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // 2. Input RMSNorm in-place on Sm::raw.
        llm::rms_norm_128c<Q::TILE_ROWS, Q::HIDDEN>(ctx, Q::TILE_ROWS, Sm::raw, Sm::input_norm_w, Sm::norm_scratch,
                                                    Config::RmsNormEps);

        // 3. Pack normalized hidden to G32E8 ONCE (reused by Q, K, and V).
        if (rv == 0) {
            using VP                = cmd::VectorCmd;
            constexpr unsigned BITS = cmd::channel_bits_for_width(Q::TILE_ROWS);
            const uint64_t out_l =
                cmd::VectorLayout<1, 1, Q::IN_W, Q::IN_W, 0, cmd::Consecutive::Channels, BITS>::with_width(Q::TILE_ROWS);
            const uint64_t in_l =
                cmd::VectorLayout<1, 1, Q::H_ROW_W, Q::H_ROW_W, 0, cmd::Consecutive::Channels, BITS>::with_width(
                    Q::TILE_ROWS);
            vector::issueSplit<0>(
                VP::Pack, VP::Packed | VP::addresses(Sm::raw / Q::SM_WORD, Sm::input / Q::SM_WORD) | VP::Sync | mg::Signals::PACK_DONE,
                out_l, in_l, VP::buffers(Sm::raw / Q::SM_WORD, Sm::input / Q::SM_WORD));
            wait(mg::Signals::PACK_DONE);
            device::barrier::rvWaitForSyncCmdDone(ctx);

            // 4. Q projection (core's half of Q heads). Overlap K scale DMA into scale1.
            const unsigned q_b0    = ctx.coreId * Q::Q_BLOCKS;
            const uint64_t q_g_off = uint64_t(q_b0 * 8) * Q::K_GROUPS * Q::GROUP_GM_BYTES;
            const unsigned kv_b0   = ctx.coreId * Q::KV_BLOCKS;
            load_proj_scales<Config, Q::Q_BLOCKS, Config::QExpOffset, Config::QSigOffset, Q::Q_B128_TOT>(
                ctx, ports[Slots::QProj], q_b0, 0);
            load_proj_scales<Config, Q::KV_BLOCKS, Config::KExpOffset, Config::KSigOffset, Q::KV_B128_TOT>(
                ctx, ports[Slots::KProj], kv_b0, 1);
            slot_cursor = mg::project_w4<QA, Q::K_GROUPS, Q::K_GROUPS, Q::Q_BLOCKS, Q::Q_ROW_W>(
                ctx, Q::TILE_ROWS, ports[Slots::QProj] + q_g_off, Sm::input / Q::SM_WORD, Sm::proj_out / Q::SM_WORD,
                slot_cursor, 0, false);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // 5. Q-Norm + RoPE + QScale -> store Q directly in (1, H_q, S, D).
        epilogue_heads<Config, Q::CORE_HQ, true, true, true>(ctx, Sm::proj_out, Sm::q_norm_w, Sm::rope_tmp,
                                                             Sm::cos_buf, Sm::sin_buf, Sm::norm_scratch,
                                                             Config::RmsNormEps, Config::QScale);
        if (rv == 0) {
            store_heads_128c<Config, Q::CORE_HQ>(ctx, Sm::proj_out, ports[Slots::QOut], row0);

            // 6. K projection (core's half of KV heads, scales already prefetched in scale1). Overlap V scale DMA in scale0.
            const unsigned kv_b0    = ctx.coreId * Q::KV_BLOCKS;
            const uint64_t kv_g_off = uint64_t(kv_b0 * 8) * Q::K_GROUPS * Q::GROUP_GM_BYTES;
            load_proj_scales<Config, Q::KV_BLOCKS, Config::KExpOffset, Config::KSigOffset, Q::KV_B128_TOT>(
                ctx, ports[Slots::VProj], kv_b0, 0);
            slot_cursor = mg::project_w4<KA, Q::K_GROUPS, Q::K_GROUPS, Q::KV_BLOCKS, Q::KV_ROW_W>(
                ctx, Q::TILE_ROWS, ports[Slots::KProj] + kv_g_off, Sm::input / Q::SM_WORD, Sm::proj_out / Q::SM_WORD,
                slot_cursor, 1, false);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // 7. K-Norm + RoPE -> store K directly in (1, H_kv, S, D).
        epilogue_heads<Config, Q::CORE_HKV, true, false, true>(ctx, Sm::proj_out, Sm::k_norm_w, Sm::rope_tmp,
                                                               Sm::cos_buf, Sm::sin_buf, Sm::norm_scratch,
                                                               Config::RmsNormEps, 1.0f);
        if (rv == 0) {
            store_heads_128c<Config, Q::CORE_HKV>(ctx, Sm::proj_out, ports[Slots::KOut], row0);

            // 8. V projection (core's half of KV heads, scales already prefetched in scale0).
            const unsigned kv_b0    = ctx.coreId * Q::KV_BLOCKS;
            const uint64_t kv_g_off = uint64_t(kv_b0 * 8) * Q::K_GROUPS * Q::GROUP_GM_BYTES;
            slot_cursor             = mg::project_w4<KA, Q::K_GROUPS, Q::K_GROUPS, Q::KV_BLOCKS, Q::KV_ROW_W>(
                ctx, Q::TILE_ROWS, ports[Slots::VProj] + kv_g_off, Sm::input / Q::SM_WORD, Sm::proj_out / Q::SM_WORD,
                slot_cursor, 0, false);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // 9. Optional unscaled V-Norm (Gemma4) -> store V directly in (1, H_kv, S, D).
        if constexpr (Config::VNorm) {
            epilogue_heads<Config, Q::CORE_HKV, false, false, false>(ctx, Sm::proj_out, Sm::k_norm_w, Sm::rope_tmp,
                                                                     Sm::cos_buf, Sm::sin_buf, Sm::norm_scratch,
                                                                     Config::RmsNormEps, 1.0f);
        }
        if (rv == 0) {
            store_heads_128c<Config, Q::CORE_HKV>(ctx, Sm::proj_out, ports[Slots::VOut], row0);
        }
        device::barrierForRVsInThisTile(ctx);
    }
}
