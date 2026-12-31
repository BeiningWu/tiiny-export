#include "qsa_score_config_gen.h"
#include "rank_bounds.h"

namespace tiiny::qsa_select {
inline namespace TIINY_ENTRY {
// Each TE output tile owns every fourth 64-byte stripe. The four owners
// send them to the tile selecting every fourth local query row.
TK_DEVICE inline void exchange(Context &ctx, unsigned blocks) {
    using namespace cmd;
    constexpr unsigned LINES_PER_BLOCK = TILE_KEYS * DOT_BYTES / (LINE * WORD);
    const auto shape                   = tensor_shape(TILE_ROWS, blocks * LINES_PER_BLOCK, LINE, 8, 8);
    const auto in                      = tensor_layout(shape, TensorStrides<LINE, CORE_TILES * DOT_WORDS, Consecutive::Channels>::bits);
    const auto out                     = tensor_layout(shape, TensorStrides<CORE_TILES * LINE, CORE_TILES * DOT_WORDS, Consecutive::Channels>::bits);
    for (unsigned h = 0; h < HEADS; ++h) {
        for (unsigned t = 0; t < CORE_TILES; ++t) {
            const unsigned src    = sm::DOT + h * HEAD_WORDS + t * DOT_WORDS;
            const unsigned dst    = sm::GATHERED + h * HEAD_WORDS + ctx.tileId * LINE;
            const auto target     = physical_mask(TileMask{0}, t, ctx.corePhyId);
            const unsigned signal = done::EXCHANGE + CORE_TILES * h + ctx.tileId;
            const auto control    = Copy::addresses(src, dst) | (ctx.tileId == t ? Copy::Local : Copy::Remote) | signal;
            dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), control, out, in, Copy::buffers(src, dst));
        }
    }
    sync::waitAll<done::EXCHANGE, HEADS * CORE_TILES>();
    join_tiles(ctx);
}

// XH2 cannot issue FP32 vector additions. For nonnegative ReLU outputs
// there is no cancellation. The sum of four 128-wide FP16 dot products
// also fits in FP32, so one normalization bit suffices before rounding.
TK_DEVICE_INLINE auto add_scores(vuint32m4_t a, vuint32m4_t b) {
    constexpr unsigned N = 64;
    constexpr unsigned F = 23; // Fraction bits in binary32.
    const auto hi        = __riscv_vmaxu(a, b, N);
    const auto lo        = __riscv_vminu(a, b, N);
    // Subtracting (max(exponent, 1) - 1) << F keeps the implicit leading bit
    // for normal values and gives zero and subnormals the correct weight.
    const auto high_exp = __riscv_vsub(__riscv_vmaxu(__riscv_vsrl(hi, F, N), 1, N), 1, N);
    const auto low_exp  = __riscv_vsub(__riscv_vmaxu(__riscv_vsrl(lo, F, N), 1, N), 1, N);
    const auto distance = __riscv_vminu(__riscv_vsub(high_exp, low_exp, N), F + 3, N);
    const auto small    = __riscv_vsll(__riscv_vsub(lo, __riscv_vsll(low_exp, F, N), N), 2, N);
    const auto large    = __riscv_vsll(__riscv_vsub(hi, __riscv_vsll(high_exp, F, N), N), 2, N);
    // Align while retaining a guard bit and a sticky bit for rounding.
    const auto aligned = __riscv_vsrl(small, distance, N);
    const auto lost    = __riscv_vmsne(__riscv_vsll(aligned, distance, N), small, N);
    const auto tail    = __riscv_vmerge(aligned, __riscv_vor(aligned, 1, N), lost, N);
    const auto total   = __riscv_vadd(large, tail, N);
    const auto carry   = __riscv_vsrl(total, F + 3, N);
    const auto shift   = __riscv_vadd(carry, 2, N);
    // Add half a unit minus one for an even retained bit, half for an odd one.
    const auto odd     = __riscv_vand(__riscv_vsrl(total, shift, N), 1, N);
    const auto bias    = __riscv_vadd(__riscv_vadd(__riscv_vsll(carry, 1, N), 1, N), odd, N);
    const auto rounded = __riscv_vsrl(__riscv_vadd(total, bias, N), shift, N);
    const auto base    = __riscv_vsll(__riscv_vadd(high_exp, carry, N), F, N);
    return __riscv_vadd(base, rounded, N);
}

TK_DEVICE_INLINE vfloat16m2_t positive_half(unsigned address) {
    const auto x = __riscv_vle16_v_f16m2(reinterpret_cast<const float16_t *>(address), 64);
    return __riscv_vfmax(x, float16_t{0}, 64);
}

TK_DEVICE __attribute__((noinline)) void combine(unsigned row, unsigned groups, unsigned upper) {
    const unsigned src = sm::GATHERED * WORD + row * GROUPS * DOT_BYTES;
    auto *dst          = reinterpret_cast<uint16_t *>(sm::SCORES * WORD + row * GROUPS * DOT_BYTES);
    for (unsigned j = 0; j < groups; j += 64) {
        if constexpr (ScoreConfig::Half) {
            const auto addr = src + j * DOT_BYTES;
            auto sum        = positive_half(addr);
            for (unsigned h = 1; h < HEADS; ++h) {
                sum = __riscv_vfadd(sum, positive_half(addr + h * STRIDE_BYTES), 64);
            }
            __riscv_vse16_v_u16m2(dst + j, __riscv_vreinterpret_v_f16m2_u16m2(sum), 64);
        } else {
            auto sums = relu(src, j);
            for (unsigned h = 1; h < HEADS; ++h) {
                sums = add_scores(sums, relu(src + h * STRIDE_BYTES, j));
            }
            __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(upper) + j, __riscv_vnsrl_wx_u16m2(sums, 16, 64), 64);
            __riscv_vse16_v_u16m4(dst + j * 2, __riscv_vreinterpret_v_u32m4_u16m4(sums), 128);
        }
    }
}

TK_DEVICE inline void prefill(Context &ctx, unsigned old) {
    const unsigned rv = ctx.hartId % RVS;
    // Round-robin query rows over all eight tiles so the padding ties
    // just beyond the first 512 groups are spread across all 32 RVs.
    const unsigned first = CORES * ctx.tileId + ctx.coreId;
    if (old + ROWS > BUDGET * GROUP) {
        if (rv == 0) {
            const unsigned groups = (old + ROWS) / GROUP;
            const unsigned panels = (groups + PANEL - 1) / PANEL;
            prepare(ctx, groups, 2 * panels);
            for (unsigned i = 0; i < panels; ++i) {
                product(ctx, i);
            }
            exchange(ctx, 2 * panels);
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
    }
    unsigned exponent = 0;
    for (unsigned row = rv; row < TILE_ROWS; row += RVS) {
        const unsigned length = old + first + row * TILES + 1;
        const unsigned groups = length / GROUP;
        const unsigned upper  = sm::UPPER * WORD + row * GROUPS * sizeof(uint16_t);
        const unsigned scores = sm::SCORES * WORD + row * GROUPS * DOT_BYTES;
        const unsigned flags  = sm::FLAGS * WORD + row * GROUPS;
        if constexpr (!ScoreConfig::Half) {
            if (groups >= BUDGET + PANEL) {
                const auto decision = bounds::select_row(row, length, upper, flags, exponent);
                if (decision == bounds::Decision::Selected) {
                    continue;
                }
                if (decision == bounds::Decision::Tied) {
                    combine(row, groups, upper);
                    resolve_ties<false>(scores, flags, length);
                    continue;
                }
            }
        }
        if (groups > BUDGET) {
            combine(row, groups, upper);
        }
        select<ScoreConfig::Half, ROWS>(scores, flags, length, upper);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);
    if (rv == 0) {
        const auto gm = ctx.variableMemSpaces[TIINY_OUTPUT_SLOT] + first * GROUPS;
        cmd::StoreCmd<cmd::LocalDma<{.rows = TILE_ROWS, .row_bytes = GROUPS, .pitch_bytes = TILES * GROUPS}>>::issue(ctx, sm::FLAGS, gm, signals::kStoreDone);
        wait(signals::kStoreDone);
    }
    device::barrierForTilesInAllCores(ctx);
}
} // namespace TIINY_ENTRY
} // namespace tiiny::qsa_select

TK_KERNEL() {
    using namespace tiiny::qsa_select;
    static_assert(TIINY_NUM_INPUTS == 3 && TIINY_NCORE == CORES);
    constexpr unsigned GM = device::GM_MEMSPACE_START;
    const auto old        = readScalarInGm(ctx, GM + 2, 4, 0, false);
    if (ctx.compatVersion < 2 || ctx.numOfCores != CORES || old > GROUPS * GROUP - ROWS || old % ROWS) {
        ctx.unsupported("QSA prefill selection requires two ECO2 cores and an aligned prefix");
        return;
    }
    prefill(ctx, old);
}
