#include <tiiny/kernel.h>
#include <tiiny/xh2/core/nl_table.h>
#include "accumulate.h"
#include "expert_tables.h"
#include "small_batch_config_gen.h"
#include "plan.h"
#include "shared.h"
#include "small_prefetch.h"
#include "small_route.h"
#include "small_softmax.h"
#include "topk.h"

namespace tiiny::moe::small {
inline namespace TIINY_ENTRY {
using Config = gen::Config;
using Slots  = Config::PortSlots;
using Sm     = Config::Sm;
using R      = RoutingLayout;
using W      = R::W4;
using L      = shared::Layout;
using VP     = cmd::VectorCmd;
using Top    = RouteTopK<cmd::TopKOutput::Indices>;
using Layout = expert::CompactLayout<256, Config::WbOrder, Config::RoutedBits>;
using sync::wait;
constexpr bool PREFETCH        = Config::Prefetch;
constexpr bool SHARED_PREFETCH = Config::SharedPrefetch;
constexpr bool SHARED_OVERLAP  = Config::SharedOverlap;
static_assert(!PREFETCH || Layout::WB_ORDER);
static_assert(!SHARED_PREFETCH || PREFETCH);
static_assert(!SHARED_OVERLAP || SHARED_PREFETCH);
static_assert(shared::matches_table<Config>());
constexpr unsigned ROWS = Config::Rows;
constexpr bool PAIRED   = Config::PairedDown;
static_assert(!Config::UniqueRoutes || (PREFETCH && (ROWS == 2 || ROWS == 4 || ROWS == 8)));
using DefaultRoutes            = std::conditional_t<PREFETCH && ROWS == 8, ReuseRoutes<ROWS>, Routes<ROWS>>;
using BatchRoutes              = std::conditional_t<Config::UniqueRoutes, UniqueRoutes<ROWS>, DefaultRoutes>;
constexpr unsigned WORD        = W::SM_WORD_BYTES;
constexpr unsigned TABLE_BYTES = Config::TableStride;
constexpr unsigned RAW = Sm::raw / WORD, LOGIT_BASE = Sm::logits / WORD;
constexpr unsigned TILE_BYTES     = ROWS * R::OUTPUT_BYTES;
constexpr unsigned PRODUCT_BYTES  = ROWS * L::PRODUCT_ROW;
constexpr unsigned PRODUCT_OFFSET = W::TILES * TILE_BYTES;
constexpr unsigned LINE           = Top::OUTPUT_WORDS;
constexpr unsigned LOGITS         = Config::LogitWidth * sizeof(uint16_t) / WORD;
constexpr unsigned SCORES         = Top::INPUT_WORDS;
constexpr unsigned IDS            = Sm::ids / WORD;
constexpr unsigned PACKED         = Sm::packed / WORD;
constexpr unsigned PEER           = Sm::peer / WORD;
static_assert(!PAIRED || (PREFETCH && ROWS == 1));
static_assert(ROWS > 0 && ROWS <= 16 && ROWS <= expert::FULL_K_ROWS);
static_assert(SCORES * WORD == W::EXPERTS * sizeof(uint16_t) && SCORES + LINE <= LOGITS);
static_assert(matches_expert<Config, Layout>() && matches_shared<Config>());
static_assert(Config::WorkspaceBytes == W::TILES * (TILE_BYTES + PRODUCT_BYTES));
static_assert(Sm::product == Sm::packed && Sm::packed == expert::SHORT_INPUT * WORD);
static_assert(PEER == PACKED + ROWS * W::INPUT_WORDS && IDS == LOGIT_BASE + ROWS * LOGITS);

// Raw logits, Top-K lines and the FP16 input successively borrow SM zero.
// Keep packed input and the partial sum alive across all routed dispatches.
static_assert(IDS + ROWS * LINE <= expert::Bias && ROWS * W::OUTPUT_WORDS <= expert::Bias);
constexpr mem::SmRange REGIONS[] = {
    {0, Layout::BYTES},
    {L::ROUTED * WORD, TILE_BYTES},
    {PACKED * WORD, ROWS * R::INPUT_BYTES},
    {PEER * WORD, TILE_BYTES},
    {expert::TileInputFields::BASE_BYTES, PREFETCH ? prefetch::DualFields::BYTES : expert::TileInputFields::BYTES},
};
static_assert(mem::isValidLayout(REGIONS));

template<typename Plan>
consteval bool matches_decode() {
    if constexpr (Plan::Prefetch) {
        using S      = typename Plan::Sm;
        using Fields = prefetch::DualFields;
        static_assert(S::w4_up_fields == S::w4_input_fields + Fields::UP_OFFSET * WORD);
        static_assert(S::w4_input_exponents == Fields::EXP * WORD);
        static_assert(S::w4_input_significands == Fields::SIG * WORD);
    }
    return true;
}

static_assert(matches_decode<Config>());
static_assert(L::DOWN_WEIGHTS + L::BLOCKS * expert::Slot <= PACKED);
static_assert(!SHARED_PREFETCH || Layout::BYTES <= L::GATE_WEIGHTS * WORD);
static_assert(!SHARED_OVERLAP || IDS + ROWS * LINE <= L::PARTIAL);

// Keep live vector values inside one row. HDPL spills a whole RVV register
// across iterations when it hoists the polynomial constants.
TK_DEVICE __attribute__((noinline)) void normalize_row(Context &ctx, BatchRoutes &routes, unsigned i, uint16_t *sigmoid) {
    const auto *ids     = reinterpret_cast<const uint16_t *>((IDS + i * LINE) * WORD);
    const auto *x       = reinterpret_cast<const float16_t *>((LOGIT_BASE + i * LOGITS) * WORD);
    const auto indices  = __riscv_vle16_v_u16m1(ids, TOP_K);
    const auto selected = __riscv_vluxei16_v_f16m1(x, __riscv_vsll(indices, 1, TOP_K), TOP_K);
    alignas(64) uint16_t indices_local[TOP_K], probs[TOP_K];
    __riscv_vse16_v_u16m1(indices_local, indices, TOP_K);
    __riscv_vse16_v_u16m1(probs, __riscv_vreinterpret_v_f16m1_u16m1(probabilities(selected)), TOP_K);
    sigmoid[i] = vec::lane_bits(vec::read((LOGIT_BASE + i * LOGITS + SCORES) * WORD), 0);
    routes.append(ctx.coreId, i, indices_local, probs);
}

TK_DEVICE inline void load_router(Context &ctx, uint64_t logits) {
    cmd::LoadCmd<cmd::LinearDma<ROWS * LOGITS * WORD>>::issue(ctx, logits, LOGIT_BASE, signals::kInputLoadDone);
    if constexpr (SHARED_PREFETCH) {
        prefetch::load_shared<PAIRED, Config::SharedBits, true>(ctx, ctx.variableMemSpaces + Slots::SharedGate);
    }
}

TK_DEVICE_INLINE void select_rows() {
    for (unsigned i = 0; i < ROWS; ++i) {
        const unsigned src = LOGIT_BASE + i * LOGITS, dst = IDS + i * LINE;
        topk_row<cmd::TopKOutput::Indices>(cmd::SmWord{src}, cmd::SmWord{dst});
        nl::applyInPlace(src + SCORES, 1, signals::kNlActivateDone);
        wait(signals::kNlActivateDone);
    }
}

TK_DEVICE_INLINE void normalize(Context &ctx, BatchRoutes &routes, uint16_t *sigmoid) {
    for (unsigned i = 0; i < ROWS; ++i) {
        normalize_row(ctx, routes, i, sigmoid);
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

TK_DEVICE inline void route(Context &ctx, uint64_t logits, uint64_t sigmoid_lut, BatchRoutes &routes, uint16_t *sigmoid) {
    nl::loadTable(ctx, sigmoid_lut);
    load_router(ctx, logits);
    wait(signals::kNlTableDone);
    wait(signals::kInputLoadDone);
    select_rows();
    if constexpr (SHARED_PREFETCH) {
        // Only the selected rows and sigmoid must be visible to RVV.
        device::barrier::rvWaitForSyncCmdDone(ctx);
    } else {
        device::barrier::rvWaitForAllCmd(ctx);
    }
    normalize(ctx, routes, sigmoid);
}

TK_DEVICE inline void prepare(Context &ctx, uint64_t x, uint64_t lut) {
    constexpr unsigned GROUP    = 256;
    constexpr unsigned PITCH    = GROUP * sizeof(uint16_t);
    constexpr unsigned FRAGMENT = PITCH / W::TILES;
    using Input                 = cmd::LocalDma<{.rows = ROWS * (W::INPUT_CHANNELS / GROUP), .row_bytes = FRAGMENT, .pitch_bytes = PITCH}>;
    nl::loadTable(ctx, lut);
    cmd::LoadCmd<Input>::issue(ctx, x + ctx.tileId * FRAGMENT, RAW, signals::kInputLoadDone);
    wait(signals::kInputLoadDone);
    wait(signals::kNlTableDone);
    constexpr auto DONE = signals::kPack256CBase;
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(RAW, PACKED) | VP::Sync | DONE,
                          cmd::VectorLayout<1, ROWS, W::INPUT_WORDS, W::INPUT_WORDS>::bits,
                          cmd::VectorLayout<1, ROWS, W::OUTPUT_WORDS, W::OUTPUT_WORDS>::bits, VP::buffers(RAW, PACKED));
    wait(DONE);
    constexpr auto CLEAR         = signals::kVectorReduceBase;
    constexpr unsigned BIAS_ROWS = Layout::WB_ORDER ? expert::TileDownFields::CLEAR_ROWS : 1;
    VP::clear_bytes<0>(expert::Bias, cmd::linearLayout(BIAS_ROWS * W::OUTPUT_WORDS), CLEAR);
    wait(CLEAR);
    if constexpr (Layout::WB_ORDER) {
        using InputFields = expert::TileInputFields;
        VP::clear_bytes<0>(InputFields::BASE, cmd::linearLayout((PREFETCH ? 2 : 1) * InputFields::BYTES / WORD), CLEAR);
        wait(CLEAR);
    }
    VP::clear_bytes<0>(L::ROUTED, cmd::linearLayout(TILE_BYTES / WORD), CLEAR);
    wait(CLEAR);
}

TK_DEVICE inline void gather(Context &ctx, unsigned count, const uint16_t *rows) {
    auto *out      = reinterpret_cast<uint16_t *>(Sm::w4_input);
    const auto *in = reinterpret_cast<const uint16_t *>(PACKED * WORD);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    for (unsigned i = 0; i < count; ++i) {
        const unsigned row = rows[i];
        const auto v       = __riscv_vle16_v_u16m8(in + row * R::ROW_LANES, R::ROW_LANES);
        __riscv_vse16_v_u16m8(out + i * R::ROW_LANES, v, R::ROW_LANES);
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

// The remote copy signals the issuing core and the receiving tile on core 0.
TK_DEVICE inline void send_down_half(Context &ctx) {
    using Cmd                = cmd::SmDmaCmd;
    constexpr unsigned HALF  = W::OUTPUT_WORDS / 2;
    constexpr unsigned START = L::DOWN + HALF;
    constexpr auto SHAPE     = cmd::linearLayout(HALF);
    constexpr unsigned DONE  = signals::kReduceLoadDone;
    const unsigned target    = ctx.corePhyId ^ ctx.coreId;
    const auto route         = Cmd::route(1ULL << (2 * ctx.tileId + target), 1ULL << ctx.chipId);
    constexpr auto CONTROL   = Cmd::addresses(START, START) | Cmd::Local | Cmd::Remote | DONE;
    dma::issueRowCopy(route, CONTROL, SHAPE, SHAPE, Cmd::row_buffers(START, START));
    wait(DONE);
}

TK_DEVICE inline void store_product(Context &ctx, uint64_t work) {
    using Product      = cmd::LocalDma<{.rows = ROWS, .row_bytes = L::SHARD, .pitch_bytes = L::PRODUCT_ROW}>;
    const uint64_t dst = work + PRODUCT_OFFSET + ctx.tileId * PRODUCT_BYTES + ctx.coreId * L::SHARD;
    cmd::StoreCmd<Product>::issue(ctx, L::DOWN, dst, signals::kStoreDone);
    wait(signals::kStoreDone);
    device::barrier::rvWaitForAllCmd(ctx);
}

TK_DEVICE inline void shared_first(Context &ctx, uint64_t work, uint64_t silu, BatchRoutes &routes, uint16_t *sigmoid) {
    load_router(ctx, ctx.variableMemSpaces[Slots::Logits]);
    wait(signals::kInputLoadDone);
    sync::waitAll<prefetch::GATE_READY, 2>();
    device::barrier::alignCmdInThisCore(ctx);

    // Top-K and sigmoid run after the first Gate TE. Switch the NL table
    // only after the last sigmoid has consumed it.
    shared::projection<ROWS, PACKED>(ctx, L::GATE_WEIGHTS, L::GATE, [&]() {
        select_rows();
        nl::loadTable(ctx, silu);
    });
    wait(signals::kNlTableDone);
    nl::applyInPlace(L::GATE, ROWS * L::PAIR_WORDS * WORD / 64, signals::kNlActivateDone);
    wait(signals::kNlActivateDone);

    // Finish VP before switching to RVV. Issue both halves of Up before
    // normalizing the routes, so scalar grouping does not delay the second TE.
    sync::waitAll<prefetch::UP_READY, 2>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
    shared::projection<ROWS, PACKED, shared::Half::Lower>(ctx, L::UP_WEIGHTS, L::UP, [&]() {
        normalize(ctx, routes, sigmoid);
    });
    shared::finish_product<ROWS>();
    prefetch::wait_down<PAIRED>(ctx);
    // The routed projections reuse the partial and product addresses.
    store_product(ctx, work);
}

TK_DEVICE inline void experts(Context &ctx, const BatchRoutes &routes, uint64_t work, const uint64_t *tables) {
    for (unsigned start = 0, end; start < routes.size; start = end) {
        const unsigned id = routes.experts[start];
        end               = start + 1;
        while (end < routes.size && routes.experts[end] == id) {
            ++end;
        }
        const unsigned count = end - start;
        if constexpr (!PREFETCH || ROWS > 1) {
            gather(ctx, count, routes.rows + start);
        }
        const auto weights = routed::weights_for<Config::RoutedBits>(tables, id, ctx.tileId);
        if constexpr (PREFETCH) {
            const bool more = end < routes.size;
            const auto next = more ? routed::weights_for<Config::RoutedBits>(tables, routes.experts[end], ctx.tileId) : weights;
            prefetch::compute<ROWS == 1 ? PACKED : Layout::INPUT, Layout>(ctx, weights, count, start == 0, next, more);
        } else {
            expert::compute_rows<false, Layout>(ctx, weights, count, true);
            expert::finish_down(ctx);
        }
        issue_mac_chunk<ROWS, 0, false>(Sm::w4_output, Sm::shared_routed, routes.rows + start, routes.scores + start, count);
        wait(signals::kVectorReduceBase);
    }
    if (ctx.coreId) {
        cmd::StoreCmd<cmd::LinearDma<TILE_BYTES>>::issue(ctx, L::ROUTED, work + ctx.tileId * TILE_BYTES, signals::kStoreDone);
        wait(signals::kStoreDone);
    }

    // The original packed input stays live through the shared Gate/Up pair.
    if constexpr (SHARED_OVERLAP) {
        device::barrier::rvWaitForAllCmd(ctx);
    } else {
        const auto *weights = tables + (Slots::SharedGate - Slots::Gate);
        if constexpr (SHARED_PREFETCH) {
            sync::waitAll<prefetch::GATE_READY, 4>();
            prefetch::wait_down<PAIRED>(ctx);
        } else if constexpr (PREFETCH) {
            prefetch::load_shared<PAIRED, Config::SharedBits>(ctx, weights);
        } else {
            shared::preload<1, Config::SharedBits>(ctx, weights);
        }
        device::barrier::alignCmdInThisCore(ctx);
        shared::activate<ROWS, PACKED>(ctx);
        store_product(ctx, work);
    }
}

TK_DEVICE inline void merge(Context &ctx, uint64_t work, uint64_t output, const uint16_t *sigmoid) {
    const auto product = work + PRODUCT_OFFSET + ctx.tileId * PRODUCT_BYTES;
    cmd::LoadCmd<cmd::LinearDma<PRODUCT_BYTES>>::issue(ctx, product, PACKED, signals::kInputLoadDone);
    if (!PAIRED || !ctx.coreId) {
        cmd::LoadCmd<cmd::LinearDma<TILE_BYTES>>::issue(ctx, work + ctx.tileId * TILE_BYTES, PEER, signals::kReducePeerDone);
    }
    wait(signals::kInputLoadDone);
    device::barrier::alignCmdInThisCore(ctx);
    shared::project_down<ROWS, PACKED, PAIRED>(ctx);
    if constexpr (PAIRED) {
        // Each tile writes half of one output row. The second half is
        // disjoint from the first core's local TE destination.
        if (ctx.coreId) {
            send_down_half(ctx);
            return;
        }
        wait(signals::kReduceLoadDone);
    }
    wait(signals::kReducePeerDone);
    constexpr uint64_t SHAPE = cmd::linearLayout(TILE_BYTES / WORD);
    constexpr unsigned DONE  = signals::kVectorReduceBase;
    VP::binary<0>(VP::Add, L::ROUTED, PEER, L::ROUTED, SHAPE, SHAPE);
    VP::saturate<0>(L::ROUTED, SHAPE, DONE);
    wait(DONE);
    shared::merge<0, ROWS>(sigmoid);
    wait(DONE);
    using Result = cmd::LocalDma<{.rows = ROWS * (W::INPUT_CHANNELS / 128), .row_bytes = 64, .pitch_bytes = 256}>;
    cmd::StoreCmd<Result>::issue(ctx, L::ROUTED, output + ctx.tileId * 64, signals::kStoreDone);
    wait(signals::kStoreDone);
    device::barrier::rvWaitForAllCmd(ctx);
}

TK_DEVICE inline void run(Context &ctx) {
    if (ctx.compatVersion < 2 || ctx.numOfCores != R::CORES) {
        ctx.unsupported("Qwen4 decode requires two XH2 ECO2 cores");
        return;
    }
    const auto *ports = ctx.variableMemSpaces;
    const auto work   = ports[Slots::Workspace];
    const auto silu   = ctx.getMemSpaceBuffer(Config::LutMemspace, 0);
    const bool leader = ctx.hartId % R::RVS == 0;
    alignas(64) uint16_t sigmoid[ROWS];
    if (leader) {
        BatchRoutes routes;
        if constexpr (SHARED_OVERLAP) {
            prepare(ctx, ports[Slots::Hidden], silu + 2 * TABLE_BYTES);
            shared_first(ctx, work, silu, routes, sigmoid);
        } else {
            route(ctx, ports[Slots::Logits], silu + 2 * TABLE_BYTES, routes, sigmoid);
            prepare(ctx, ports[Slots::Hidden], silu);
        }
        experts(ctx, routes, work, ports + Slots::Gate);
    }
    // Join both 64-byte product halves and the remote routed partial.
    device::barrierForTilesInAllCores(ctx);
    if (leader && (PAIRED || !ctx.coreId)) {
        merge(ctx, work, ports[Slots::Output], sigmoid);
    }
    device::barrierForTilesInAllCores(ctx);
}
} // namespace TIINY_ENTRY
} // namespace tiiny::moe::small

TK_KERNEL() {
    tiiny::moe::small::run(ctx);
}
