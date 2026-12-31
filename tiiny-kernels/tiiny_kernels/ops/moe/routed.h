#pragma once
#include <algorithm>
#include <type_traits>
#ifndef TIINY_HOST_MOCK
#include <tiiny/kernel.h>
#include "hmir/Hmir.h"
#endif
#include "accumulate.h"
#include "balance.h"
#include "large.h"
#include "expert_tables.h"
#include "small_prefetch.h"

namespace tiiny::moe {
namespace routed {
using Stripe             = PrefillLayout;
using W4                 = Stripe::W4;
constexpr unsigned SMALL = ExpertBalance::SMALL;

// compute_rows uses Full-K at eight rows or fewer. Never leave a tail
// that small when dispatching a Split-K queue.
HDPL_KEYWORD_DEVICE constexpr unsigned split_batch(unsigned remaining, unsigned capacity = expert::Compact::ROWS) {
    if (remaining <= capacity) {
        return remaining;
    }
    return remaining <= capacity + SMALL ? capacity - SMALL : capacity;
}

template<unsigned Stripes, bool Grouped = false, bool WbOrder = Grouped, unsigned RoutedBits = 4, bool Balanced = false>
struct Window {
    static_assert(Stripes == 1 || Stripes == 2 || Stripes == 4 || Stripes == 8 || Stripes == 16);
    static_assert(WbOrder == Grouped || Stripes == 1);
    using Scores                           = std::conditional_t<Grouped, ScoreLines, ScalarScores>;
    static constexpr bool GROUPED          = Grouped;
    static constexpr bool BALANCED         = Balanced;
    static constexpr unsigned GROUPS       = Stripes > 8 ? 8 : Stripes;
    static constexpr unsigned ROWS         = GROUPS * Stripe::STRIPE;
    static constexpr unsigned PASSES       = Stripes / GROUPS;
    static constexpr unsigned LONG_BATCH   = PASSES == 2 ? 384 : Stripe::STRIPE;
    static constexpr unsigned SHORT_BATCH  = Stripes * SMALL;
    static constexpr unsigned BORROW_LIMIT = PASSES == 2 ? 64 : 0;
    static constexpr bool PAIR_DOWN        = PASSES == 2 || Grouped;
    static constexpr unsigned CARRY_ROWS   = Grouped && PASSES == 2 ? ROWS + ROWS / Stripe::CORES : ROWS;
    static constexpr bool PIPELINE         = Grouped && (Stripes == 1 || Stripes == 16);
    static constexpr bool DUAL_FIELDS      = Grouped && WbOrder && Stripes == 1 && RoutedBits == 4;
    static_assert(!Balanced || DUAL_FIELDS);
    using Layout = expert::CompactLayout<LONG_BATCH, WbOrder, RoutedBits, PIPELINE>;

    // Scores stay live from gather through Down and MAC. The largest group
    // fits between the third weight ring slot and the first bias byte.
    static constexpr unsigned BIAS  = expert::Bias * W4::SM_WORD_BYTES;
    static constexpr unsigned LINES = BIAS - LONG_BATCH * MAC_SCORE_BYTES;
    static_assert(LINES % MAC_SCORE_BYTES == 0 && LINES >= W4::SLOTS * expert::Slot * W4::SM_WORD_BYTES);
    static_assert(LINES < BIAS && BIAS <= Layout::OUTPUT * W4::SM_WORD_BYTES);

    // Small windows keep all probabilities resident. Eight resident stripes
    // share a 64 KiB page, scanning half as many experts when looking ahead.
    static constexpr bool PAGED       = GROUPS == 8 || Grouped;
    static constexpr unsigned EXPERTS = Balanced ? ExpertBalance::EXPERTS : Stripe::EXPERTS_PER_CORE;
    static constexpr unsigned PAGE    = GROUPS == 8 ? 16 : EXPERTS;
    static constexpr unsigned INPUT   = Layout::INPUT * W4::SM_WORD_BYTES;
    static constexpr unsigned OUTPUT  = Layout::OUTPUT * W4::SM_WORD_BYTES;
    static constexpr unsigned PACKED  = Layout::BYTES;
    static constexpr unsigned ACCUM   = PACKED + ROWS * Stripe::INPUT_BYTES;
    static constexpr unsigned PROBS   = ACCUM + ROWS * Stripe::OUTPUT_BYTES;
    // Balanced T256 reads both core shards, then exchanges one count per expert within each tile.
    static constexpr unsigned PROB_BYTES    = ROWS * PAGE * sizeof(uint16_t);
    static constexpr unsigned COUNTS        = PROBS + PROB_BYTES;
    static constexpr unsigned COUNT_BYTES   = Balanced ? ExpertBalance::TABLE_BYTES : 0;
    static constexpr unsigned FIELD_BYTES   = DUAL_FIELDS ? small::prefetch::DualFields::BYTES : expert::TileInputFields::BYTES;
    static constexpr mem::SmRange REGIONS[] = {
        {0, Layout::BYTES},
        {PACKED, ROWS * Stripe::INPUT_BYTES},
        {ACCUM, ROWS * Stripe::OUTPUT_BYTES},
        {PROBS, PROB_BYTES},
        {COUNTS, COUNT_BYTES},
        {WbOrder ? expert::TileInputFields::BASE_BYTES : 0, WbOrder ? FIELD_BYTES : 0},
    };
    static_assert(mem::isValidLayout(REGIONS));
    static_assert(Stripe::OUTPUT_TILE_BYTES <= Layout::BYTES);
    static_assert(ROWS <= MAC_MAX_ROWS && SHORT_BATCH <= expert::FULL_K_ROWS);
    static_assert(EXPERTS % PAGE == 0 && PAGE % PASSES == 0);
    static_assert(!Balanced || PROB_BYTES == ExpertBalance::PROB_BYTES);
    static_assert(Stripes * (PAGE / PASSES) == GROUPS * PAGE);
    static_assert(BORROW_LIMIT <= UINT8_MAX && Stripes * Stripe::STRIPE - 1 <= UINT16_MAX);
    static_assert(BORROW_LIMIT * Stripe::OUTPUT_BYTES / W4::SM_WORD_BYTES <= (1U << 16));
    static_assert(Stripe::CORES * W4::TILES * Stripe::OUTPUT_TILE_BYTES <= Stripe::PACKED_OFFSET);

    HDPL_KEYWORD_DEVICE static constexpr unsigned next_batch(unsigned remaining, bool full_k) {
        // Even with lookahead, Full-K contributes at most SMALL rows per stripe and fits one batch.
        return full_k ? remaining : split_batch(remaining, LONG_BATCH);
    }

    // Only borrow when a complete projection disappears from the second
    // pass. The prefix fits in this pass's last batch and keeps its K class.
    HDPL_KEYWORD_DEVICE static constexpr unsigned borrow_rows(unsigned local, unsigned next, unsigned capacity, unsigned used) {
        if (!local || !next || used >= CARRY_ROWS) {
            return 0;
        }
        const unsigned take = (next - 1) % capacity + 1;
        const unsigned free = capacity - 1 - (local - 1) % capacity;
        return take <= free && take <= BORROW_LIMIT && take <= CARRY_ROWS - used ? take : 0;
    }

    // Only the Split-K tail can wait for the next Full-K product. Restoring
    // a carry first would overwrite this result and reverse publication order.
    HDPL_KEYWORD_DEVICE static constexpr unsigned down_prefix(unsigned tail, unsigned local, unsigned borrowed, bool restore) {
        if (!PAIR_DOWN || !tail || (restore && borrowed)) {
            return 0;
        }
        return tail + local + borrowed <= LONG_BATCH ? local + borrowed : 0;
    }

    // Before pass two, a stripe in the second window has space for both
    // cores. Pass one's reduced output occupies only its first MiB. Share
    // the other MiB between alternating cores, one per first-window stripe.
    static_assert(Stripe::CORES == 2 && Stripe::PACKED_OFFSET == 2 * Stripe::REDUCED_BYTES);
    static_assert(!Grouped || PASSES == 1 || (CARRY_ROWS - ROWS) * Stripe::CORES == GROUPS * Stripe::STRIPE);

    HDPL_KEYWORD_DEVICE static constexpr unsigned carry_offset(unsigned core, unsigned tile, unsigned pos) {
        if (Grouped && PASSES == 2 && pos >= ROWS) {
            const unsigned page = ((pos - ROWS) / Stripe::STRIPE) * Stripe::CORES + core;
            return page * Stripe::WORKSPACE + Stripe::REDUCED_BYTES +
                   tile * Stripe::OUTPUT_TILE_BYTES + (pos % Stripe::STRIPE) * Stripe::OUTPUT_BYTES;
        }
        return (GROUPS + pos / Stripe::STRIPE) * Stripe::WORKSPACE +
               (core * W4::TILES + tile) * Stripe::OUTPUT_TILE_BYTES + (pos % Stripe::STRIPE) * Stripe::OUTPUT_BYTES;
    }
};

template<unsigned Capacity>
struct Queue {
    uint16_t scores[Capacity], rows[Capacity];
    unsigned size;
};

// Classify each original T256 call before joining rows. The SDK writes a
// full stripe to the destination even when fewer than 256 entries match.
template<unsigned Stripes>
HDPL_KEYWORD_DEVICE inline void collect(Context &ctx, unsigned id, Queue<Window<Stripes>::ROWS> &split,
                                        Queue<Stripes * SMALL> &full) {
    split.size = full.size = 0;
    for (unsigned s = 0; s < Stripes; ++s) {
        const unsigned base  = Window<Stripes>::PROBS + s * Stripe::PROB_BYTES;
        const unsigned src   = base + id * Stripe::STRIPE * sizeof(uint16_t);
        auto *scores         = split.scores + split.size;
        auto *rows           = split.rows + split.size;
        const unsigned count = primitive_hmir_moe_loop_gather_probs(ctx, src, Stripe::STRIPE, scores, rows);
        if (count <= SMALL) {
            for (unsigned i = 0; i < count; ++i) {
                full.rows[full.size]     = s * Stripe::STRIPE + rows[i];
                full.scores[full.size++] = scores[i];
            }
        } else {
            if (s) {
                for (unsigned i = 0; i < count; ++i) {
                    rows[i] += s * Stripe::STRIPE;
                }
            }
            split.size += count;
        }
    }
}

HDPL_KEYWORD_DEVICE inline void drain(Context &ctx) {
    device::waitForAllLaunchedSyncCmdDone(ctx);
    device::barrierForRVsInThisTile(ctx);
}

template<typename Plan, unsigned Workers = Stripe::RVS>
TK_DEVICE inline void gather(Context &ctx, unsigned worker, const uint16_t *rows, const uint16_t *scores,
                             unsigned n, unsigned offset = 0) {
    for (unsigned i = worker; i < n; i += Workers) {
        auto *src = reinterpret_cast<const uint16_t *>(Plan::PACKED + rows[i] * Stripe::INPUT_BYTES);
        auto *dst = reinterpret_cast<uint16_t *>(Plan::INPUT + i * Stripe::INPUT_BYTES);
        __riscv_vse16_v_u16m8(dst, __riscv_vle16_v_u16m8(src, Stripe::ROW_LANES), Stripe::ROW_LANES);
        if constexpr (Plan::GROUPED) {
            if (n >= MAC_PARALLEL_MIN) {
                auto *line    = reinterpret_cast<uint16_t *>(Plan::LINES + (offset + i) * MAC_SCORE_BYTES);
                unsigned bits = scores[i];
                // Force an ordinary scalar fetch instead of an unsupported vlse16.v.
                asm volatile("" : "+r"(bits));
                __riscv_vse16_v_u16m1(line, __riscv_vmv_v_x_u16m1(bits, MAC_SCORE_LANES), MAC_SCORE_LANES);
            }
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

template<typename Plan>
HDPL_KEYWORD_DEVICE inline void accumulate(Context &ctx, unsigned result, const uint16_t *rows,
                                           const uint16_t *scores, unsigned n, typename Plan::Scores lines = {}) {
    if (!try_parallel_mac<Plan::ROWS, Plan::LONG_BATCH>(ctx, result, Plan::ACCUM, rows, scores, n, Plan::ROWS, lines)) {
        for (unsigned i = 0; i < n; ++i) {
            primitive_hmir_moe_loop_mac(ctx, result + i * Stripe::OUTPUT_BYTES,
                                        Plan::ACCUM + rows[i] * Stripe::OUTPUT_BYTES, Stripe::OUTPUT_BYTES,
                                        scores[i], true);
        }
    }
}

template<typename Plan>
HDPL_KEYWORD_DEVICE inline void project(Context &ctx, const expert::Weights &weights, const uint16_t *rows,
                                        const uint16_t *scores, unsigned n, bool full_k) {
    gather<Plan>(ctx, ctx.hartId % Stripe::RVS, rows, scores, n);
    device::barrierForRVsInThisTile(ctx);
    expert::compact<false, typename Plan::Layout>(ctx, weights, n, full_k);
    accumulate<Plan>(ctx, Plan::OUTPUT, rows, scores, n);
    // The next gather writes into the SM arena shared with this Down result.
    drain(ctx);
}

template<typename Plan>
TK_DEVICE inline void load_borrowed(Context &ctx, uint64_t gm, const uint16_t *rows, unsigned n, unsigned dest) {
    constexpr unsigned BASE  = signals::kPipelineLoadBase;
    constexpr unsigned DEPTH = 8;
    constexpr unsigned BYTES = Stripe::INPUT_BYTES;
    constexpr unsigned WORDS = BYTES / W4::SM_WORD_BYTES;
    static_assert(BASE + DEPTH <= signals::kNlActivateDone);
    // Rows in one queue span at most the dispatch group's GM workspace.
    constexpr uint64_t SPAN = uint64_t(Plan::GROUPS) * Plan::PASSES * Stripe::WORKSPACE;
    static_assert(SPAN / cmd::GmLine::UNIT < (1U << 20));
    static_assert(Stripe::WORKSPACE % cmd::GmLine::UNIT == 0 && BYTES % cmd::GmLine::UNIT == 0);
    const auto address = [&](unsigned row) {
        return gm + (row / Stripe::STRIPE) * Stripe::WORKSPACE + Stripe::PACKED_OFFSET +
               (ctx.tileId * Stripe::STRIPE + row % Stripe::STRIPE) * BYTES;
    };
    // A queue is in increasing token order. Any two source rows form a
    // strided GM load, even when they lie in different T256 workspaces.
    const unsigned loads = (n + 1) / 2;
    for (unsigned i = 0; i < loads; ++i) {
        const unsigned id = BASE + i % DEPTH;
        const auto src    = address(rows[2 * i]);
        const auto dst    = dest / W4::SM_WORD_BYTES + 2 * i * WORDS;
        if (i >= DEPTH) {
            sync::wait(id);
        }
        if (2 * i + 1 < n) {
            const auto pitch = static_cast<unsigned>(address(rows[2 * i + 1]) - src);
            dma::loadLocal(ctx, src, dst, cmd::linearLayout(2 * WORDS), cmd::gm_rows(2, pitch), id, cmd::gmExtent(BYTES));
        } else {
            cmd::LoadCmd<cmd::LinearDma<BYTES>>::issue(ctx, src, dst, id);
        }
    }
    for (unsigned i = 0; i < std::min(loads, DEPTH); ++i) {
        sync::wait(BASE + i);
    }
}

template<bool Load, typename Plan>
HDPL_KEYWORD_DEVICE inline void transfer_carry(Context &ctx, uint64_t gm, unsigned pos, unsigned sm, unsigned rows) {
    if (ctx.hartId % Stripe::RVS != 0) {
        return;
    }
    constexpr auto DONE = Load ? signals::kInputLoadDone : signals::kStoreDone;
    while (rows != 0) {
        const unsigned chunk = std::min(rows, Stripe::STRIPE - pos % Stripe::STRIPE);
        const auto addr      = gm + Plan::carry_offset(ctx.coreId, ctx.tileId, pos);
        const unsigned bytes = chunk * Stripe::OUTPUT_BYTES;
        const auto shape     = cmd::linearLayout(bytes / W4::SM_WORD_BYTES);
        const auto extent    = cmd::gmExtent(bytes);
        if constexpr (Load) {
            dma::loadLocal(ctx, addr, sm / W4::SM_WORD_BYTES, shape, 0, DONE, extent);
        } else {
            dma::storeLocal(ctx, sm / W4::SM_WORD_BYTES, addr, shape, 0, DONE, extent);
        }
        sync::wait(DONE);
        rows -= chunk;
        pos += chunk;
        sm += bytes;
    }
}

struct Resident {
    unsigned split, full;
};

// Each window keeps a single page of probabilities, read-only until refill.
template<unsigned Stripes>
HDPL_KEYWORD_DEVICE inline Resident scan(Context &ctx, uint64_t gm, unsigned pass, unsigned id,
                                         Queue<Stripes * Stripe::STRIPE> &split, Queue<Stripes * SMALL> &full) {
    using Plan             = Window<Stripes>;
    const unsigned scanned = pass ? Plan::GROUPS : Stripes;
    const unsigned page    = pass ? Plan::PAGE : Plan::PAGE / Plan::PASSES;
    const unsigned bytes   = page * Stripe::STRIPE * sizeof(uint16_t);
    if (id % page == 0) {
        drain(ctx);
        const auto src = gm + Stripe::PROB_OFFSET + ctx.coreId * Stripe::PROB_BYTES +
                         id * Stripe::STRIPE * sizeof(uint16_t);
        if (ctx.hartId % Stripe::RVS == 0) {
            constexpr unsigned DONE = signals::kParamLoadDone;
            if constexpr (Plan::PASSES == 1) {
                // Shorter windows load one strided page per tile without a cross-tile join.
                using Page = cmd::LocalDma<{
                    .rows        = Stripes,
                    .row_bytes   = Plan::PAGE * Stripe::STRIPE * sizeof(uint16_t),
                    .pitch_bytes = Stripe::WORKSPACE,
                }>;
                cmd::LoadCmd<Page>::issue(ctx, src, Plan::PROBS / W4::SM_WORD_BYTES, DONE);
            } else {
                // Fence prior readers before tile zero broadcasts the next page.
                constexpr unsigned TOTAL_BYTES = Plan::ROWS * Plan::PAGE * sizeof(uint16_t);
                static_assert(TOTAL_BYTES / W4::SM_WORD_BYTES <= 1u << 16);
                sync::command_barrier_4t(ctx);
                if (ctx.tileId == 0) {
                    const auto mask = cmd::physical_mask(cmd::TileMask{0b1111}, 0, ctx.corePhyId);
                    cmd::GmDmaCmd::load(ctx.chipId, mask, cmd::GmLine::from_bytes(cmd::Bytes{src}),
                                        cmd::SmWord::from_bytes(cmd::Bytes{Plan::PROBS}), DONE,
                                        cmd::linearLayout(TOTAL_BYTES / W4::SM_WORD_BYTES), cmd::gm_rows(scanned, Stripe::WORKSPACE), cmd::gmExtent(bytes));
                }
            }
            sync::wait(DONE);
        }
    }
    split.size = full.size = 0;
    Resident local{};
    drain(ctx);
    for (unsigned b = 0; b < scanned; ++b) {
        const unsigned src = Plan::PROBS + b * bytes + (id % page) * Stripe::STRIPE * sizeof(uint16_t);
        // Keep vid local to this stripe. Hoisting it across calls spills an m8 register on HDPL.
        unsigned vl = Stripe::STRIPE;
        asm volatile("" : "+r"(vl));
        const auto values = __riscv_vle16_v_u16m8(reinterpret_cast<const uint16_t *>(src), vl);
        const auto mask   = __riscv_vmsne_vx_u16m8_b2(values, 0, vl);
        unsigned hits;
        asm volatile("vpopc.m %0, %1" : "=r"(hits) : "vr"(mask));
        if (hits) {
            const bool full_k  = hits <= SMALL;
            auto *scores       = full_k ? full.scores + full.size : split.scores + split.size;
            auto *rows         = full_k ? full.rows + full.size : split.rows + split.size;
            const auto packed  = __riscv_vcompress_vm_u16m8(values, mask, vl);
            const auto ids     = __riscv_vadd_vx_u16m8(__riscv_vid_v_u16m8(vl), b * Stripe::STRIPE, vl);
            const auto offsets = __riscv_vcompress_vm_u16m8(ids, mask, vl);
            // The short queue reserves only SMALL entries per stripe.
            __riscv_vse16_v_u16m8(scores, packed, hits);
            __riscv_vse16_v_u16m8(rows, offsets, hits);
            if (full_k) {
                full.size += hits;
            } else {
                split.size += hits;
            }
        }
        if (b + 1 == Plan::GROUPS) {
            local = {split.size, full.size};
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
    return local;
}

template<unsigned Stripes, typename Plan>
HDPL_KEYWORD_DEVICE inline void project_page(Context &ctx, uint64_t workspace, const expert::Weights &weights,
                                             const Queue<Stripes * Stripe::STRIPE> &split, const Queue<Stripes * SMALL> &full,
                                             Resident local, unsigned pass, uint8_t *saved, unsigned &pos) {
    constexpr unsigned OUTPUT = Plan::OUTPUT;
    if constexpr (Plan::PASSES == 2) {
        if (!pass) {
            saved[0] = Plan::borrow_rows(local.split, split.size - local.split, Plan::LONG_BATCH, pos);
            saved[1] = Plan::borrow_rows(local.full, full.size - local.full, Plan::SHORT_BATCH, pos + saved[0]);
        }
    }
    const auto publish = [&](unsigned result, unsigned offset, const uint16_t *rows, const uint16_t *scores,
                             unsigned resident, unsigned remote, unsigned start = 0) {
        if (remote) {
            transfer_carry<false, Plan>(ctx, workspace, offset, result + resident * Stripe::OUTPUT_BYTES, remote);
            device::barrierForRVsInThisTile(ctx);
        }
        typename Plan::Scores lines{};
        if constexpr (Plan::GROUPED) {
            lines.base = Plan::LINES + start * MAC_SCORE_BYTES;
        }
        accumulate<Plan>(ctx, result, rows, scores, resident, lines);
    };
    bool pending  = false;
    unsigned held = 0;
    for (unsigned kind = 0; kind < 2; ++kind) {
        const bool full_k        = kind != 0;
        const unsigned available = full_k ? local.full : local.split;
        const auto *rows         = full_k ? full.rows : split.rows;
        const auto *scores       = full_k ? full.scores : split.scores;
        const unsigned take      = Plan::BORROW_LIMIT ? saved[kind] : 0;
        if (pass && take) {
            if (pending) {
                drain(ctx);
            }
            transfer_carry<true, Plan>(ctx, workspace, pos, OUTPUT, take);
            device::barrierForRVsInThisTile(ctx);
            accumulate<Plan>(ctx, OUTPUT, rows, scores, take);
            pending = true;
        }
        const unsigned end = pass ? available : available + take;
        for (unsigned at = pass ? take : 0; at < end;) {
            if (pending) {
                drain(ctx);
            }
            const unsigned count    = Plan::next_batch(end - at, full_k);
            const unsigned resident = std::min(available - at, count);
            const unsigned remote   = count - resident;
            // When Down is shared, keep the split scores at the front.
            // held + count fits its slot by the down_prefix check.
            // RV0 loads the borrowed suffix while the other RVs gather
            // resident inputs into the disjoint prefix. Join before TE.
            const unsigned rv = ctx.hartId % Stripe::RVS;
            if (!Plan::BORROW_LIMIT || !remote) {
                gather<Plan>(ctx, rv, rows + at, scores + at, resident, held);
            } else if (rv == 0) {
                load_borrowed<Plan>(ctx, workspace, rows + at + resident, remote, Plan::INPUT + resident * Stripe::INPUT_BYTES);
            } else {
                gather<Plan, Stripe::RVS - 1>(ctx, rv - 1, rows + at, scores + at, resident, held);
            }
            device::barrierForRVsInThisTile(ctx);
            if constexpr (Plan::PAIR_DOWN) {
                const unsigned tail    = !full_k && at + count == end ? count : 0;
                const unsigned reserve = Plan::down_prefix(tail, local.full, Plan::BORROW_LIMIT ? saved[1] : 0, pass);
                expert::compact<false, typename Plan::Layout>(ctx, weights, count, full_k, {reserve, held});
                if (reserve) {
                    // The previous MAC drained before gather. No new MAC exists until Down runs.
                    pending = false;
                    held    = count;
                    at += count;
                    continue;
                }
                if (held) {
                    // Down writes [full, split]. Publish split first to preserve both
                    // the original MAC order and the carry order of the next window.
                    const unsigned borrowed = Plan::BORROW_LIMIT && !pass ? saved[0] : 0;
                    const unsigned here     = held - borrowed;
                    const unsigned first    = local.split - here;
                    publish(OUTPUT + count * Stripe::OUTPUT_BYTES, pos - borrowed, split.rows + first, split.scores + first,
                            here, borrowed);
                    drain(ctx);
                }
            } else {
                expert::compact<false, typename Plan::Layout>(ctx, weights, count, full_k);
            }
            publish(OUTPUT, pos, rows + at, scores + at, resident, remote, held);
            held    = 0;
            pending = true;
            at += count;
        }
        pos += take;
    }
}

template<typename Plan>
HDPL_KEYWORD_DEVICE inline void prepare(Context &ctx, uint64_t silu_lut) {
    using Layout = typename Plan::Layout;
    if (ctx.hartId % Stripe::RVS == 0) {
        nl::loadTable(ctx, silu_lut);
        sync::wait(signals::kNlTableDone);
    }
    // Keep zero bias and padding in the field records across the whole window.
    constexpr unsigned rows = Layout::WB_ORDER ? expert::TileDownFields::CLEAR_ROWS : 1;
    primitive_hmir_moe_loop_fill_zero_sm(ctx, expert::Bias * W4::SM_WORD_BYTES, rows, W4::DOWN_BIAS_BYTES);
    if constexpr (Layout::WB_ORDER) {
        using Input                   = expert::TileInputFields;
        constexpr unsigned clear_rows = (Plan::DUAL_FIELDS ? 2 : 1) * Input::CLEAR_ROWS;
        primitive_hmir_moe_loop_fill_zero_sm(ctx, Input::BASE_BYTES, clear_rows, W4::DOWN_BIAS_BYTES);
    }
}

// Each tile independently computes the same cut from all 256 experts.
// Its four RVs share their counts through tile-local SM.
template<typename SM>
TK_DEVICE_INLINE void count_experts(Context &ctx, unsigned rv, uint16_t (&counts)[ExpertBalance::EXPERTS]) {
    using B = ExpertBalance;
    static_assert(SM::BALANCED && SM::COUNTS + SM::COUNT_BYTES <= expert::TileInputFields::BASE_BYTES);
    const auto *prob     = reinterpret_cast<const uint16_t *>(SM::PROBS);
    auto *scratch        = reinterpret_cast<uint16_t *>(SM::COUNTS);
    const unsigned first = rv * B::QUARTER;
    for (unsigned id = first; id < first + B::QUARTER; ++id) {
        unsigned vl = Stripe::STRIPE;
        asm volatile("" : "+r"(vl));
        const auto values = __riscv_vle16_v_u16m8(prob + id * Stripe::STRIPE, vl);
        const auto mask   = __riscv_vmsne_vx_u16m8_b2(values, 0, vl);
        unsigned hits;
        asm volatile("vpopc.m %0, %1" : "=r"(hits) : "vr"(mask));
        counts[id] = hits;
    }
    const auto local = __riscv_vle16_v_u16m2(counts + first, B::QUARTER);
    __riscv_vse16_v_u16m2(scratch + first, local, B::QUARTER);
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);
    const auto all = __riscv_vle16_v_u16m8(scratch, B::EXPERTS);
    __riscv_vse16_v_u16m8(counts, all, B::EXPERTS);
    device::barrier::rvWaitForRvvDone(ctx);
}

// A single T256 stripe never splits an expert between the Full-K and
// Split-K queues. Each RV keeps the current and next active id in order.
template<bool Balanced>
TK_DEVICE inline unsigned scan_next(Context &ctx, const uint16_t *prob, unsigned id, unsigned end, const uint16_t *counts, Queue<Stripe::STRIPE> &batch) {
    for (; id < end; ++id) {
        if constexpr (Balanced) {
            if (!counts[id]) {
                continue;
            }
        }
        unsigned vl = Stripe::STRIPE;
        asm volatile("" : "+r"(vl));
        const auto values = __riscv_vle16_v_u16m8(prob + id * Stripe::STRIPE, vl);
        const auto mask   = __riscv_vmsne_vx_u16m8_b2(values, 0, vl);
        unsigned hits;
        if constexpr (Balanced) {
            hits = counts[id];
        } else {
            asm volatile("vpopc.m %0, %1" : "=r"(hits) : "vr"(mask));
        }
        if (hits) {
            const auto scores = __riscv_vcompress_vm_u16m8(values, mask, vl);
            const auto rows   = __riscv_vcompress_vm_u16m8(__riscv_vid_v_u16m8(vl), mask, vl);
            __riscv_vse16_v_u16m8(batch.scores, scores, hits);
            __riscv_vse16_v_u16m8(batch.rows, rows, hits);
            batch.size = hits;
            break;
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
    return id;
}

template<typename SM>
TK_DEVICE inline void route_single(Context &ctx, uint64_t base, const uint64_t *tables) {
    using Layout = typename SM::Layout;
    static_assert(SM::DUAL_FIELDS && SM::ROWS == Stripe::STRIPE && Layout::ROUTED_BITS == 4);
    constexpr bool BALANCED = SM::BALANCED;
    const unsigned rv       = ctx.hartId % Stripe::RVS;
    const unsigned offset   = BALANCED ? 0 : ctx.coreId * Stripe::EXPERTS_PER_CORE;
    const auto weights      = [&](unsigned id) { return weights_for<Layout::ROUTED_BITS>(tables, offset + id, ctx.tileId); };
    if (rv == 0) {
        using Read = cmd::LoadCmd<cmd::LinearDma<SM::PROB_BYTES>>;
        Read::issue(ctx, base + Stripe::PROB_OFFSET + offset * Stripe::STRIPE * sizeof(uint16_t), SM::PROBS / W4::SM_WORD_BYTES, signals::kParamLoadDone);
        sync::wait(signals::kParamLoadDone);
    }
    drain(ctx);

    const auto load_fields = [&](unsigned id, unsigned n) {
        const auto w = weights(id);
        if (n <= SMALL) {
            small::prefetch::DualFields::load(ctx, w);
        } else {
            expert::load_scales(ctx, w.gate);
        }
    };
    const auto load_gate = [&](unsigned id, unsigned n) {
        const auto w = weights(id);
        if (n <= SMALL) {
            expert::fetch<false, Layout::ROUTED_BITS>(ctx, w.gate.mantissa, 0);
        } else {
            expert::fetchHalf<Layout::ROUTED_BITS>(ctx, w.gate.mantissa, 0);
        }
    };
    if (rv == 0) {
        sync::command_barrier_4t(ctx);
    }
    const auto *prob = reinterpret_cast<const uint16_t *>(SM::PROBS);
    alignas(64) uint16_t counts[BALANCED ? ExpertBalance::EXPERTS : 1];
    unsigned begin = 0, end = Stripe::EXPERTS_PER_CORE;
    if constexpr (BALANCED) {
        count_experts<SM>(ctx, rv, counts);
        const unsigned cut = ExpertBalance::cut(counts);
        begin              = ctx.coreId ? cut : 0;
        end                = ctx.coreId ? ExpertBalance::EXPERTS : cut;
    }
    Queue<Stripe::STRIPE> queued[2];
    unsigned slot = 0;
    unsigned id   = scan_next<BALANCED>(ctx, prob, begin, end, counts, queued[slot]);
    if (rv == 0 && id != end) {
        load_fields(id, queued[slot].size);
        load_gate(id, queued[slot].size);
    }
    while (id != end) {
        const unsigned next = scan_next<BALANCED>(ctx, prob, id + 1, end, counts, queued[slot ^ 1]);
        const auto &batch   = queued[slot];
        const unsigned n    = batch.size;
        gather<SM>(ctx, rv, batch.rows, batch.scores, n);
        device::barrierForRVsInThisTile(ctx);
        if (rv == 0) {
            const auto w = weights(id);
            // Down uses slots 2, 0, 1, 2. The join before block 2 releases
            // slot 0 on all receivers while blocks 2 and 3 use slots 1 and 2.
            const auto advance = [&]() {
                if (next != end) {
                    load_gate(next, queued[slot ^ 1].size);
                }
            };
            if (n <= SMALL) {
                small::prefetch::compute_ready<Layout::INPUT, Layout>(ctx, w, n, w, false, advance);
            } else {
                expert::compute_rows<false, Layout, expert::ImmediateDown, true>(ctx, w, n, false, {}, advance);
            }
        }
        device::barrierForRVsInThisTile(ctx);
        if (rv == 0 && next != end) {
            load_fields(next, queued[slot ^ 1].size);
        }
        accumulate<SM>(ctx, SM::OUTPUT, batch.rows, batch.scores, n, {SM::LINES});
        // Gather reuses the current Down output. Only Gate loads may overlap the MAC.
        drain(ctx);
        if (rv == 0) {
            // A new Gate cannot reclaim slots 1 and 2 until all tiles
            // have finished the previous Down. Its first load uses slot 0.
            if (next != end) {
                device::barrier::alignCmdInThisCore(ctx);
            } else {
                expert::finish_down(ctx);
            }
        }
        id = next;
        slot ^= 1;
    }
}
} // namespace routed

// Collective on one core per stripe. Stage FP16 128C rows in SM,
// gathering 64 channels per tile out of each 256-channel pack group.
// Store the resulting tile-major bytes at PrefillLayout::PACKED_OFFSET.
template<unsigned RawBytes = 0, unsigned PackedBytes = PrefillLayout::OUTPUT_TILE_BYTES>
TK_DEVICE inline void pack_stripe(Context &ctx, uint64_t x, uint64_t workspace) {
    if (ctx.compatVersion < 2) {
        ctx.unsupported("Input vector packing requires XH2 ECO2 or later");
        return;
    }
    using P                     = PrefillLayout;
    using W4                    = P::W4;
    using VP                    = cmd::VectorCmd;
    constexpr unsigned CHANNELS = 256;
    constexpr unsigned PITCH    = CHANNELS * sizeof(uint16_t);
    constexpr unsigned FRAGMENT = PITCH / W4::TILES;
    constexpr unsigned GROUPS   = P::STRIPE * (W4::INPUT_CHANNELS / CHANNELS);
    constexpr unsigned SRC      = RawBytes / W4::SM_WORD_BYTES;
    constexpr unsigned DEST     = PackedBytes / W4::SM_WORD_BYTES;
    static_assert((RawBytes | PackedBytes) % W4::GM_LINE_BYTES == 0);
    static_assert(GROUPS * FRAGMENT == P::OUTPUT_TILE_BYTES && RawBytes + P::OUTPUT_TILE_BYTES <= PackedBytes);
    static_assert(PackedBytes + P::PACKED_TILE_BYTES <= expert::Compact::BYTES);
    using Load  = cmd::LocalDma<{.rows = GROUPS, .row_bytes = FRAGMENT, .pitch_bytes = PITCH}>;
    using Store = cmd::LinearDma<P::PACKED_TILE_BYTES>;
    if (ctx.hartId % P::RVS == 0) {
        cmd::LoadCmd<Load>::issue(ctx, x + ctx.tileId * FRAGMENT, SRC, signals::kInputLoadDone);
        sync::wait(signals::kInputLoadDone);
        constexpr auto DONE = signals::kPack256CBase;
        vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(SRC, DEST) | VP::Sync | DONE,
                              cmd::VectorLayout<1, P::STRIPE, W4::INPUT_WORDS, W4::INPUT_WORDS>::bits,
                              cmd::VectorLayout<1, P::STRIPE, W4::OUTPUT_WORDS, W4::OUTPUT_WORDS>::bits, VP::buffers(SRC, DEST));
        sync::wait(DONE);
        const auto out = workspace + P::PACKED_OFFSET + ctx.tileId * P::PACKED_TILE_BYTES;
        cmd::StoreCmd<Store>::issue(ctx, DEST, out, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}

// Collective on both cores. Provide consecutive PrefillLayout workspaces
// with packed inputs and FP16 probabilities [expert, token] from T256 Top-K.
// tables holds the Gate, Up and Down GM bases from WeightLayout.expert.
// A single stripe can read the same WB-ordered Down table as grouped dispatch.
// Both passes may reuse bytes before PACKED_OFFSET for partials and carry.
template<unsigned Stripes, bool Grouped = false, bool WbOrder = Grouped, unsigned RoutedBits = 4, bool Retain = false, bool Balanced = false>
HDPL_KEYWORD_DEVICE __attribute__((aligned(8))) inline void routed_stripes(Context &ctx, uint64_t workspace,
                                                                           const uint64_t *tables, uint64_t silu_lut) {
    using namespace routed;
    using SM = Window<Stripes, Grouped, WbOrder, RoutedBits, Balanced>;
    static_assert(!Balanced || Retain);
    if (ctx.compatVersion < 2 || ctx.numOfCores != Stripe::CORES) {
        ctx.unsupported("Routed experts require two XH2 ECO2 cores");
        return;
    }
    // Either core may have produced any of these stripes. Complete all stores before loading them.
    device::barrierForTilesInAllCores(ctx);
    uint8_t saved[Stripe::EXPERTS_PER_CORE][2];
    Queue<Stripes * Stripe::STRIPE> split;
    Queue<Stripes * SMALL> full;
    for (unsigned pass = 0; pass < SM::PASSES; ++pass) {
        const auto base = workspace + pass * SM::GROUPS * Stripe::WORKSPACE;
        if constexpr (!SM::PAGED) {
            prepare<SM>(ctx, silu_lut);
        }
        if (ctx.hartId % Stripe::RVS == 0) {
            using Packed            = cmd::LinearDma<Stripe::PACKED_TILE_BYTES>;
            using Probs             = cmd::LinearDma<Stripe::PROB_BYTES>;
            constexpr unsigned DONE = signals::kPipelineLoadBase;
            for (unsigned s = 0; s < SM::GROUPS; ++s) {
                const auto gm     = base + s * Stripe::WORKSPACE;
                const auto packed = gm + Stripe::PACKED_OFFSET + ctx.tileId * Stripe::PACKED_TILE_BYTES;
                cmd::LoadCmd<Packed>::issue(ctx, packed, (SM::PACKED + s * Stripe::PACKED_TILE_BYTES) / W4::SM_WORD_BYTES, DONE);
                if constexpr (!SM::PAGED) {
                    const auto probs = gm + Stripe::PROB_OFFSET + ctx.coreId * Stripe::PROB_BYTES;
                    cmd::LoadCmd<Probs>::issue(ctx, probs, (SM::PROBS + s * Stripe::PROB_BYTES) / W4::SM_WORD_BYTES, DONE + 1);
                }
                sync::waitAll<DONE, SM::PAGED ? 1 : 2>();
                primitive_hmir_moe_loop_fill_zero_sm(ctx, SM::ACCUM + s * Stripe::OUTPUT_TILE_BYTES, Stripe::STRIPE, Stripe::OUTPUT_BYTES);
            }
        }
        if constexpr (SM::PAGED) {
            prepare<SM>(ctx, silu_lut);
        }
        if constexpr (SM::DUAL_FIELDS) {
            route_single<SM>(ctx, base, tables);
        } else {
            // Keep expert ID order within each core. Each token belongs to at most one queue per expert.
            unsigned pos = 0;
            for (unsigned id = 0; id < Stripe::EXPERTS_PER_CORE; ++id) {
                if constexpr (SM::PAGED) {
                    const auto local   = scan<Stripes>(ctx, base, pass, id, split, full);
                    const auto weights = weights_for<RoutedBits>(tables, ctx.coreId * Stripe::EXPERTS_PER_CORE + id, ctx.tileId);
                    project_page<Stripes, SM>(ctx, workspace, weights, split, full, local, pass, saved[id], pos);
                } else {
                    collect<Stripes>(ctx, id, split, full);
                    if (!split.size && !full.size) {
                        continue;
                    }
                    const auto weights = weights_for<RoutedBits>(tables, ctx.coreId * Stripe::EXPERTS_PER_CORE + id, ctx.tileId);
                    for (unsigned start = 0; start < split.size;) {
                        const unsigned count = split_batch(split.size - start);
                        project<SM>(ctx, weights, split.rows + start, split.scores + start, count, false);
                        start += count;
                    }
                    if (full.size) {
                        project<SM>(ctx, weights, full.rows, full.scores, full.size, true);
                    }
                }
            }
        }
        // Finish both cores before core 1 writes its partial to core 0 at SM
        // zero. In pass two this also retires every read of the GM carry.
        device::barrierForTilesInAllCores(ctx);
        if constexpr (Retain) {
            // The paired shared expert reduces these partials directly from SM.
            static_assert(SM::DUAL_FIELDS && SM::PASSES == 1 && SM::GROUPS == 1);
            return;
        }
        for (unsigned s = 0; s < SM::GROUPS; ++s) {
            const auto out = base + s * Stripe::WORKSPACE + ctx.tileId * Stripe::OUTPUT_TILE_BYTES;
            primitive_hmir_moe_loop_core_reduce(ctx, SM::ACCUM + s * Stripe::OUTPUT_TILE_BYTES, out,
                                                Stripe::STRIPE, Stripe::OUTPUT_BYTES, true);
        }
    }
}
} // namespace tiiny::moe
