#include "prefetch.h"
#include "score.h"
#if TK_BLOCK_ROWS > 1
#include "prefix.h"
#endif

namespace tiiny::qsa_block {
using namespace qsa_select;
constexpr unsigned TOKENS        = TK_BLOCK_ROWS;
constexpr unsigned QUERY_BYTES   = HEADS * ROW_BYTES;
constexpr unsigned SCORE_BYTES   = GROUPS * sizeof(float);
constexpr unsigned INDEX_QUERY   = causal::INPUT_COUNT;
constexpr unsigned INDEX_NEW     = INDEX_QUERY + 1;
constexpr unsigned INDEX_HISTORY = INDEX_NEW + 1;

// All selector addresses below are bytes. Masks use one contiguous bank just
// above the attention scratch area. Each query owns one full flag row.
constexpr unsigned MASKS   = qsa::MASK * WORD;
constexpr unsigned QUERIES = MASKS + TOKENS * GROUPS;
constexpr unsigned KEYS    = QUERIES + TOKENS * QUERY_BYTES;
constexpr unsigned SCORES  = KEYS + PART * ROW_BYTES;
static_assert(TOKENS == 1 || TOKENS == 2 || TOKENS == 4 || TOKENS == 8);
static_assert(GROUPS * GROUP == causal::CAPACITY && WORD == causal::WORD_BYTES);
static_assert(SCORES + TOKENS * SCORE_BYTES <= mem::kSmLimitBytes);
static_assert(TOKENS != 1 || SCORES + SCORE_BYTES <= qsa::PrefixRead::RAW_VALUES * WORD);

HDPL_KEYWORD_DEVICE inline void commit_keys(Context &ctx, unsigned old) {
    constexpr unsigned NEW_GROUPS = TOKENS < GROUP ? 1 : TOKENS / GROUP;
    using Transfer                = cmd::LinearDma<NEW_GROUPS * ROW_BYTES>;
    if (ctx.coreId == 0 && ctx.tileId == 0 && ctx.hartId % RVS == 0) {
        const auto *gm = ctx.variableMemSpaces;
        cmd::LoadCmd<Transfer>::issue(ctx, gm[INDEX_NEW], 0, signals::kInputLoadDone);
        sync::wait(signals::kInputLoadDone);
        cmd::StoreCmd<Transfer>::issue(ctx, 0, gm[INDEX_HISTORY] + old / GROUP * ROW_BYTES, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
    }
    device::barrierForTilesInAllCores(ctx);
}

HDPL_KEYWORD_DEVICE inline void score_block(Context &ctx, unsigned old, unsigned base) {
    const unsigned rv = ctx.hartId % RVS;
    // Keys can be committed as a batch. Only groups complete by this query's
    // own causal position can participate in its ranking.
    for (unsigned i = 0; i < TOKENS; ++i) {
        const unsigned visible = (old + i + 1) / GROUP;
        if (visible > BUDGET && visible > base) {
            const unsigned n = visible - base < PART ? visible - base : PART;
            score_keys(rv, n, QUERIES + i * QUERY_BYTES, KEYS, SCORES + i * SCORE_BYTES);
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);
    // Send all rows in a single strided copy. The selector on the root
    // reads only the valid score prefix of each row.
    if (base != 0 && rv == 0) {
        using Copy            = cmd::SmDmaCmd;
        const auto root       = score_root(ctx.coreId, ctx.corePhyId);
        const auto dst        = (SCORES + base * sizeof(float)) / WORD;
        constexpr auto layout = cmd::VectorLayout<1, TOKENS, PART * sizeof(float) / WORD, SCORE_BYTES / WORD>::bits;
        const auto ctrl       = Copy::Remote | Copy::addresses(SCORES / WORD, dst) | (signals::kGatherBase + base / PART);
        dma::issueCopy(Copy::route(root, 1ULL << ctx.chipId), ctrl, layout, layout, Copy::buffers(SCORES / WORD, dst));
    }
}

HDPL_KEYWORD_DEVICE inline void select_block(Context &ctx, unsigned old, qsa::PrefixRead prefix) {
    const unsigned groups = (old + TOKENS) / GROUP;
    const unsigned base   = (ctx.coreId * CORE_TILES + ctx.tileId) * PART;
    const unsigned rv     = ctx.hartId % RVS;
    if (base < groups) {
        const unsigned count = groups - base < PART ? groups - base : PART;
        const auto *gm       = ctx.variableMemSpaces;
        load_inputs<TOKENS, QUERIES, KEYS>(ctx, gm[INDEX_QUERY], gm[INDEX_HISTORY], groups, base, count);
    }
    // All tiles need KV, including those without an active selector partition.
    if (TOKENS == 1 && rv == 0) {
        prefix.issue(ctx);
    }
    if (base < groups) {
        score_block(ctx, old, base);
    }
    if (base == 0) {
        if (rv == 0) {
            for (unsigned tile = 1; tile * PART < groups; ++tile) {
                sync::wait(signals::kGatherBase + tile);
            }
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        if constexpr (TOKENS > 1) {
            device::barrierForRVsInThisTile(ctx);
        }
        for (unsigned i = rv; i < TOKENS; i += RVS) {
            select(SCORES + i * SCORE_BYTES, MASKS + i * GROUPS, old + i + 1);
        }
        if (rv < TOKENS) {
            device::barrier::rvWaitForRvvDone(ctx);
        }
        if constexpr (TOKENS > 1) {
            device::barrierForRVsInThisTile(ctx);
        }
        if (rv == 0) {
            using Copy      = cmd::SmDmaCmd;
            const auto root = score_root(0, ctx.corePhyId);
            const cmd::PhysicalMask peers{((1u << TILES) - 1) ^ root.value};
            constexpr auto layout = cmd::linearLayout(TOKENS * GROUPS / WORD);
            constexpr auto ctrl   = Copy::Remote | Copy::addresses(qsa::MASK, qsa::MASK) | signals::kRowTransferBase;
            dma::issueCopy(Copy::route(peers, 1ULL << ctx.chipId), ctrl, layout, layout, Copy::buffers(qsa::MASK, qsa::MASK));
        }
    } else if (rv == 0) {
        sync::wait(signals::kRowTransferBase);
    }
    device::barrierForTilesInAllCores(ctx);
}
} // namespace tiiny::qsa_block

TK_KERNEL() {
    using namespace tiiny;
    using namespace tiiny::qsa_block;
    static_assert(TIINY_NUM_INPUTS == INDEX_HISTORY + 1 && TIINY_NCORE == 2);
    constexpr unsigned GM = device::GM_MEMSPACE_START;
    const auto old        = readScalarInGm(ctx, GM + causal::OLD_LENGTH, 4, 0, false);
    const auto count      = readScalarInGm(ctx, GM + causal::NEW_LENGTH, 4, 0, false, device::nullopt, TOKENS);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2 || old > causal::CAPACITY - TOKENS || count != TOKENS) {
        ctx.unsupported("Expected a complete QSA decode block on two ECO2 cores");
        return;
    }
    // A T2 append at lane 0 or 1 only extends the tail. The placeholder
    // produced by the pool must not overwrite the next key in that case.
    if ((old + TOKENS) / GROUP > old / GROUP) {
        commit_keys(ctx, old);
    }
    const bool masked = (old + TOKENS) / GROUP > BUDGET;
    const qsa::PrefixRead prefix{TOKENS == 1 ? static_cast<unsigned>(old) / causal::SEGMENT : 0};
    if (masked) {
        select_block(ctx, old, prefix);
    } else if (TOKENS == 1 && ctx.hartId % RVS == 0) {
        prefix.issue(ctx);
    }
    const unsigned first = TOKENS == 1 ? 0 : old / causal::SEGMENT * causal::SEGMENT;
#if TK_BLOCK_ROWS > 1
    qsa::prefix::run(ctx, first, masked);
#endif
    // Append sequentially so V is requantized with the exact per-row tail.
    for (unsigned i = 0; i < TOKENS; ++i) {
        if (ctx.hartId % RVS == 0) {
            causal::append(ctx, old + i, i);
        }
        device::barrierForTilesInThisCore(ctx, true);
        if (ctx.hartId % RVS == 0) {
#if TK_BLOCK_ROWS > 1
            if (i && first) {
                qsa::prefix::restore(ctx, i);
            }
#else
            causal::begin_decode<qsa::COLUMNS>(ctx);
            prefix.finish(ctx);
#endif
            const unsigned length = old + i + 1;
            const unsigned mask   = length / GROUP > BUDGET ? qsa::MASK + i * GROUPS / WORD : 0;
            qsa::decode_pages<TOKENS == 1>(ctx, length, mask, i, first);
        }
        device::barrierForRVsInThisTile(ctx);
    }
}
