// 8-tile pipelined LocalDma64 row gather (with optional mask-tail trimming and zero-aligned tail fill).
#include "gather_rows_config_gen.h"
#ifdef HDPL_CC
#include <hmipu_vector.h>
#endif
#include <tiiny/entry.h>
#include "device/DCacheUtil.h"
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/isa/local_dma.h>

namespace gather_rows {

using Config = tiiny::gather::gen::Config;

static_assert(Config::TableRows > 0);
static_assert(Config::OutRows > 0u && Config::OutRows % 64u == 0u);
static_assert(Config::Width > 0u && Config::Width % 128u == 0u);
static_assert(Config::MaskOffset <= Config::MaskLen);
static_assert(Config::Sm::RingSlots % 16u == 0u);
static_assert(Config::Sm::ZeroBank % 64u == 0u);

#ifdef TIINY_SCRATCH_SLOT
static_assert(TIINY_NCORE == 2);
static_assert(TIINY_NUM_INPUTS == (Config::MaskLen > 0u ? 3 : 2));
static_assert(Config::PortSlots::Table == 0u);
static_assert(Config::PortSlots::Indices == 1u);
static_assert(Config::PortSlots::Scratch == TIINY_SCRATCH_SLOT);
static_assert(Config::PortSlots::Output == TIINY_OUTPUT_SLOT);
#endif

constexpr unsigned ROW_BYTES                 = Config::Width * 2u;
constexpr unsigned ROW_CHUNKS_64             = ROW_BYTES / 64u;
constexpr unsigned SLOT_UNITS                = ROW_BYTES / 16u;
constexpr unsigned RING_BASE_UNITS           = Config::Sm::RingSlots / 16u;
constexpr unsigned PIPELINE_DEPTH            = 4u;
constexpr unsigned ZERO_BANK_BYTES           = Config::Sm::ZeroBank;
constexpr unsigned ZERO_BANK_UNITS           = ZERO_BANK_BYTES / 16u;
constexpr unsigned long long LOAD_DONE_BASE  = 210ULL;
constexpr unsigned long long STORE_DONE_BASE = 214ULL;
constexpr unsigned long long ZERO_DONE       = 218ULL;
static_assert(ROW_CHUNKS_64 > 0u && ROW_CHUNKS_64 <= 4096u);
static_assert((Config::MaskLen > 0u && Config::ZeroAlign > 0u ? 5u : 4u) * ROW_BYTES <= 65536u);

using RowLayout = tiiny::cmd::LocalDma64<ROW_CHUNKS_64, 64, 64>;
using RowLoad   = tiiny::cmd::LoadCmd<RowLayout>;
using RowStore  = tiiny::cmd::StoreCmd<RowLayout>;

TK_DEVICE_INLINE bool is_masked_fp16(uint16_t bits) {
    return (bits & 0x8000u) != 0u && (bits & 0x7c00u) >= (29u << 10);
}

TK_DEVICE_INLINE uint64_t row_source_address(uint64_t source_base, const int32_t *indices, unsigned row_index) {
    int32_t source_row = indices[row_index];
    if (source_row < 0 || source_row >= Config::TableRows) {
        source_row = 0;
    }
    return source_base + static_cast<uint64_t>(source_row) * static_cast<uint64_t>(ROW_BYTES);
}

template<typename C>
TK_DEVICE_INLINE void run(Context &ctx) {
    if (ctx.hartId % 4u == 0u) {
        const uint64_t source_base = ctx.variableMemSpaces[C::PortSlots::Table];
        const uint64_t index_base  = ctx.variableMemSpaces[C::PortSlots::Indices];
        const uint64_t output_base = ctx.variableMemSpaces[C::PortSlots::Output];

        device::invalidateDCache(ctx, index_base, static_cast<uint64_t>(C::OutRows) * 4ULL);
        unsigned active_rows = C::OutRows;
        if constexpr (C::MaskLen > 0u) {
            const uint64_t mask_base = ctx.variableMemSpaces[C::PortSlots::Mask];
            device::invalidateDCache(ctx, mask_base, static_cast<uint64_t>(C::MaskLen) * 2ULL);
            device::barrier::alignRvInThisCore(ctx, true);

            const uint16_t *mask = reinterpret_cast<const uint16_t *>(mask_base);
            unsigned trimmed     = C::MaskLen;
            while (trimmed > C::MaskOffset && (trimmed & 3u) != 0u && is_masked_fp16(mask[trimmed - 1u])) {
                --trimmed;
            }
            if (trimmed > C::MaskOffset && (trimmed & 3u) == 0u) {
                const uint64_t *mask_words = reinterpret_cast<const uint64_t *>(mask);
                while (trimmed >= C::MaskOffset + 4u && mask_words[(trimmed >> 2) - 1u] == 0xfbfffbfffbfffbffULL) {
                    trimmed -= 4u;
                }
                while (trimmed > C::MaskOffset && is_masked_fp16(mask[trimmed - 1u])) {
                    --trimmed;
                }
            }
            const unsigned tail = trimmed - C::MaskOffset;
            active_rows         = tail < C::OutRows ? tail : C::OutRows;
        } else {
            device::barrier::alignRvInThisCore(ctx, true);
        }

        const unsigned tile    = static_cast<unsigned>(ctx.coreId) * 4u + static_cast<unsigned>(ctx.tileId);
        const unsigned start   = (active_rows * tile) / 8u;
        const unsigned end     = (active_rows * (tile + 1u)) / 8u;
        const unsigned count   = end - start;
        const int32_t *indices = reinterpret_cast<const int32_t *>(index_base);

        if (count > 0u) {
            unsigned loaded           = 0u;
            unsigned stored           = 0u;
            unsigned completed_stores = 0u;
            const unsigned prime      = count < 2u ? count : 2u;
            for (; loaded < prime; ++loaded) {
                const unsigned slot = loaded & 3u;
                RowLoad::issue(ctx, row_source_address(source_base, indices, start + loaded),
                               RING_BASE_UNITS + slot * SLOT_UNITS, LOAD_DONE_BASE + slot);
            }
            while (stored < count) {
                const unsigned store_slot = stored & 3u;
                tiiny::sync::wait(LOAD_DONE_BASE + store_slot);
                RowStore::issue(ctx, RING_BASE_UNITS + store_slot * SLOT_UNITS,
                                output_base + static_cast<uint64_t>(start + stored) * ROW_BYTES,
                                STORE_DONE_BASE + store_slot);
                ++stored;
                if (loaded < count) {
                    if (loaded >= PIPELINE_DEPTH) {
                        tiiny::sync::wait(STORE_DONE_BASE + (completed_stores & 3u));
                        ++completed_stores;
                    }
                    const unsigned load_slot = loaded & 3u;
                    RowLoad::issue(ctx, row_source_address(source_base, indices, start + loaded),
                                   RING_BASE_UNITS + load_slot * SLOT_UNITS, LOAD_DONE_BASE + load_slot);
                    ++loaded;
                }
            }
            while (completed_stores < stored) {
                tiiny::sync::wait(STORE_DONE_BASE + (completed_stores & 3u));
                ++completed_stores;
            }
        }

        if constexpr (C::MaskLen > 0u && C::ZeroAlign > 0u) {
            if (active_rows > 0u) {
                const unsigned aligned  = ((active_rows + C::ZeroAlign - 1u) / C::ZeroAlign) * C::ZeroAlign;
                const unsigned zero_end = aligned < C::OutRows ? aligned : C::OutRows;
                if (zero_end > active_rows) {
                    const unsigned zero_rows  = zero_end - active_rows;
                    const unsigned zero_start = active_rows + (zero_rows * tile) / 8u;
                    const unsigned zero_limit = active_rows + (zero_rows * (tile + 1u)) / 8u;
                    if (zero_limit > zero_start) {
                        const vuint16m1_t zero_vector = __riscv_vmv_v_x_u16m1(0u, 32);
                        for (unsigned offset = 0u; offset < ROW_BYTES; offset += 64u) {
                            __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(ZERO_BANK_BYTES + offset), zero_vector,
                                                  32);
                        }
                        device::barrier::rvWaitForRvvDone(ctx);
                        for (unsigned row = zero_start; row < zero_limit; ++row) {
                            RowStore::issue(ctx, ZERO_BANK_UNITS, output_base + static_cast<uint64_t>(row) * ROW_BYTES,
                                            ZERO_DONE);
                            tiiny::sync::wait(ZERO_DONE);
                        }
                    }
                }
            }
        }

        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}

} // namespace gather_rows

TK_KERNEL() {
    gather_rows::run<gather_rows::Config>(ctx);
}
