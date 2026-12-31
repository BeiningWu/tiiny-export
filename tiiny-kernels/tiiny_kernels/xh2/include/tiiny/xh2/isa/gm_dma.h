#pragma once
// XH2 GM transfer field encoder. Callers supply 64-byte lines for GM and 16-byte units for SM.
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>
#include <tiiny/xh2/isa/buffer.h>
#include <tiiny/xh2/isa/gm_layout.h>
#include <tiiny/xh2/isa/route.h>
#include <tiiny/xh2/isa/sync.h>

namespace tiiny::cmd {
struct GmDmaCmd {
    static constexpr uint64_t Raw = (64ULL - 1) << 28;
    // A 64-element W4 group in GM is sign-extended into 64 bytes of BFP mantissas in SM.
    static constexpr uint64_t Dequantize = 1ULL << 54;
    static constexpr uint64_t BfpToBfp   = 3ULL << 55;
    static constexpr uint64_t W4         = ((32ULL - 1) << 28) | Dequantize | BfpToBfp | (4ULL << 57);

    template<unsigned Bits>
    static constexpr uint64_t packedWeight() {
        static_assert(Bits >= 4 && Bits <= 8);
        if constexpr (Bits == 8) {
            return Raw;
        }
        return ((uint64_t(Bits) * 8ULL - 1) << 28) | Dequantize | BfpToBfp | (uint64_t(Bits) << 57);
    }

    static constexpr uint64_t DestinationSync    = SyncCmd::SMD;
    static constexpr uint64_t SourceSync         = SyncCmd::DMS;
    static constexpr uint64_t StoreFp16          = (5ULL << 30) | SourceSync;
    static constexpr uint64_t StoreRoute         = 63ULL << 7;
    static constexpr uint64_t DefaultLoadExtent  = gmExtent(64, 4, 64);
    static constexpr uint64_t DefaultStoreExtent = gmExtent(64);

    static constexpr uint64_t distribute(uint64_t groups, bool enabled = true) {
        return (uint64_t(enabled) << 12) | Field<13, 16>::pack(groups);
    }

    static constexpr void gmLine(uint64_t line, uint64_t &word) {
        word |= GmLine::Index::pack(line);
    }

    static constexpr void loadDestination(uint64_t sm, uint64_t &word) {
        word |= Field<38, 18>::pack(sm);
    }

    static constexpr void storeSource(uint64_t sm, uint64_t &word) {
        word |= Field<12, 18>::pack(sm);
    }

    static constexpr void buffer(uint64_t sm, uint64_t &word) {
        word |= SmBuffer::Secondary::pack(sm);
    }

    static constexpr void chipMask(uint64_t mask, uint64_t &word) {
        word |= Field<8, 8>::pack(mask);
    }

    static constexpr void sourceChip(uint64_t chip, uint64_t &word) {
        word |= Field<58, 3>::pack(chip);
    }

    static constexpr void sourceTile(uint64_t tile, uint64_t &word) {
        word |= Field<52, 2>::pack(tile);
    }

    static constexpr void targets(uint64_t physicalMask, uint64_t &word) {
        word |= Field<16, 8>::pack(physicalMask);
    }

    // Tile zero issues this load to a physical target mask. GM addresses count 64-byte lines.
    static TK_DEVICE_INLINE void load(
        unsigned chip, PhysicalMask mask, GmLine line, SmWord sm, uint64_t done, uint64_t shape,
        uint64_t gm, uint64_t extent) {
        uint64_t route = Raw, control = DestinationSync | SyncCmd::Indicator::pack(done), buf = 0;
        chipMask(1ULL << chip, route);
        sourceChip(chip, extent);
        targets(mask.value, route);
        gmLine(line.value, gm);
        loadDestination(sm.value, control);
        buffer(sm.value, buf);
        issue(extent, buf, shape, gm, route, control);
    }

    static TK_DEVICE_INLINE void load(
        unsigned chip, unsigned mask, uint64_t line, uint64_t sm16, uint64_t done, uint64_t shape,
        uint64_t gm, uint64_t extent) {
        load(chip, PhysicalMask{mask}, GmLine{line}, SmWord{sm16}, done, shape, gm, extent);
    }

    // Separate writes allow address calculation to overlap dispatch in a distributed load.
    static TK_DEVICE_INLINE void issue_split(
        uint64_t extent, uint64_t buf, uint64_t shape, uint64_t gm, uint64_t route, uint64_t control) {
        asm volatile("xh2_load_2 %0, %1\n" : : "r"(extent), "r"(buf) : "memory");
        asm volatile("xh2_load_1 %0, %1\n" : : "r"(shape), "r"(gm) : "memory");
        asm volatile("xh2_load_0 %0, %1\n" : : "r"(route), "r"(control) : "memory");
    }

    static TK_DEVICE_INLINE void issue(
        uint64_t extent, uint64_t buf, uint64_t shape, uint64_t gm, uint64_t route, uint64_t control) {
        asm volatile("xh2_load_2 %0, %1\nxh2_load_1 %2, %3\nxh2_load_0 %4, %5" ::"r"(extent), "r"(buf), "r"(shape), "r"(gm),
                     "r"(route), "r"(control) : "memory");
    }
};
} // namespace tiiny::cmd
