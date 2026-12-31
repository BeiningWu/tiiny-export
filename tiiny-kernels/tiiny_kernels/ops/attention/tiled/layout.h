#pragma once
#include "block_slots.h"
#include <tiiny/xh2/isa/gm_layout.h>

#ifndef SPLIT_KV
#define SPLIT_KV 0
#endif

#if !SPLIT_KV
#include "kv_layout.h"
#endif

namespace tiled {
using Ports  = WindowConfig::PortSlots;
using Spaces = WindowConfig::MemSpaces;
using tiiny::attention::BlockSlots;

constexpr unsigned Capacity     = WindowConfig::Capacity;
constexpr unsigned QCapacity    = WindowConfig::QCapacity;
constexpr unsigned HeadsPerCore = WindowConfig::Heads / 2;
constexpr uint64_t QueryPitch   = uint64_t(QCapacity) * 256;
constexpr unsigned OutputPort   = Ports::Output;

static_assert(WindowConfig::Heads >= 8 && WindowConfig::Heads <= 56 && WindowConfig::Heads % 2 == 0);
static_assert(QCapacity > 0 && QCapacity <= 131072 && QCapacity % 128 == 0);
static_assert(Capacity > 0 && Capacity <= 131072 && Capacity % 1024 == 0);

#if SPLIT_KV
constexpr unsigned GqaGroup       = WindowConfig::Heads / WindowConfig::KvHeads;
constexpr unsigned PrefixCapacity = WindowConfig::PrefixCapacity, CurCapacity = Capacity;
static_assert(WindowConfig::Heads % WindowConfig::KvHeads == 0 && (GqaGroup == 1 || GqaGroup == 4));
static_assert(GqaGroup == 1 || HeadsPerCore % 4 == 0);
static_assert(PrefixCapacity > 0 && PrefixCapacity % 1024 == 0);
static_assert((PrefixCapacity / 1024) + (CurCapacity / 1024) <= 128);
constexpr uint64_t PrefixHeadBytes   = uint64_t(PrefixCapacity) * 128;
constexpr uint64_t CurHeadBytes      = uint64_t(CurCapacity) * 128;
constexpr uint64_t PrefixKeyStride   = tiiny::cmd::gm_rows(128, PrefixCapacity);
constexpr uint64_t PrefixValueStride = tiiny::cmd::gm_rows(GqaGroup == 4 ? 128 : 512, PrefixCapacity);
constexpr uint64_t CurKeyStride      = tiiny::cmd::gm_rows(128, CurCapacity);
constexpr uint64_t CurValueStride    = tiiny::cmd::gm_rows(GqaGroup == 4 ? 128 : 512, CurCapacity);

TK_DEVICE_INLINE void setSplitKvSlotsPair(
    uint64_t *slots, const uint64_t *ports, unsigned index, unsigned curIdx, unsigned nextIdx, unsigned pBlocks) {
    const bool curIsPrefix         = curIdx < pBlocks;
    const unsigned curBlock        = curIsPrefix ? curIdx : (curIdx - pBlocks);
    const unsigned kvIndex         = index / GqaGroup;
    const uint64_t curHeadBytes    = curIsPrefix ? PrefixHeadBytes : CurHeadBytes;
    const uint64_t curOffset       = uint64_t(kvIndex) * curHeadBytes + uint64_t(curBlock) * 1024ULL;
    slots[BlockSlots::HeadBytes]   = curHeadBytes;
    slots[BlockSlots::Key]         = ports[curIsPrefix ? Ports::PrefixKey : Ports::CurKey] + curOffset;
    slots[BlockSlots::Value]       = ports[curIsPrefix ? Ports::PrefixValue : Ports::CurValue] + curOffset;
    slots[BlockSlots::KeyStride]   = curIsPrefix ? PrefixKeyStride : CurKeyStride;
    slots[BlockSlots::ValueStride] = curIsPrefix ? PrefixValueStride : CurValueStride;
    const uint64_t maskOffset =
        curIsPrefix ? (uint64_t(curBlock) * 2048ULL) : (uint64_t(PrefixCapacity) * 2ULL + uint64_t(curBlock) * 2048ULL);
    slots[BlockSlots::Mask] = ports[Ports::Mask] + maskOffset;

    const bool nextIsPrefix          = nextIdx < pBlocks;
    const unsigned nextBlock         = nextIsPrefix ? nextIdx : (nextIdx - pBlocks);
    const uint64_t nextHeadBytes     = nextIsPrefix ? PrefixHeadBytes : CurHeadBytes;
    slots[BlockSlots::NextKey]       = ports[nextIsPrefix ? Ports::PrefixKey : Ports::CurKey] + uint64_t(kvIndex) * nextHeadBytes + uint64_t(nextBlock) * 1024ULL;
    slots[BlockSlots::NextHeadBytes] = nextHeadBytes;
    slots[BlockSlots::NextKeyStride] = nextIsPrefix ? PrefixKeyStride : CurKeyStride;
}

TK_DEVICE_INLINE void setSplitKvSlots(
    uint64_t *slots, const uint64_t *ports, unsigned index, unsigned i, unsigned pBlocks, unsigned totalBlocks) {
    const unsigned nextIdx = (i + 1u < totalBlocks) ? (i + 1u) : i;
    setSplitKvSlotsPair(slots, ports, index, i, nextIdx, pBlocks);
}
#else
#if SINGLE_WINDOW
static_assert(WindowConfig::Heads == 8 && QCapacity == 384);
#endif
#endif
} // namespace tiled
