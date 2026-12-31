#pragma once
// D=256 Q384xKV1024 paired deferred-norm attention geometry and tile-local SM layout.
// All SM addresses are in 16-byte units per tile (4 MB = 0x40000 units per tile).
#include <cstdint>
#include <tiiny/xh2/isa/gm_layout.h>

#include "../../tiled/block_slots.h"

namespace d256 {
using tiiny::attention::BlockSlots;

#ifdef TIINY_ENTRY
using Ports  = Config::PortSlots;
using Spaces = Config::MemSpaces;
static_assert(Config::Heads >= 8 && Config::Heads <= 64 && Config::Heads % 2 == 0);
constexpr unsigned HeadsPerCore = Config::Heads / 2;
#endif

constexpr unsigned Capacity = Config::Capacity;
static_assert(Capacity > 0 && Capacity <= 129024 && Capacity % 1024 == 0 && Capacity % 384 == 0);
constexpr uint64_t HeadBytes   = uint64_t(Capacity) * 256ULL;
constexpr uint64_t QueryPitch  = 2ULL * HeadBytes;
constexpr uint64_t QueryStride = tiiny::cmd::gm_rows(4, QueryPitch);
constexpr uint64_t KeyStride   = tiiny::cmd::gm_rows(256, Capacity);
constexpr uint64_t ValueStride = tiiny::cmd::gm_rows(1024, Capacity);

namespace sm {
using Bytes                  = Config::Sm;
constexpr uint64_t ScoreBase = Bytes::Score / 16;
static_assert(Bytes::Matrix == 0 && ScoreBase == 0xc000, "shared Q384 score DMA");
static_assert(Bytes::Exchange / 16 == 0x18000 && Bytes::ZeroWeight == Bytes::Exchange, "shared P pack / WB clear");

constexpr uint64_t DeltaO       = Bytes::DeltaO / 16;
constexpr uint64_t TempD        = Bytes::TempD / 16;
constexpr uint64_t KStage0      = Bytes::KStage0 / 16;
constexpr uint64_t KStage1      = Bytes::KStage1 / 16;
constexpr uint64_t BroadcastVec = Bytes::BroadcastVec / 16;
constexpr uint64_t StateLeft    = Bytes::StateLeft / 16;
constexpr uint64_t StateRight   = Bytes::StateRight / 16;
constexpr uint64_t KRaw         = Bytes::KRaw / 16;
constexpr uint64_t VTrans       = Bytes::VTrans / 16;
constexpr uint64_t VRaw         = Bytes::VRaw / 16;
// [0x2d800 .. 0x2f000) pinned to q384/online_softmax.h & q384/row_max.h temps:
// PreviousWeight=0x2d800, Scratch=0x2de00, Scale=0x2e400, Sum=0x2ea00.
constexpr uint64_t SoftmaxTempBegin = Bytes::Softmax / 16;
constexpr uint64_t SoftmaxTempEnd   = SoftmaxTempBegin + 4 * 0x600;
constexpr uint64_t OLeft            = Bytes::OLeft / 16;
constexpr uint64_t ORight           = Bytes::ORight / 16;
constexpr uint64_t QLeft            = Bytes::QLeft / 16;
constexpr uint64_t QRight           = Bytes::QRight / 16;
constexpr uint64_t StagedV          = Bytes::StagedV / 16;
constexpr uint64_t QFp16            = Bytes::QFp16 / 16;

constexpr uint64_t HeadOutputUnits = 3072; // 384 * 64 * 2 / 16
constexpr uint64_t HeadQueryUnits  = 1536; // 384 * 64 * 1 / 16
constexpr uint64_t HeadKVUnits     = 4096; // 1024 * 64 * 1 / 16
constexpr uint64_t QKStepUnits     = 1024; // 256 * 64 * 1 / 16

static_assert(Bytes::MaskScan == 0 && Bytes::Mask == Bytes::Matrix);
static_assert(KStage0 == Bytes::KPreload / 16 && KStage0 == Bytes::Exchange / 16);
static_assert(KStage0 + 0x0600 <= KStage1 && KStage1 + 0x0600 <= BroadcastVec);
static_assert(DeltaO + 4 * HeadOutputUnits <= TempD);
static_assert(TempD + 4 * HeadOutputUnits <= 0x0c000);
static_assert(BroadcastVec + 4 * 96 <= StateLeft);
static_assert(StateLeft + 0x1800 <= StateRight);
static_assert(StateRight + 0x1800 <= KRaw);
static_assert(KRaw + 4 * HeadKVUnits <= VTrans);
static_assert(VTrans + 4 * HeadKVUnits <= VRaw);
static_assert(VRaw + 4 * HeadKVUnits <= SoftmaxTempBegin);
static_assert(SoftmaxTempEnd <= OLeft);
static_assert(OLeft + 4 * HeadOutputUnits <= ORight);
static_assert(ORight + 4 * HeadOutputUnits <= QLeft);
static_assert(QLeft + 4 * HeadQueryUnits <= QRight);
static_assert(QRight + 4 * HeadQueryUnits <= StagedV);
static_assert(StagedV + 4 * 4608 <= QFp16);
static_assert(QFp16 + 4 * HeadOutputUnits <= 0x40000);
} // namespace sm

} // namespace d256

// Provide q384_layout alias expected by shared q384/online_softmax.h.
enum class QueryRole { solo,
                       left,
                       right };

template<QueryRole Role>
struct D256QueryLayout {
    static constexpr bool Paired         = Role != QueryRole::solo;
    static constexpr bool Second         = Role == QueryRole::right;
    static constexpr uint64_t QueryBase  = Second ? d256::sm::QRight : d256::sm::QLeft;
    static constexpr uint64_t ResultBase = Second ? d256::sm::ORight : d256::sm::OLeft;
    static constexpr uint64_t StateBase  = Second ? d256::sm::StateRight : d256::sm::StateLeft;
};

#ifndef Q384_ROLE
#define Q384_ROLE solo
#endif
using q384_layout = D256QueryLayout<QueryRole::Q384_ROLE>;
