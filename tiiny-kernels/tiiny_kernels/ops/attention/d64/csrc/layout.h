#pragma once
// SM layout and XH2 GM port geometry for pure-hardware D=64 Q384xKV1024 attention with fused QK-Norm and RoPE.
// All SM addresses are in 16-byte units per tile (4 MB = 0x40000 units per tile).
#include <cstdint>

namespace d64 {

using Ports = Config::PortSlots;
static_assert(Config::Heads > 0 && Config::Heads <= 64 && Config::Heads % 8 == 0);
static_assert(Config::Capacity > 0 && Config::Capacity <= 2048 && Config::Capacity % 1024 == 0);
static_assert(Config::SeqLen > 0 && Config::SeqLen <= Config::Capacity);
constexpr unsigned SeqLen       = Config::SeqLen;
constexpr unsigned HeadsPerCore = Config::Heads / 2;
constexpr uint64_t RowFp16Bytes = uint64_t(Config::Heads) * 64ULL * 2ULL;
constexpr unsigned KV_ROWS      = 1024;
constexpr unsigned KV_BLOCKS    = (SeqLen + KV_ROWS - 1) / KV_ROWS;
constexpr bool HAS_KV_TAIL      = SeqLen % KV_ROWS != 0;
static_assert(KV_BLOCKS <= 2);

namespace sm {
using Bytes                  = Config::Sm;
constexpr uint64_t ScoreBase = Bytes::Score / 16;
static_assert(Bytes::Matrix == 0 && ScoreBase == 0xc000, "shared Q384 score DMA");
static_assert(Bytes::Exchange / 16 == 0x18000 && Bytes::ZeroWeight == Bytes::Exchange, "shared P pack / WB clear");

constexpr uint64_t Scratch     = Bytes::Scratch / 16;
constexpr uint64_t Scratch128C = Bytes::Scratch128C / 16;
constexpr uint64_t OTrans      = Bytes::OTrans / 16;

constexpr uint64_t BroadcastVec     = Bytes::BroadcastVec / 16;
constexpr uint64_t VPacked          = Bytes::VPacked / 16;
constexpr uint64_t KFp16            = Bytes::KFp16 / 16;
constexpr uint64_t VTrans           = Bytes::VTrans / 16;
constexpr uint64_t KPacked          = Bytes::KPacked / 16;
constexpr uint64_t StatePing        = Bytes::StatePing / 16;
constexpr uint64_t StatePong        = Bytes::StatePong / 16;
constexpr uint64_t SoftmaxTempBegin = Bytes::Softmax / 16;
constexpr uint64_t SoftmaxTempEnd   = SoftmaxTempBegin + 4 * 0x600;
constexpr uint64_t VFp16            = Bytes::VFp16 / 16;
constexpr uint64_t DeltaO           = Bytes::DeltaO / 16;
constexpr uint64_t OResult          = Bytes::OResult / 16;
constexpr uint64_t QFp16            = Bytes::QFp16 / 16;
constexpr uint64_t QueryBase        = Bytes::QueryBase / 16;
constexpr uint64_t MaskRes          = Bytes::MaskRes / 16;
constexpr uint64_t KRawRes0         = Bytes::KRawRes0 / 16;
constexpr uint64_t KRawRes1         = Bytes::KRawRes1 / 16;
constexpr uint64_t VStagedRes0      = Bytes::VStagedRes0 / 16;
constexpr uint64_t VStagedRes1      = Bytes::VStagedRes1 / 16;

constexpr uint64_t HeadOUnits128C   = 1536; // 384 * 32 channels * 2B / 16 (per tile on Tiles 0..1)
constexpr uint64_t HeadOUnits16W32C = 768;  // 384 * 64 * 2B / 4 tiles / 16
constexpr uint64_t HeadQUnits       = 384;  // 384 * 64 * 1B / 4 tiles / 16
constexpr uint64_t HeadKUnits       = 1024; // 256 keys * 64B / 16 per tile
constexpr uint64_t HeadVUnits       = 4096; // 1024 keys * 64B / 16 on Tile 0

// Temporary scratch inside [0x00000 .. 0x0c000) for pure-VP qk_norm + RoPE before d64_run_kv_block.
namespace fuse {
// K: 4 heads x 256 rows/tile x 32 cols/half (8 x 32x32 = 1024 units per head-half).
constexpr uint64_t KLo     = Bytes::KLo / 16;
constexpr uint64_t KHi     = Bytes::KHi / 16;
constexpr uint64_t KLoT    = Bytes::KLoT / 16;
constexpr uint64_t KHiT    = Bytes::KHiT / 16;
constexpr uint64_t KSqLo   = Bytes::KSqLo / 16;
constexpr uint64_t KSqHi   = Bytes::KSqHi / 16;
constexpr uint64_t KInvRms = Bytes::KInvRms / 16;
constexpr uint64_t KC_lo   = Bytes::KC_lo / 16;
constexpr uint64_t KC_hi   = Bytes::KC_hi / 16;
constexpr uint64_t KS_lo   = Bytes::KS_lo / 16;
constexpr uint64_t KS_hi   = Bytes::KS_hi / 16;
constexpr uint64_t KTmp0   = Bytes::KTmp0 / 16;
constexpr uint64_t KTmp1   = Bytes::KTmp1 / 16;

static_assert(KLo + 0x1000 <= KHi && KHi + 0x1000 <= KLoT && KLoT + 0x1000 <= KHiT);
static_assert(KHiT + 0x1000 <= KSqLo && KSqLo + 0x1000 <= KSqHi && KSqHi + 0x1000 <= KInvRms);
static_assert(KInvRms + 4 * 32 <= KC_lo && KC_lo + 0x0400 <= KC_hi);
static_assert(KC_hi + 0x0400 <= KS_lo && KS_lo + 0x0400 <= KS_hi && KS_hi + 0x0400 <= KTmp0);
static_assert(KTmp0 + 0x1000 <= KTmp1 && KTmp1 + 0x1000 <= ScoreBase);

// Q: 4 heads x 96 rows/tile x 32 cols/half (3 x 32x32 = 384 units per head-half).
constexpr uint64_t QLo     = Bytes::QLo / 16;
constexpr uint64_t QHi     = Bytes::QHi / 16;
constexpr uint64_t QLoT    = Bytes::QLoT / 16;
constexpr uint64_t QHiT    = Bytes::QHiT / 16;
constexpr uint64_t QSqLo   = Bytes::QSqLo / 16;
constexpr uint64_t QSqHi   = Bytes::QSqHi / 16;
constexpr uint64_t QInvRms = Bytes::QInvRms / 16;
constexpr uint64_t QC_lo   = Bytes::QC_lo / 16;
constexpr uint64_t QC_hi   = Bytes::QC_hi / 16;
constexpr uint64_t QS_lo   = Bytes::QS_lo / 16;
constexpr uint64_t QS_hi   = Bytes::QS_hi / 16;
constexpr uint64_t QTmp0   = Bytes::QTmp0 / 16;
constexpr uint64_t QTmp1   = Bytes::QTmp1 / 16;

static_assert(QLo + 0x0600 <= QHi && QHi + 0x0600 <= QLoT && QLoT + 0x0600 <= QHiT);
static_assert(QHiT + 0x0600 <= QSqLo && QSqLo + 0x0600 <= QSqHi && QSqHi + 0x0600 <= QInvRms);
static_assert(QInvRms + 4 * 12 <= QC_lo && QC_lo + 0x0180 <= QC_hi);
static_assert(QC_hi + 0x0180 <= QS_lo && QS_lo + 0x0180 <= QS_hi && QS_hi + 0x0180 <= QTmp0);
static_assert(QTmp0 + 0x0600 <= QTmp1 && QTmp1 + 0x0600 <= ScoreBase);
} // namespace fuse

static_assert(Scratch == Bytes::Exchange / 16 && Scratch128C == Scratch);
static_assert(Scratch + 0x2000 <= BroadcastVec);
static_assert(KPacked + 0x1000 <= StatePing);
static_assert(DeltaO + 4 * HeadOUnits16W32C <= OResult);
static_assert(Scratch128C + 4 * HeadOUnits128C <= OTrans);
static_assert(OTrans + 4 * HeadOUnits128C <= BroadcastVec);
static_assert(BroadcastVec + 4 * 96 <= VPacked);
static_assert(VPacked + 0x1000 <= KFp16);
static_assert(KFp16 + 0x2000 <= VTrans);
static_assert(VTrans + 4 * HeadVUnits <= StatePing);
static_assert(StatePing + 0x0c00 <= StatePong);
static_assert(StatePong + 0x0c00 <= SoftmaxTempBegin);
static_assert(SoftmaxTempEnd <= VFp16);
static_assert(VFp16 + 0x2000 <= OResult);
static_assert(OResult + 4 * HeadOUnits128C <= QFp16);
static_assert(QFp16 + 0x0c00 <= QueryBase);
static_assert(QueryBase + 4 * HeadQUnits <= MaskRes);
static_assert(MaskRes + KV_ROWS / 8 <= KRawRes0);
static_assert(KRawRes0 + 0x1000 <= KRawRes1);
static_assert(KRawRes1 + 0x1000 <= VStagedRes0);
static_assert(VStagedRes0 + 4 * 4608 <= VStagedRes1);
static_assert(VStagedRes1 + 4 * 4608 <= 0x40000);
} // namespace sm

} // namespace d64
