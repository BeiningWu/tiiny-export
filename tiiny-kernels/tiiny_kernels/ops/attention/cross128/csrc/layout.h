#pragma once
// Resident-KV D=128 Q384xKV1024 cross-attention geometry and tile-local SM layout.
// All SM addresses are in 16-byte units per tile (4 MB = 0x40000 units per tile).
#include <cstdint>

namespace cross128 {

constexpr unsigned KVLength    = Config::KVLength;
constexpr unsigned QueryRows   = 384;
constexpr uint64_t HeadKVBytes = uint64_t(KVLength) * 128ULL;
static_assert(KVLength == 1024);

#ifdef TIINY_ENTRY
using Ports                     = Config::PortSlots;
using Spaces                    = Config::MemSpaces;
constexpr unsigned QCapacity    = Config::QCapacity;
constexpr unsigned HeadsPerCore = Config::Heads / 2;
constexpr uint64_t QueryPitch   = uint64_t(QCapacity) * 256ULL;
static_assert(Config::Heads > 0 && Config::Heads <= 64 && Config::Heads % 8 == 0);
static_assert(QCapacity > 0 && QCapacity <= 65536 && QCapacity % QueryRows == 0);
#endif

namespace sm {
using Bytes                  = Config::Sm;
constexpr uint64_t ScoreBase = Bytes::Score / 16;
static_assert(Bytes::Matrix == 0 && ScoreBase == 0xc000, "shared Q384 score DMA");
static_assert(Bytes::Exchange / 16 == 0x18000 && Bytes::ZeroWeight == Bytes::Exchange, "shared P pack / WB clear");

// Init-only buffers (live only inside cross128_prepare_kv).
constexpr uint64_t KRaw     = Bytes::KRaw / 16;
constexpr uint64_t VRaw     = Bytes::VRaw / 16;
constexpr uint64_t VHeadBuf = Bytes::VHeadBuf / 16;
constexpr uint64_t VScratch = Bytes::VScratch / 16;

// Resident per head-group (populated once in cross128_prepare_kv, read across all Q384 windows).
constexpr uint64_t StagedV = Bytes::StagedV / 16;
constexpr uint64_t StagedK = Bytes::StagedK / 16;

// Resident per kernel + per-window scalar vectors.
constexpr uint64_t MaskRes     = Bytes::MaskRes / 16;
constexpr uint64_t Max         = Bytes::Max / 16;
constexpr uint64_t Total       = Bytes::Total / 16;
constexpr uint64_t InvSumLocal = Bytes::InvSumLocal / 16;

// Per-window Q and O buffers.
constexpr uint64_t O      = Bytes::O / 16;
constexpr uint64_t QFp16  = Bytes::QFp16 / 16;
constexpr uint64_t QHmfp8 = Bytes::QHmfp8 / 16;

constexpr uint64_t HeadOutputUnits = 1536; // 384 * 32 * 2 / 16
constexpr uint64_t HeadQueryUnits  = 768;  // 384 * 32 * 1 / 16

static_assert(VScratch == Bytes::Exchange / 16 && VScratch + 0x1000 <= StagedV);
static_assert(KRaw + 0x2000 <= VRaw);
static_assert(VRaw + 0x2000 <= VHeadBuf);
static_assert(VHeadBuf + 0x1000 <= 0x0c000);
static_assert(StagedV + 4 * 4608 <= StagedK);
static_assert(StagedK + 16 * 768 <= MaskRes);
static_assert(MaskRes + 32 <= Max);
static_assert(Max + 48 <= Total);
static_assert(Total + 48 <= InvSumLocal);
static_assert(InvSumLocal + 48 <= O);
static_assert(O + 4 * HeadOutputUnits <= QFp16);
static_assert(QFp16 + 4 * HeadOutputUnits <= QHmfp8);
static_assert(QHmfp8 + 4 * HeadQueryUnits <= 0x40000);
} // namespace sm

} // namespace cross128
