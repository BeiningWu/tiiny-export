#pragma once
// Named XH2 hardware completion signal IDs shared across projection, FFN and LUT primitives.
// Keeping signal allocations named prevents accidental collisions when fusing operators.
#include <cstdint>

namespace tiiny::signals {
constexpr unsigned kIndicatorCount = 512; // 9-bit hardware field.
// The SDK uses 19..22 while alignCmdInThisCore exchanges notifications.
constexpr unsigned kSdkBarrier4Base = 19;
constexpr unsigned kTensorDone      = 7;
constexpr unsigned kSdkPackDone     = 8; // primitive_xh2_bfp_cast

// Packed SSFP projections consume eight signals for a full panel, twelve with a split tail.
constexpr unsigned kPanelStageBase = 55; // 55..66

// Projection / FFN pipeline completion IDs.
constexpr unsigned kPipelineLoadBase  = 100; // 2 banks x up to 4 inputs: 100..107
constexpr unsigned kNlActivateDone    = 108;
constexpr unsigned kTransposeDone     = 109;
constexpr unsigned kVectorReduceBase  = 110; // 4 VPs: 110..113
constexpr unsigned kInputLoadDone     = 114;
constexpr unsigned kReducePeerDone    = 115;
constexpr unsigned kReduceLoadDone    = 116;
constexpr unsigned kStoreDone         = 117;
constexpr unsigned kPipelineStoreBase = 118; // 2 banks: 118..119
constexpr unsigned kReducePeerBase    = 120; // 2 cores: 120..121
constexpr unsigned kProductPeerBase   = 122; // 2 cores: 122..123
constexpr unsigned kDownPeerBase      = 124; // 2 cores: 124..125

// Streaming GEMM parameter and weight buffer staging IDs.
constexpr unsigned kParamLoadDone    = 130;
constexpr unsigned kWeightStageBase  = 132; // 4 macros: 132..135
constexpr unsigned kFieldStageBase   = 136; // 4 macros: 136..139
constexpr unsigned kRowTransferBase  = 140; // 4 tiles: 140..143
constexpr unsigned kSlotLoadBase     = 150; // 3 ring slots: 150..152
constexpr unsigned kRowTransferExtra = 160;
constexpr unsigned kGatherBase       = 180; // Reuse row transfer IDs only after the projection drains.

// Shared NL lookup table and 256C vector packing signals.
constexpr unsigned kNlTableDone  = 210;
constexpr unsigned kPack256CBase = 210; // 2 or 4 VPs: 210..213
} // namespace tiiny::signals
