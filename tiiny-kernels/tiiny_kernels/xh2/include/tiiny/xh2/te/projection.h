#pragma once
// Umbrella header for two-core XH2 streaming projections.
// Define TIINY_PACK_VPS (2 or 4) to select native vector packing on XH2 ECO2+;
// omit it to use the SDK primitive_xh2_bfp_cast packer.
#include <tiiny/xh2/core/device.h>
#include <tiiny/xh2/mem/feature_sync.h>
#ifdef TIINY_PACK_VPS
#include <tiiny/xh2/mem/pack_256c.h>
#else
#include <tiiny/xh2/mem/packed_feature.h>
#endif
#include <tiiny/xh2/te/projection_input.h>
#include <tiiny/xh2/te/projection_rows.h>
#include <tiiny/xh2/te/projection_weights.h>
#include <tiiny/xh2/te/stream_gemm.h>
