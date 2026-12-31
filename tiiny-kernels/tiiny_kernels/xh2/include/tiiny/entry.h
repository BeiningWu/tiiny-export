#pragma once
#include <cstddef>
#include <cstdint>
#include <tiiny/xh2/core/device.h>

#ifndef TK_DEVICE
#define TK_DEVICE HDPL_KEYWORD_DEVICE
#endif
#define TK_KERNEL() TK_DEVICE void TIINY_ENTRY(Context &ctx)

namespace tiiny {
// V2 packs constants and private workspaces after the data inputs.
#ifdef TIINY_NUM_DATA_INPUTS
constexpr size_t map_inputs = TIINY_NUM_DATA_INPUTS;
#else
constexpr size_t map_inputs = TIINY_NUM_INPUTS;
#endif
#ifdef TIINY_NUM_OUTPUTS
constexpr size_t map_outputs = TIINY_NUM_OUTPUTS;
#else
constexpr size_t map_outputs = 1;
#endif
} // namespace tiiny
