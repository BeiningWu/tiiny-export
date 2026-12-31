#include "qkv_config_gen.h"
#include <tiiny/entry.h>
#include "packed_qkv.h"

namespace tiiny::qkv {
using Config = gen::Config;
using Kernel = PackedQKV<Config>;
static_assert(TIINY_NUM_DATA_INPUTS == 8 && TIINY_NUM_WEIGHTS == 6 &&
              TIINY_NUM_OUTPUTS == (Config::EmitMeans ? 5 : 3) && TIINY_NCORE == 2);
static_assert(TIINY_NUM_WORKSPACES == 0);
static_assert(Config::PortSlots::Hidden == 0u);
static_assert(Config::PortSlots::Norm1Weight == TIINY_WEIGHT_SLOT);
static_assert(Config::PortSlots::Scratch == TIINY_SCRATCH_SLOT);
static_assert(Config::PortSlots::QOut == TIINY_OUTPUT_SLOT);
static_assert(Kernel::QkvWeights::Bytes == Config::WeightBytes);
} // namespace tiiny::qkv

TK_KERNEL() {
    tiiny::qkv::Kernel::run(ctx, tiiny::qkv::Config::NormEps, tiiny::qkv::Config::QkEps);
}
