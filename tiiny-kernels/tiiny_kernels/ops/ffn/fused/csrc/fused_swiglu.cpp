#include "fused_swiglu_config_gen.h"
#include <tiiny/entry.h>

#include "pipeline.h"

namespace tiiny::ffn {
using Schedule = gen::FusedSwiGLUConfig;
using Kernel   = FusedSwiGLU<Schedule>;
static_assert(TIINY_NCORE == 2);
static_assert(Kernel::PairWeights::Bytes == Schedule::GateWeightBytes);
static_assert(Kernel::DownWeights::Bytes == Schedule::DownWeightBytes);
} // namespace tiiny::ffn

TK_KERNEL() {
    tiiny::ffn::Kernel::run(ctx);
}
