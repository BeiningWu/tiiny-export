#include "post_attention.h"
#include "post_attention_config_gen.h"
#include <tiiny/entry.h>

namespace tiiny::ffn {
using Config = gen::PostAttentionConfig;
using Kernel = PostAttention<Config>;
static_assert(TIINY_NCORE == 2);
static_assert(Kernel::ToOutWeights::Bytes == Config::ToOutWeightBytes);
static_assert(Kernel::ModFfn::PairWeights::Bytes == Config::GateWeightBytes);
static_assert(Kernel::ModFfn::DownWeights::Bytes == Config::DownWeightBytes);
} // namespace tiiny::ffn

TK_KERNEL() {
    tiiny::ffn::Kernel::run(ctx, tiiny::ffn::Config::Eps);
}
