#include "residual_rmsnorm_config_gen.h"
#include <tiiny/entry.h>
#include <tiiny/row.h>

namespace {
using Config = tiiny::normalization::gen::Config;
using Slots  = Config::PortSlots;
using Sm     = Config::Sm;

// The row primitive reads the two data banks in order and writes both results from SM zero.
static_assert(Slots::Input == 0 && Slots::Residual == 1 && Slots::Scale == 2);
static_assert(Slots::Normalized == Slots::Sum + 1);
static_assert(Sm::Input == 0 && Sm::Residual == tiiny::bank_bytes);
static_assert(Sm::Scale == 2 * tiiny::bank_bytes && Sm::SumSquares == 4 * tiiny::bank_bytes);
static_assert(Config::BatchRows == (Config::Epsilon >= 1e-9f ? Config::BatchLimit : 1u));
} // namespace

TK_KERNEL() {
    tiiny::row::normalize<Config::Rows, Config::Width, true, false, Config::BatchLimit>(ctx, Config::Epsilon);
}
