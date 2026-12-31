#pragma once
// Shared XH2 device headers for Q384 and Q128 attention translation units.
// Define Q384_ROLE (solo, left, or right) before including to select the query slot layout.
#include <tiiny/xh2/core/device.h>

#include "declarations.h"
#include "../tiled/block_slots.h"
#include "window_layout.h"

namespace tiled {
using Sm = WindowConfig::Sm;
#if SPLIT_KV
constexpr unsigned GqaGroup = WindowConfig::GqaGroup;
#endif
} // namespace tiled

#ifndef Q384_ROLE
#define Q384_ROLE solo
#endif
using q384_layout = QueryLayout<QueryRole::Q384_ROLE>;

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>

#include "tile_sync.h"
#include "row_max.h"
#include "score_dma.h"
#include "score_mask.h"

#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/sm_copy.h>

#ifndef Q384_NO_CALLBACKS
#include <tiiny/xh2/mem/exchange.h>
#include <tiiny/xh2/mem/hmfp8.h>
#include "../tiled/packing.h"
#endif

#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include "online_softmax.h"
#include "output.h"

#include <tiiny/xh2/mem/weight_dma.h>
#include "product.h"
#include "qk_transfer.h"
#include "pv_transfer.h"

#include <tiiny/xh2/isa/tensor_cmd.h>

// The fixed-size score and weight primitives are also used outside this window library.
static_assert(tiled::Sm::Matrix == 0 && tiled::Sm::Score / 16 == 0xc000 && tiled::Sm::Exchange / 16 == 0x18000);
static_assert(tiled::Sm::Softmax / 16 == online_softmax::PreviousWeight);
static_assert(tiled::Sm::Key / 16 == qk::KeyBase && tiled::Sm::StagedValue / 16 == pv_deferred::StagedVBase);
static_assert(tiled::Sm::Value / 16 == product::FirstStripe<0> && tiled::Sm::GatheredValue / 16 == 0x28000);
