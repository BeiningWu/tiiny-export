#pragma once
// Full Q384 translation unit header set (steady-state callbacks and optional boundary blocks).
#include "common.h"

namespace product {
constexpr unsigned QueryRows = 384;
}

#include "../tiled/tensor.h"

#include "tensor.h"
#include "input.h"
#include "score_schedule.h"
#include "pv_schedule.h"
#include "schedule.h"
#include "callback_entry.h"

#ifdef Q384_WITH_BOUNDARY
#include "boundary_softmax.h"
#include "boundary_pv.h"
#include "first.h"
#include "prefetch.h"
#include "boundary_entry.h"
#endif

#ifdef Q384_WITH_PAIRED_FIRST
#include "first_paired.h"
#endif
