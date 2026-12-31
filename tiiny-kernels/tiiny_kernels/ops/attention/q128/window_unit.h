#pragma once
// Full Q128 short-window translation unit header set.
#include "../q384/common.h"

namespace product {
constexpr unsigned QueryRows = 128;
}

#include "../tiled/tensor.h"
#include "../q384/input.h"

#include "query.h"
#include "mask.h"
#include "softmax.h"
#include "probability.h"
#include "pv.h"
#include "window_entry.h"
