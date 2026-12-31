// Unified device entry for full-sequence and single-window tiled Q384/Q128 attention.
#include "window_config_gen.h"
#include <tiiny/entry.h>
#if SPLIT_KV || TRIM_MASK_TAIL || WIDE_MASK
#include "device/DCacheUtil.h"
#endif

#include "blocks.h"
#include "layout.h"

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/isa/local_dma.h>

#include "output_layout.h"
#include "transfer.h"
#include "window.h"

#if SINGLE_WINDOW
#include "single.cpp"
#else
#include "paired.h"
#include "schedule.cpp"
#endif

#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose.h>

#include "softmax.h"
#include "probability.h"
