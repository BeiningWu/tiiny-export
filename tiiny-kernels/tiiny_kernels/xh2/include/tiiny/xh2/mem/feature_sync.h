#pragma once
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif

namespace tiiny::feature {
HDPL_KEYWORD_DEVICE inline void sync(Context &ctx) {
    barrier::rvWaitForAllCmd(ctx);
    barrier::alignRvInThisCore(ctx, true);
}
} // namespace tiiny::feature
