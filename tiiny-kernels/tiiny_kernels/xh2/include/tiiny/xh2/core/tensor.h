#pragma once
#include <tiiny/xh2/core/hdpl.h>

namespace tiiny::tensor {
// Dynamic unformatted weights, no bias or residual. Geometry, SM descriptors
// and completion waits belong to the caller.
TK_DEVICE_INLINE void issue(
    Context &ctx, const KernelConfig &config, std::array<TensorDesc, 3> &tensors,
    std::array<WorkspaceDesc, 1> &ws,
    int64_t (&segments)[8], int64_t (&kernel)[4], int64_t (&stride)[2], int64_t (&padding)[2]) {
    primitive_xh2_fused_te(ctx, config, tensors, ws, segments, kernel[2], kernel[3], kernel, stride,
                           padding, padding, false, 0, false, false, false, 32, false, false, 0, 0);
}
} // namespace tiiny::tensor
