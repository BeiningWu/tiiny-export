#pragma once
#include <tiiny/xh2/isa/local_dma.h>

namespace tiiny::attention {
// A 128-channel FP16 prefix row spans four 64 B tile slices. K packing fetches
// two adjacent slices per row. V packing and K mean read one slice per row.
template<unsigned Planes>
TK_DEVICE_INLINE void load_prefix_rows(
    Context &ctx, uint64_t src_gm, uint64_t dst_sm, unsigned rows, unsigned signal) {
    static_assert(Planes == 1 || Planes == 2);
    using Layout    = cmd::LocalDma64<256 / Planes, 256, Planes * 64, Planes, Planes == 1 ? 0 : 64>;
    const auto tile = Layout::with_rows(rows);
    dma::loadLocal(ctx, src_gm, dst_sm, tile.sm, tile.gm, signal, Layout::Extent);
}
} // namespace tiiny::attention
