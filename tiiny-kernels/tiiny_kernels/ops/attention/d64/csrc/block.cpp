#include "d64_config_gen.h"
#include "block.h"

namespace {

template<unsigned Tile, unsigned KvIdx>
TK_DEVICE_INLINE void run_kv_shape(Context &ctx, bool tail9) {
    if (tail9) {
        d64::runKvBlockFromSm<Tile, KvIdx, 9>(ctx);
    } else {
        d64::runKvBlockFromSm<Tile, KvIdx, 12>(ctx);
    }
}

template<unsigned KvIdx>
TK_DEVICE_INLINE void dispatch_tile(Context &ctx, bool tail9) {
    switch (ctx.tileId) {
    case 0:
        run_kv_shape<0, KvIdx>(ctx, tail9);
        break;
    case 1:
        run_kv_shape<1, KvIdx>(ctx, tail9);
        break;
    case 2:
        run_kv_shape<2, KvIdx>(ctx, tail9);
        break;
    case 3:
        run_kv_shape<3, KvIdx>(ctx, tail9);
        break;
    }
}

} // namespace

TK_DEVICE void d64_init_core(Context &ctx, uint64_t mask_base) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    tiiny::nl::loadTable(ctx);
    d64::wait(210);
    d64::prepareZero<0>(ctx);
    d64::prepareZero<1>(ctx);
    if constexpr (d64::HAS_KV_TAIL) {
        d64::load_tail_mask(ctx, mask_base);
    }
    d64::alignCore(ctx);
}

TK_DEVICE void d64_prepare_kv(Context &ctx, uint64_t kHeadBase, uint64_t vHeadBase, uint64_t ropeGmAddr,
                              unsigned kvIdx, unsigned n) {
    const unsigned kvStart = kvIdx * d64::KV_ROWS;
    if (kvIdx == 0) {
        switch (ctx.tileId) {
        case 0:
            d64::prepareKvResident<0, d64::sm::KRawRes0, d64::sm::VStagedRes0>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        case 1:
            d64::prepareKvResident<1, d64::sm::KRawRes0, d64::sm::VStagedRes0>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        case 2:
            d64::prepareKvResident<2, d64::sm::KRawRes0, d64::sm::VStagedRes0>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        case 3:
            d64::prepareKvResident<3, d64::sm::KRawRes0, d64::sm::VStagedRes0>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        }
    } else {
        switch (ctx.tileId) {
        case 0:
            d64::prepareKvResident<0, d64::sm::KRawRes1, d64::sm::VStagedRes1>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        case 1:
            d64::prepareKvResident<1, d64::sm::KRawRes1, d64::sm::VStagedRes1>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        case 2:
            d64::prepareKvResident<2, d64::sm::KRawRes1, d64::sm::VStagedRes1>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        case 3:
            d64::prepareKvResident<3, d64::sm::KRawRes1, d64::sm::VStagedRes1>(ctx, kHeadBase, vHeadBase, ropeGmAddr,
                                                                               kvStart, n);
            break;
        }
    }
}

TK_DEVICE void d64_run_kv_block(Context &ctx, unsigned kvIdx, bool tail9) {
    if constexpr (d64::KV_BLOCKS == 2) {
        if (kvIdx == 1) {
            dispatch_tile<1>(ctx, tail9);
            return;
        }
    }
    dispatch_tile<0>(ctx, tail9);
}
