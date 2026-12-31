// Prepare two 1024-aligned mask segments (prefix + current) from the concatenated [past_len, cur_len] input mask.
#include "split_mask_prepare_config_gen.h"
#include <cstdint>
#include <cstring>
#include <tiiny/entry.h>
#include "device/DCacheUtil.h"
#include <tiiny/xh2/core/barrier.h>

using MaskConfig = tiiny::attention::split_mask_prepare::Config;
static_assert(MaskConfig::InCapacity > 0 && MaskConfig::InCapacity % 128 == 0);
static_assert(MaskConfig::PrefixAligned > 0 && MaskConfig::PrefixAligned % 1024 == 0);
static_assert(MaskConfig::CurrentAligned > 0 && MaskConfig::CurrentAligned % 1024 == 0);

TK_KERNEL() {
    const int32_t pastLen = static_cast<int32_t>(readScalarInGm(ctx, MaskConfig::MemSpaces::PastLength, 4, 0, true, 4, MaskConfig::InCapacity));
    const int32_t curLen  = static_cast<int32_t>(readScalarInGm(ctx, MaskConfig::MemSpaces::CurrentLength, 4, 0, true, 4, MaskConfig::InCapacity));
    if (ctx.coreId == 0 && ctx.tileId == 0 && ctx.hartLogicId == 0) {
        if (pastLen >= 0 && curLen >= 0 && pastLen <= static_cast<int32_t>(MaskConfig::PrefixAligned) &&
            curLen <= static_cast<int32_t>(MaskConfig::CurrentAligned) &&
            pastLen + curLen <= static_cast<int32_t>(MaskConfig::InCapacity)) {
            const uint64_t srcBase       = ctx.variableMemSpaces[MaskConfig::PortSlots::Mask];
            const uint64_t dstBase       = ctx.variableMemSpaces[MaskConfig::PortSlots::Output];
            const unsigned activeInBytes = static_cast<unsigned>(pastLen + curLen) * 2u;
            if (activeInBytes > 0u) {
                device::invalidateDCache(ctx, srcBase, activeInBytes);
            }
            const auto *src = reinterpret_cast<const uint16_t *>(srcBase);
            auto *dst       = reinterpret_cast<uint16_t *>(dstBase);

            const unsigned pAligned       = pastLen > 0 ? ((static_cast<unsigned>(pastLen) + 1023u) / 1024u) * 1024u : 0u;
            const unsigned cAligned       = curLen > 0 ? ((static_cast<unsigned>(curLen) + 1023u) / 1024u) * 1024u : 0u;
            constexpr uint16_t kMaskFloor = 0xFBFFu; // -65504.0 in FP16

            if (pastLen > 0) {
                std::memcpy(dst, src, static_cast<size_t>(pastLen) * 2u);
                for (unsigned i = static_cast<unsigned>(pastLen); i < pAligned; ++i) {
                    dst[i] = kMaskFloor;
                }
                device::flushDCache(dstBase, static_cast<uint64_t>(pAligned) * 2u);
            }
            if (curLen > 0) {
                auto *dstCur = dst + MaskConfig::PrefixAligned;
                std::memcpy(dstCur, src + pastLen, static_cast<size_t>(curLen) * 2u);
                for (unsigned i = static_cast<unsigned>(curLen); i < cAligned; ++i) {
                    dstCur[i] = kMaskFloor;
                }
                device::flushDCache(dstBase + static_cast<uint64_t>(MaskConfig::PrefixAligned) * 2u,
                                    static_cast<uint64_t>(cAligned) * 2u);
            }
        }
    }
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
