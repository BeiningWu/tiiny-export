#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/feature_sync.h>

namespace tiiny::te {
// Each tile holds every fourth row of one core's partial FP16 projection.
template<unsigned M, unsigned Width, bool Direct, unsigned OutputWidth = Width>
struct RowReduction {
    static constexpr unsigned RowBytes       = Width * 2;
    static constexpr unsigned OutputRowBytes = OutputWidth * 2;
    static constexpr unsigned Half           = M / 8 * RowBytes;
    static constexpr unsigned Peer           = 2 * Half;
    static_assert(M % 8 == 0 && Width % 256 == 0 && OutputWidth >= Width && OutputWidth % 256 == 0 && Half / 16 <= 65536);
    static_assert(Direct || OutputWidth == Width, "GM exchange requires full-width output");

    template<unsigned VP>
    static HDPL_KEYWORD_DEVICE void add(uint64_t local) {
        using Vec                = cmd::VectorCmd;
        constexpr uint64_t units = Half / 4 / 16;
        uint64_t lhs = local + VP * units, rhs = Peer / 16 + VP * units;
        constexpr uint64_t shape = cmd::linearLayout(units);
        Vec::binary<VP>(Vec::MaskAdd, lhs, rhs, lhs, shape, shape, Vec::FP16,
                        Vec::Sync | (tiiny::signals::kVectorReduceBase + VP));
    }

    // Exchange half-results between cores and add into the local half.
    // Leaves both Peer (Peer / 16) and the reduced output (local) in SM.
    static HDPL_KEYWORD_DEVICE uint64_t exchange_and_add(Context &ctx, uint64_t output) {
        const uint64_t local = ctx.coreId * Half / 16, remote = (1 - ctx.coreId) * Half / 16;
        const uint64_t slot      = output + ctx.tileId * 2 * Half;
        constexpr uint64_t shape = cmd::linearLayout(Half / 16);
        if constexpr (Direct) {
            using SmCmd = cmd::SmDmaCmd;
            // Peer overlaps the previous TE workspace. Both cores must finish before either writes.
            barrier::alignCmdInAllDevices(ctx, 1, 2);
            const uint64_t route = SmCmd::route(1ULL << (2 * ctx.tileId + (1 - ctx.corePhyId)), 1ULL << ctx.chipId);
            // Preserve C_SPLIT on this cross-core copy. SMS|SMD signals both source and peer.
            constexpr uint64_t peer = Peer / 16;
            const uint64_t ctrl     = (tiiny::signals::kReducePeerBase + ctx.coreId) | SmCmd::Local | SmCmd::Remote |
                                      SmCmd::Fp16CSplit | SmCmd::addresses(remote, peer);
            const uint64_t buf      = SmCmd::buffers(remote, peer);
            asm volatile("xh2_sm2sm_2 %0, zero\nxh2_sm2sm_1 %1, %1\nxh2_sm2sm_0 %2, %3"
                         : : "r"(buf), "r"(shape), "r"(route), "r"(ctrl) : "memory");
            tiiny::sync::waitAll<tiiny::signals::kReducePeerBase, 2>();
            barrier::alignCmdInAllDevices(ctx, 1, 2);
        } else {
            tiiny::dma::storeLocal(ctx, remote, slot + remote * 16, shape, 0, tiiny::signals::kReducePeerDone,
                                   (uint64_t(Half) - 1) << 36);
            tiiny::sync::wait(tiiny::signals::kReducePeerDone);
            barrier::alignCmdInAllDevices(ctx, 1, 2);
            tiiny::dma::loadLocal(ctx, slot + local * 16, Peer / 16, shape, 0, tiiny::signals::kReduceLoadDone,
                                  (uint64_t(Half) - 1) << 36);
            tiiny::sync::wait(tiiny::signals::kReduceLoadDone);
            barrier::alignCmdInAllDevices(ctx, 1, 2);
        }
        add<0>(local);
        add<1>(local);
        add<2>(local);
        add<3>(local);
        tiiny::sync::waitAll<tiiny::signals::kVectorReduceBase, 4>();
        return local;
    }

    // Each core owns half the final rows. Borrow the final GM output for the two
    // disjoint half-transfers, then overwrite it only after both loads complete.
    static HDPL_KEYWORD_DEVICE void reduce(Context &ctx, uint64_t output, unsigned col = 0) {
        const uint64_t local = exchange_and_add(ctx, output);
        using Store          = tiiny::cmd::LocalDma<{.rows = M / 8, .row_bytes = RowBytes, .pitch_bytes = 4 * OutputRowBytes}>;
        uint64_t dst         = output + (ctx.coreId * (M / 2) + ctx.tileId) * OutputRowBytes + col * sizeof(uint16_t);
        tiiny::cmd::StoreCmd<Store>::issue(ctx, local, dst, tiiny::signals::kStoreDone);
        tiiny::sync::wait(tiiny::signals::kStoreDone);
        tiiny::feature::sync(ctx);
    }

    static HDPL_KEYWORD_DEVICE void reduce(Context &ctx) {
#ifdef TIINY_OUTPUT_SLOT
        reduce(ctx, ctx.variableMemSpaces[TIINY_OUTPUT_SLOT]);
#else
        reduce(ctx, ctx.variableMemSpaces[3]);
#endif
    }
};
} // namespace tiiny::te
