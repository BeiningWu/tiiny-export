#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/core/route_load.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/weight_dma.h>
#include <tiiny/xh2/te/gemm_plan.h>
#include <tiiny/xh2/te/te_command.h>

namespace tiiny::te {
// Native [N/32,K/64,2048] weights per core. The caller provides packed G32E8 input,
// scratch SM addresses in bytes, and a layout-specific FP16 output transfer.
// Output::move must drain the transfer before the next TE overwrites Temp.
template<typename T_plan, typename Output, typename Policy = RoutedLoads>
struct StreamGemm {
    using Plan                       = T_plan;
    using Shape                      = typename Plan::Shape;
    static constexpr unsigned Groups = Shape::Groups, Steps = Shape::Steps, Blocks = Shape::Blocks;
    static constexpr unsigned BlockBytes = Shape::BlockBytes, BlockFields = Shape::BlockFields;
    static constexpr unsigned FieldBytes = Shape::FieldBytes;
    static constexpr bool SingleMacro = Policy::SingleMacro, AlignLoads = Policy::AlignLoads, RouteLoads = Policy::RouteLoads;
    static_assert(!RouteLoads || AlignLoads);

    // Step zero owns a dedicated slot so its short-load padding survives every block.
    template<unsigned Step>
    struct Batch {
        static constexpr bool tail      = Step == 0 && Groups % 16;
        static constexpr bool broadcast = tail && SingleMacro;
        static constexpr unsigned slot  = Step == 0 ? 2 : Step % 2;
        static constexpr uint64_t base  = (Plan::SlotBase + slot * Shape::SlotBytes) / 16;
        static constexpr uint64_t lanes = broadcast ? 1 : 2;
        static constexpr uint64_t ring  = lanes * 18432 / 16;

        static HDPL_KEYWORD_DEVICE void fetch(Context &ctx, uint64_t weights, unsigned block) {
            if (RouteLoads ? ctx.tileId != 0 : (broadcast && ctx.tileId < 2)) {
                return;
            }
            constexpr uint64_t groups = 4 / lanes, width = tail ? 8192 : 32768;
            unsigned group              = block * 8 + (ctx.tileId % (8 / groups)) * groups;
            uint64_t gm                 = weights + (group * Groups + (Steps - 1 - Step) * 16) * 2048;
            constexpr uint64_t shape    = (1ULL << 62) | (ring << 45) | (3ULL << 24) | ((groups - 1) << 20) | (width / 16 - 1);
            constexpr uint64_t src      = ((width - 1) << 36) | ((groups - 1) << 24) | (Groups * 2048 / 64);
            constexpr unsigned slotDone = tiiny::signals::kSlotLoadBase + slot;
            if constexpr (!RouteLoads) {
                tiiny::dma::loadLocal(ctx, gm, base, shape, 0, slotDone, src);
            } else {
                // Tile zero issues both commands. Full K splits 1+3 tiles, short K targets the two WB senders.
                constexpr uint64_t ctl   = cmd::GmDmaCmd::distribute(width / 64, false) | cmd::GmDmaCmd::DestinationSync | slotDone;
                constexpr uint64_t pitch = groups * Groups * 2048;
                if constexpr (broadcast) {
                    tiiny::dma::routeLoad(ctx, gm + pitch, base, 8, ctl, shape, 0, src);
                    tiiny::dma::routeLoad(ctx, gm, base, 4, ctl, shape, 0, src);
                } else {
                    tiiny::dma::routeLoad(ctx, gm, base, 1, ctl, shape, 0, src);
                    constexpr uint64_t stride = (2ULL << 52) | ((pitch / 64) << 32);
                    tiiny::dma::routeLoad(ctx, gm + pitch, base, 14, ctl | cmd::GmDmaCmd::distribute(0, true),
                                          shape + 2 * width / 16, stride, src);
                }
            }
        }

        template<unsigned Mask>
        static HDPL_KEYWORD_DEVICE void send(Context &ctx, unsigned bank) {
            // A two-row stride wraps the ring in physical order 0, 2, 1.
            constexpr uint64_t shape = (1ULL << 62) | ((lanes * 12288 / 16) << 28) | (3ULL << 24) | (2ULL << 16) | 383;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                if (!broadcast && i == 3) {
                    tiiny::sync::wait(tiiny::signals::kWeightStageBase);
                }
                uint64_t src = base + (i / lanes) * ring + (i % lanes) * 6144 / 16;
                tiiny::dma::loadWeight<Mask>(ctx, cmd::WeightBufferCmd::target(bank, i),
                                             cmd::WeightBufferCmd::control(src, 0, tiiny::signals::kWeightStageBase + i),
                                             shape, cmd::WeightBufferCmd::buffer(src, ring));
            }
        }

        static HDPL_KEYWORD_DEVICE void stage(Context &ctx, unsigned block) {
            // An odd step count flips the starting bank on every output block.
            const unsigned bank = (block * Steps + Step) % 2;
            if (!broadcast || ctx.tileId >= 2) {
                tiiny::sync::wait(tiiny::signals::kSlotLoadBase + slot);
            }
            if constexpr (broadcast) {
                if constexpr (!AlignLoads) {
                    barrier::alignCmdInThisCore(ctx);
                }
                if (ctx.tileId == 2) {
                    send<5>(ctx, bank);
                }
                if (ctx.tileId == 3) {
                    send<10>(ctx, bank);
                }
            } else {
                send<0>(ctx, bank);
            }
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                uint64_t src = (Plan::Metadata + ((block * Steps + Step) * 4 + i) * Shape::Fields) / 16;
                tiiny::dma::loadWeight<0>(
                    ctx, cmd::WeightBufferCmd::target(bank, i),
                    cmd::WeightBufferCmd::control(src, 18432ULL / 16, tiiny::signals::kFieldStageBase + i),
                    cmd::linearLayout(Shape::Fields / 16), cmd::WeightBufferCmd::buffer(src));
            }
            tiiny::sync::waitAll<broadcast ? tiiny::signals::kWeightStageBase : tiiny::signals::kWeightStageBase + 1,
                                 broadcast ? 8 : 7>();
        }
    };

    template<unsigned Step>
    HDPL_KEYWORD_DEVICE static void run(Context &ctx, uint64_t weights, unsigned block, uint64_t output) {
        if constexpr (AlignLoads) {
            barrier::alignCmdInThisCore(ctx);
        }
        if constexpr (Step + 1 < Steps) {
            Batch<Step + 1>::fetch(ctx, weights, block);
        } else if (block + 1 < Blocks) {
            Batch<0>::fetch(ctx, weights, block + 1);
        }
        Batch<Step>::stage(ctx, block);
        if (Step || block) {
            tiiny::sync::wait(tiiny::signals::kTensorDone);
        }
        if (Step == 0 && block) {
            Output::move(ctx, block - 1, output);
        }
        // HDPL treats a class-static configuration with member defaults as host storage.
        constexpr ProjectionConfig PROJECTION{
            .rows         = Shape::Rows,
            .groups       = Groups,
            .input        = Plan::Input,
            .temp         = Plan::Temp,
            .single_macro = SingleMacro,
        };
        issueProjection<PROJECTION, Step>(block);
        if constexpr (Step + 1 < Steps) {
            run<Step + 1>(ctx, weights, block, output);
        }
    }

    // Keep parameter DMA independent of any in-flight non-linear activation.
    template<uint64_t Bytes>
    static HDPL_KEYWORD_DEVICE void startLoad(Context &ctx, uint64_t src, unsigned dst) {
        static_assert(Bytes > 0 && Bytes <= 1048576 && Bytes % 64 == 0);
        cmd::LoadCmd<cmd::LinearDma<Bytes>>::issue(ctx, src, dst / 16, signals::kParamLoadDone);
    }

    // Padding holes persist across projections. Initialize once per scratch lifetime.
    static HDPL_KEYWORD_DEVICE void initialize(Context &ctx, uint64_t zeros) {
        for (unsigned slot = 0; slot < 3; ++slot) {
            startLoad<73728>(ctx, zeros, Plan::SlotBase + slot * Shape::SlotBytes);
            tiiny::sync::wait(tiiny::signals::kParamLoadDone);
        }
    }

    struct Weights {
        uint64_t mantissa, fields;
    };

    // Once the last TE is issued, all field and mantissa reads from SM are complete.
    // The caller may prime the next projection here, before draining the last output.
    template<bool FirstBatch = false>
    static HDPL_KEYWORD_DEVICE void prime(Context &ctx, Weights weights) {
        if constexpr (FirstBatch) {
            barrier::alignCmdInThisCore(ctx);
            Batch<0>::fetch(ctx, weights.mantissa, 0);
        }
        startLoad<FieldBytes>(ctx, weights.fields, Plan::Metadata);
    }

    template<bool FirstBatch = false>
    static HDPL_KEYWORD_DEVICE void compute(Context &ctx, Weights weights, uint64_t output) {
        tiiny::sync::wait(tiiny::signals::kParamLoadDone);
        if constexpr (!FirstBatch) {
            barrier::alignCmdInThisCore(ctx);
            Batch<0>::fetch(ctx, weights.mantissa, 0);
        }
        for (unsigned block = 0; block < Blocks; ++block) {
            run<0>(ctx, weights.mantissa, block, output);
        }
    }

    static HDPL_KEYWORD_DEVICE void drain(Context &ctx, uint64_t output) {
        tiiny::sync::wait(tiiny::signals::kTensorDone);
        Output::move(ctx, Blocks - 1, output);
    }

    static HDPL_KEYWORD_DEVICE void project(Context &ctx, Weights weights, uint64_t output) {
        prime(ctx, weights);
        compute(ctx, weights, output);
        drain(ctx, output);
    }
};
} // namespace tiiny::te
