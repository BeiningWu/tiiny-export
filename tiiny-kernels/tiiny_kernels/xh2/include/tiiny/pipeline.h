#pragma once
#include <tiiny/entry.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/bit.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>

namespace tiiny::vp {
// FP16 across two cores, four tiles per core and four VPs per tile.
struct PipelineConfig {
    unsigned elements;
    unsigned stripes;
    unsigned inputs;
    unsigned slots;
    unsigned stages = 2;
};

template<PipelineConfig Config>
class Pipeline {
    static_assert(TIINY_NCORE == 2 && Config.inputs > 0 && Config.inputs <= 4 && Config.slots > Config.inputs);
    static_assert(Config.stages == 1 || Config.stages == 2);
    static_assert(Config.stripes >= 1 && Config.stripes <= 256 && (Config.stages == 1 || Config.stripes % 2 == 0));
    static_assert(Config.elements && Config.elements % (1024 * Config.stripes) == 0);

    static constexpr unsigned STRIPE_BYTES = Config.elements / (4 * Config.stripes);
    static constexpr unsigned SLOT_UNITS   = STRIPE_BYTES / 16;
    static constexpr unsigned VP_UNITS     = SLOT_UNITS / 4;
    static constexpr unsigned OUTPUT_SLOT  = Config.slots - 1;
    static constexpr unsigned LOAD_DONE    = signals::kPipelineLoadBase;
    static constexpr unsigned STORE_DONE   = signals::kPipelineStoreBase;
    using Transfer                         = cmd::LinearDma<STRIPE_BYTES>;
    static_assert(STRIPE_BYTES <= 448 * 1024 && uint64_t(Config.stages) * Config.slots * STRIPE_BYTES <= mem::kSmLimitBytes);
    static_assert(LOAD_DONE + Config.stages * Config.inputs <= signals::kNlActivateDone);

    // DMA addresses use the full slot. Each VP addresses just its quarter, in 16-byte units.
    static HDPL_KEYWORD_DEVICE constexpr unsigned slot_base(unsigned bank, unsigned slot) {
        return (bank * Config.slots + slot) * SLOT_UNITS;
    }

    template<unsigned Bank, unsigned Id>
    class Stripe {
        using Cmd                              = cmd::VectorCmd;
        static constexpr uint64_t VECTOR_SHAPE = cmd::VectorLayout<1, 1, VP_UNITS>::bits;

        template<unsigned Index>
        static HDPL_KEYWORD_DEVICE constexpr uint64_t address() {
            static_assert(Index < Config.slots);
            return slot_base(Bank, Index) + Id * VP_UNITS;
        }

        template<unsigned Index>
        static HDPL_KEYWORD_DEVICE constexpr uint64_t destination() {
            static_assert(Index >= Config.inputs, "pipeline input slots are read-only");
            return address<Index>();
        }

        static HDPL_KEYWORD_DEVICE inline uint16_t scalar(float value) {
            return tiiny::bit_cast<uint16_t>(static_cast<_Float16>(value));
        }

    public:
        template<unsigned Dst, unsigned Left, unsigned Right>
        HDPL_KEYWORD_DEVICE void add() const {
            Cmd::binary<Id>(Cmd::Add, address<Left>(), address<Right>(), destination<Dst>(), VECTOR_SHAPE, VECTOR_SHAPE);
        }

        template<unsigned Dst, unsigned Left, unsigned Right>
        HDPL_KEYWORD_DEVICE void sub() const {
            Cmd::binary<Id>(Cmd::Sub, address<Left>(), address<Right>(), destination<Dst>(), VECTOR_SHAPE, VECTOR_SHAPE);
        }

        template<unsigned Dst, unsigned Left, unsigned Right>
        HDPL_KEYWORD_DEVICE void mul() const {
            Cmd::binary<Id>(Cmd::Mul, address<Left>(), address<Right>(), destination<Dst>(), VECTOR_SHAPE, VECTOR_SHAPE);
        }

        template<unsigned Dst, unsigned Src>
        HDPL_KEYWORD_DEVICE void shift(float value) const {
            Cmd::shiftScalar<Id>(address<Src>(), destination<Dst>(), scalar(value), VECTOR_SHAPE);
        }

        template<unsigned Dst, unsigned Src>
        HDPL_KEYWORD_DEVICE void scale(float value) const {
            Cmd::scaleScalar<Id>(address<Src>(), destination<Dst>(), scalar(value), VECTOR_SHAPE);
        }

        HDPL_KEYWORD_DEVICE void finish() const {
            Cmd::saturate<Id>(address<OUTPUT_SLOT>(), VECTOR_SHAPE, signals::kVectorReduceBase + Id);
        }
    };

    template<unsigned Bank>
    static HDPL_KEYWORD_DEVICE void load(Context &ctx, uint64_t offset) {
        for (unsigned slot = 0; slot < Config.inputs; ++slot) {
            cmd::LoadCmd<Transfer>::issue(ctx, ctx.variableMemSpaces[slot] + offset, slot_base(Bank, slot),
                                          LOAD_DONE + Bank * Config.inputs + slot);
        }
    }

    template<unsigned Bank, unsigned Id, typename F>
    static HDPL_KEYWORD_DEVICE void issue(F process) {
        Stripe<Bank, Id> stripe;
        process(stripe);
        stripe.finish();
    }

    template<unsigned Bank, typename F>
    static HDPL_KEYWORD_DEVICE void step(Context &ctx, uint64_t offset, bool has_next, bool reuse_bank, F process) {
        sync::waitAll<LOAD_DONE + Bank * Config.inputs, Config.inputs>();
        if (has_next) {
            load<1 - Bank>(ctx, offset + STRIPE_BYTES);
        }
        // The previous store reads the final slot. Refill only disjoint inputs.
        if (reuse_bank) {
            sync::wait(STORE_DONE + Bank);
        }
        issue<Bank, 0>(process);
        issue<Bank, 1>(process);
        issue<Bank, 2>(process);
        issue<Bank, 3>(process);
        sync::waitAll<signals::kVectorReduceBase, 4>();
        cmd::StoreCmd<Transfer>::issue(ctx, slot_base(Bank, OUTPUT_SLOT), ctx.variableMemSpaces[TIINY_OUTPUT_SLOT] + offset,
                                       STORE_DONE + Bank);
    }

public:
    // Inputs are read-only. The callback writes the final slot and can use intermediate slots as scratch.
    template<typename F>
    static HDPL_KEYWORD_DEVICE void run(Context &ctx, F process) {
        if (ctx.hartId % 4 != 0) {
            return;
        }
        uint64_t offset = uint64_t(ctx.coreId * 4 + ctx.tileId) * Config.stripes * STRIPE_BYTES;
        if constexpr (Config.stages == 1) {
            for (unsigned i = 0; i < Config.stripes; ++i) {
                // The input load overlaps the previous output store. Only step() waits for that store.
                load<0>(ctx, offset);
                step<0>(ctx, offset, false, i != 0, process);
                offset += STRIPE_BYTES;
            }
        } else {
            load<0>(ctx, offset);
            for (unsigned i = 0; i < Config.stripes; i += 2) {
                step<0>(ctx, offset, true, i != 0, process);
                step<1>(ctx, offset + STRIPE_BYTES, i + 2 < Config.stripes, i != 0, process);
                offset += 2 * STRIPE_BYTES;
            }
        }
        sync::waitAll<STORE_DONE, Config.stages>();
        device::barrier::rvWaitForAllCmd(ctx);
    }
};
} // namespace tiiny::vp
