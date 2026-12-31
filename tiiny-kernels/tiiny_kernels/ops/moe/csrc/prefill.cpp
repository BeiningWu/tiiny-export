#include "routed.h"
#include "router.h"
#include "shared_t256.h"
#include "prefill_config_gen.h"
#include "plan.h"

namespace tiiny::moe {
inline namespace TIINY_ENTRY {
using Config            = gen::Config;
using Sm                = Config::Sm;
using Slots             = Config::PortSlots;
constexpr unsigned ROWS = Config::Rows, STRIPES = Config::Stripes;
constexpr bool GROUPED = Config::Grouped, WB_ORDER = Config::WbOrder;
using Window          = routed::Window<STRIPES, GROUPED, WB_ORDER, Config::RoutedBits, Config::Balanced>;
using Shared          = shared::Layout;
constexpr bool RETAIN = Window::DUAL_FIELDS && Config::SharedBits == 4;
static_assert(!GROUPED || ROWS == STRIPES * PrefillLayout::STRIPE);
static_assert(WB_ORDER == GROUPED || ROWS == PrefillLayout::STRIPE);
constexpr unsigned TABLE_BYTES  = Config::TableStride;
constexpr unsigned LOGIT_BYTES  = PrefillLayout::STRIPE * route::TOKEN_BYTES;
constexpr unsigned HIDDEN_BYTES = PrefillLayout::REDUCED_BYTES;
static_assert(ROWS == 256 || ROWS == 512 || ROWS == 1024 || ROWS == 2048 || ROWS == 4096);
static_assert(STRIPES == 1 || STRIPES == 2 || STRIPES == 4 || STRIPES == 8 || STRIPES == 16);
static_assert(ROWS % (STRIPES * PrefillLayout::STRIPE) == 0);
static_assert(matches_expert<Config, Window::Layout>() && matches_shared<Config>());
static_assert(shared::matches_table<Config>());
static_assert(Config::WorkspaceBytes == STRIPES * PrefillLayout::WORKSPACE);
static_assert(Config::LogitWidth * sizeof(uint16_t) == route::TOKEN_BYTES);
static_assert(Sm::raw == route::RAW * route::SM_WORD && mem::highWaterMark(route::SCRATCH) <= Sm::packed);
static_assert(Sm::window_input == Window::PACKED && Sm::window_accum == Window::ACCUM);
static_assert(Sm::window_probs == Window::PROBS && Sm::peer == 0);
static_assert(Sm::shared_input == Shared::INPUT * Shared::WORD);

template<typename Storage>
consteval bool valid_window() {
    static_assert(Config::Balanced == requires { Storage::window_counts; });
    if constexpr (Config::Balanced) {
        static_assert(RETAIN && Storage::window_counts == Window::COUNTS);
    }
    static_assert(RETAIN == requires { Storage::shared_sigmoid_lines; });
    if constexpr (!RETAIN) {
        static_assert(Storage::shared_sigmoid == Shared::SIGMOID * Shared::WORD);
    }
    static_assert(Window::DUAL_FIELDS == requires { Storage::w4_up_fields; });
    if constexpr (Window::DUAL_FIELDS) {
        using Fields            = small::prefetch::DualFields;
        constexpr unsigned word = expert::W4Layout::SM_WORD_BYTES;
        static_assert(Storage::w4_up_fields == Storage::w4_input_fields + Fields::UP_OFFSET * word);
        static_assert(Storage::w4_input_exponents == Fields::EXP * word);
        static_assert(Storage::w4_input_significands == Fields::SIG * word);
    }
    if constexpr (GROUPED) {
        return Storage::scores == Window::LINES;
    }
    return true;
}

static_assert(valid_window<Sm>());

template<typename Storage>
TK_DEVICE inline void prefill(Context &ctx) {
    using P = PrefillLayout;
    if (ctx.compatVersion < 2 || ctx.numOfCores != P::CORES) {
        ctx.unsupported("Qwen4 prefill requires two XH2 ECO2 cores");
        return;
    }
    const auto *ports          = ctx.variableMemSpaces;
    const auto *routed_weights = ports + Slots::Gate;
    const auto *shared_weights = ports + Slots::SharedGate;
    const auto base            = ports[Slots::Workspace];
    const auto silu            = ctx.getMemSpaceBuffer(Config::LutMemspace, 0);
    const auto exp             = silu + TABLE_BYTES;
    const auto gate            = exp + TABLE_BYTES;
    const bool leader          = ctx.hartId % P::RVS == 0;
    for (unsigned start = 0; start < ROWS / P::STRIPE; start += STRIPES) {
        // Core 0 writes probabilities and the shared gate. Core 1 writes
        // the disjoint packed inputs. routed_stripes joins both producers.
        for (unsigned s = 0; s < STRIPES; ++s) {
            const auto work = base + s * P::WORKSPACE;
            if (ctx.coreId == 0) {
                route_stripe<GROUPED>(ctx, work, ports[Slots::Logits] + (start + s) * LOGIT_BYTES, exp, gate);
            } else {
                pack_stripe<Sm::raw, Sm::packed>(ctx, ports[Slots::Hidden] + (start + s) * HIDDEN_BYTES, work);
            }
        }
        routed_stripes<STRIPES, GROUPED, WB_ORDER, Config::RoutedBits, RETAIN, Config::Balanced>(ctx, base, routed_weights, silu);
        if constexpr (RETAIN) {
            if (leader) {
                shared::PairedStripe<Storage>::run(ctx, shared_weights, base, ports[Slots::Output]);
                device::barrier::rvWaitForAllCmd(ctx);
            }
            device::barrierForTilesInAllCores(ctx);
            return;
        }

        // The cores fill disjoint halves of each product row. Join them
        // once after the last stripe, before Down reads both halves.
        device::barrierForTilesInAllCores(ctx);
        if (leader) {
            shared::preload<STRIPES, Config::SharedBits>(ctx, shared_weights);
            for (unsigned s = 0; s < STRIPES; ++s) {
                shared_pair(ctx, base + s * P::WORKSPACE, silu);
                device::barrier::rvWaitForAllCmd(ctx);
            }
        }
        device::barrierForTilesInAllCores(ctx);
        if (leader) {
            for (unsigned s = ctx.coreId; s < STRIPES; s += P::CORES) {
                const auto out = ports[Slots::Output] + (start + s) * HIDDEN_BYTES;
                shared_down(ctx, base + s * P::WORKSPACE, out);
                device::barrier::rvWaitForAllCmd(ctx);
            }
        }
        // Retire every consumer before the next group reuses these GM slots.
        device::barrierForTilesInAllCores(ctx);
    }
}
} // namespace TIINY_ENTRY
} // namespace tiiny::moe

TK_KERNEL() {
    tiiny::moe::prefill<tiiny::moe::Sm>(ctx);
}
