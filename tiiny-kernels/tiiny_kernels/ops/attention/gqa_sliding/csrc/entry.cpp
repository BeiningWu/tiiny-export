#include "gqa_sliding.h"
#include "gqa_sliding_config_gen.h"

namespace tiiny::gqa_sliding {
inline namespace TIINY_ENTRY {

using Config = gen::Config;
using G      = Geom<Config>;
using Slots  = Config::PortSlots;

} // namespace TIINY_ENTRY
} // namespace tiiny::gqa_sliding

TK_KERNEL() {
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2) {
        if (ctx.hartId % 4 == 0) {
            ctx.unsupported("GQA sliding attention requires two ECO2 cores");
        }
        return;
    }
    using namespace tiiny::gqa_sliding;
    if (ctx.hartId % 4 == 0) {
        const auto *ports = ctx.variableMemSpaces;
        tiiny::nl::loadTable(ctx);
        clear_bias<Config>(ctx);
        tiiny::sync::wait(tiiny::signals::kNlTableDone);

        for (unsigned h_local = 0; h_local < G::CORE_HKV; ++h_local) {
            const unsigned h_kv_g = ctx.coreId * G::CORE_HKV + h_local;
            for (unsigned q0 = 0; q0 < G::SEQ_LEN; q0 += G::Q_TILE) {
                load_and_pack_q<Config>(ctx, ports[Slots::Query], h_kv_g, q0);
                issue_kv_load<Config>(ctx, ports[Slots::Key], ports[Slots::Value], h_kv_g, 0, 0);
                unsigned cur_buf = 0;
                for (unsigned k0 = 0; k0 < G::KV_LEN; k0 += G::K_TILE) {
                    prepare_kv_from_buf<Config>(ctx, cur_buf);
                    if (k0 + G::K_TILE < G::KV_LEN) {
                        issue_kv_load<Config>(ctx, ports[Slots::Key], ports[Slots::Value], h_kv_g, k0 + G::K_TILE,
                                              1U - cur_buf);
                    }
                    compute_k_step<Config>(ctx, ports[Slots::Mask], q0, k0);
                    cur_buf = 1U - cur_buf;
                }
                store_output_tile<Config>(ctx, ports[Slots::Output], h_kv_g, q0);
            }
        }
    }
    device::barrierForRVsInThisTile(ctx);
}
