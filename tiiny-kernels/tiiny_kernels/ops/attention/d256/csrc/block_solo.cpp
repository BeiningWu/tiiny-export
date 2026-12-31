#define Q384_ROLE solo
#include "d256_config_gen.h"
#include "block.h"

TK_DEVICE void d256_solo_first(Context &ctx) {
    d256::dispatchFirst(ctx);
}

TK_DEVICE void d256_solo_full_ping(Context &ctx) {
    d256::dispatchSteady<false, true>(ctx);
}

TK_DEVICE void d256_solo_full_pong(Context &ctx) {
    d256::dispatchSteady<false, false>(ctx);
}

TK_DEVICE void d256_solo_stream_ping(Context &ctx) {
    d256::dispatchSteady<true, true>(ctx);
}

TK_DEVICE void d256_solo_stream_pong(Context &ctx) {
    d256::dispatchSteady<true, false>(ctx);
}
