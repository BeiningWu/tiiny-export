#define Q384_ROLE right
#define Q384_WITH_BOUNDARY 1
#define Q384_WITH_PAIRED_FIRST 1
#include "schedule_unit.h"

HDPL_KEYWORD_DEVICE void right_first_stream(Context &ctx) {
    q384::runFirstPaired<true>(ctx);
}

HDPL_KEYWORD_DEVICE void right_first_full(Context &ctx) {
    q384::runFirstPaired<false>(ctx);
}

HDPL_KEYWORD_DEVICE void right_stream_ping(Context &ctx) {
    q384::runCallback<q384::STREAM_PING>(ctx);
}

HDPL_KEYWORD_DEVICE void right_stream_pong(Context &ctx) {
    q384::runCallback<q384::STREAM_PONG>(ctx);
}

HDPL_KEYWORD_DEVICE void right_full_ping(Context &ctx) {
    q384::runCallback<q384::FULL_PING>(ctx);
}

HDPL_KEYWORD_DEVICE void right_full_pong(Context &ctx) {
    q384::runCallback<q384::FULL_PONG>(ctx);
}
