#include "schedule_unit.h"

HDPL_KEYWORD_DEVICE void stream_ping(Context &ctx) {
    q384::runCallback<q384::STREAM_PING>(ctx);
}

HDPL_KEYWORD_DEVICE void stream_pong(Context &ctx) {
    q384::runCallback<q384::STREAM_PONG>(ctx);
}

HDPL_KEYWORD_DEVICE void full_ping(Context &ctx) {
    q384::runCallback<q384::FULL_PING>(ctx);
}

HDPL_KEYWORD_DEVICE void full_pong(Context &ctx) {
    q384::runCallback<q384::FULL_PONG>(ctx);
}

#include "device/DCacheUtil.h"
#include "../zero_mask.h"
