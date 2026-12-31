#define DECLARE(name)                                    \
    HDPL_KEYWORD_DEVICE void name##_prefetch(Context &); \
    HDPL_KEYWORD_DEVICE void name##_tail(Context &);
DECLARE(tiiny_q384_first)
DECLARE(tiiny_q384_steady_ping)
DECLARE(tiiny_q384_steady_pong)
DECLARE(tiiny_q128_first)
DECLARE(tiiny_q128_steady_ping)
DECLARE(tiiny_q128_steady_pong)
#undef DECLARE

HDPL_KEYWORD_DEVICE uint64_t zeroMaskBlocks(Context &, int32_t);
HDPL_KEYWORD_DEVICE void full_ping(Context &);
HDPL_KEYWORD_DEVICE void full_pong(Context &);
HDPL_KEYWORD_DEVICE void stream_ping(Context &);
HDPL_KEYWORD_DEVICE void stream_pong(Context &);

namespace tiled {
template<unsigned Rows>
HDPL_KEYWORD_DEVICE void compute(Context &ctx, int index, bool more) {
    static_assert(Rows == 384 || Rows == 128);
#define CALL(name) (more ? name##_prefetch(ctx) : name##_tail(ctx))
    if constexpr (Rows == 384) {
        if (!index) {
            CALL(tiiny_q384_first);
        } else if (index & 1) {
            CALL(tiiny_q384_steady_pong);
        } else {
            CALL(tiiny_q384_steady_ping);
        }
    } else {
        if (!index) {
            CALL(tiiny_q128_first);
        } else if (index & 1) {
            CALL(tiiny_q128_steady_pong);
        } else {
            CALL(tiiny_q128_steady_ping);
        }
    }
#undef CALL
}
} // namespace tiled
