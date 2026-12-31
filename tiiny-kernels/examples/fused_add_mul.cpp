#ifdef TK_STRIPES
#include <tiiny/pipeline.h>

TK_KERNEL() {
    using Pipeline = tiiny::vp::Pipeline<{
        .elements = TK_ELEMENTS,
        .stripes  = TK_STRIPES,
        .inputs   = 2,
        .slots    = 4,
    }>;
    Pipeline::run(ctx, [](auto stripe) {
        stripe.template add<2, 0, 1>();
        stripe.template mul<3, 2, 1>();
    });
}
#else
#include <tiiny/kernel.h>

TK_KERNEL() {
    tiiny::map<TK_ELEMENTS, TK_CHUNK>(ctx, [](auto x, auto y) {
        return tiiny::vec::mul(tiiny::vec::add(x, y), y);
    });
}
#endif
