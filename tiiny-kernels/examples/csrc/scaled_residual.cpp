#include <tiiny/kernel.h>

TK_KERNEL() {
    tiiny::map<TK_ELEMENTS, TK_CHUNK>(ctx, [](tiiny::vec::Half hidden, tiiny::vec::Half projected) {
        const tiiny::vec::Half scaled = tiiny::vec::mul(projected, tiiny::vec::splat(0.03125f));
        return tiiny::vec::add(hidden, scaled);
    });
}
