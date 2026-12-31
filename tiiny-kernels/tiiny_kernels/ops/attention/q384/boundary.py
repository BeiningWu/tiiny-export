"""Emit the six Q384 boundary entry points directly."""

from collections.abc import Iterator


def boundary_sources() -> Iterator[tuple[str, str]]:
    prelude = '#define Q384_WITH_BOUNDARY 1\n#include "schedule_unit.h"\n\n'
    for mode in ("first", "steady_pong", "steady_ping"):
        for prefetch in (True, False):
            entry = f"tiiny_q384_{mode}_" + ("prefetch" if prefetch else "tail")
            if mode == "first":
                call = f"q384::runFirst<{str(not prefetch).lower()}>(ctx);"
            else:
                pong = str(mode == "steady_pong").lower()
                tail = str(not prefetch).lower()
                call = f"q384::runContinuation<{pong}, {tail}>(ctx);"
            yield entry, f"{prelude}HDPL_KEYWORD_DEVICE void {entry}(Context &ctx) {{\n    {call}\n}}\n"
