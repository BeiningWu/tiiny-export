"""Emit the short query windows in linker order."""

from collections.abc import Iterator


# Each pair starts the command bundles for a prefetched window and a final window.
_WINDOWS = (("first", 366, 373), ("steady_pong", 379, 389), ("steady_ping", 398, 408))


def window_sources() -> Iterator[tuple[str, str]]:
    """Emit both prefetch policies for the initial window and the two running states."""
    for mode, prefetch, final in _WINDOWS:
        first = str(mode == "first").lower()
        pong = str(mode == "steady_pong").lower()
        for offset, base in enumerate((prefetch, final)):
            more = str(offset == 0).lower()
            entry = f"tiiny_q128_{mode}_" + ("prefetch" if offset == 0 else "tail")
            source = (
                '#include "window_unit.h"\n\n'
                f"HDPL_KEYWORD_DEVICE void {entry}(Context &ctx) {{\n"
                f"    q128::runWindow<{{.base = {base}, .first = {first}, .more = {more}, .pong = {pong}}}>(ctx);\n"
                "}\n"
            )
            yield entry, source
