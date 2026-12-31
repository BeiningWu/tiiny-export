"""SM spans in the recurrent update and the independent gated readout."""

from ...xh2.linear import CORES, TILES_PER_CORE
from ...xh2.resources import SmAllocation, SmLayout


HEADS = 32
WIDTH = 128
TOKENS = 256
HISTORY_ROWS = 3
QKV_WIDTH = 2 * HEADS * WIDTH
_TILES = CORES * TILES_PER_CORE
_HEADS_PER_TILE = HEADS // _TILES
HISTORY_BYTES = HISTORY_ROWS * QKV_WIDTH * 2 // _TILES
STATE_BYTES = _HEADS_PER_TILE * WIDTH * WIDTH * 2
OUTPUT_ROWS = TOKENS * _HEADS_PER_TILE
_BANK = 64 * 1024
_ROW_BYTES = WIDTH * 2


def commit_layout(recurrent: bool) -> SmLayout:
    regions = (SmAllocation("history", 0, HISTORY_BYTES),)
    if recurrent:
        regions += (SmAllocation("state", _BANK, STATE_BYTES),)
    return SmLayout(regions)


def decode_layout(paired: bool, *, steps: int = 1, inplace: bool = False) -> SmLayout:
    """A tile holds one set of states and one row of Q/K, V, gates and readout per step."""
    if not paired and (steps != 1 or inplace):
        raise ValueError("Multi-step and in-place updates require paired Q/K")
    qk_heads = _HEADS_PER_TILE // 2 if paired else _HEADS_PER_TILE
    qk_bytes = qk_heads * _ROW_BYTES
    column_bytes = qk_heads * WIDTH * 64
    tile_bytes = _HEADS_PER_TILE * _ROW_BYTES
    # One transpose reads [Q0 Q1 K0 K1] per token. Subsequent rows follow the first key.
    extra = ()
    if steps > 1:
        extra += (SmAllocation("qk_tail", tile_bytes, (steps - 1) * tile_bytes),)
    if inplace:
        extra += (SmAllocation("history", _BANK, HISTORY_BYTES),)
    return SmLayout(
        (
            SmAllocation("query", 0, qk_bytes),
            SmAllocation("key", qk_bytes if paired else _BANK, qk_bytes),
            *extra,
            SmAllocation("value", 2 * _BANK, steps * tile_bytes),
            SmAllocation("gate", 3 * _BANK, steps * HEADS * 2),
            SmAllocation("beta", 4 * _BANK, steps * HEADS * 2),
            SmAllocation("state", 5 * _BANK, STATE_BYTES),
            SmAllocation("decayed", 7 * _BANK, STATE_BYTES),
            SmAllocation("product", 9 * _BANK, STATE_BYTES),
            SmAllocation("query_col", 11 * _BANK, column_bytes),
            SmAllocation("key_col", 11 * _BANK + column_bytes if paired else 13 * _BANK, column_bytes),
            SmAllocation("next_state", 15 * _BANK, STATE_BYTES),
            SmAllocation("memory", 17 * _BANK, tile_bytes),
            SmAllocation("delta", 18 * _BANK, tile_bytes),
            SmAllocation("readout", 19 * _BANK, steps * tile_bytes),
        )
    )


def output_layout() -> SmLayout:
    tile_bytes = OUTPUT_ROWS * _ROW_BYTES
    return SmLayout(
        (
            SmAllocation("data", 0, tile_bytes),
            SmAllocation("gate", 4 * _BANK, tile_bytes),
            SmAllocation("weight", 8 * _BANK, _ROW_BYTES),
            SmAllocation("maximum", 8 * _BANK + _ROW_BYTES, 64),
            SmAllocation("sum", 9 * _BANK, OUTPUT_ROWS * 64),
            SmAllocation("factor", 10 * _BANK, OUTPUT_ROWS * 64),
        )
    )
