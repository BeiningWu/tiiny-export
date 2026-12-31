"""Pinned XH2 geometry and port layouts shared by compilation and binding."""

from dataclasses import dataclass
from pathlib import Path

from ...spec import KernelSpec, Port
from ...xh2.bundle import sha


@dataclass(frozen=True)
class AttentionProfile:
    heads: int
    width: int
    capacity: int
    tiles: tuple[int, int]
    head_tile: int | None
    kv_precision: str


# Default dense graph. A block archive fixes capacity, while the caller selects head groups.
Q384_PROFILE = AttentionProfile(
    heads=56, width=128, capacity=63488, tiles=(384, 1024), head_tile=4, kv_precision="hmfp8"
)
LUT_SHA256 = "dae2f42528fef582da88f878ce09f4288706ddec535cd5d432562b39475b9074"


LUT_HEADER = {
    "headers": [{"hash": 16272162904961027761, "memspace": 200000, "name": "200000", "offset": 0, "size": 768}],
    "total_size": 768,
}


def exponent_table() -> Path:
    lut = Path(__file__).with_name("exp.npy")
    if sha(lut) != LUT_SHA256:
        raise ValueError("Unexpected XH2 exp table")
    return lut


MAX_CAPACITY = 131072


def validate_geometry(
    heads: int, capacity: int, *, max_capacity: int = Q384_PROFILE.capacity, head_multiple: int = 8
) -> None:
    if type(heads) is not int or not 8 <= heads <= 56 or heads % head_multiple:
        raise ValueError(f"heads must be a positive multiple of {head_multiple} in [8, 56]")
    if type(capacity) is not int or not 0 < capacity <= max_capacity or capacity % 1024:
        raise ValueError(f"capacity must be a positive multiple of 1024 up to {max_capacity}")


def sparse_score_grid(capacity: int) -> tuple[int, int]:
    """Return ``(q_pairs, score_cols)`` for Q768 x K1024 routing scores aligned to 128C."""
    validate_geometry(8, capacity, max_capacity=MAX_CAPACITY)
    q_pairs = (capacity + 767) // 768
    return q_pairs, 128


def _ports(heads: int, rows: int, capacity: int) -> tuple[tuple[Port, ...], Port]:
    query = (1, heads, rows, Q384_PROFILE.width)
    kv = (1, heads, capacity, Q384_PROFILE.width)

    def packed(axis: int) -> Port:
        strides = (0, capacity * Q384_PROFILE.width, 1, capacity)
        return Port(kv, "256W", (1, 1, 256, 1), dtype="int8", axis=axis, strides=strides)

    inputs = (
        Port(query, "16W32C", (1, 1, 16, 32)),
        packed(axis=3),
        packed(axis=2),
        Port((1, 1, 1, capacity), "128C", (1, 1, 1, 128)),
        Port((1,), "64C", (64,), "int32"),
    )
    return inputs, Port(query, "128C", (1, 1, 1, 128))


def dense_ports(heads: int, capacity: int) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q and G32E8 K/V with a shared active query/key length."""
    return _ports(heads, capacity, capacity)


def rectangular_ports(heads: int, q_capacity: int, kv_capacity: int) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q (q_capacity) and G32E8 K/V (kv_capacity) with separate active lengths."""
    validate_geometry(heads, kv_capacity, max_capacity=MAX_CAPACITY, head_multiple=2)
    if type(q_capacity) is not int or not 0 < q_capacity <= MAX_CAPACITY or q_capacity % 128:
        raise ValueError(f"q_capacity must be a positive multiple of 128 up to {MAX_CAPACITY}")
    base_inputs, output = _ports(heads, q_capacity, kv_capacity)
    return (*base_inputs, Port((1,), "64C", (64,), "int32")), output


def split_kv_ports(
    heads: int,
    q_capacity: int,
    prefix_capacity: int,
    cur_capacity: int,
    *,
    kv_heads: int | None = None,
) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q and split G32E8 (prefix_K/V + cur_K/V) with aligned 1D mask and active lengths."""
    validate_geometry(heads, prefix_capacity, max_capacity=MAX_CAPACITY, head_multiple=2)
    validate_geometry(heads, cur_capacity, max_capacity=MAX_CAPACITY, head_multiple=2)
    resolved_kv = heads if kv_heads is None else kv_heads
    if type(resolved_kv) is not int or resolved_kv <= 0 or heads % resolved_kv or (heads // resolved_kv) not in (1, 4):
        raise ValueError(f"kv_heads must divide heads with GQA group 1 or 4, got heads={heads}, kv_heads={resolved_kv}")
    if type(q_capacity) is not int or not 0 < q_capacity <= MAX_CAPACITY or q_capacity % 128:
        raise ValueError(f"q_capacity must be a positive multiple of 128 up to {MAX_CAPACITY}")
    if (prefix_capacity // 1024) + (cur_capacity // 1024) > 128:
        raise ValueError("Combined prefix and current KV blocks must not exceed 128")

    def packed(cap: int, axis: int) -> Port:
        strides = (0, cap * Q384_PROFILE.width, 1, cap)
        return Port(
            (1, resolved_kv, cap, Q384_PROFILE.width),
            "256W",
            (1, 1, 256, 1),
            dtype="int8",
            axis=axis,
            strides=strides,
        )

    q_shape = (1, heads, q_capacity, Q384_PROFILE.width)
    inputs = (
        Port(q_shape, "16W32C", (1, 1, 16, 32)),
        packed(prefix_capacity, axis=3),
        packed(prefix_capacity, axis=2),
        packed(cur_capacity, axis=3),
        packed(cur_capacity, axis=2),
        Port((1, 1, 1, prefix_capacity + cur_capacity), "128C", (1, 1, 1, 128)),
        Port((1,), "64C", (64,), "int32"),
        Port((1,), "64C", (64,), "int32"),
        Port((1,), "64C", (64,), "int32"),
    )
    return inputs, Port(q_shape, "128C", (1, 1, 1, 128))


def split_kv_sparse_ports(
    heads: int,
    q_capacity: int,
    prefix_capacity: int,
    cur_capacity: int,
    *,
    kv_heads: int | None = None,
    requested_p_dtype: str = "float16",
) -> tuple[tuple[Port, ...], Port]:
    """Split-KV dense ports plus Q768 x K1024 (4-head grouped) routing scores and top-p threshold."""
    if requested_p_dtype not in ("float16", "float32"):
        raise ValueError(f"requested_p_dtype must be float16 or float32, got {requested_p_dtype!r}")
    if type(heads) is not int or heads % 4:
        raise ValueError(f"heads must be divisible by 4 for 4-head grouped sparse routing, got {heads}")
    base_inputs, output = split_kv_ports(heads, q_capacity, prefix_capacity, cur_capacity, kv_heads=kv_heads)
    q_pairs = (q_capacity + 767) // 768
    total_blocks = (prefix_capacity // 1024) + (cur_capacity // 1024)
    if total_blocks > 128:
        raise ValueError("Combined prefix and current KV blocks must not exceed 128")
    scores = Port((1, heads // 4, q_pairs, 128), "128C", (1, 1, 1, 128))
    requested_p = Port((1,), "64C", (64,), requested_p_dtype)
    return (*base_inputs, scores, requested_p), output


def sparse_ports(
    heads: int,
    capacity: int,
    *,
    requested_p_dtype: str = "float32",
) -> tuple[tuple[Port, ...], Port]:
    """Prescaled FP16 Q, G32E8 K/V, mask, active length, Q768 routing scores, and top-p threshold."""
    if requested_p_dtype not in ("float32", "float16"):
        raise ValueError(f"requested_p_dtype must be float32 or float16, got {requested_p_dtype!r}")
    validate_geometry(heads, capacity, max_capacity=MAX_CAPACITY)
    q_pairs, score_cols = sparse_score_grid(capacity)
    base_inputs, output = _ports(heads, capacity, capacity)
    scores = Port((1, heads // 4, q_pairs, score_cols), "128C", (1, 1, 1, score_cols))
    requested_p = Port((1,), "64C", (64,), requested_p_dtype)
    return (*base_inputs, scores, requested_p), output


def attention_ports(
    *, full_sequence: bool, heads: int | None = None, capacity: int = Q384_PROFILE.capacity
) -> tuple[tuple[Port, ...], Port]:
    if heads is None:
        heads = Q384_PROFILE.heads if full_sequence else 8
    validate_geometry(
        heads,
        capacity,
        max_capacity=MAX_CAPACITY if full_sequence else Q384_PROFILE.capacity,
        head_multiple=2 if full_sequence else 8,
    )
    if full_sequence:
        return dense_ports(heads, capacity)
    if heads != 8:
        raise ValueError("The single-window benchmark requires 8 heads")
    # Only the original single-window benchmark receives the host control bitset.
    inputs, output = _ports(8, Q384_PROFILE.tiles[0], capacity)
    return (*inputs, Port((64,), "64C", (64,), "int32")), output


DENSE = KernelSpec("flash_attention", *attention_ports(full_sequence=True), lut_header=LUT_HEADER)
TILE = KernelSpec("flash_q384", *attention_ports(full_sequence=False), lut_header=LUT_HEADER)
