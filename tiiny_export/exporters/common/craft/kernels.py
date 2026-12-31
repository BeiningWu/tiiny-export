"""Shared tiiny-kernels resolution, caching, validation, and Craft stage binding helpers.

Keep all ``tiiny_kernels`` imports lazy inside functions so package-only flows
never load compiler or device-kernel modules eagerly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tiiny_export.exporters.common.craft.dynamic import ceil_multiple


if TYPE_CHECKING:
    from tiiny_export.exporters.common.craft.policy import ResolvedKernelBinding
    from tiiny_kernels import Kernel, KernelSpec, KernelSpecV2
    from tiiny_kernels.ops import KernelOp


@dataclass(frozen=True)
class PrefixPackKernelDirs:
    """Compiled bundle directories for prefix KV packing (and optional K block means)."""

    prefix_k: str | Path
    prefix_v: str | Path
    prefix_k_mean: str | Path | None = None


@dataclass(frozen=True)
class SplitKvKernelDirs:
    """Compiled bundle directories for split-KV mask alignment and attention."""

    mask: str | Path
    attention: str | Path


def default_kernel_cache_dir(cache_dir: str | Path) -> Path:
    """Return the canonical flat tiiny-kernels cache root under a Craft cache directory."""
    return Path(cache_dir).resolve() / "tiiny_kernels"


def aligned_attention_capacity(capacity: int, *, alignment: int = 1024) -> int:
    """Round a declared token capacity up to the requested kernel alignment."""
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(f"capacity must be a positive int, got {capacity!r}")
    if type(alignment) is not int or alignment <= 0:
        raise ValueError(f"alignment must be a positive int, got {alignment!r}")
    return ceil_multiple(capacity, alignment)


def resolve_kernel_ops(
    ops_by_key: Mapping[str, KernelOp | Kernel],
    *,
    cache_dir: str | Path,
    overrides: Mapping[str, str | Path] | None = None,
) -> dict[str, str]:
    """Resolve specialized declarations and raw C++ recipes once per distinct implementation."""
    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    override_map = overrides or {}
    compiled_by_op: dict[object, str] = {}
    resolved: dict[str, str] = {}
    for key, op in ops_by_key.items():
        if not callable(getattr(op, "verify", None)) or not callable(getattr(op, "compile", None)):
            raise TypeError(f"{key}: expected a KernelOp or Kernel, use fn.specialize(shape) for a DSL function")
        if key in override_map:
            bundle_path = op.verify(override_map[key])
            resolved[key] = str(bundle_path)
            continue
        identity = op
        try:
            cached = compiled_by_op.get(identity)
        except TypeError:
            # Custom operators may be mutable dataclasses. Freeze their build inputs before deduplication.
            identity = op.build()
            cached = compiled_by_op.get(identity)
        if cached is None:
            cached = str(op.compile(cache))
            compiled_by_op[identity] = cached
        resolved[key] = cached
    return resolved


def ensure_attention_bundles(
    cache_dir: str | Path,
    *,
    capacities: Sequence[int],
    heads: int,
    sparse: bool = False,
    short_tail: bool = True,
    trim_mask_tail: bool = False,
    requested_p_dtype: str = "float32",
    alignment: int | None = None,
) -> dict[int, Path]:
    """Compile (or reuse from cache) verified dense or sparse attention bundles for each capacity."""
    from tiiny_kernels.ops.attention.sparse import SparseAttentionOp
    from tiiny_kernels.ops.attention.tiled import TiledAttentionOp

    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if alignment is not None:
        caps = tuple(dict.fromkeys(aligned_attention_capacity(cap, alignment=alignment) for cap in capacities))
    else:
        caps = tuple(dict.fromkeys(capacities))
    result: dict[int, Path] = {}
    for cap in caps:
        op = (
            SparseAttentionOp(
                heads=heads,
                capacity=cap,
                short_tail=short_tail,
                requested_p_dtype=requested_p_dtype,
            )
            if sparse
            else TiledAttentionOp(
                heads=heads,
                capacity=cap,
                short_tail=short_tail,
                trim_mask_tail=trim_mask_tail,
            )
        )
        result[cap] = op.compile(cache)
    return result


def prefix_pack_ops(
    *,
    kv_heads: int,
    prefix_capacity: int,
    out_heads: int | None = None,
    include_k_mean: bool = False,
    key_prefix: str = "prefix",
) -> dict[str, KernelOp]:
    """Declare PrefixPackFp16Op K/V (and optional K-mean) operators for a prefix cache."""
    from tiiny_kernels.ops.attention.prefix import PrefixKMeanFp16Op, PrefixPackFp16Op

    resolved_out_heads = kv_heads if out_heads is None else out_heads
    prefix_aligned = ceil_multiple(prefix_capacity, 1024)
    declared: dict[str, KernelOp] = {
        f"{key_prefix}_k": PrefixPackFp16Op(
            kv_heads=kv_heads,
            out_heads=resolved_out_heads,
            in_capacity=prefix_capacity,
            out_capacity=prefix_aligned,
            axis=3,
        ),
        f"{key_prefix}_v": PrefixPackFp16Op(
            kv_heads=kv_heads,
            out_heads=resolved_out_heads,
            in_capacity=prefix_capacity,
            out_capacity=prefix_aligned,
            axis=2,
        ),
    }
    if include_k_mean:
        declared[f"{key_prefix}_k_mean"] = PrefixKMeanFp16Op(
            kv_heads=kv_heads,
            in_capacity=prefix_capacity,
            out_capacity=prefix_aligned,
        )
    return declared


def split_kv_ops(
    *,
    heads: int,
    kv_heads: int,
    q_capacity: int,
    prefix_capacity: int,
    mask_in_capacity: int,
    sparse: bool = False,
    requested_p_dtype: str = "float16",
    short_tail: bool = True,
    skip_prefix_tail_zero: bool = True,
    key_prefix: str = "split_kv",
) -> dict[str, KernelOp]:
    """Declare SplitMaskPrepareOp and split-KV dense or sparse attention operators."""
    from tiiny_kernels.ops.attention.prefix import SplitMaskPrepareOp
    from tiiny_kernels.ops.attention.sparse import SplitKvSparseAttentionOp
    from tiiny_kernels.ops.attention.tiled import TiledAttentionOp

    prefix_aligned = ceil_multiple(prefix_capacity, 1024)
    cur_aligned = ceil_multiple(q_capacity, 1024)
    attn_op = (
        SplitKvSparseAttentionOp(
            heads=heads,
            kv_heads=kv_heads,
            q_capacity=q_capacity,
            prefix_capacity=prefix_aligned,
            cur_capacity=cur_aligned,
            short_tail=short_tail,
            requested_p_dtype=requested_p_dtype,
            skip_prefix_tail_zero=skip_prefix_tail_zero,
        )
        if sparse
        else TiledAttentionOp(
            heads=heads,
            kv_heads=kv_heads,
            q_capacity=q_capacity,
            prefix_capacity=prefix_aligned,
            capacity=cur_aligned,
            short_tail=short_tail,
            skip_prefix_tail_zero=skip_prefix_tail_zero,
        )
    )
    return {
        f"{key_prefix}_mask": SplitMaskPrepareOp(
            in_capacity=mask_in_capacity,
            prefix_aligned=prefix_aligned,
            cur_aligned=cur_aligned,
        ),
        f"{key_prefix}_attn": attn_op,
    }


def _port_abi(port: Any) -> tuple[str, str | None, dict[str, Any]]:
    return (port.layout, port.cache_role, port.describe(0, ""))


def bind_resolved_kernel(
    binding: ResolvedKernelBinding,
    *,
    expected_spec: KernelSpec | KernelSpecV2 | None = None,
    expected_weight_layouts: Mapping[str, str] | None = None,
) -> tuple[KernelSpec | KernelSpecV2, Any]:
    """Bind a parent-resolved kernel archive after checking digest, identity, ABI, and weight layouts."""
    from tiiny_kernels.spec import KernelSpecV2
    from tiiny_kernels.xh2.bundle import load_bundle
    from tiiny_kernels.xh2.craft import bind

    if binding.backend != "tk" or binding.bundle_dir is None:
        raise ValueError(f"Kernel binding {binding.key!r} is not routed to tiiny-kernels")
    verified = load_bundle(binding.bundle_dir)
    if binding.bundle_digest is not None and verified.digest != binding.bundle_digest:
        raise ValueError(
            f"Kernel bundle digest mismatch for {binding.key!r}: "
            f"expected {binding.bundle_digest}, got {verified.digest}"
        )
    if binding.recipe_sha256 is not None and verified.info.recipe_sha256 != binding.recipe_sha256:
        raise ValueError(
            f"Kernel implementation mismatch for {binding.key!r}: "
            f"expected recipe {binding.recipe_sha256}, got {verified.info.recipe_sha256}"
        )
    if binding.kernel_name is not None and verified.info.name != binding.kernel_name:
        raise ValueError(
            f"Kernel name mismatch for {binding.key!r}: expected {binding.kernel_name!r}, got {verified.info.name!r}"
        )
    if expected_spec is not None:
        if type(verified.spec) is not type(expected_spec):
            raise ValueError(
                f"Kernel ABI version mismatch for {binding.key!r}: "
                f"expected {type(expected_spec).__name__}, got {type(verified.spec).__name__}"
            )
        if verified.spec.ncore != expected_spec.ncore:
            raise ValueError(
                f"Kernel core count mismatch for {binding.key!r}: "
                f"expected {expected_spec.ncore}, got {verified.spec.ncore}"
            )
        if (
            tuple(_port_abi(p) for p in verified.spec.inputs) != tuple(_port_abi(p) for p in expected_spec.inputs)
            or tuple(_port_abi(p) for p in verified.spec.outputs) != tuple(_port_abi(p) for p in expected_spec.outputs)
            or verified.spec.writable_inputs != expected_spec.writable_inputs
        ):
            raise ValueError(f"Kernel ABI mismatch for {binding.key!r}")
        if isinstance(expected_spec, KernelSpecV2):
            assert isinstance(verified.spec, KernelSpecV2)
            if tuple((n, _port_abi(p)) for n, p in verified.spec.weights) != tuple(
                (n, _port_abi(p)) for n, p in expected_spec.weights
            ) or dict(verified.spec.weight_layouts) != dict(expected_spec.weight_layouts):
                raise ValueError(f"Kernel weight ABI or layout mismatch for {binding.key!r}")
    actual_layouts = dict(verified.spec.weight_layouts) if isinstance(verified.spec, KernelSpecV2) else {}
    if expected_weight_layouts is not None and actual_layouts != dict(expected_weight_layouts):
        raise ValueError(f"Kernel weight layout mismatch for {binding.key!r}")
    if binding.weight_layouts and actual_layouts != dict(binding.weight_layouts):
        raise ValueError(f"Kernel weight layout changed after parent resolution for {binding.key!r}")
    stage = bind(verified.directory, kernel=verified.spec)
    return verified.spec, stage


def bind_external_attention(
    directory: str | Path,
    *,
    reference=None,
    heads: int,
    width: int,
    capacity: int | None = None,
    q_capacity: int | None = None,
    kv_length: int | None = None,
    prefix_capacity: int | None = None,
    cur_capacity: int | None = None,
    kv_heads: int | None = None,
    seq_len: int | None = None,
    tiles: tuple[int, int] = (384, 1024),
    head_tile: int | None = 4,
    kv_precision: str = "hmfp8",
    sparse: bool = False,
    cross: bool = False,
    requested_p_dtype: str = "float32",
):
    """Bind any verified external attention bundle via the matching ``tiiny_kernels.ops`` binder."""
    from tiiny_kernels.ops import attention as attention_ops

    if width == 64:
        return attention_ops.d64_attention(
            directory,
            reference=reference,
            heads=heads,
            width=width,
            seq_len=seq_len,
            capacity=capacity,
            kv_precision=kv_precision,
        )
    if width == 128 and cross:
        return attention_ops.cross128_attention(
            directory,
            reference=reference,
            heads=heads,
            width=width,
            q_capacity=q_capacity,
            kv_length=1024 if kv_length is None else kv_length,
            kv_precision=kv_precision,
        )
    if width == 256:
        if sparse:
            return attention_ops.d256_sparse_attention(
                directory,
                reference=reference,
                heads=heads,
                width=width,
                capacity=capacity,
                kv_precision=kv_precision,
                requested_p_dtype=requested_p_dtype,
            )
        return attention_ops.d256_attention(
            directory,
            reference=reference,
            heads=heads,
            width=width,
            capacity=capacity,
            kv_precision=kv_precision,
        )
    if width == 128 and prefix_capacity is not None:
        eff_cur = capacity if cur_capacity is None else cur_capacity
        if sparse:
            return attention_ops.split_kv_sparse_attention(
                directory,
                reference=reference,
                heads=heads,
                width=width,
                q_capacity=q_capacity,
                prefix_capacity=prefix_capacity,
                cur_capacity=eff_cur,
                kv_heads=kv_heads,
                kv_precision=kv_precision,
                requested_p_dtype=requested_p_dtype,
            )
        return attention_ops.split_kv_flash_attention(
            directory,
            reference=reference,
            heads=heads,
            width=width,
            q_capacity=q_capacity,
            prefix_capacity=prefix_capacity,
            cur_capacity=eff_cur,
            kv_heads=kv_heads,
            kv_precision=kv_precision,
        )
    if width == 128 and sparse:
        return attention_ops.sparse_attention(
            directory,
            reference=reference,
            heads=heads,
            width=width,
            capacity=capacity,
            kv_precision=kv_precision,
            requested_p_dtype=requested_p_dtype,
        )
    if width == 128:
        return attention_ops.flash_attention(
            directory,
            reference=reference,
            heads=heads,
            width=width,
            capacity=capacity,
            tiles=tiles,
            head_tile=head_tile,
            kv_precision=kv_precision,
            q_capacity=q_capacity,
        )
    raise ValueError(f"Unsupported external attention width={width}")


def bind_prefix_pack_stages(
    kernel_dirs: PrefixPackKernelDirs,
    *,
    kv_heads: int,
    in_capacity: int,
    out_heads: int | None = None,
    out_capacity: int | None = None,
):
    """Bind prefix KV pack stages (and optional K block-mean stage) from compiled directories."""
    from tiiny_kernels import ops

    resolved_out_heads = kv_heads if out_heads is None else out_heads
    resolved_out_capacity = ceil_multiple(in_capacity, 1024) if out_capacity is None else out_capacity
    pack_k_stage = ops.prefix_pack_fp16(
        kernel_dirs.prefix_k,
        kv_heads=kv_heads,
        out_heads=resolved_out_heads,
        in_capacity=in_capacity,
        out_capacity=resolved_out_capacity,
        axis=3,
    )
    pack_v_stage = ops.prefix_pack_fp16(
        kernel_dirs.prefix_v,
        kv_heads=kv_heads,
        out_heads=resolved_out_heads,
        in_capacity=in_capacity,
        out_capacity=resolved_out_capacity,
        axis=2,
    )
    mean_k_stage = None
    if kernel_dirs.prefix_k_mean is not None:
        mean_k_stage = ops.prefix_k_mean_fp16(
            kernel_dirs.prefix_k_mean,
            kv_heads=kv_heads,
            in_capacity=in_capacity,
            out_capacity=resolved_out_capacity,
        )
    return pack_k_stage, pack_v_stage, mean_k_stage


def bind_split_kv_stages(
    kernel_dirs: SplitKvKernelDirs,
    *,
    heads: int,
    kv_heads: int,
    width: int,
    q_capacity: int,
    prefix_capacity: int,
    mask_in_capacity: int,
    sparse: bool = False,
    requested_p_dtype: str = "float16",
):
    """Bind split-KV mask alignment and attention stages from compiled directories."""
    from tiiny_kernels import ops

    prefix_aligned = ceil_multiple(prefix_capacity, 1024)
    cur_aligned = ceil_multiple(q_capacity, 1024)
    mask_stage = ops.split_mask_prepare(
        kernel_dirs.mask,
        in_capacity=mask_in_capacity,
        prefix_aligned=prefix_aligned,
        cur_aligned=cur_aligned,
    )
    attn_stage = bind_external_attention(
        kernel_dirs.attention,
        heads=heads,
        width=width,
        q_capacity=q_capacity,
        prefix_capacity=prefix_aligned,
        cur_capacity=cur_aligned,
        kv_heads=kv_heads,
        sparse=sparse,
        requested_p_dtype=requested_p_dtype,
    )
    return mask_stage, attn_stage
