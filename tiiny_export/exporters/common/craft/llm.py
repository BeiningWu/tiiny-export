"""Shared LLM craft graph primitives: ports, precision, build options, and lookup assets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft.artifacts import LookupAsset


if TYPE_CHECKING:
    import tiiny_ir as tir

    from tiiny_kernels.spec import KernelSpecV2


T = TypeVar("T")


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    """Standard per-layer KV cache port pair."""

    key: T
    value: T


@dataclass(frozen=True)
class SharedPorts(Generic[T]):
    """Standard shared decoding position/length ports."""

    valid: T
    current: T


@dataclass(frozen=True)
class QuantPrecision:
    """Unified quantization precision profile for dense and MoE LLM craft graphs."""

    attention_weights: int
    ffn_weights: int
    head_weights: int
    attention_qkvp: int = 8
    moe_weights: int | None = None
    cache_hmfp: bool = False

    def __post_init__(self) -> None:
        for name in ("attention_weights", "ffn_weights", "head_weights"):
            if type(getattr(self, name)) is not int or getattr(self, name) not in (4, 5, 6, 7, 8):
                raise ValueError(f"{name} must be an integer from 4 through 8")
        if self.moe_weights is not None and (
            type(self.moe_weights) is not int or self.moe_weights not in (4, 5, 6, 7, 8)
        ):
            raise ValueError("moe_weights must be an integer from 4 through 8, or None")
        if self.attention_qkvp not in (8, 16):
            raise ValueError("attention_qkvp must be 8 or 16")
        if type(self.cache_hmfp) is not bool:
            raise ValueError("cache_hmfp must be bool")

    @classmethod
    def from_quant(
        cls,
        *,
        int8: bool,
        quant_groups: dict[str, Any] | None,
        moe: bool = False,
        cache_hmfp: bool = False,
        attention_qkvp: int = 8,
    ) -> QuantPrecision:
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=moe)
        return cls(
            attention_weights=bits["attention"],
            ffn_weights=bits["moe"] if moe else bits["ffn"],
            head_weights=bits["base"],
            attention_qkvp=attention_qkvp,
            moe_weights=bits["moe"] if moe else None,
            cache_hmfp=cache_hmfp,
        )

    def to_manifest(self) -> dict[str, Any]:
        data = asdict(self)
        if data["moe_weights"] is None:
            data.pop("moe_weights")
        return data


def kv_cache_ports(
    shape: tuple[int, ...],
    *,
    dtype: str = "float16",
    cache_hmfp: bool = False,
) -> CachePorts[Any]:
    """Build standard per-layer K/V cache TensorSpec or CacheSpec pair."""
    import tiiny_ir as tir

    if cache_hmfp:
        return CachePorts(
            tir.CacheSpec(shape, dtype, role="k"),
            tir.CacheSpec(shape, dtype, role="v"),
        )
    spec = tir.TensorSpec(shape, dtype)
    return CachePorts(spec, spec)


def fused_attention_graph(
    hidden: tir.TensorSpec,
    length: tir.TensorSpec,
    spec: KernelSpecV2,
    num_layers: int,
    *,
    mask: tir.TensorSpec | None = None,
) -> tuple[tir.GraphBuilder, tuple[tuple[tir.TensorHandle, ...], ...]]:
    """Keep request inputs first and expose each layer's writable cache by name."""
    import tiiny_ir as tir

    cache = tuple(spec.inputs[i] for i in spec.writable_inputs)
    roles = tuple(port.cache_role for port in cache)
    if roles == ("k", "v", "v_tail"):
        names = ("k_cache", "v_cache", "v_tail")
    elif roles == (None, None) and all(port.dtype == "float16" for port in cache):
        names = ("k_cache", "v_cache")
    else:
        raise ValueError(f"Unexpected fused attention cache roles {roles}")
    inputs = {"hidden": hidden, "valid": length, "current": length}
    if mask is not None:
        inputs["attention_mask"] = mask
    for layer in range(num_layers):
        for name, port in zip(names, cache, strict=True):
            inputs[f"{name}_{layer}"] = port.spec()
    builder = tir.GraphBuilder(inputs)
    layers = tuple(tuple(builder.input(f"{name}_{layer}") for name in names) for layer in range(num_layers))
    return builder, layers


def shared_length_ports(*, dtype: str = "int32") -> SharedPorts[Any]:
    """Build standard (valid, current) 1-element scalar length port pair."""
    import tiiny_ir as tir

    spec = tir.TensorSpec((1,), dtype)
    return SharedPorts(spec, spec)


def default_llm_build_options(
    *,
    num_layers: int,
    cache_hmfp: bool = True,
    ncore: int = 2,
    jobs: int = 16,
    codegen_backend: str = "cpp-v2",
    flash_attention: int = 2,
    **extra: Any,
) -> tir.BuildOptions:
    """Standard XH2 BuildOptions for LLM decoder craft graphs."""
    import tiiny_ir as tir

    return tir.BuildOptions(
        ncore=ncore,
        jobs=jobs,
        codegen_backend=codegen_backend,
        flash_attention=flash_attention,
        llm_opt=cache_hmfp,
        subgraph_repeat_hint=num_layers,
        **extra,
    )


def token_embedding_asset(
    *,
    vocab_size: int,
    hidden_size: int,
    source: str = "model.embed_tokens.weight",
    filename: str = "token_embedding.safetensors",
    scale: float | None = None,
) -> dict[str, LookupAsset]:
    """Standard runtime token-embedding lookup asset declaration."""
    return {filename: LookupAsset(source=source, shape=(vocab_size, hidden_size), scale=scale)}
