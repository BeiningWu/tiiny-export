"""D3 checkpoint resolution, rotary tables, activation LUTs and Gated DeltaNet constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from tiiny_craft import quantize_ssfp_linear
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

from .model import D3CraftConfig


if TYPE_CHECKING:
    from .graph import D3Graph


class D3WeightResolver(CraftWeightResolver):
    """The standalone readout is absent from the backbone's shard index."""

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        if name == "readout.weight":
            return self.model_dir / "readout.safetensors", "weight"
        return super()._checkpoint_location(name)

    def token_embedding(self, source: str, shape: tuple[int, ...]) -> torch.Tensor:
        """Convert the large BF16 table directly to FP16 without an intermediate FP32 copy."""
        weight = self._read_tensor(source)
        if weight is None:
            raise FileNotFoundError(f"Missing D3 token embedding {source!r} under {self.model_dir}")
        if tuple(weight.shape) != shape:
            raise ValueError(f"{source}: expected {shape}, got {tuple(weight.shape)}")
        table = weight.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if not all(torch.isfinite(rows).all() for rows in table.split(4096)):
            raise ValueError(f"{source}: non-finite token embedding after FP16 conversion")
        return table


@dataclass(frozen=True)
class RopeTable:
    config: D3CraftConfig
    length: int
    component: str

    def build(self) -> np.ndarray:
        c = self.config
        half = c.rotary_dim // 2
        inv_freq = 1.0 / (c.rope_theta ** (np.arange(0, half, dtype=np.float32) / half))
        positions = np.arange(self.length, dtype=np.float32)
        freqs = np.outer(positions, inv_freq)
        emb = np.concatenate((freqs, freqs), axis=-1)
        value = np.cos(emb) if self.component == "cos" else np.sin(emb)
        return np.ascontiguousarray(value.astype(np.float16))


def _mrope_masks(section: tuple[int, int, int], rotary_dim: int) -> tuple[np.ndarray, ...]:
    half = rotary_dim // 2
    masks = [np.zeros(half, dtype=np.float16) for _ in range(3)]
    for axis, count in enumerate(section):
        masks[axis][axis::3][:count] = 1.0
    return tuple(np.concatenate((mask, mask)).astype(np.float16) for mask in masks)


@dataclass(frozen=True, eq=False)
class _ArrayBuilder:
    _value: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "_value", np.ascontiguousarray(self._value))

    def build(self) -> np.ndarray:
        return self._value


def _register_array(registry: BindingRegistry, name: str, value: np.ndarray) -> None:
    registry.register_constant(name, shape=value.shape, dtype=str(value.dtype), builder=_ArrayBuilder(value))


@dataclass(frozen=True)
class ActivationTable:
    """Build the native activation LUT with its scales and ordered endpoints."""

    _CUTS = {
        "silu": (
            -20.359375,
            -17.0,
            -4.21484375,
            -0.25830078125,
            -0.0081329345703125,
            -0.0003147125244140625,
            0.00749969482421875,
            0.4765625,
            5.359375,
            133.375,
            65504.0,
        ),
        "sigmoid": (
            -65504.0,
            -19.5625,
            -10.4453125,
            -7.62890625,
            -6.3203125,
            -4.59375,
            -2.890625,
            -1.2880859375,
            2.068359375,
            8.6484375,
            65504.0,
        ),
        "softplus": (
            -65504.0,
            -19.5625,
            -10.4453125,
            -7.62890625,
            -6.31640625,
            -4.58984375,
            -2.8828125,
            -1.0712890625,
            0.921875,
            5.5234375,
            65504.0,
        ),
        "exp": (
            -17.609375,
            -15.1484375,
            -7.984375,
            -4.640625,
            -2.265625,
            -0.265625,
            1.7333984375,
            3.708984375,
            7.10546875,
            10.9296875,
            11.0859375,
        ),
    }

    kind: str

    def __post_init__(self) -> None:
        if self.kind not in self._CUTS:
            raise ValueError(f"unsupported D3 activation: {self.kind}")

    def build(self) -> np.ndarray:
        cuts = torch.tensor(self._CUTS[self.kind], dtype=torch.float32, device="cpu")
        samples = torch.cat(
            [
                *(
                    torch.linspace(start, end, 33, dtype=torch.float32, device="cpu")[:-1]
                    for start, end in zip(cuts[1:9], cuts[2:10])
                ),
                cuts[[9, 10, 0]],
            ]
        )
        operation = {
            "silu": functional.silu,
            "sigmoid": torch.sigmoid,
            "softplus": functional.softplus,
            "exp": torch.exp,
        }[self.kind]
        values = operation(samples).clamp(-65504, 65504).to(torch.float16)
        scales = torch.tensor([1] + [32] * 8 + [1], dtype=torch.float32, device="cpu") / cuts.diff()
        scales = scales.clamp(2**-16, 2**15).to(torch.float16)
        return torch.cat((values, scales, cuts.to(torch.float16))).numpy()


def register_constants(graph: D3Graph, registry: BindingRegistry) -> None:
    """Bind tables shared by all layers and windows in one D3 graph."""
    config = graph.config
    for kind in ("silu", "sigmoid", "softplus", "exp"):
        registry.register_constant(
            f"model.activation.{kind}", shape=(280,), dtype="float16", builder=ActivationTable(kind)
        )

    for component in ("cos", "sin"):
        registry.register_constant(
            f"model.rotary.{component}",
            shape=(graph.context_length, config.rotary_dim),
            dtype="float16",
            builder=RopeTable(config, graph.context_length, component),
        )
    masks = _mrope_masks(config.mrope_section, config.rotary_dim)
    for axis, mask in zip(("t", "h", "w"), masks, strict=True):
        _register_array(registry, f"model.rotary.mask_{axis}", mask)

    mask = np.tril(np.ones((64, 64), dtype=np.float16))
    cumsum = quantize_ssfp_linear(mask, bits=graph.precision.attention_weights)
    _register_array(registry, "model.gdn.cumsum.mantissa", cumsum.mantissa)
    _register_array(registry, "model.gdn.cumsum.scale", cumsum.scale)
    _register_array(registry, "model.gdn.mask_incl", mask)
    _register_array(registry, "model.gdn.mask_strict", np.tril(mask, -1))

    # Each 64-token scan chunk contains eight diagonal blocks for the triangular inverse.
    eye_count = config.linear_num_value_heads * (graph.window // 64) * 8
    _register_array(registry, "model.gdn.eye8", np.tile(np.eye(8, dtype=np.float16), (eye_count, 1, 1)))
    chunk_scale = np.array([1 / np.sqrt(config.linear_key_head_dim)], dtype=np.float16)
    _register_array(registry, "model.gdn.chunk_scale", chunk_scale)
    _register_array(registry, "model.gdn.minus_one", np.array([-1.0], dtype=np.float16))
