"""Logical tensor contracts and physical XH2 port ABI descriptions."""

from __future__ import annotations

import copy
import math
import re
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    import tiiny_ir as tir


def dense_span(dims: tuple[int, ...], strides: tuple[int, ...], itemsize: int) -> int:
    """Return the byte extent of a padded tensor in any dense axis order."""
    if len(strides) != len(dims) or any(s < 0 for s in strides):
        raise ValueError("Invalid strides")
    span = itemsize
    for stride, n in sorted(zip(strides, dims, strict=True)):
        if n > 1:
            if stride != span:
                raise ValueError("Expected dense storage")
            span *= n
    return span


@dataclass(frozen=True)
class Port:
    """Logical tensor shape paired with its physical XH2 layout and optional HMFP8 packing."""

    shape: tuple[int, ...]
    layout: str
    block: tuple[int, ...]
    dtype: str = "float16"
    axis: int | None = None
    strides: tuple[int, ...] | None = None
    cache_role: Literal["k", "v", "v_tail"] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "block", tuple(self.block))
        if self.strides is not None:
            object.__setattr__(self, "strides", tuple(self.strides))
        if self.cache_role is not None:
            if self.cache_role not in ("k", "v", "v_tail"):
                raise ValueError(f"Invalid cache_role: {self.cache_role!r}")
            if self.cache_role == "v_tail":
                if (
                    self.dtype != "float16"
                    or self.axis is not None
                    or len(self.shape) != 4
                    or self.shape[0] != 1
                    or self.shape[2] != 64
                ):
                    raise ValueError("V cache tail requires FP16 storage with shape [1, Hkv, 64, D]")
            else:
                axis = len(self.shape) - (1 if self.cache_role == "k" else 2)
                if len(self.shape) < 2 or self.dtype != "int8" or type(self.axis) is not int or self.axis != axis:
                    raise ValueError(f"Cache role {self.cache_role!r} requires int8 with HMFP8 packing axis {axis}")

    def spec(self) -> tir.TensorSpec:
        """Create the logical SDK tensor description on demand."""
        import tiiny_ir as tir

        packing = None if self.axis is None else tir.Hmfp8Packing(axis=self.axis)
        if self.cache_role is not None:
            return tir.CacheSpec(
                self.shape,
                self.dtype,
                role=self.cache_role,
                pack_axis=self.axis,
                packing=packing,
            )
        return tir.TensorSpec(self.shape, self.dtype, packing=packing)

    def describe(self, index: int, name: str) -> dict:
        size = {"float16": 2, "float32": 4, "int8": 1, "int32": 4}[self.dtype]
        if not self.shape or len(self.shape) != len(self.block) or min(*self.shape, *self.block) <= 0:
            raise ValueError("Invalid port dimensions")
        dtype: dict[str, object] = dict(code="float" if self.dtype in ("float16", "float32") else "int", bits=size * 8)
        if self.axis is not None:
            if self.dtype != "int8" or not 0 <= self.axis < len(self.shape) or self.shape[self.axis] % 64:
                raise ValueError("Invalid HMFP8 packing")
            dtype["decode"] = dict(format="g32e8", axis=self.axis)
        dims = tuple((n + b - 1) // b * b for n, b in zip(self.shape, self.block, strict=True))
        strides = (
            self.strides
            if self.strides is not None
            else tuple(0 if n == 1 else math.prod(dims[i + 1 :]) * size for i, n in enumerate(dims))
        )
        return dict(
            name=name,
            shape=self.shape,
            layout_block_shape=self.block,
            strides=strides,
            mem_size=dense_span(dims, strides, size),
            dtype=dtype,
            format="ND",
            mem_type="DEV0",
            memspace=100000 + index,
        )


def _writable_inputs(indices: tuple[int, ...], inputs: int) -> tuple[int, ...]:
    """Only public data input slots can be declared mutable, in readback order."""
    if (
        not isinstance(indices, (tuple, list))
        or any(type(index) is not int or not 0 <= index < inputs for index in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("writable_inputs must contain distinct data input indices")
    return tuple(indices)


@dataclass(frozen=True)
class KernelSpec:
    """Graph-facing ABI contract of a compiled XH2 kernel bundle (independent of source/build inputs)."""

    name: str
    inputs: tuple[Port, ...]
    output: Port
    lut_header: dict | None = field(default=None, hash=False)
    ncore: int = 2
    writable_inputs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "writable_inputs", _writable_inputs(self.writable_inputs, len(self.inputs)))
        if type(self.ncore) is not int or self.ncore <= 0:
            raise ValueError("ncore must be a positive integer")

    @property
    def outputs(self) -> tuple[Port, ...]:
        """Ordered graph results, using the same accessor as V2."""
        return (self.output,)

    @property
    def scratch_slot(self) -> int:
        """Index of the SDK-reserved 512-byte scratch slot in ctx.variableMemSpaces."""
        return len(self.inputs)

    @property
    def output_slot(self) -> int:
        """Index of the primary output tensor in ctx.variableMemSpaces (after the hidden scratch slot)."""
        return len(self.inputs) + 1

    def port_defines(self) -> tuple[tuple[str, str], ...]:
        """Compile-time C++ macros exposing logical port slots without hand-counting the scratch gap."""
        return (
            ("TIINY_NUM_INPUTS", str(len(self.inputs))),
            ("TIINY_SCRATCH_SLOT", str(self.scratch_slot)),
            ("TIINY_OUTPUT_SLOT", str(self.output_slot)),
            ("TIINY_NCORE", str(self.ncore)),
        )

    def metadata(self, symbol: str) -> dict:
        return self._metadata(symbol, self.outputs)

    def _metadata(self, symbol: str, outputs: tuple[Port, ...]) -> dict:
        scratch = Port((1, 1, 256), "NativeLayout", (1, 1, 1))
        ports = (*self.inputs, scratch)
        ins = [p.describe(i, f"arg{i}") for i, p in enumerate(ports)]
        outs = [p.describe(len(ports) + i, f"result{i}") for i, p in enumerate(outputs)]
        constants = []
        if self.lut_header is not None:
            constants = [{**copy.deepcopy(self.lut_header), "file_path": "lut.npy"}]
        kernel = dict(
            name=symbol,
            core_num=self.ncore,
            inputs=ins,
            outputs=outs,
            constants=constants,
            workspaces=[],
            quant_infos=[],
        )
        doc = {
            "abi.json": dict(target="xh2", version=1),
            "model.json": dict(
                Model=dict(ncore=self.ncore, model_name=symbol, inputs=ins, outputs=outs, kernels=[kernel])
            ),
            "ports.json": list(range(len(ports) + len(outputs))),
            "input_layouts.json": [p.layout for p in ports] + [None],
            "output_layouts.json": [p.layout for p in outputs],
        }
        # Host ownership does not change the SDK ABI or add device output ports.
        if self.writable_inputs:
            doc["model.json"]["tiiny_writable_inputs"] = list(self.writable_inputs)
        roles = {
            desc["name"]: port.cache_role
            for desc, port in zip((*ins, *outs), (*ports, *outputs), strict=True)
            if port.cache_role is not None
        }
        if roles:
            doc["model.json"]["tiiny_cache_roles"] = roles
        return doc


@dataclass(frozen=True, kw_only=True)
class KernelSpecV2:
    """Explicit data edges followed by shared constants and private graph buffers."""

    name: str
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    weights: tuple[tuple[str, Port], ...] = ()
    weight_layouts: tuple[tuple[str, str], ...] = ()
    workspaces: tuple[Port, ...] = ()
    ncore: int = 2
    lut_header: dict | None = field(default=None, hash=False)
    writable_inputs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "writable_inputs", _writable_inputs(self.writable_inputs, len(self.inputs)))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "weights", tuple((k, p) for k, p in self.weights))
        object.__setattr__(self, "workspaces", tuple(self.workspaces))
        if not self.inputs or not self.outputs or type(self.ncore) is not int or self.ncore <= 0:
            raise ValueError("V2 requires data inputs, outputs and positive core count")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("expected a nonempty kernel name")
        for port in (*self.operands, *self.outputs):
            if not isinstance(port, Port):
                raise TypeError("expected a Port")
            if (
                not isinstance(port.layout, str)
                or not port.layout
                or port.dtype not in ("float16", "float32", "int8", "int32")
            ):
                raise ValueError("missing layout or unsupported dtype")
            if any(type(n) is not int for n in (*port.shape, *port.block)):
                raise ValueError("expected static integer dimensions")
            port.describe(0, "port")
        if len(dict(self.weights)) != len(self.weights):
            raise ValueError("duplicate weight name")
        layouts = tuple((name, fingerprint) for name, fingerprint in self.weight_layouts)
        by_name = dict(layouts)
        if (
            len(by_name) != len(layouts)
            or not by_name.keys() <= dict(self.weights).keys()
            or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in by_name.values())
        ):
            raise ValueError("Expected unique SHA-256 layout fingerprints for declared weights")
        object.__setattr__(self, "weight_layouts", tuple((k, by_name[k]) for k, _ in self.weights if k in by_name))
        for name, port in self.weights:
            block = {"float16": 128, "int8": 256}.get(port.dtype)
            if (
                not block
                or not isinstance(name, str)
                or not name.isidentifier()
                or port.axis is not None
                or port.cache_role is not None
                or port.layout != f"{block}C"
                or port.shape[-1] % block
                or port.block != (1,) * (len(port.shape) - 1) + (block,)
                or port.strides is not None
            ):
                raise ValueError("weights require named, dense 128C FP16 or 256C int8 ports")
        for port in self.workspaces:
            if (
                port.dtype != "float16"
                or port.cache_role is not None
                or port.strides is not None
                or port.block != (1,) * len(port.shape)
                or port.layout != "NativeLayout"
            ):
                raise ValueError("workspace must be a dense native FP16 port")

    @property
    def operands(self) -> tuple[Port, ...]:
        """Physical operands before the reserved scratch slot, in device order."""
        return (*self.inputs, *(p for _, p in self.weights), *self.workspaces)

    @property
    def output(self) -> Port:
        """First output for callers shared with the single-output ABI."""
        return self.outputs[0]

    @property
    def scratch_slot(self) -> int:
        return len(self.operands)

    @property
    def output_slot(self) -> int:
        return self.scratch_slot + 1

    def _base(self) -> KernelSpec:
        return KernelSpec(
            self.name, self.operands, self.output, self.lut_header, self.ncore, writable_inputs=self.writable_inputs
        )

    def port_defines(self) -> tuple[tuple[str, str], ...]:
        return (
            *self._base().port_defines(),
            ("TIINY_NUM_DATA_INPUTS", str(len(self.inputs))),
            ("TIINY_WEIGHT_SLOT", str(len(self.inputs))),
            ("TIINY_NUM_WEIGHTS", str(len(self.weights))),
            ("TIINY_WORKSPACE_SLOT", str(len(self.inputs) + len(self.weights))),
            ("TIINY_NUM_WORKSPACES", str(len(self.workspaces))),
            ("TIINY_NUM_OUTPUTS", str(len(self.outputs))),
        )

    def metadata(self, symbol: str) -> dict:
        doc = self._base()._metadata(symbol, self.outputs)
        doc["abi.json"] = dict(
            target="xh2", version=2, weights=[name for name, _ in self.weights], workspaces=len(self.workspaces)
        )
        # The SDK matches abi.json exactly. Keep private layouts in the checksummed model and recipe identity.
        if self.weight_layouts:
            doc["model.json"]["tiiny_weight_layouts"] = dict(self.weight_layouts)
        return doc


def describe_spec(spec: KernelSpec | KernelSpecV2) -> dict:
    """Preserve the serialized ABI and plan IDs of existing stateless kernels."""
    description = asdict(spec)
    if not spec.writable_inputs:
        del description["writable_inputs"]
    return description


def make_spec(
    name: str,
    inputs: tuple[Port, ...],
    outputs: tuple[Port, ...],
    *,
    weights: tuple[tuple[str, Port], ...] = (),
    workspaces: tuple[Port, ...] = (),
    ncore: int = 2,
    lut_header: dict | None = None,
    writable_inputs: tuple[int, ...] = (),
) -> KernelSpec | KernelSpecV2:
    """Select the physical SDK ABI after planning all public edges and private storage."""
    if len(outputs) == 1 and not weights and not workspaces:
        return KernelSpec(name, inputs, outputs[0], lut_header=lut_header, ncore=ncore, writable_inputs=writable_inputs)
    return KernelSpecV2(
        name=name,
        inputs=inputs,
        outputs=outputs,
        weights=weights,
        workspaces=workspaces,
        ncore=ncore,
        lut_header=lut_header,
        writable_inputs=writable_inputs,
    )
