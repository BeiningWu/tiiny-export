"""Build the XH2 launch context and pack logical tensors into the verified physical slots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..spec import KernelSpecV2, dense_span
from .bundle import VerifiedBundle
from .target import COMPAT_VERSION


if TYPE_CHECKING:
    import numpy as np


_MAX_VARS = 64
_MAX_CONSTS = 16


@dataclass(frozen=True)
class DeviceBufferRef:
    """Validated reference to a GM-resident buffer inside an active SimSession."""

    handle: str
    port_desc: dict[str, Any]

    @property
    def mem_size(self) -> int:
        return int(self.port_desc["mem_size"])


def validate_device_buffer(buf_desc: dict[str, Any], port_desc: dict[str, Any]) -> None:
    expected_dtype, expected_strides = _dense_layout(port_desc)
    actual_dtype, actual_strides = _dense_layout(buf_desc)
    expected_shape = tuple(int(d) for d in port_desc["shape"])
    actual_shape = tuple(int(d) for d in buf_desc["shape"])
    if actual_shape != expected_shape:
        raise ValueError(f"Port {port_desc['name']}: expected shape {expected_shape}, got {actual_shape}")
    if actual_dtype != expected_dtype:
        raise ValueError(f"Port {port_desc['name']}: expected dtype {expected_dtype}, got {actual_dtype}")
    if actual_strides != expected_strides:
        raise ValueError(f"Port {port_desc['name']}: expected strides {expected_strides}, got {actual_strides}")
    if int(buf_desc["mem_size"]) != int(port_desc["mem_size"]):
        raise ValueError(
            f"Port {port_desc['name']}: expected mem_size {port_desc['mem_size']}, got {buf_desc['mem_size']}"
        )


def launcher_source(symbol: str, *, rv0_only: bool) -> str:
    """Specialize the C++ launcher for an already verified bundle."""
    defines = (
        f"#define TK_ISIM_ENTRY {symbol}\n"
        f"#define TK_ISIM_COMPAT_VERSION {COMPAT_VERSION}\n"
        f"#define TK_ISIM_MAX_VARS {_MAX_VARS}\n"
        f"#define TK_ISIM_MAX_CONSTS {_MAX_CONSTS}\n"
        f"#define TK_ISIM_ALL_HARTS {'false' if rv0_only else 'true'}\n"
    )
    return defines + Path(__file__).with_name("isim_launcher.cpp").read_text()


def launcher_base_source(*, rv0_only: bool) -> str:
    """Return the shared C++ launcher dispatching through ``tk_isim_dispatch``."""
    return launcher_source("tk_isim_dispatch", rv0_only=rv0_only)


def thunk_source(symbol: str) -> str:
    """Return a zero-header device thunk forwarding ``tk_isim_dispatch`` to ``symbol``."""
    return (
        "namespace device { struct Context; }\n"
        f"__device__ void {symbol}(device::Context &ctx);\n"
        f"__device__ void tk_isim_dispatch(device::Context &ctx) {{ {symbol}(ctx); }}\n"
    )


def _port_dtype(port_desc: dict[str, Any]) -> np.dtype:
    import numpy as np

    dtype_desc = port_desc["dtype"]
    if "decode" in dtype_desc:
        # G32E8 uses one byte per logical element, including exponent bits.
        # The caller supplies the packed image. Never decode or requantize it.
        decode = dtype_desc["decode"]
        axis = decode.get("axis") if isinstance(decode, dict) else None
        if (
            dtype_desc.get("code") != "int"
            or dtype_desc.get("bits") != 8
            or type(axis) is not int
            or decode != {"format": "g32e8", "axis": axis}
            or not 0 <= axis < len(port_desc["shape"])
            or port_desc["shape"][axis] % 64
        ):
            raise NotImplementedError(f"Unsupported HMFP8 packed port: {port_desc['name']}")
    code = dtype_desc["code"]
    bits = int(dtype_desc["bits"])
    key = (code, bits)
    mapping = {
        ("float", 16): np.float16,
        ("float", 32): np.float32,
        ("int", 8): np.int8,
        ("int", 32): np.int32,
    }
    if key not in mapping:
        raise NotImplementedError(f"Unsupported port dtype {dtype_desc} for {port_desc['name']}")
    return np.dtype(mapping[key])


def _padded_shape(port_desc: dict[str, Any]) -> tuple[int, ...]:
    shape = tuple(int(d) for d in port_desc["shape"])
    block = tuple(int(b) for b in port_desc["layout_block_shape"])
    if len(shape) != len(block):
        raise ValueError(f"Mismatched shape/block rank for {port_desc['name']}: {shape} vs {block}")
    if not shape or min(*shape, *block) <= 0:
        raise ValueError(f"Invalid shape/block for {port_desc['name']}: {shape} vs {block}")
    return tuple((n + b - 1) // b * b for n, b in zip(shape, block))


def _dense_layout(port_desc: dict[str, Any]) -> tuple[np.dtype, tuple[int, ...]]:
    dtype = _port_dtype(port_desc)
    dims = _padded_shape(port_desc)
    strides = tuple(int(s) for s in port_desc["strides"])
    try:
        size = dense_span(dims, strides, dtype.itemsize)
    except ValueError as exc:
        raise NotImplementedError(f"Non-standard strides for {port_desc['name']}: {strides}") from exc
    if size != int(port_desc["mem_size"]):
        raise ValueError(f"Port {port_desc['name']}: dense layout size does not match mem_size")
    return dtype, strides


def _pack_port_view(array: np.ndarray, port_desc: dict[str, Any]) -> memoryview:
    import numpy as np

    dtype, strides = _dense_layout(port_desc)
    shape = tuple(int(d) for d in port_desc["shape"])

    arr = np.asarray(array)
    if arr.shape != shape:
        raise ValueError(f"Port {port_desc['name']}: expected shape {shape}, got {arr.shape}")
    if arr.dtype != dtype:
        raise ValueError(f"Port {port_desc['name']}: expected dtype {dtype}, got {arr.dtype}")

    size = int(port_desc["mem_size"])
    if (
        arr.nbytes == size
        and arr.flags.c_contiguous
        and all(n == 1 or src == dst for n, src, dst in zip(shape, arr.strides, strides, strict=True))
    ):
        return memoryview(arr).cast("B")
    # Address the logical region with the compiler's byte strides. Leave all physical padding zero.
    raw = bytearray(size)
    np.ndarray(shape, dtype=dtype, buffer=raw, strides=strides)[...] = arr
    return memoryview(raw)


def _pack_port(array: np.ndarray, port_desc: dict[str, Any]) -> bytes:
    return _pack_port_view(array, port_desc).tobytes()


def unpack_port(raw: bytes, port_desc: dict[str, Any]) -> np.ndarray:
    import numpy as np

    dtype, strides = _dense_layout(port_desc)
    shape = tuple(int(d) for d in port_desc["shape"])

    mem_size = int(port_desc["mem_size"])
    if len(raw) != mem_size:
        raise ValueError(f"Port {port_desc['name']}: read size {len(raw)} != mem_size {mem_size}")
    return np.ndarray(shape, dtype=dtype, buffer=raw, strides=strides).copy()


def prepare_launch_buffers(
    bundle: VerifiedBundle,
    inputs: Sequence[np.ndarray | DeviceBufferRef],
    weights: Mapping[str, np.ndarray] | None,
) -> tuple[list[memoryview | DeviceBufferRef | int], list[dict[str, Any]], bytes | None, tuple[int, ...]]:
    """Zero-copy data/weight views plus integer sizes for zero-initialized workspaces and scratch."""
    spec = bundle.spec
    model = bundle.model_doc["Model"]
    descriptors, outputs = model["inputs"], model["outputs"]
    if len(descriptors) + len(outputs) > _MAX_VARS:
        raise ValueError(f"{spec.name} needs {len(descriptors) + len(outputs)} variable slots (max {_MAX_VARS})")
    if len(inputs) != len(spec.inputs):
        raise ValueError(f"Expected {len(spec.inputs)} data inputs for {spec.name}, got {len(inputs)}")
    weight_names = [name for name, _ in spec.weights] if isinstance(spec, KernelSpecV2) else []
    weights = weights or {}
    if set(weights) != set(weight_names):
        raise ValueError(f"Expected weights {weight_names} for {spec.name}, got {sorted(weights)}")
    for output in outputs:
        _dense_layout(output)
    payloads: list[memoryview | DeviceBufferRef | int] = []
    for i, item in enumerate(inputs):
        if isinstance(item, DeviceBufferRef):
            validate_device_buffer(item.port_desc, descriptors[i])
            payloads.append(item)
        else:
            payloads.append(_pack_port_view(item, descriptors[i]))
    weight_offset = len(inputs)
    for j, k in enumerate(weight_names):
        payloads.append(_pack_port_view(weights[k], descriptors[weight_offset + j]))
    payloads.extend(int(desc["mem_size"]) for desc in descriptors[weight_offset + len(weight_names) :])
    lut = None
    if bundle.info.has_lut:
        import numpy as np

        lut = np.ascontiguousarray(np.load(bundle.directory / "lut.npy", allow_pickle=False)).tobytes()
        if len(lut) != spec.lut_header["total_size"]:
            raise ValueError(f"{spec.name}: incorrect LUT size ({len(lut)} bytes)")
    weight_indices = tuple(range(len(inputs), len(inputs) + len(weight_names)))
    return payloads, outputs, lut, weight_indices


def prepare_buffers(
    bundle: VerifiedBundle,
    inputs: Sequence[np.ndarray],
    weights: Mapping[str, np.ndarray] | None,
) -> tuple[list[bytes], list[dict[str, Any]], bytes | None]:
    """Data, read-only weights, workspaces and scratch all count towards Context.numOfInput."""
    views, outputs, lut, _weight_indices = prepare_launch_buffers(bundle, inputs, weights)
    payloads = [bytes(v) if isinstance(v, int) else v.tobytes() for v in views]
    return payloads, outputs, lut
