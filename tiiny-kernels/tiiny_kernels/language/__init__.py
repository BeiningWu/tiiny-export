"""NumPy references for the kernel DSL.

Data tensors have shape [1, rows, width]. Device vectors and final floating results use FP16.
Row reductions keep a singleton last axis. Sum, mean and dot keep FP32 through scalar math.

Reference arithmetic uses IEEE-754 float16 overflow semantics (except ``exp``, which saturates
at 65504), whereas XH2 vector units saturate FP16 outputs to ``±65504``. Keep validation inputs
within the finite FP16 dynamic range for intermediate products and epilogues.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    _FloatArray = NDArray[np.floating]
    _Half = NDArray[np.float16]
    _Single = NDArray[np.float32]


__all__ = [
    "abs",
    "dot",
    "exp",
    "gelu",
    "layer_norm",
    "linear",
    "max",
    "maximum",
    "mean",
    "minimum",
    "relu",
    "residual_rms_norm",
    "rms_norm",
    "rsqrt",
    "sigmoid",
    "silu",
    "softmax",
    "sqrt",
    "sum",
    "tanh",
]


def exp(x: _FloatArray) -> _Half:
    """Compute the elementwise exponential in FP32 and saturate to 65504 before FP16 conversion."""
    import numpy as np

    return np.exp(np.minimum(np.asarray(x, dtype="f4"), np.log(65504.0))).clip(max=65504).astype("f2")


def maximum(x: _FloatArray | float, y: _FloatArray | float) -> _FloatArray:
    """Return the larger value per element. Either operand can be a scalar."""
    import numpy as np

    return np.maximum(x, y)


def minimum(x: _FloatArray | float, y: _FloatArray | float) -> _FloatArray:
    """Return the smaller value per element. Either operand can be a scalar."""
    import numpy as np

    return np.minimum(x, y)


def relu(x: _FloatArray) -> _FloatArray:
    """Clamp negative elements to zero, preserving the shape."""
    return maximum(x, 0)


def abs(x: _FloatArray) -> _FloatArray:
    """Return the absolute value of each element."""
    import numpy as np

    return np.abs(x)


def sqrt(x: _FloatArray) -> _FloatArray:
    """Return the elementwise square root for nonnegative inputs."""
    import numpy as np

    return np.sqrt(x)


def rsqrt(x: _FloatArray) -> _FloatArray:
    """Return the reciprocal square root of each positive element."""
    return 1 / sqrt(x)


def tanh(x: _FloatArray) -> _FloatArray:
    """Apply hyperbolic tangent elementwise. The device uses a lookup table."""
    import numpy as np

    return np.tanh(x)


def sigmoid(x: _FloatArray) -> _Half:
    """Compute the logistic function elementwise in FP32 and return FP16."""
    import numpy as np

    return (1 / (1 + np.exp(np.clip(-x.astype("f4"), -80, 80)))).astype("f2")


def silu(x: _FloatArray) -> _Half:
    """Compute x times its sigmoid in FP32 and return FP16."""
    import numpy as np

    xf = x.astype("f4")
    return (xf / (1 + np.exp(np.clip(-xf, -80, 80)))).astype("f2")


def gelu(x: _FloatArray) -> _Half:
    """Use the tanh approximation to GELU with FP32 intermediates and an FP16 result."""
    xf = x.astype("f4")
    return (xf * 0.5 * (1 + tanh(0.7978845608 * (xf + 0.044715 * xf**3)))).astype("f2")


def sum(x: _FloatArray) -> _Single:
    """Accumulate each last-axis row in FP32 and return [1, rows, 1]."""
    return x.astype("f4").sum(axis=-1, keepdims=True)


def mean(x: _FloatArray) -> _Single:
    """Average each last-axis row in FP32 and return [1, rows, 1]."""
    return x.astype("f4").mean(axis=-1, keepdims=True)


def dot(x: _FloatArray, y: _FloatArray) -> _Single:
    """Multiply two equal-shaped inputs and sum along the last axis in FP32, retaining that axis."""
    return sum(x.astype("f4") * y.astype("f4"))


def max(x: _FloatArray) -> _FloatArray:
    """Return one maximum per last-axis row, retaining a singleton last axis."""
    return x.max(axis=-1, keepdims=True)


def softmax(x: _FloatArray) -> _Half:
    """Normalize over the last axis after subtracting the row maximum. Return the original shape in FP16."""
    import numpy as np

    e = np.exp(x.astype("f4") - max(x))
    return (e / sum(e)).astype("f2")


def rms_norm(x: _FloatArray, weight: _FloatArray, eps: float = 1e-6) -> _Half:
    """Normalize using the FP32 row mean of squares plus eps, scale by weight[width] and return FP16."""
    xf = x.astype("f4")
    return (xf * rsqrt(mean(xf * xf) + eps) * weight).astype("f2")


def layer_norm(x: _FloatArray, weight: _FloatArray, bias: _FloatArray, eps: float = 1e-6) -> _Half:
    """Center each row in FP32, apply RMS normalization and weight[width], then add bias[width] in FP16."""
    return (rms_norm(x.astype("f4") - mean(x), weight, eps) + bias).astype("f2")


def residual_rms_norm(x: _Half, residual: _Half, weight: _Half, eps: float = 1e-6) -> tuple[_Half, _Half]:
    """Return (FP16 sum, RMS-normalized sum) in that order. The shared scale has shape [width]."""
    hidden = x + residual
    return hidden, rms_norm(hidden, weight, eps)


def linear(x: _FloatArray, weight: _FloatArray) -> _Half:
    """Project [1, rows, in] with logical weight[out, in] in FP32, returning FP16. Pack device weights separately."""
    return (x.astype("f4") @ weight.astype("f4").T).astype("f2")
