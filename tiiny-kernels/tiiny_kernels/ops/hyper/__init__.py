"""Four-stream Hyper kernels for the Qwen4 text graph."""

from .projection import HyperProjectionOp
from .residual import HyperExpandOp, HyperInjectOp


__all__ = ["HyperExpandOp", "HyperInjectOp", "HyperProjectionOp"]
