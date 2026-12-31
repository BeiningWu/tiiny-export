"""XH2 gated delta rule kernels for prefill, decode and short token blocks."""

from ...xh2.lut import gated_sigmoid_payload as sigmoid_payload
from .block import GatedDeltaBlockOp
from .commit import GatedDeltaCommitOp
from .common import exp_payload
from .decode import GatedDeltaDecodeOp
from .output import GatedDeltaOutputOp
from .prefill import GatedDeltaPrefillOp
from .thin import GatedDeltaThinOp, softplus_payload


__all__ = [
    "GatedDeltaBlockOp",
    "GatedDeltaCommitOp",
    "GatedDeltaDecodeOp",
    "GatedDeltaOutputOp",
    "GatedDeltaPrefillOp",
    "GatedDeltaThinOp",
    "exp_payload",
    "sigmoid_payload",
    "softplus_payload",
]
