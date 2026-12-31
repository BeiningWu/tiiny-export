"""Qwen4 FP16 selection for causal queries and contiguous unpadded history."""

from dataclasses import dataclass, field
from pathlib import Path

from .....kernel_op import KernelOp
from .....recipe import Kernel
from .....spec import KernelSpec, Port
from .....xh2.config_gen import ConfigHeader
from ..ports import INDEX_HISTORY, group_mask


@dataclass(frozen=True)
class QsaSelectOp(KernelOp):
    """Select complete four-token groups from an 8192-token Qwen4 cache.

    Inputs are four FP16 query heads, the shared FP16 key of each complete
    group (already pooled, normalized and rotated), and the old token count.
    For 256 queries the prefix must be 256-aligned. Supply all complete
    keys through the end of the block. Each query sees only its causal prefix.
    The binary int8 mask also includes the unfinished group outside the quota.

    T256 defaults to FP32 dot products and head sums. Opting into float16
    changes only the index scoring path. Positive cutoff ties among up to
    16 groups favor lower IDs. Zero and broader ties use the CPU partition.
    """

    rows: int = 1
    score_dtype: str = field(default="float32", kw_only=True)

    def __post_init__(self) -> None:
        if type(self.rows) is not int or self.rows not in (1, 256):
            raise ValueError("Expected 1 or 256 QSA queries")
        if self.score_dtype not in ("float32", "float16"):
            raise ValueError("QSA score_dtype must be float32 or float16")
        if self.rows != 256 and self.score_dtype == "float16":
            raise ValueError("FP16 index scores require 256 QSA queries")

    @property
    def name(self) -> str:
        if self.score_dtype == "float16":
            return "qsa_select_prefill_fp16"
        return "qsa_select" if self.rows == 1 else "qsa_select_prefill"

    def spec(self) -> KernelSpec:
        query = Port((1, 4, self.rows, 128), "64C", (1, 1, 1, 64), dtype="float16")
        length = Port((1,), "64C", (64,), dtype="int32")
        return KernelSpec(self.name, (query, INDEX_HISTORY, length), group_mask(self.rows))

    def build(self) -> Kernel:
        if self.rows == 1:
            return Kernel.from_file(self.spec(), Path(__file__).with_name("entry.cpp"), check_rvv=True)
        config = ConfigHeader(
            filename="qsa_score_config_gen.h",
            namespace="tiiny::qsa_select",
            struct_name="ScoreConfig",
            entry_scoped=True,
            constants=(("bool", "Half", "true" if self.score_dtype == "float16" else "false"),),
        )
        return Kernel.from_file(
            self.spec(), Path(__file__).with_name("prefill.cpp"), generated_headers=(config.as_tuple(),), check_rvv=True
        )
