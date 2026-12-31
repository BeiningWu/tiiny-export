"""Compose the Qwen4 index selector and cache-aware attention as two external stages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import QsaDecodeOp
from .ports import cache_words
from .prefill import QsaPrefillOp
from .select import QsaSelectOp


if TYPE_CHECKING:
    import tiiny_ir as tir

    from ....xh2.craft import Registry


class QsaGraph:
    """Bind an indexed Qwen4 attention block at an explicit graph boundary.

    Pass post-RoPE Q and K, and unrotated V. Scale Q by 1/16. Supply pooled
    post-RoPE index keys and the corresponding four FP16 index query heads.
    The three cache inputs must be distinct, caller-owned mutable buffers.
    With opaque_cache=True, K/V are dense int32 views of the same packed bytes.
    score_dtype controls the index selector alone. Attention and KV storage
    use the same formats for both T256 score precisions.
    """

    def __init__(self, rows: int = 1, *, opaque_cache: bool = False, score_dtype: str = "float32"):
        if type(opaque_cache) is not bool:
            raise ValueError("opaque_cache must be a boolean")
        self.selector = QsaSelectOp(rows, score_dtype=score_dtype)
        op = QsaDecodeOp() if rows == 1 else QsaPrefillOp()
        attention = op.spec()
        if opaque_cache:
            attention = cache_words(attention)
        self.attention = op.build().with_spec(attention) if opaque_cache else op
        index = self.selector.spec()
        if index.output != attention.inputs[8] or index.inputs[2] != attention.inputs[3]:
            raise ValueError("QSA selector and attention must share mask and old length contracts")
        self.inputs = (*attention.inputs[:8], *index.inputs[:2])
        self.writable_inputs = attention.writable_inputs

    def bind_graph(self, graph: tir.GraphBuilder, registry: Registry):
        """Return a call yielding the attention result and optional diagnostic group flags."""
        attend = registry.bind_graph(graph, self.attention)
        select = registry.bind_graph(graph, self.selector)

        def call(q, k, v, old_length, new_length, k_cache, v_cache, v_tail, index_q, index_k):
            flags = select(index_q, index_k, old_length)
            output = attend(q, k, v, old_length, new_length, k_cache, v_cache, v_tail, flags)
            return output, flags

        return call
