"""Qwen4 index history, selection flags and byte-equivalent K/V loop views."""

from dataclasses import replace

from ....spec import KernelSpec, Port


CAPACITY = 8192
GROUP = 4
INDEX_HISTORY = Port((1, 1, CAPACITY // GROUP, 128), "64C", (1, 1, 1, 64))


def group_mask(rows: int) -> Port:
    return Port((1, rows, CAPACITY // GROUP), "256C", (1, 1, 256), dtype="int8")


def completed_keys(rows: int) -> Port:
    return Port((1, max(1, rows // GROUP), 128), "64C", (1, 1, 64))


def cache_words(spec: KernelSpec) -> KernelSpec:
    """Use dense int32 views for Tiiny IR loop indexing without moving packed bytes."""
    key, value = spec.inputs[5:7]
    if (key.axis, value.axis) != (3, 2) or key != replace(value, axis=3) or key.strides is not None:
        raise ValueError("Expected matching G32E8 K and V pages packed on axes 3 and 2")
    words = Port((*key.shape[:-1], key.shape[-1] // 4), "64C", (1, 1, 1, 64), dtype="int32")
    size = words.describe(0, "words")["mem_size"]
    if any(port.describe(0, "cache")["mem_size"] != size for port in (key, value)):
        raise ValueError("QSA cache words must preserve the packed byte span")
    return replace(spec, name=spec.name + "_words", inputs=(*spec.inputs[:5], words, words, *spec.inputs[7:]))
