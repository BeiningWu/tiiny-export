"""Optional timings for the same full-reset, named-input Prefill used by normal inference."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from statistics import fmean, median
from typing import TYPE_CHECKING, Any

import torch

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.craft import CraftSession


if TYPE_CHECKING:
    from tiiny_example.jev.knowline_qwen3_5.model import KnowLineModel


logger = get_logger(__name__)


class _CacheTimer:
    """Observe the actual zero_input calls made by CraftSession.reset_caches."""

    def __init__(self, session: CraftSession, times: dict[str, float]) -> None:
        self.device = session.model
        self.roles = {physical: role for role, physical, _ in session.port_map.cache_ports}
        self.times = times

    def __getattr__(self, name: str) -> Any:
        return getattr(self.device, name)

    def zero_input(self, name: str) -> None:
        start = time.perf_counter()
        self.device.zero_input(name)
        elapsed = time.perf_counter() - start
        self.times["zero_" + self.roles[name]] += elapsed


@contextmanager
def _measure_session(session: CraftSession, times: dict[str, float]) -> Iterator[None]:
    """Instrument just this instance, leaving graph calls, state rotation and downloads intact."""
    original = vars(session).copy()
    set_input, output = session.set_input, session.output

    def timed_input(name: str, value: torch.Tensor) -> None:
        start = time.perf_counter()
        set_input(name, value)
        times["set_input"] += time.perf_counter() - start

    def timed_output(name: str) -> torch.Tensor:
        start = time.perf_counter()
        result = output(name)
        times["get_logits"] += time.perf_counter() - start
        return result

    session.model = _CacheTimer(session, times)
    session.set_input = timed_input
    session.output = timed_output
    try:
        yield
    finally:
        for name in ("model", "set_input", "output"):
            if name in original:
                setattr(session, name, original[name])
            else:
                delattr(session, name)


def profile(
    model: KnowLineModel,
    run_request: Callable[[], tuple[dict[str, Any], dict[str, float]]],
    repeats: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Measure the first request and N warm repetitions on the same resident model."""
    if repeats < 1:
        raise ValueError("Profiling requires at least one warm repetition")
    sizes, counts = Counter(), Counter()
    for role, physical, _ in model.prefill.port_map.cache_ports:
        sizes[role] += model.prefill.model.get_input_info(physical).mem_size
        counts[role] += 1
    logger.info("Cache per reset: %s", ", ".join(f"{k}={counts[k]} ports/{sizes[k] / 2**20:g} MiB" for k in counts))
    rows = []
    for index in range(repeats + 1):
        row: dict[str, float] = defaultdict(float)
        with _measure_session(model.prefill, row):
            result, stats = run_request()
        if index == 0:
            first_result, first_stats = result, stats
        elif first_result != result:
            raise RuntimeError(f"Decision changed on repetition {index}")

        row.update({k.removesuffix("_seconds"): v for k, v in stats.items() if k.endswith("_seconds")})
        row["kv_zero"] = row["zero_key"] + row["zero_value"]
        row["gdn_zero"] = row["zero_state"] + row["zero_conv"]
        row["outside_kernel"] = row["score"] - row["kernel"]
        row["chunk_prep_and_dispatch"] = row["prefill"] - row["kernel"] - row["set_input"] - row["get_logits"]
        row["frontend_rest"] = row["total"] - sum(
            row[k] for k in ("vision", "tokenize", "embedding_positions", "score")
        )
        rows.append(row)

    logger.info("Milliseconds per request, %d warm repeats, identical answers", repeats)
    logger.info("%-24s %9s %9s %9s %9s %9s", "stage", "first", "mean", "median", "min", "max")
    for key in (
        "total",
        "frontend_rest",
        "vision",
        "vision_kernel",
        "tokenize",
        "embedding_positions",
        "score",
        "prefill",
        "kernel",
        "outside_kernel",
        "reset_total",
        "kv_zero",
        "zero_key",
        "zero_value",
        "gdn_zero",
        "zero_state",
        "zero_conv",
        "offsets",
        "chunk_prep_and_dispatch",
        "set_input",
        "get_logits",
        "logits_check",
        "log_softmax_gather",
    ):
        if key.startswith("vision") and not first_stats.get("image_tokens"):
            continue
        values = [row[key] * 1000 for row in rows[1:]]
        summary = (rows[0][key] * 1000, fmean(values), median(values), min(values), max(values))
        logger.info("%-24s %9.3f %9.3f %9.3f %9.3f %9.3f", key, *summary)
    tokens = first_result["usage"]["input_tokens"]
    logger.info("Warm median Prefill: %.2f tokens/s", median(tokens / row["prefill"] for row in rows[1:]))
    total = sum(row["outside_kernel"] for row in rows[1:])
    if total > 0:
        shares = [f"{k}={sum(row[k] for row in rows[1:]) / total:.2%}" for k in ("reset_total", "kv_zero", "gdn_zero")]
        logger.info("Warm share of (score - kernel): %s", ", ".join(shares))
    return first_result, first_stats
