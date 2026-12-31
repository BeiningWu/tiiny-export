"""Explicit offline schedule selection. Model export never runs a benchmark."""

from __future__ import annotations

import json
import math
import statistics
import tempfile
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from .compiler import (
    KernelFunction,
    Schedule,
    ScheduleSpec,
    ShapeSpec,
)
from .compiler.shapes import normalize_shape, unpack_shape
from .evaluation.storage import digest as _digest
from .evaluation.storage import publish as _publish
from .testing import _port_arrays, _reference_files
from .xh2.bundle import sha


if TYPE_CHECKING:
    import numpy as np


def _serialize_schedule(schedule) -> dict:
    if isinstance(schedule, Schedule):
        return asdict(schedule)
    return {"kind": type(schedule).__name__, **asdict(schedule)}


class TuningStudy:
    """Deprecated single-function study for existing study.json archives.

    Target identifies a deployment hardware/runtime combination. One study directory
    is portable to the board. Only reports from that directory may select a schedule.
    """

    def __init__(
        self,
        fn: KernelFunction,
        shape: ShapeSpec,
        *,
        target: str,
        frequency_hz: int,
        schedules: Sequence[ScheduleSpec] | None = None,
        out_features: int | None = None,
        toolchain: list | None = None,
    ) -> None:
        warnings.warn(
            "TuningStudy is deprecated. Use Task and Study with a Benchmark protocol for new comparisons.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not isinstance(target, str) or not target or type(frequency_hz) is not int or frequency_hz <= 0:
            raise ValueError("provide a target name and a positive clock frequency in Hz")
        self.function = fn
        normalized = normalize_shape(shape, fn.program.names)
        self.shape = unpack_shape(normalized)
        self.out_features = out_features
        self.target = target
        self.frequency_hz = frequency_hz
        self.candidates: dict[str, ScheduleSpec] = {}
        plan = fn.plan(self.shape, out_features=out_features)
        base = plan.build()
        if schedules is None:
            schedules = plan.candidates()
            if not schedules:
                raise ValueError("the lowering does not expose tunable schedules")
        if toolchain is None:
            from .xh2.compiler import hdpl_toolchain_fingerprint

            _, toolchain = hdpl_toolchain_fingerprint()
        fingerprints = {}
        for schedule in (Schedule(), *schedules):
            kernel = fn.build(self.shape, schedule=schedule, out_features=out_features)
            if kernel.spec != base.spec:
                raise ValueError("candidate changes the graph ABI or lookup data")
            key = kernel.key(toolchain)
            if key in fingerprints:
                continue
            if len(self.candidates) >= 32:
                raise ValueError("at most 32 distinct schedules per study")
            label = f"case{len(self.candidates)}"
            self.candidates[label] = schedule
            fingerprints[key] = label
        if len(self.candidates) < 2:
            raise ValueError("provide two or more distinct schedules")
        self.key = _digest(
            dict(
                version=1,
                features=out_features,
                shape=normalized,
                frequency=frequency_hz,
                target=target,
                kernels=fingerprints,
            )
        )

    def prepare(
        self,
        directory: str | Path,
        *,
        cache: str | Path,
        inputs: Sequence[np.ndarray],
        reference: np.ndarray | tuple[np.ndarray, ...] | None = None,
        weights: Mapping[str, np.ndarray] | None = None,
        rtol: float = 0.0,
        atol: float = 0.0,
    ) -> Path:
        """Export candidates and one reference per result, in graph output order."""
        import numpy as np

        if any(not math.isfinite(t) or t < 0 for t in (atol, rtol)):
            raise ValueError("tolerances must be finite and nonnegative")
        root = Path(directory).resolve()
        base = self.function.build(self.shape, out_features=self.out_features)
        inputs = _port_arrays("input", inputs, base.inputs)
        if reference is None:
            if weights:
                raise ValueError("supply an explicit reference for a prepacked projection")
            reference = self.function(*inputs)
        if not isinstance(reference, tuple):
            reference = (reference,)
        results = _port_arrays("output", reference, base.spec.outputs)
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            staged = Path(tmp) / "study"
            staged.mkdir()
            np.savez(staged / "inputs.npz", **{f"input{i}": arr for i, arr in enumerate(inputs)})
            for filename, result in zip(_reference_files(len(results)), results, strict=True):
                np.save(staged / filename, result)
            for label, schedule in self.candidates.items():
                self.function.export(
                    self.shape,
                    staged / label,
                    cache=cache,
                    schedule=schedule,
                    weights=weights,
                    out_features=self.out_features,
                )
            files = {str(p.relative_to(staged)): sha(p) for p in sorted(staged.rglob("*")) if p.is_file()}
            doc = dict(
                key=self.key,
                target=self.target,
                frequency_hz=self.frequency_hz,
                input_count=len(inputs),
                output_count=len(results),
                files=files,
                schedules={k: _serialize_schedule(v) for k, v in self.candidates.items()},
                rtol=rtol,
                atol=atol,
            )
            _publish(staged / "study.json", doc)
            staged.rename(root)
        return root

    def select(
        self, directory: str | Path, reports: Iterable[dict], *, cache: str | Path, min_gain: float = 0.03
    ) -> ScheduleSpec:
        """Require both load orders and beat the baseline in each before promoting a candidate."""
        root = Path(directory)
        doc = json.loads((root / "study.json").read_text())
        if (
            doc["key"] != self.key
            or doc["target"] != self.target
            or doc["frequency_hz"] != self.frequency_hz
            or doc["schedules"] != {k: _serialize_schedule(v) for k, v in self.candidates.items()}
            or not 0 <= min_gain < 1
        ):
            raise ValueError("study identity or gain threshold mismatch")
        return self._select(doc, reports, Path(cache), min_gain)

    def _select(self, doc, reports, cache, min_gain):
        groups = {False: [], True: []}
        expected = _digest(doc)
        for report in reports:
            if (
                report["study"] != expected
                or report["frequency_hz"] != self.frequency_hz
                or report["target"] != self.target
                or report["warmup"] < 1
                or report["verified"] is not True
                or type(report["reverse"]) is not bool
                or set(report["ms"]) != set(self.candidates)
            ):
                raise ValueError("invalid or incompatible timing report")
            lengths = {len(a) for a in report["ms"].values()}
            if (
                len(lengths) != 1
                or min(lengths) < 8
                or any(
                    type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                    for row in report["ms"].values()
                    for t in row
                )
            ):
                raise ValueError("require balanced samples with finite, positive timings")
            groups[report["reverse"]].append(report["ms"])
        if not all(groups.values()):
            raise ValueError("measure both forward and reverse load orders")
        medians = [
            {key: statistics.median(t for r in runs for t in r[key]) for key in self.candidates}
            for runs in groups.values()
        ]
        eligible = ["case0"] + [
            k for k in self.candidates if k != "case0" and all(m[k] < m["case0"] * (1 - min_gain) for m in medians)
        ]
        winner = min(eligible, key=lambda k: sum(m[k] for m in medians))
        _publish(
            cache / "tuning" / f"{self.key}.json",
            dict(
                key=self.key,
                study=expected,
                winner=winner,
                medians=medians,
                schedule=_serialize_schedule(self.candidates[winner]),
            ),
        )
        return self.candidates[winner]

    def best(self, cache: str | Path) -> ScheduleSpec:
        """Load a reviewed result for the exact kernels, toolchain and target. Default on miss."""
        path = Path(cache) / "tuning" / f"{self.key}.json"
        if not path.is_file():
            return Schedule()
        doc = json.loads(path.read_text())
        schedule = self.candidates.get(doc.get("winner"))
        if schedule is None or doc["key"] != self.key or doc["schedule"] != _serialize_schedule(schedule):
            raise ValueError("invalid tuning cache entry")
        return schedule
