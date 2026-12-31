"""Portable ASIC benchmark identities, measurement records and model evidence."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .. import testing
from .storage import digest, key, publish
from .trial import Trial


@dataclass(frozen=True, kw_only=True)
class Protocol:
    """Fix the measurement conditions and adoption threshold before seeing any timing data."""

    target: str
    frequency_hz: int
    warmup: int = 12
    runs: int = 96
    repeats: int = 2
    min_gain: float = 0.03
    graph_min_gain: float = 0.01
    graph_max_regression: float = 0.0
    graph_weights: Mapping[str, float] | None = None
    require_native_accuracy: bool = True
    timeout_s: int = 600

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("provide the ASIC target")
        for name, minimum in (("frequency_hz", 1), ("warmup", 1), ("runs", 8), ("repeats", 2), ("timeout_s", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("min_gain", "graph_min_gain", "graph_max_regression"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not 0 <= value < 1:
                raise ValueError(f"{name} must be a fraction in [0, 1)")
        if type(self.require_native_accuracy) is not bool:
            raise ValueError("require_native_accuracy must be a boolean")
        if self.graph_weights is not None:
            if not isinstance(self.graph_weights, Mapping) or not self.graph_weights:
                raise ValueError("expected graph weights by bucket name")
            weights = dict(self.graph_weights)
            for name, value in weights.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("expected a nonempty graph bucket name")
                if type(value) not in (float, int) or value < 0 or not math.isfinite(value):
                    raise ValueError("graph weights must be finite and nonnegative")
            if not any(weights.values()):
                raise ValueError("at least one graph bucket needs positive weight")
            object.__setattr__(self, "graph_weights", MappingProxyType(weights))

    def describe(self) -> dict:
        """Return detached JSON data for the immutable measurement policy."""
        return {**vars(self), "graph_weights": dict(self.graph_weights) if self.graph_weights is not None else None}


@dataclass(frozen=True)
class Benchmark:
    directory: Path
    benchmark_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "directory", Path(self.directory).expanduser().resolve())
        key(self.benchmark_id)

    @property
    def path(self) -> Path:
        return self.directory / "benchmarks" / self.benchmark_id

    def _metadata(self) -> dict:
        doc = json.loads((self.path / "experiment.json").read_bytes())
        if digest(doc) != self.benchmark_id or doc.get("schema") not in ("tiiny.benchmark/1", "tiiny.benchmark/2"):
            raise ValueError("benchmark identity mismatch")
        for variant in doc["variants"].values():
            if "trial_id" in variant:
                trial = Trial(self.directory, variant["trial_id"])
                row = trial.read()
                if row["status"] != "isim_ok" or row["task_id"] != doc["task_id"]:
                    raise ValueError("benchmark does not match a successful trial")
                if row["build"]["bundle_id"] != variant["bundle_id"]:
                    raise ValueError("benchmark bundle mismatch")
        return doc

    def read(self) -> dict:
        """Bind the exact benchmark, including its executable artifacts and policy."""
        doc = self._metadata()
        testing._verify_files(self.path, doc["files"], {"testing.py"})
        return doc

    def review(self, report: dict) -> dict:
        """Check raw paired samples and numerical evidence before considering any timing."""
        return self._review(self.read(), report)

    def run(self, device: str, *, python: str = "python3", runtime: str | None = None, cpu: int | None = None) -> dict:
        """Measure on the explicitly named SSH device and archive all paired samples locally."""
        from .device import measure

        return self.record(measure(self, device, python=python, runtime=runtime, cpu=cpu))

    def _review(self, doc: dict, report: dict) -> dict:
        from .selection import review

        current = Trial(self.directory, doc["variants"]["current"]["trial_id"])
        try:
            return review(doc, report, current.read()["fixtures"]["hashes"])
        except (KeyError, AttributeError, TypeError) as exc:
            raise ValueError("malformed ASIC measurement") from exc

    def record(self, report: dict) -> dict:
        """Keep independent reports separately, including negative and inconclusive results."""
        from .selection import AccuracyError

        if not isinstance(report, dict) or report.get("benchmark_id") != self.benchmark_id:
            raise ValueError("benchmark identity mismatch")
        path = self.directory / "reports" / self.benchmark_id / f"{digest(report)}.json"
        publish(path, report)
        try:
            decision = self.review(report)
        except AccuracyError as exc:
            return dict(
                report=str(path),
                benchmark_id=self.benchmark_id,
                status="accuracy_failed",
                native_accuracy_failed=exc.diagnostic["variant"] == "native",
                diagnostic=exc.diagnostic,
                winner_trial_id=None,
                next_action="inspect_outputs",
            )
        except ValueError as exc:
            raise ValueError(f"{exc}. Rejected report saved to {path}") from exc
        return dict(report=str(path), **decision)

    def reports(self, *, task_id: str | None = None) -> list[dict]:
        """Summarize historical JSON evidence. Execution and selection separately verify all binary files."""
        from .qualification import qualify
        from .selection import AccuracyError

        archive = self.directory / "reports" / self.benchmark_id
        if not archive.is_dir():
            return []
        doc = self._metadata()
        if task_id is not None and doc["task_id"] != task_id:
            raise ValueError("benchmark task index mismatch")
        summaries = []
        for path in sorted(archive.glob("*.json")):
            report = json.loads(path.read_bytes())
            if digest(report) != path.stem:
                raise ValueError("measurement identity mismatch")
            item = dict(benchmark_id=self.benchmark_id, report=str(path), artifacts_verified=False)
            try:
                decision = self._review(doc, report)
            except AccuracyError as exc:
                item.update(
                    status="accuracy_failed",
                    native_accuracy_failed=exc.diagnostic["variant"] == "native",
                    diagnostic=exc.diagnostic,
                    next_action="inspect_outputs",
                )
            except ValueError as exc:
                item.update(status="rejected", diagnostic=dict(message=str(exc)), next_action="inspect_protocol")
            else:
                winner = decision["variants"][decision["winner"]]
                item.update(
                    status=decision["status"],
                    next_action=decision["next_action"],
                    winner_trial_id=decision["winner_trial_id"],
                    gain_vs_current=winner["gain_vs_current"],
                    gain_vs_hmcc=winner["gain_vs_hmcc"],
                    native_accuracy_failed=decision["native_accuracy_failed"],
                    native_diagnostics=decision["native_diagnostics"],
                )
                graphs = []
                for evidence in sorted((path.parent / "graphs" / path.stem).glob("*.json")):
                    graph = json.loads(evidence.read_bytes())
                    if digest(graph) != evidence.stem:
                        raise ValueError("graph evidence identity mismatch")
                    check = qualify(decision, report["protocol"], graph)
                    graphs.append(dict(path=str(evidence), model=check["model"], status=check["status"]))
                if graphs:
                    item["graphs"] = graphs
                    item["next_action"] = "review_graph_results"
            summaries.append(item)
        return summaries

    def qualify(self, report: dict, graph: dict) -> dict:
        """Attach a trusted model runner's paired graph evidence to an exact standalone measurement."""
        from .qualification import qualify

        decision = self.record(report)
        result = qualify(decision, report["protocol"], graph)
        source = Path(decision["report"])
        path = source.parent / "graphs" / source.stem / f"{digest(graph)}.json"
        publish(path, graph)
        return dict(benchmark_id=self.benchmark_id, report=str(source), graph=str(path), **result)
