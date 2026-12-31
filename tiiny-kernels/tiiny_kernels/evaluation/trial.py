"""Append-only trial evidence. A trial can be read without importing the candidate or SDK."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..xh2.bundle import load_bundle
from ..xh2.target import resolve_subtarget
from .storage import digest, index_record, key, publish


if TYPE_CHECKING:
    from ..compiler.plan import Plan
    from .fixtures import Fixtures


def recorded_subtarget(record: dict) -> str:
    """Only explicit simulation evidence can qualify a trial for this device target."""
    simulation = record.get("simulation")
    if not isinstance(simulation, dict) or not isinstance(simulation.get("RUN_ON_SUBTARGET"), str):
        raise ValueError("Trial lacks a recorded RUN_ON_SUBTARGET. Run a new study check")
    return resolve_subtarget(simulation)


@dataclass(frozen=True)
class Trial:
    """One recorded attempt, including inapplicable schedules and failed builds."""

    directory: Path
    trial_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "directory", Path(self.directory).expanduser().resolve())
        key(self.trial_id)

    @property
    def path(self) -> Path:
        return self.directory / "trials" / self.trial_id

    @classmethod
    def from_path(cls, path: str | Path) -> Trial:
        """Locate a trial in its work directory from the path in the compact report."""
        path = Path(path).expanduser().resolve()
        if path.name == "trial.json":
            path = path.parent
        if path.parent.name != "trials":
            raise ValueError("expected a trial directory or its trial.json")
        return cls(path.parent.parent, path.name)

    @classmethod
    def publish(cls, root: Path, staged: Path, record: dict) -> Trial:
        """Publish the complete attempt atomically. Only the evaluator writes a trial."""
        record = dict(schema="tiiny.trial/1", **record)
        trial = cls(root, digest(record))
        publish(staged / "trial.json", record)
        index_record(trial.path, record.get("task_id"))
        trial.path.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(trial.path)
        return trial

    def read(self) -> dict:
        """Verify before returning a detached copy of the full report."""
        doc = json.loads((self.path / "trial.json").read_bytes())
        if digest(doc) != self.trial_id or doc.get("schema") != "tiiny.trial/1":
            raise ValueError("trial identity mismatch")
        return doc

    @property
    def status(self) -> str:
        return self.read()["status"]

    def report(self) -> dict:
        """Compact feedback for an optimizer. Missing device timings always remain null."""
        doc = self.read()
        return dict(
            trial_id=self.trial_id,
            path=str(self.path),
            task_id=doc.get("task_id"),
            proposal=doc["proposal"],
            status=doc["status"],
            stage=doc["stage"],
            diagnostic=doc.get("diagnostic"),
            next_action=doc["next_action"],
            schedule=doc.get("plan", {}).get("schedule"),
            resources=doc.get("plan", {}).get("resources"),
            build_id=doc.get("build", {}).get("bundle_id"),
            reused_from=doc.get("reused_from"),
            replay_of=doc.get("replay_of"),
            subtarget=doc.get("simulation", {}).get("RUN_ON_SUBTARGET"),
            cases=doc.get("cases", {}),
            host_ms=doc.get("host_ms"),
            asic_ms=None,
        )

    def bundle(self) -> Path:
        """Get the verified artifact for this trial, including failed numerical checks."""
        build = self.read()["build"]
        path = self.directory / "cache" / key(build["cache_key"])
        if load_bundle(path).digest != build["bundle_id"]:
            raise ValueError("bundle identity mismatch")
        return path

    def fixtures(self) -> Fixtures:
        from .fixtures import Fixtures

        doc = self.read()
        return Fixtures.load(self.directory, doc["task_id"], doc["fixtures"])

    def device_fixtures(self) -> Fixtures:
        """Load the exact weights sent to ISIM, even if the host packer has since changed."""
        from .fixtures import Fixtures

        data = self.read().get("device_fixtures")
        if data is None:
            return self.fixtures()
        return Fixtures.load(self.directory, digest(data), data)

    def replay(self, *, isim_lib: str | Path | None = None) -> Trial:
        """Replay the original cases. A relocated simulator must match the original library digest."""
        from .runner import replay

        return replay(self, isim_lib=isim_lib)

    def restore(self, base: Plan) -> Plan:
        """Apply a checked DSL schedule to a model declaration only if the exact plan and source still match."""
        from dataclasses import replace

        from ..compiler.schedules import parse_schedule

        row = self.read()
        if row["status"] != "isim_ok" or "plan_id" not in row["plan"]:
            raise ValueError("expected a successful DSL trial")
        recorded_subtarget(row)
        plan = replace(base, schedule=parse_schedule(row["plan"]["schedule"]))
        if plan.describe()["plan_id"] != row["plan"]["plan_id"]:
            raise ValueError("model computation or shape differs from the trial")
        plan.verify(self.bundle())
        return plan

    def diff(self, candidate: Trial) -> dict:
        """Compare planned resources and observed traces only for identical workloads."""
        before = self.read()
        after = candidate.read()
        if not before.get("task_id") or before["task_id"] != after.get("task_id"):
            raise ValueError("trial workloads differ")

        def changed(a: dict, b: dict) -> dict:
            return {
                name: [a.get(name), b.get(name)] for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)
            }

        a, b = before.get("plan", {}), after.get("plan", {})
        left, right = before.get("cases", {}), after.get("cases", {})

        def trace_diff(field: str) -> dict:
            return {
                name: changed(left[name].get(field, {}), right[name].get(field, {}))
                for name in sorted(left.keys() & right.keys())
            }

        return dict(
            trials=[self.trial_id, candidate.trial_id],
            status=[before["status"], after["status"]],
            schedule=changed(a.get("schedule") or {}, b.get("schedule") or {}),
            resources=changed(a.get("resources", {}), b.get("resources", {})),
            macro_counts=trace_diff("macro_counts"),
            payload_bytes=trace_diff("payload_bytes"),
            same_build=before["build"]["bundle_id"] == after["build"]["bundle_id"]
            if "build" in before and "build" in after
            else None,
            asic_ms=None,
        )
