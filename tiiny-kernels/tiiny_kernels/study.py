"""Explicit kernel proposals and a resumable local history shared by Python and the CLI."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from .compiler.plan import Plan
from .compiler.schedules import ScheduleError, schedule_dict
from .evaluation.storage import key, task_entries
from .evaluation.trial import Trial, recorded_subtarget
from .kernel_op import KernelOp, as_kernel
from .recipe import Kernel
from .task import Implementation, Task


if TYPE_CHECKING:
    import tiiny_ir as tir

    from .evaluation.benchmark import Benchmark, Protocol
    from .xh2.isim import SimOptions


@dataclass(frozen=True)
class Proposal:
    """A registered implementation and a bounded set of schedule edits."""

    implementation: str
    schedule: Mapping[str, object] = field(default_factory=dict)
    base_plan: str | None = None
    hypothesis: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.implementation, str) or not self.implementation.isidentifier():
            raise ValueError("expected an implementation identifier")
        if self.base_plan is not None:
            key(self.base_plan)
        if not isinstance(self.hypothesis, str) or not isinstance(self.schedule, Mapping):
            raise ValueError("expected a schedule object and a textual hypothesis")
        if any(not isinstance(k, str) or type(v) not in (str, bool, int, type(None)) for k, v in self.schedule.items()):
            raise ValueError("expected named scalar schedule fields")
        object.__setattr__(self, "schedule", MappingProxyType(dict(self.schedule)))

    def describe(self) -> dict:
        return dict(
            implementation=self.implementation,
            schedule=dict(self.schedule),
            base_plan=self.base_plan,
            hypothesis=self.hypothesis,
        )


@dataclass(frozen=True)
class Study:
    """A task and implementations that may compete for the same public boundary."""

    task: Task
    implementations: Mapping[str, Implementation]
    current: str | None = None
    native: Callable[[], tir.Program] | Path | None = None

    def __post_init__(self) -> None:
        if not self.implementations:
            raise ValueError("provide at least one implementation")
        for name in self.implementations:
            Proposal(name)
        if self.current is not None and self.current not in self.implementations:
            raise ValueError("current must name a registered implementation")
        if self.native is not None and not (callable(self.native) or isinstance(self.native, Path)):
            raise TypeError("native must be a graph factory or a Path to an embedded-weight HMM directory")
        object.__setattr__(self, "implementations", MappingProxyType(dict(self.implementations)))

    def plan(self, proposal: Proposal | str) -> Kernel | KernelOp:
        """Validate the original and edited boundary before creating a build."""
        if isinstance(proposal, str):
            proposal = Proposal(proposal)
        if proposal.implementation not in self.implementations:
            raise ValueError(f"unknown implementation {proposal.implementation!r}")
        op = self.task.plan(self.implementations[proposal.implementation])
        if proposal.base_plan is None and not proposal.schedule:
            return op
        if not isinstance(op, Plan):
            raise ValueError("a hand-written implementation requires a registered C++ variant")
        if proposal.base_plan is not None and proposal.base_plan != op.describe()["plan_id"]:
            raise ScheduleError("STALE_PLAN", "base plan changed", "base_plan == plan_id", "inspect_base_plan")
        return self.task.plan(op.edit(**proposal.schedule)) if proposal.schedule else op

    def inspect(self) -> dict:
        """Describe the task and available implementations offline, including rejected ones."""
        from .evaluation.runner import describe, rejection

        implementations = {}
        for name in self.implementations:
            try:
                implementations[name] = describe(self.plan(name))
            except (ValueError, TypeError) as exc:
                implementations[name] = rejection(exc, "plan")
        return dict(
            task=self.task.describe(),
            current=self.current,
            has_native=self.native is not None,
            implementations=implementations,
        )

    def proposals(self) -> Iterable[Proposal]:
        """Try registered implementations first, then applicable schedule edits."""
        for name in self.implementations:
            yield Proposal(name)
        for name in self.implementations:
            try:
                plan = self.plan(name)
            except (ValueError, TypeError):
                continue
            if isinstance(plan, Plan):
                base = plan.describe()["plan_id"]
                for schedule in plan.candidates():
                    parameters = schedule_dict(schedule)
                    if parameters != plan.parameters:
                        yield Proposal(name, parameters, base)

    def check(
        self,
        proposal: Proposal | str,
        *,
        directory: str | Path,
        options: SimOptions | None = None,
        trace: bool = True,
    ) -> Trial:
        """Run a fresh check even when a matching trial already exists."""
        return next(self.sweep([proposal], directory=directory, budget=1, options=options, trace=trace))

    def sweep(
        self,
        proposals: Iterable[Proposal | str] | None = None,
        *,
        directory: str | Path,
        budget: int,
        options: SimOptions | None = None,
        trace: bool = True,
    ) -> Iterable[Trial]:
        """Run up to budget proposals, charging failed attempts and deduplicating identical builds."""
        from itertools import islice

        from .evaluation.runner import evaluate

        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        root = Path(directory).expanduser().resolve()
        seen = {}
        for item in islice(self.proposals() if proposals is None else proposals, budget):
            proposal = Proposal(item) if isinstance(item, str) else item
            yield evaluate(
                root,
                self.task,
                proposal.describe(),
                lambda: self.plan(proposal),
                options=options,
                trace=trace,
                seen=seen,
            )

    def _records(self, root: Path) -> list[tuple[Trial, dict]]:
        task_id = self.task.fixtures.task_id
        entries = []
        for trial_id in task_entries(root / "trials", task_id):
            trial = Trial(root, trial_id)
            row = trial.read()
            if row.get("task_id") != task_id:
                raise ValueError("trial task index mismatch")
            entries.append((trial, row))
        return sorted(entries, key=lambda pair: pair[1]["started_ns"])

    def history(self, directory: str | Path) -> list[Trial]:
        """List attempts matching the exact inputs, weights, reference and accuracy rule."""
        root = Path(directory).expanduser().resolve()
        return [trial for trial, _ in self._records(root)]

    def resume(self, directory: str | Path, *, budget: int, debug: bool = False) -> dict:
        """Show prior evidence and the next distinct untried recipes. Do not promote historical timings."""
        from .evaluation.benchmark import Benchmark

        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        root = Path(directory).expanduser().resolve()
        attempts = []
        tried = set()
        for trial, row in self._records(root):
            if "replay_of" in row:
                continue
            mode = row.get("debug", row.get("simulation", {}).get("options", {}).get("debug", False))
            next_action = row["next_action"]
            eligible = mode == debug
            if "simulation" in row or row["status"] == "isim_ok":
                try:
                    recorded_subtarget(row)
                except ValueError:
                    eligible = False
                    next_action = "check_current_target"
            if eligible:
                tried.add(row.get("build", {}).get("recipe_id", row.get("recipe_id")))
            attempts.append(
                dict(
                    trial_id=trial.trial_id,
                    proposal=row["proposal"],
                    status=row["status"],
                    debug=mode,
                    next_action=next_action,
                )
            )
        remaining = max(0, budget - len(attempts))
        pending = []
        for proposal in self.proposals():
            if len(pending) == remaining:
                break
            try:
                recipe = as_kernel(self.plan(proposal))
                recipe_id = recipe.key([])
            except (TypeError, ValueError):
                continue
            if recipe_id not in tried:
                tried.add(recipe_id)
                pending.append(proposal.describe())
        task_id = self.task.fixtures.task_id
        measurements = []
        for benchmark_id in task_entries(root / "benchmarks", task_id):
            measurements.extend(Benchmark(root, benchmark_id).reports(task_id=task_id))
        return dict(
            task_id=task_id,
            attempts=attempts,
            measurements=measurements,
            remaining=remaining,
            proposals=pending,
        )

    def verified(self, trial: Trial) -> Kernel:
        """Recover a checked recipe for explicit graph experiments, refusing stale source and task data."""
        row = trial.read()
        if row["status"] != "isim_ok" or row["task_id"] != self.task.fixtures.task_id:
            raise ValueError("trial did not pass this task")
        recorded_subtarget(row)
        op = self.plan(Proposal(**row["proposal"]))
        kernel = as_kernel(op)
        self.task.validate(kernel.spec, layouts=op.weight_layouts if isinstance(op, KernelOp) else ())
        kernel.verify(trial.bundle())
        return kernel

    def prepare(
        self,
        trials: Sequence[Trial],
        protocol: Protocol,
        *,
        component: str | None = None,
        weight_keys: dict[str, str] | None = None,
    ) -> Benchmark:
        """Prepare a portable ASIC comparison with optional explicit Craft replacement."""
        from .evaluation.package import prepare

        return prepare(self, trials, protocol, component=component, weight_keys=weight_keys)

    def best_verified(self, benchmark: Benchmark, report: dict) -> Kernel:
        """Return a measured standalone choice for explicit integration. Never edit a model policy."""
        decision = benchmark.review(report)
        current = Trial(benchmark.directory, decision["variants"]["current"]["trial_id"])
        if current.read()["proposal"]["implementation"] != self.current:
            raise ValueError("the current implementation changed since the benchmark")
        self.verified(current)
        as_kernel(self.plan(self.current)).verify(current.bundle())
        return self.verified(Trial(benchmark.directory, decision["winner_trial_id"]))
