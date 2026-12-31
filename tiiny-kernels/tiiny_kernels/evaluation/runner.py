"""Trusted local driver for planning, compiling and validating one implementation."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from ..compiler.plan import Plan
from ..compiler.schedules import ScheduleError
from ..kernel_op import KernelOp, as_kernel
from ..recipe import Kernel
from ..spec import describe_spec
from ..task import ContractError, Task
from ..testing import compare_output
from ..xh2.bundle import bundle_digest, inspect_bundle, sha
from ..xh2.includes import DynamicIncludeError
from ..xh2.isim import SimOptions, SimSession, find_isim_lib, run_linked
from ..xh2.isim_link import link_bundle
from ..xh2.sources import publish_sources, source_dir
from ..xh2.target import _ENV_LOCK, resolve_subtarget
from .fixtures import Fixtures, array_hash
from .storage import digest
from .trace import trace_summary
from .trial import Trial, recorded_subtarget


def describe(op: Kernel | KernelOp) -> dict:
    if isinstance(op, Plan):
        return op.describe()
    spec = op.spec if isinstance(op, Kernel) else op.spec()
    execution = op.execution
    sm = op.sm_layout
    resources = sm.describe() if sm is not None else {"sm_bytes_per_tile": None}
    if execution is not None:
        # A trace may model only a subset of the operator's full physical layout.
        end = max((r.offset + r.size for r in execution.regions), default=0)
        resources["sm_bytes_per_tile"] = max(sm.high_water, end) if sm is not None else end
        resources["execution"] = execution.summary()
    return dict(
        name=spec.name,
        target="xh2",
        abi=describe_spec(spec),
        variant=op.variant if isinstance(op, Kernel) else type(op).__name__,
        schedule=None,
        parameters={},
        resources=resources,
    )


def rejection(error: Exception, stage: str) -> dict:
    """Stable failure classes for both dry plans and persisted trials."""
    diagnostic = dict(message=str(error), code=type(error).__name__)
    if isinstance(error, ScheduleError):
        diagnostic.update(error.describe())
        status, action = "schedule_inapplicable", error.next_action
    elif isinstance(error, ContractError):
        status, action = "abi_mismatch", "restore_task_ports"
    else:
        status = f"{stage}_failed"
        action = {
            "fixture": "inspect_reference_and_inputs",
            "plan": "inspect_parameters",
            "compile": "inspect_build_log",
            "link": "inspect_toolchain",
            "isim": "inspect_diagnostics",
            "compare": "inspect_outputs",
        }.get(stage, "inspect_failure")
    return dict(status=status, diagnostic=diagnostic, next_action=action)


def _compile(root: Path, dest: Path, record: dict, op: Kernel | KernelOp, options: SimOptions) -> Path:
    record["plan"] = describe(op)
    record["stage"] = "emit"
    kernel = as_kernel(op)
    if isinstance(op, KernelOp) and kernel.spec != op.spec():
        raise ContractError("build() changed the planned ABI")
    record["plan"]["source_map"] = kernel.source_map
    sources = dest / "sources"
    sources.mkdir()
    units = kernel.translation_units
    # Failed compiles have no bundle. Keep the generated configuration with the attempt.
    publish_sources(units, sources, debug=False)
    snapshots = []
    for unit in units:
        path = sources / f"{unit.name}.cpp"
        if unit.is_entry:
            record["plan"]["entry_file"] = path.name
        path.write_text(unit.source, encoding="utf-8")
        snapshot = dict(name=unit.name, entry=unit.is_entry, defines=unit.defines, sha256=sha(path))
        if unit.generated_headers:
            folder = source_dir(sources / "generated", unit, units)
            snapshot["generated_headers"] = {name: sha(folder / name) for name, _ in unit.generated_headers}
        snapshots.append(snapshot)
    record["sources"] = snapshots
    record["stage"] = "compile"
    try:
        record["recipe_id"] = kernel.key([])
    except DynamicIncludeError:
        # Only HDPL can identify the dependencies of a computed include.
        pass
    start = time.perf_counter()
    bundle = kernel.compile(root / "cache", debug=options.debug)
    record["host_ms"] = dict(compile=(time.perf_counter() - start) * 1000)
    kernel.verify(bundle)
    record["build"] = dict(
        cache_key=bundle.name,
        recipe_id=inspect_bundle(bundle).recipe_sha256,
        bundle_id=bundle_digest(bundle),
        archive_sha256=sha(bundle / "block.a"),
    )
    return bundle


def _simulate(
    root: Path,
    dest: Path,
    record: dict,
    bundle: Path,
    fixtures: Fixtures,
    options: SimOptions,
    trace: bool,
    seen: dict[str, Trial] | None = None,
) -> None:
    record["stage"] = "link"
    if options.in_process or options.extra_env or options.trace_log or options.trace_dir:
        raise ValueError("studies manage process isolation, trace paths and environment. Use the trace flag")
    with _ENV_LOCK:
        environment = {"RUN_ON_SUBTARGET": resolve_subtarget(), "ISIM_ASYNC": os.environ.get("ISIM_ASYNC", "0")}
        if "ISIM_SKIP_VEC_ADD_SUB_FIXED_CHECK" in os.environ:
            environment["ISIM_SKIP_VEC_ADD_SUB_FIXED_CHECK"] = os.environ["ISIM_SKIP_VEC_ADD_SUB_FIXED_CHECK"]
        lib = find_isim_lib(options.isim_lib)
    linked = link_bundle(bundle, root / "links", debug=options.debug, rv0_only=options.rv0_only)
    timings = record.setdefault("host_ms", {})
    timings["link"] = linked.link_ms
    if linked.bundle.digest != record["build"]["bundle_id"]:
        raise ValueError("linked a different bundle")
    if linked.bundle.spec.writable_inputs:
        raise ContractError("Stateless trials cannot replay a bundle with writable_inputs")
    simulation = dict(
        options=asdict(replace(options, isim_lib=None)),
        trace=trace,
        async_mode=environment["ISIM_ASYNC"],
        RUN_ON_SUBTARGET=environment["RUN_ON_SUBTARGET"],
        binary_sha256=sha(linked.bin_path),
        library_sha256=sha(lib),
    )
    if "ISIM_SKIP_VEC_ADD_SUB_FIXED_CHECK" in environment:
        simulation["ISIM_SKIP_VEC_ADD_SUB_FIXED_CHECK"] = environment["ISIM_SKIP_VEC_ADD_SUB_FIXED_CHECK"]
    if "simulation" in record and recorded_subtarget(record) == environment["RUN_ON_SUBTARGET"]:
        # Keep a historical spelling such as 0x2 in the original execution ID.
        simulation["RUN_ON_SUBTARGET"] = record["simulation"]["RUN_ON_SUBTARGET"]
    if "simulation" in record and record["simulation"] != simulation:
        raise ValueError("replay environment or linked binary changed")
    record["simulation"] = simulation
    record["library"] = str(lib)
    execution_id = digest([fixtures.task_id, linked.bundle.digest, simulation])
    record["execution_id"] = execution_id
    if seen is not None and execution_id in seen:
        previous = seen[execution_id]
        record.update(
            stage="reuse",
            status="isim_ok",
            next_action="skip_duplicate_build",
            reused_from=previous.trial_id,
            cases=previous.read()["cases"],
        )
        return

    record["cases"] = {}
    timings["isim"] = {}
    from contextlib import nullcontext

    session_ctx = nullcontext(None) if trace else SimSession()
    with session_ctx as session:
        for case in fixtures.cases:
            record["stage"] = "isim"
            sample = dest / "cases" / case.name
            sample.mkdir(parents=True)
            opts = replace(
                options,
                isim_lib=lib,
                trace_dir=sample / "trace" if trace else None,
                extra_env=environment,
            )
            result = run_linked(linked, case.inputs, weights=case.weights, options=opts, session=session)
            timings["isim"][case.name] = result.wall_ms
            evidence = dict(returncode=result.returncode, isim_version=result.isim_version)
            record["cases"][case.name] = evidence
            # Keep paths into the attempt valid when the staging directory is atomically published.
            report, observed = result._diagnostics()
            report = report.replace(str(dest) + os.sep, "")
            (sample / "report.txt").write_text(report + "\n")
            if result.returncode:
                record.update(
                    status="isim_failed",
                    next_action="inspect_diagnostics",
                    diagnostic=dict(
                        code=result.failure_stage or "execution",
                        case=case.name,
                        report=f"cases/{case.name}/report.txt",
                        message=(result.stderr or result.stdout)[-1600:],
                    ),
                )
                return
            if trace:
                record["stage"] = "trace"
                if observed is None or not observed.tile_counts:
                    raise ValueError("no ISIM tile traces were captured")
                evidence.update(trace_summary(result, observed, record["plan"], sample))
            record["stage"] = "compare"
            outputs = {}
            evidence["outputs"] = outputs
            for port, actual, expected in zip(fixtures.contract["outputs"], result.outputs, case.expected, strict=True):
                metrics = compare_output(actual, expected, fixtures.contract["accuracy"])
                outputs[port["name"]] = dict(sha256=array_hash(actual), **metrics)
            failed = [name for name, metrics in outputs.items() if not metrics["passed"]]
            if failed:
                record.update(
                    status="numerical_mismatch",
                    next_action="inspect_formula_and_memory",
                    diagnostic=dict(code="OUTPUT_MISMATCH", case=case.name, outputs=failed),
                )
                return
    record.update(status="isim_ok", next_action="measure_on_asic")


def evaluate(
    root: Path,
    task: Task,
    proposal: dict,
    resolve: Callable[[], Kernel | KernelOp],
    *,
    options: SimOptions | None = None,
    trace: bool = True,
    seen: dict[str, Trial] | None = None,
) -> Trial:
    """Record failed attempts as well as positive evidence. Only identical simulator runs may be reused."""
    root.mkdir(parents=True, exist_ok=True)
    options = options or SimOptions()
    record = dict(
        started_ns=time.time_ns(), proposal=proposal, stage="fixture", task=task.describe(), debug=options.debug
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "attempt"
        dest.mkdir()
        try:
            fixtures = task.fixtures
            record.update(task_id=fixtures.task_id, fixtures=fixtures.describe())
            record["stage"] = "plan"
            op = resolve()
            record["stage"] = "fixture"
            if not seen:
                fixtures.save(root)
            spec = op.spec if isinstance(op, Kernel) else op.spec()
            layouts = () if isinstance(op, Kernel) else op.weight_layouts
            device = fixtures.for_device(task.validate(spec, layouts=layouts))
            if device is not fixtures:
                # Pin the exact packed bytes so replay never has to rerun the quantizer.
                device.save(root)
                record["device_fixtures"] = device.describe()
            bundle = _compile(root, dest, record, op, options)
            _simulate(root, dest, record, bundle, device, options, trace, seen)
        except Exception as exc:
            record.update(rejection(exc, record["stage"]))
        trial = Trial.publish(root, dest, record)
    if seen is not None and record["status"] == "isim_ok":
        seen.setdefault(record["execution_id"], trial)
    return trial


def replay(trial: Trial, *, isim_lib: str | Path | None = None) -> Trial:
    """Replay an artifact with its original inputs and reference, bypassing all candidate code."""
    old = trial.read()
    if "simulation" not in old:
        raise ValueError("trial has no executable simulation to replay")
    try:
        if recorded_subtarget(old) != resolve_subtarget():
            raise ValueError("RUN_ON_SUBTARGET differs from the recorded trial")
    except ValueError as exc:
        raise ValueError(f"replay environment changed. {exc}") from exc
    bundle = trial.bundle()
    fixtures = trial.device_fixtures()
    record = {k: old[k] for k in ("proposal", "task", "task_id", "fixtures", "build", "plan", "simulation")}
    if "device_fixtures" in old:
        record["device_fixtures"] = old["device_fixtures"]
    if "entry_file" not in record["plan"]:
        for unit in old.get("sources", ()):
            if unit["entry"]:
                record["plan"]["entry_file"] = f"{unit['name']}.cpp"
    record.update(started_ns=time.time_ns(), replay_of=trial.trial_id)
    library = Path(old["library"] if isim_lib is None else isim_lib)
    options = replace(SimOptions(**record["simulation"]["options"]), isim_lib=library)
    with tempfile.TemporaryDirectory(dir=trial.directory) as tmp:
        dest = Path(tmp) / "attempt"
        dest.mkdir()
        _simulate(trial.directory, dest, record, bundle, fixtures, options, record["simulation"]["trace"])
        return Trial.publish(trial.directory, dest, record)
