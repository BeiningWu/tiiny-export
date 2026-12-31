"""Portable uninstrumented HMM comparisons built from successful local trials."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .. import testing
from ..kernel_op import as_kernel
from ..xh2.bundle import bundle_digest, sha
from ..xh2.craft import Registry, _array_bindings, bind_graph, replace_component, validate_writes
from .benchmark import Benchmark, Protocol
from .storage import digest, index_record, publish
from .trial import Trial


if TYPE_CHECKING:
    import tiiny_ir as tir

    from ..study import Study
    from .fixtures import Fixtures


def _program(
    study: Study,
    trial: Trial,
    native: tir.Program | None,
    component: str | None,
    keys: dict,
    device: Fixtures | None = None,
):
    import tiiny_ir as tir

    task = study.task
    kernel = study.verified(trial)
    stage = kernel.bind(trial.bundle())
    ports = dict(kernel.spec.weights) if device is not None else task.weights
    fixtures = device or task.fixtures
    arrays = fixtures.cases[0].weights
    if component is not None:
        return replace_component(native, component, stage, weights=keys), {keys[k]: v for k, v in arrays.items()}
    graph = tir.GraphBuilder({k: port.spec() for k, port in task.inputs.items()})
    bindings, values = _array_bindings(
        ports, arrays, getattr(stage, "weight_layouts", ()), keys=keys, task_id=fixtures.task_id
    )
    call = bind_graph(graph, stage, weights=bindings)
    return graph.build(call(*graph.inputs)), values


def _copy_native(study: Study, source: Path, dest: Path, ncore: int) -> None:
    """Support an independently compiled, embedded-weight HMCC baseline for packed projections."""
    ports = json.loads((source / "ports.json").read_bytes())
    task = study.task
    inputs = [[k, dict(shape=list(p.shape), dtype=p.dtype, packing=None)] for k, p in task.inputs.items()]
    if (
        ports["graph_inputs"] != inputs
        or ports["build_options"]["ncore"] != ncore
        or len(ports["inputs"]) != len(inputs) + 1
        or len(ports["outputs"]) != len(task.outputs)
        or ports.get("cache_layouts")
    ):
        raise ValueError("native HMM has a different graph boundary or target")
    dest.mkdir()
    for name in ("ports.json", "output.hmm"):
        shutil.copyfile(source / name, dest / name)


def _check_input_writes(program: tir.Program, label: str) -> None:
    """Repeated trials reuse public inputs. Private graph buffers may be updated."""
    try:
        validate_writes(program, stateless=True)
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from error


def _variants(study: Study, trials: Sequence[Trial]) -> tuple[dict, dict[str, Trial], int]:
    """Name unique, verified builds independently of submission order."""
    root = trials[0].directory
    current_id = None
    builds = {}
    cores = set()
    layouts = set()
    for trial in trials:
        if trial.directory != root:
            raise ValueError("trials must share the same working directory")
        kernel = study.verified(trial)
        row = trial.read()
        if row["simulation"]["options"]["debug"]:
            raise ValueError("repeat the ISIM check without debug symbols before benchmarking")
        if kernel.compile(root / "cache") != trial.bundle():
            raise ValueError("toolchain or build changed since the ISIM trial")
        bundle_id = row["build"]["bundle_id"]
        if bundle_id in builds:
            raise ValueError("submit only one trial per distinct build")
        proposal = row["proposal"]
        if proposal["implementation"] == study.current and not proposal["schedule"]:
            current_id = bundle_id
        builds[bundle_id] = trial, proposal
        cores.add(kernel.spec.ncore)
        # Only repacked slots have independent, checksummed device tables.
        packed = row.get("device_fixtures", {}).get("contract", {}).get("weights", ())
        converted = {port["name"]: port["layout_fingerprint"] for port in packed if "layout_fingerprint" in port}
        fingerprints = dict(getattr(kernel.spec, "weight_layouts", ()))
        if any(fingerprints.pop(name, None) != fingerprint for name, fingerprint in converted.items()):
            raise ValueError("device weights do not match the verified trial layout")
        layouts.add(tuple(fingerprints.items()))
    if len(layouts) > 1:
        raise ValueError("one set of prepacked weights requires identical weight layouts across trials")
    if current_id is None:
        # Explicitly spelling the default parameters must identify the same compiled baseline.
        current_id = bundle_digest(as_kernel(study.plan(study.current)).compile(root / "cache"))
    if (
        current_id not in builds
        or builds[current_id][1]["implementation"] != study.current
        or len(builds) < 2
        or len(cores) != 1
    ):
        raise ValueError("include the current trial and at least one candidate with matching core count")

    # Canonicalize both the portable labels and the physical load order.
    variants = {}
    selected = {}
    for i, bundle_id in enumerate([current_id, *sorted(builds.keys() - {current_id})]):
        trial, proposal = builds[bundle_id]
        label = f"candidate{i}" if i else "current"
        selected[label] = trial
        variants[label] = dict(trial_id=trial.trial_id, bundle_id=bundle_id, proposal=proposal)
    return variants, selected, cores.pop()


def prepare(
    study: Study,
    trials: Sequence[Trial],
    protocol: Protocol,
    *,
    component: str | None = None,
    weight_keys: dict[str, str] | None = None,
) -> Benchmark:
    """Export matching graphs using the exact physical tables verified by each trial."""
    import numpy as np

    if not trials or not study.current:
        raise ValueError("supply verified trials and declare the current implementation")
    root = trials[0].directory
    task = study.task
    fixtures = task.fixtures
    keys = weight_keys if weight_keys is not None else {k: k for k in task.weights}
    if (
        set(keys) != set(task.weights)
        or any(not isinstance(key, str) or not key for key in keys.values())
        or len(set(keys.values())) != len(keys)
    ):
        raise ValueError("expected one unique graph key per task weight")
    source = fixtures.cases[0]
    hashes = fixtures.describe()["hashes"]
    for case in fixtures.cases[1:]:
        if any(hashes[case.name][f"weight_{k}"] != hashes[source.name][f"weight_{k}"] for k in case.weights):
            raise ValueError("one portable benchmark must use fixed compiled weights")

    variants, selected, ncore = _variants(study, trials)
    native = study.native() if callable(study.native) else None
    if component is not None and native is None:
        raise ValueError("component replacement requires a native comparison graph")
    if study.native is not None:
        variants["native"] = dict(role="hmcc")
    registry = Registry(root / "cache")
    order = list(variants)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "package"
        (staged / "cases").mkdir(parents=True)
        shutil.copyfile(testing.__file__, staged / "testing.py")
        for case in fixtures.cases:
            arrays = {k: v for k, v in case.arrays().items() if not k.startswith("weight_")}
            np.savez(staged / "cases" / f"{case.name}.npz", **arrays)
        for label in order:
            if label == "native" and isinstance(study.native, Path):
                _copy_native(study, study.native, staged / label, ncore)
                continue
            if label == "native":
                program, weights = native, {keys[k]: v for k, v in source.weights.items()}
            else:
                trial = selected[label]
                device = trial.device_fixtures() if "device_fixtures" in trial.read() else None
                program, weights = _program(study, trial, native, component, keys, device)
            flow = program.dataflow
            inputs = [(k, port.spec()) for k, port in task.inputs.items()]
            if (
                flow is None
                or [(p.name, p.spec) for p in flow.arguments] != inputs
                or len(flow.results) != len(task.outputs)
            ):
                raise ValueError(f"{label}: unexpected graph boundary")
            _check_input_writes(program, label)
            compiled = registry.prepare(program, root / "cache", ncore=ncore)
            compiled.export(staged / label, weights.__getitem__ if weights else None)
        files = {p.relative_to(staged).as_posix(): sha(p) for p in sorted(staged.rglob("*")) if p.is_file()}
        doc = dict(
            schema="tiiny.benchmark/2",
            task_id=fixtures.task_id,
            contract=task.describe(),
            component=component,
            weight_keys=keys,
            variants=variants,
            order=order,
            protocol=protocol.describe(),
            files=files,
        )
        publish(staged / "experiment.json", doc)
        benchmark = Benchmark(root, digest(doc))
        index_record(benchmark.path, fixtures.task_id)
        benchmark.path.parent.mkdir(exist_ok=True)
        if not benchmark.path.exists():
            staged.rename(benchmark.path)
        benchmark.read()
        return benchmark
