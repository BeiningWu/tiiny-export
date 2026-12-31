"""Standalone NumPy/TCIM benchmark. Can be copied to an XH2 device without the compiler."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import numpy as np

    from .recipe import Kernel


def accuracy(actual: np.ndarray, expected: np.ndarray) -> dict[str, bool | float | None]:
    """Compare matching result buffers, rejecting mismatched or nonfinite values."""
    import numpy as np

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("Output shape or dtype mismatch")
    x, y = actual.astype("f8").ravel(), expected.astype("f8").ravel()
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite output")
    a, b = np.linalg.norm(x), np.linalg.norm(y)
    delta = x - y
    max_abs = float(np.max(np.abs(delta)))
    cosine = float(max_abs == 0)
    if max_abs and a and b:
        cosine = min(1.0, max(-1.0, float(x @ y / (a * b))))
    return dict(
        bitwise=actual.tobytes() == expected.tobytes(),
        max_abs=max_abs,
        relative_l2=float(np.linalg.norm(delta) / b) if b else (0.0 if not a else None),
        cosine=cosine,
    )


def cosine_l2_passes(metrics: dict, rule: dict) -> bool:
    """Compare whole tensors. A nonzero result against a zero reference has no relative L2."""
    return (
        not metrics.get("nonfinite")
        and metrics["relative_l2"] is not None
        and metrics["relative_l2"] <= rule["max_relative_l2"]
        and metrics["cosine"] >= rule["min_cosine"]
    )


def compare_output(actual: np.ndarray, expected: np.ndarray, rule: dict) -> dict:
    """Apply the same finite numerical contract in ISIM and on an ASIC."""
    import numpy as np

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("Output shape or dtype mismatch")
    finite = np.isfinite(actual) & np.isfinite(expected)
    metrics = accuracy(actual, expected) if finite.all() else {"nonfinite": int((~finite).sum())}
    if rule["kind"] == "CosineL2":
        return dict(passed=cosine_l2_passes(metrics, rule), **metrics)
    if rule["kind"] == "Bitwise":
        raw = np.dtype(f"V{actual.itemsize}")
        matches = actual.view(raw) == expected.view(raw)
    elif rule["kind"] == "AllClose":
        matches = np.isclose(actual.astype("f8"), expected.astype("f8"), rtol=rule["rtol"], atol=rule["atol"])
    else:
        raise ValueError("unknown accuracy rule")
    errors = ~(matches & finite)
    if errors.any():
        index = np.unravel_index(errors.argmax(), errors.shape)
        metrics.update(
            mismatches=int(errors.sum()),
            first_index=list(map(int, index)),
            actual=str(actual[index]),
            expected=str(expected[index]),
        )
    return dict(passed=not bool(errors.any()), **metrics)


def _case_hashes(root):
    files = {}
    for name in ("case.npz", "ports.json", "output.hmm"):
        with (root / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def _port_arrays(kind, values, ports):
    """Validate in declaration order, rounding floating references to the device writeback dtype."""
    import numpy as np

    if len(values) != len(ports):
        raise ValueError(f"expected {len(ports)} {kind} arrays")
    result = []
    for i, (array, port) in enumerate(zip(values, ports, strict=True)):
        if port.axis is not None or getattr(array, "shape", None) != port.shape:
            raise ValueError(f"{kind} {i} must be an unpacked array of shape {port.shape}")
        if kind == "output" and array.dtype.kind == "f" and port.dtype.startswith("float"):
            array = array.astype(port.dtype, copy=False)
        if array.dtype != port.dtype or not np.isfinite(array).all():
            raise ValueError(f"{kind} {i} requires finite {port.dtype} data")
        result.append(array)
    return tuple(result)


def export_case(
    kernel: Kernel,
    inputs: Sequence[np.ndarray],
    reference: np.ndarray | tuple[np.ndarray, ...],
    output_dir: str | Path,
    *,
    cache: str | Path,
    weights: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Write the data beside a standalone HMM, separate from all deployable model packages."""
    import numpy as np

    if kernel.spec.writable_inputs:
        raise ValueError("export_case requires stateless inputs. Use export and benchmark with writable_inputs")
    root = Path(output_dir).resolve()
    if root.exists():
        raise FileExistsError(root)
    arrays = {}
    if not isinstance(reference, tuple):
        reference = (reference,)
    for kind, values, ports in (("input", inputs, kernel.inputs), ("output", reference, kernel.spec.outputs)):
        arrays.update({f"{kind}{i}": array for i, array in enumerate(_port_arrays(kind, values, ports))})
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        dest = Path(tmp) / "case"
        kernel.export(dest, cache=cache, weights=weights)
        np.savez(dest / "case.npz", **arrays)
        manifest = dict(name=kernel.name, files=_case_hashes(dest))
        (dest / "case.json").write_text(json.dumps(manifest, sort_keys=True))
        dest.rename(root)
    return root


def check_case(root: str | Path, *, runs: int = 1, warmup: int = 0, rtol: float = 0.005, atol: float = 0.004) -> dict:
    """Validate all user-defined inputs and results without importing the kernel package or SDK."""
    import numpy as np

    root = Path(root)
    manifest = json.loads((root / "case.json").read_text())
    if manifest["files"] != _case_hashes(root):
        raise ValueError("case checksum mismatch")
    ports = json.loads((root / "ports.json").read_text())
    with np.load(root / "case.npz", allow_pickle=False) as arrays:
        inputs = tuple(arrays[f"input{i}"] for i in range(len(ports["inputs"]) - 1))
        expected = tuple(arrays[f"output{i}"] for i in range(len(ports["outputs"])))
    result = benchmark({"case": root}, inputs, expected, runs=runs, warmup=warmup, rtol=rtol, atol=atol)
    return dict(op=manifest["name"], shape=inputs[0].shape, **result)


def benchmark(
    paths: Mapping[str, str | Path],
    inputs: Sequence[np.ndarray],
    reference: np.ndarray | tuple[np.ndarray, ...] | None,
    *,
    warmup: int = 12,
    runs: int = 96,
    reverse: bool = False,
    rtol: float = 0.0,
    atol: float = 0.0,
    extra_inputs: Mapping[str, Sequence[np.ndarray]] | None = None,
    accuracy_rule: dict | None = None,
    writable_inputs: Sequence[int] = (),
) -> dict:
    """Measure graphs with identical activations and optional V1 prepacked weight operands.

    Restore writable inputs before every invocation outside the timed interval.
    Include their contents after sync as extra results in the requested order.
    """
    import numpy as np
    import tcim_lite as tcim

    if not paths or runs < 1 or warmup < 0:
        raise ValueError("Expected graphs, positive runs and nonnegative warmup")
    if len(set(writable_inputs)) != len(writable_inputs) or any(
        type(i) is not int or not 0 <= i < len(inputs) for i in writable_inputs
    ):
        raise ValueError("Expected distinct writable data input indices")
    if not all(np.isfinite(t) and t >= 0 for t in (rtol, atol)):
        raise ValueError("tolerances must be finite and nonnegative")
    options = {"timeout": 120000000} if os.getenv("HDPL_PLATFORM") == "ISIM" else {}
    opt = tcim.runtime.RunOption(**options)
    models, outputs, writebacks = {}, {}, {}
    timings: dict[str, list[float]] = {}
    names = list(paths)
    if reverse:
        names.reverse()
    for name in names:
        root = Path(paths[name])
        ports = json.loads((root / "ports.json").read_text())
        model = tcim.runtime.Module.load(str(root / "output.hmm"))
        operands = (*inputs, *(extra_inputs or {}).get(name, ()))
        writebacks[name] = tuple(ports["inputs"][i] for i in writable_inputs)
        for i, (port, value) in enumerate(zip(ports["inputs"][:-1], operands, strict=True)):
            if i not in writable_inputs:
                model.set_input(port, np.ascontiguousarray(value))
        model.set_input(ports["inputs"][-1], np.zeros(ports["scratch_shape"], "f2"))
        models[name] = model
        outputs[name] = ports["outputs"]
        if not outputs[name]:
            raise ValueError("expected a graph with at least one result")
        timings[name] = []

    def read(name: str) -> tuple[np.ndarray, ...]:
        model = models[name]
        results = tuple(model.get_output(key).numpy().copy() for key in outputs[name])
        return results + tuple(model.get_dev_input(key).to_host(True).numpy().copy() for key in writebacks[name])

    first = {}
    for i in range(warmup + runs + 1):
        j = i % len(names)
        for name in names[j:] + names[:j]:
            model = models[name]
            for port, index in zip(writebacks[name], writable_inputs, strict=True):
                model.set_input(port, inputs[index].copy(order="C"))
            start = time.perf_counter_ns()
            model.run(run_option=opt)
            model.sync()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i == 0:
                first[name] = read(name)
            elif i > warmup:
                timings[name].append(elapsed)
    results = {name: read(name) for name in names}
    if reference is None:
        reference = results["native"]
    elif not isinstance(reference, tuple):
        reference = (reference,)

    def compare(actual, expected) -> dict | list[dict]:
        values = [accuracy(a, b) for a, b in zip(actual, expected, strict=True)]
        return values[0] if len(values) == 1 else values

    metrics = {}
    for name, result in results.items():
        if any(a.tobytes() != b.tobytes() for a, b in zip(first[name], result, strict=True)):
            raise ValueError(f"Non-deterministic output for {name}")
        if accuracy_rule is not None:
            metrics[name] = [
                dict(compare_output(a, b, accuracy_rule), sha256=hashlib.sha256(a.tobytes()).hexdigest())
                for a, b in zip(result, reference, strict=True)
            ]
        else:
            metrics[name] = compare(result, reference)
            if not all(np.allclose(a, b, rtol=rtol, atol=atol) for a, b in zip(result, reference, strict=True)):
                raise ValueError(f"{name} vs reference: {metrics[name]}")
    baseline = results.get("native", reference)
    valid = accuracy_rule is None or all(output["passed"] for row in metrics.values() for output in row)
    return dict(
        reverse=reverse,
        ms=timings,
        reference=metrics,
        baseline={k: compare(v, baseline) for k, v in results.items()} if valid else None,
        percentiles={k: np.percentile(v, [10, 50, 90]).tolist() for k, v in timings.items()},
    )


def _reference_files(count):
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError("expected one to four tuning outputs")
    return ("reference.npy", *(f"reference{i}.npy" for i in range(1, count)))


def _verify_files(root: Path, files: dict, expected: set[str]) -> None:
    if not expected <= files.keys():
        raise ValueError("incomplete study")
    for filename, digest in files.items():
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError("invalid study path")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"study checksum mismatch for {filename}")


def _open_device():
    import tcim_lite as tcim

    control = getattr(tcim, "dev_ctrl", None)
    if control is None:
        # Some TCIM Lite wheels ship the extension without re-exporting the alias.
        from tcim_lite import pydev_ctrl as control

    return control.HalDeviceFactory.create()


def _check_clock(device, expected: int) -> None:
    status, hz = device.get_ipu_frequency(0)
    if status.value != 0 or hz != expected:
        raise RuntimeError("device frequency differs from study target")


def measure_study(root: str | Path, *, target: str, warmup: int = 12, runs: int = 96, reverse: bool = False) -> dict:
    """Run one load order of a portable study and reject changed fixtures or clocks."""
    import numpy as np

    root = Path(root).resolve()
    doc = json.loads((root / "study.json").read_text())
    if target != doc["target"] or os.environ.get("HDPL_PLATFORM") == "ISIM":
        raise ValueError("tuning requires the declared ASIC target")
    paths = {name: root / name for name in doc["schedules"]}
    if set(paths) != {f"case{i}" for i in range(len(paths))}:
        raise ValueError("invalid schedule identifiers")
    references = _reference_files(doc.get("output_count", 1))
    if "inputs.npz" in doc["files"]:
        input_count = doc.get("input_count")
        if type(input_count) is not int or input_count < 1:
            raise ValueError("invalid study input count")
        input_file = "inputs.npz"
    else:
        input_file = "inputs.npy"
    expected = {input_file, *references} | {f"{k}/{file}" for k in paths for file in ("ports.json", "output.hmm")}
    _verify_files(root, doc["files"], expected)
    device = _open_device()
    _check_clock(device, doc["frequency_hz"])
    if input_file == "inputs.npz":
        with np.load(root / "inputs.npz", allow_pickle=False) as archive:
            keys = tuple(f"input{i}" for i in range(doc["input_count"]))
            if any(k not in archive.files for k in keys):
                raise ValueError("incomplete study inputs")
            inputs = tuple(archive[k] for k in keys)
    else:
        inputs = tuple(np.load(root / "inputs.npy", allow_pickle=False))
    result = benchmark(
        paths,
        inputs,
        tuple(np.load(root / filename, allow_pickle=False) for filename in references),
        warmup=warmup,
        runs=runs,
        reverse=reverse,
        rtol=doc["rtol"],
        atol=doc["atol"],
    )
    _check_clock(device, doc["frequency_hz"])
    key = hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(study=key, verified=True, target=target, frequency_hz=doc["frequency_hz"], warmup=warmup, **result)


def _device_environment() -> dict:
    """The TCIM version alone does not identify the loaded HAL. Hash libraries outside timed sections."""
    libraries = {}
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text().splitlines():
            path = Path(line.split()[-1])
            if path.name.startswith(("libhal_xh2a.so", "libtcim_runtime_lite.so")) and path.name not in libraries:
                if path.is_file():
                    with path.open("rb") as stream:
                        libraries[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(libraries=libraries, cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)


def measure_experiment(root: str | Path, *, target: str) -> dict:
    """Run a complete comparison on the target. Holdouts are checked outside the timed sample."""
    import platform

    import numpy as np
    import tcim_lite as tcim

    root = Path(root).resolve()
    doc = json.loads((root / "experiment.json").read_bytes())
    protocol = doc["protocol"]
    if doc["schema"] != "tiiny.benchmark/2" or target != protocol["target"] or os.getenv("HDPL_PLATFORM") == "ISIM":
        raise ValueError("expected the declared ASIC target")
    names = doc["order"]
    samples = doc["contract"]["samples"]
    if not samples or any(not n.isidentifier() for n in (*names, *samples)):
        raise ValueError("invalid sample or implementation name")
    if set(names) != set(doc["variants"]) or len(names) != len(set(names)):
        raise ValueError("invalid variant order")
    required = {f"cases/{case}.npz" for case in samples} | {"testing.py"}
    required.update(f"{name}/{file}" for name in names for file in ("ports.json", "output.hmm"))
    _verify_files(root, doc["files"], required)
    paths = {name: root / name for name in names}
    device = _open_device()
    frequency = protocol["frequency_hz"]
    _check_clock(device, frequency)

    def run(label: str, warmup: int, runs: int, reverse: bool) -> dict:
        with np.load(root / "cases" / f"{label}.npz", allow_pickle=False) as data:
            inputs = tuple(data[f"input{i}"] for i in range(len(doc["contract"]["inputs"])))
            expected = tuple(data[f"output{i}"] for i in range(len(doc["contract"]["outputs"])))
        report = benchmark(
            paths,
            inputs,
            expected,
            warmup=warmup,
            runs=runs,
            reverse=reverse,
            accuracy_rule=doc["contract"]["accuracy"],
        )
        _check_clock(device, frequency)
        return report

    orders = []
    for repeat in range(protocol["repeats"]):
        for reverse in (False, True):
            report = run(samples[0], protocol["warmup"], protocol["runs"], reverse)
            orders.append(dict(repeat=repeat, **report))
    holdouts = {label: run(label, 0, 1, False)["reference"] for label in samples[1:]}
    identity = hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(
        benchmark_id=identity,
        target=target,
        frequency_hz=frequency,
        runtime=getattr(tcim, "__version__", "unknown"),
        environment=_device_environment(),
        host=platform.node(),
        protocol=protocol,
        orders=orders,
        holdouts=holdouts,
    )


def main() -> None:
    """Run an exported case, benchmark or tuning study on the configured device."""
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--runs", type=int, default=96)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--op",
        choices=[
            "add",
            "fused_add_mul",
            "scaled_residual",
            "swiglu",
            "residual_norm",
            "projection",
            "study",
            "case",
            "experiment",
        ],
    )
    parser.add_argument("--rtol", type=float, help="Relative tolerance for a user-provided case")
    parser.add_argument("--atol", type=float, help="Absolute tolerance for a user-provided case")
    parser.add_argument("--target", help="target identity for a tuning study")
    parser.add_argument("--report", type=Path, help="write a study report to a new JSON file")
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    if args.op not in ("case", "experiment"):
        warnings.warn(
            "Legacy benchmark modes are deprecated. Use --op experiment with a package from tk prepare.",
            FutureWarning,
        )
    tolerances = {k: v for k, v in (("atol", args.atol), ("rtol", args.rtol)) if v is not None}
    if args.op == "case":
        print(json.dumps(check_case(args.root, runs=args.runs, warmup=args.warmup, **tolerances), allow_nan=False))
        return
    if tolerances:
        parser.error("--atol and --rtol are specific to --op case")
    if args.op in ("experiment", "study"):
        if args.op == "experiment":
            report = measure_experiment(args.root, target=args.target)
        else:
            report = measure_study(
                args.root, target=args.target, warmup=args.warmup, runs=args.runs, reverse=args.reverse
            )
        if args.report:
            with args.report.open("x") as stream:
                json.dump(report, stream, allow_nan=False)
        print(json.dumps(report))
        return
    for op in [args.op] if args.op else ["add", "fused_add_mul", "swiglu"]:
        if op == "projection":
            paths = {name: args.root / name for name in ("manual", "dsl", "vp2", "vp4")}
            paths["native"] = args.root / "sdk512"
            shape = json.loads((paths["native"] / "ports.json").read_text())["shape"]
            x = np.random.default_rng(args.seed).standard_normal(shape, dtype="f4").astype("f2")
            packed = np.load(args.root / "packed.npy", mmap_mode="r")
            report = benchmark(
                paths,
                (x,),
                None,
                extra_inputs={"manual": (packed,)},
                runs=args.runs,
                warmup=args.warmup,
                reverse=args.reverse,
            )
            print(json.dumps(dict(op=op, seed=args.seed, shape=shape, **report)), flush=True)
            continue
        root = args.root / op
        paths = {name: root / name for name in ("native", "dsl")}
        for name in ("manual", "rvv"):
            if (root / name).is_dir():
                paths[name] = root / name
        paths.update({p.name: p for p in sorted(root.glob("vp[0-9]*")) if p.is_dir()})
        shape = json.loads((paths["native"] / "ports.json").read_text())["shape"]
        x, y = np.random.default_rng(args.seed).standard_normal((2, *shape)).astype("f2")
        ref = x + y
        if op == "fused_add_mul":
            ref = ref * y
        if op == "scaled_residual":
            ref = x + y * 0.03125
        if op == "swiglu":
            ref = (x.astype("f4") / (1 + np.exp(-x.astype("f4"))) * y).astype("f2")
        tol = 0.004 if op == "swiglu" else 0.0
        if op == "residual_norm":
            scale = np.linspace(0.5, 1.5, shape[-1], dtype="f2")
            hidden = ref.astype("f4")
            normalized = hidden / np.sqrt(np.mean(hidden * hidden, axis=-1, keepdims=True) + 1e-6)
            ref = (ref, (normalized * scale).astype("f2"))
            tol = 0.002
        report = benchmark(
            paths, (x, y), ref, runs=args.runs, warmup=args.warmup, reverse=args.reverse, rtol=tol, atol=tol
        )
        print(json.dumps(dict(op=op, shape=shape, **report)), flush=True)


if __name__ == "__main__":
    main()
