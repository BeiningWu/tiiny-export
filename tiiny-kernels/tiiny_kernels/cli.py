"""Run explicit kernel experiments. All successful commands emit one JSON document on stdout."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path

from .evaluation.benchmark import Benchmark, Protocol
from .evaluation.runner import describe, rejection
from .evaluation.trial import Trial
from .kernel_op import KernelOp
from .study import Proposal, Study
from .xh2.isim import SimOptions


def _study(spec: str) -> Study:
    """Only a trusted local Python project can define a task. Proposals are plain data."""
    module, separator, name = spec.rpartition(":")
    if not separator or not name.isidentifier():
        raise ValueError("expected a trusted file.py:study or module:study")
    if module.endswith(".py"):
        path = Path(module).expanduser().resolve()
        sys.path.insert(0, str(path.parent))
        try:
            value = runpy.run_path(str(path))[name]
        finally:
            sys.path.pop(0)
    else:
        value = getattr(import_module(module), name)
    if not isinstance(value, Study):
        raise TypeError(f"{spec} must identify a Study")
    return value


def _json(value: str) -> dict | list:
    text = value if value.lstrip().startswith(("{", "[")) else Path(value).read_text()
    return json.loads(text)


def _proposal(args: argparse.Namespace) -> Proposal:
    if args.proposal:
        if args.implementation or args.schedule:
            raise ValueError("use either --proposal or an implementation and optional --schedule")
        return Proposal(**_json(args.proposal))
    if not args.implementation:
        raise ValueError("choose an implementation or provide a proposal")
    return Proposal(args.implementation, _json(args.schedule) if args.schedule else {})


def _trial(root: Path, value: str) -> Trial:
    return Trial.from_path(value) if "/" in value else Trial(root, value)


def _benchmark(root: Path, value: str) -> Benchmark:
    if "/" not in value:
        return Benchmark(root, value)
    path = Path(value).expanduser().resolve()
    if path.parent.name != "benchmarks":
        raise ValueError("expected a benchmark directory")
    return Benchmark(path.parent.parent, path.name)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tk", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work-dir", type=Path, default=Path("work_dirs/tiiny-kernels"))
    host = argparse.ArgumentParser(add_help=False, parents=[common])
    host.add_argument("study", help="trusted file.py:variable or module:variable")
    single = argparse.ArgumentParser(add_help=False, parents=[host])
    single.add_argument("implementation", nargs="?")
    single.add_argument("--schedule", help="JSON schedule edits or a file containing them")
    single.add_argument("--proposal", help="one JSON proposal or its file")
    sim = argparse.ArgumentParser(add_help=False)
    sim.add_argument("--debug", action="store_true", help="build with DWARF and map ISIM events")
    sim.add_argument("--no-trace", action="store_true")
    sim.add_argument("--check-sm-hazard", type=int, choices=(0, 1, 2), default=0)
    sim.add_argument("--timeout-ms", type=int, default=60000)
    budget = argparse.ArgumentParser(add_help=False)
    budget.add_argument("--budget", type=int, required=True, help="max proposals including failed attempts")

    actions.add_parser("inspect", parents=[host], help="show the boundary and registered implementations")
    plan = actions.add_parser("plan", parents=[single], help="check an edit without compiling")
    plan.add_argument("--execution", action="store_true", help="include modeled issue and wait events when available")
    actions.add_parser("check", parents=[single, sim], help="compile and compare all fixtures in ISIM")
    sweep = actions.add_parser("sweep", parents=[host, sim, budget], help="evaluate a bounded set of edits")
    mode = sweep.add_mutually_exclusive_group()
    mode.add_argument("--proposals", help="JSON array of proposals or its file")
    mode.add_argument("--resume", action="store_true", help="only check untried recipes within a total budget")
    resume = actions.add_parser("resume", parents=[host, budget], help="list prior evidence and untried proposals")
    resume.add_argument("--debug", action="store_true", help="list proposals without a debug build")
    diff = actions.add_parser("diff", parents=[common], help="compare two trial paths or IDs")
    diff.add_argument("base")
    diff.add_argument("candidate")
    replay = actions.add_parser("replay", parents=[common], help="repeat an archived simulation")
    replay.add_argument("trial")
    replay.add_argument("--isim-lib", type=Path, help="relocated copy of the original libriscv.so, verified by digest")

    prepare = actions.add_parser("prepare", parents=[host], help="export a portable ASIC benchmark")
    prepare.add_argument("trials", nargs="+")
    prepare.add_argument("--target", required=True)
    prepare.add_argument("--frequency-hz", type=int, required=True)
    prepare.add_argument("--component", help="replace this explicit component in the native program")
    prepare.add_argument("--weight-keys", help="JSON mapping of task weight names to Craft keys")
    prepare.add_argument("--warmup", type=int, default=Protocol.warmup)
    prepare.add_argument("--runs", type=int, default=Protocol.runs)
    prepare.add_argument("--repeats", type=int, default=Protocol.repeats)
    prepare.add_argument("--min-gain", type=float, default=Protocol.min_gain)
    prepare.add_argument(
        "--graph-min-gain", type=float, default=Protocol.graph_min_gain, help="minimum weighted graph improvement"
    )
    prepare.add_argument(
        "--graph-max-regression", type=float, default=Protocol.graph_max_regression, help="per-order slowdown allowance"
    )
    prepare.add_argument("--graph-weights", help="JSON weight for every graph bucket, zero for guard-only buckets")
    prepare.add_argument("--allow-native-mismatch", action="store_true", help="exclude inaccurate HMCC comparisons")
    prepare.add_argument(
        "--timeout-s", type=int, default=Protocol.timeout_s, help="device execution timeout in seconds"
    )
    bench = actions.add_parser("bench", parents=[common], help="run a prepared comparison on the declared SSH host")
    bench.add_argument("benchmark")
    bench.add_argument("--device", required=True)
    bench.add_argument("--python", default="python3", help="Python on the device")
    bench.add_argument("--runtime", help="TCIM Lite directory on the device")
    bench.add_argument("--cpu", type=int)
    select = actions.add_parser("select", parents=[common], help="validate and score a portable measurement")
    select.add_argument("benchmark")
    select.add_argument("report", type=Path)
    qualify = actions.add_parser("qualify", parents=[common], help="verify a candidate in the model graph")
    qualify.add_argument("benchmark")
    qualify.add_argument("report", type=Path)
    qualify.add_argument("graph", type=Path, help="paired graph evidence from a trusted model runner")
    return parser


def _run(args: argparse.Namespace) -> dict:
    root = args.work_dir
    if args.action == "diff":
        return _trial(root, args.base).diff(_trial(root, args.candidate))
    if args.action == "replay":
        return _trial(root, args.trial).replay(isim_lib=args.isim_lib).report()
    if args.action in ("bench", "select", "qualify"):
        bench = _benchmark(root, args.benchmark)
        if args.action == "bench":
            return bench.run(args.device, python=args.python, runtime=args.runtime, cpu=args.cpu)
        report = json.loads(args.report.read_bytes())
        if args.action == "qualify":
            return bench.qualify(report, json.loads(args.graph.read_bytes()))
        return bench.record(report)

    study = _study(args.study)
    if args.action == "inspect":
        return study.inspect()
    if args.action == "plan":
        op = study.plan(_proposal(args))
        result = dict(status="planned", plan=describe(op))
        if args.execution:
            execution = op.execution if isinstance(op, KernelOp) else None
            result["execution"] = execution.describe() if execution is not None else None
        return result
    if args.action == "resume":
        return study.resume(root, budget=args.budget, debug=args.debug)
    if args.action == "prepare":
        protocol = Protocol(
            target=args.target,
            frequency_hz=args.frequency_hz,
            warmup=args.warmup,
            runs=args.runs,
            repeats=args.repeats,
            min_gain=args.min_gain,
            graph_min_gain=args.graph_min_gain,
            graph_max_regression=args.graph_max_regression,
            graph_weights=_json(args.graph_weights) if args.graph_weights else None,
            require_native_accuracy=not args.allow_native_mismatch,
            timeout_s=args.timeout_s,
        )
        package = study.prepare(
            [_trial(root, item) for item in args.trials],
            protocol,
            component=args.component,
            weight_keys=_json(args.weight_keys) if args.weight_keys else None,
        )
        return dict(benchmark_id=package.benchmark_id, path=str(package.path), protocol=protocol.describe())

    options = SimOptions(debug=args.debug, timeout_ms=args.timeout_ms, check_sm_hazard=args.check_sm_hazard)
    if args.action == "check":
        return study.check(_proposal(args), directory=root, options=options, trace=not args.no_trace).report()
    proposals = None
    if args.resume:
        pending = study.resume(root, budget=args.budget, debug=args.debug)
        proposals = [Proposal(**row) for row in pending["proposals"]]
    elif args.proposals:
        proposals = [Proposal(**row) for row in _json(args.proposals)]
    trials = study.sweep(proposals, directory=root, options=options, trace=not args.no_trace, budget=args.budget)
    return dict(trials=[trial.report() for trial in trials])


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            result = _run(args)
    except Exception as exc:
        result = rejection(exc, args.action)
        print(json.dumps(result, allow_nan=False))
        return 1
    print(json.dumps(result, allow_nan=False))
    if args.action in ("check", "replay"):
        return int(result["status"] != "isim_ok")
    if args.action in ("bench", "select", "qualify"):
        return int(result["status"] in ("accuracy_failed", "graph_accuracy_failed"))
    if args.action == "sweep" and result["trials"]:
        return int(not any(t["status"] == "isim_ok" for t in result["trials"]))
    return 0
