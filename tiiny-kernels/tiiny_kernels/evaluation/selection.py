"""Apply a predeclared decision rule to complete, comparable ASIC measurements."""

import math
from statistics import median, quantiles

from ..testing import cosine_l2_passes
from .benchmark import Protocol
from .storage import digest, key


class AccuracyError(ValueError):
    """A measured output violated the same contract used for ISIM."""

    def __init__(self, variant: str, case: str, output: str, metrics: dict):
        super().__init__(f"{variant} failed the accuracy contract for {case}.{output}")
        self.diagnostic = dict(
            code="OUTPUT_MISMATCH", variant=variant, case=case, output=output, metrics=metrics, message=str(self)
        )


def _numerics(
    metrics: list[dict],
    expected: dict,
    contract: dict,
    variant: str,
    case: str,
    failures: list[dict] | None = None,
) -> tuple[str, ...]:
    if not isinstance(metrics, list) or len(metrics) != len(contract["outputs"]):
        raise ValueError("missing output metrics")
    hashes = []
    rule = contract["accuracy"]
    for i, output in enumerate(metrics):
        result = key(output["sha256"])
        bitwise = result == expected[f"output{i}"]
        hashes.append(result)
        if type(output.get("passed")) is not bool:
            raise ValueError("missing accuracy verdict")
        if not output["passed"]:
            error = AccuracyError(variant, case, contract["outputs"][i]["name"], output)
            if failures is None:
                raise error
            nonfinite = output.get("nonfinite", 0)
            if bitwise or type(nonfinite) is not int or nonfinite < 0:
                raise ValueError("inconsistent mismatch evidence")
            if rule["kind"] != "CosineL2":
                count = output.get("mismatches")
                if type(count) is not int or count <= 0 or nonfinite > count:
                    raise ValueError("inconsistent mismatch evidence")
            failures.append(error.diagnostic)
            if nonfinite:
                continue
        elif output.get("nonfinite") or output.get("mismatches"):
            raise ValueError("inconsistent accuracy verdict")
        if output["bitwise"] is not bitwise:
            raise ValueError("output checksum disagrees with reported accuracy")
        if output["passed"] and rule["kind"] == "Bitwise" and not bitwise:
            raise ValueError("expected bitwise equality")
        for field in ("cosine", "max_abs", "relative_l2"):
            value = output[field]
            if value is None and field == "relative_l2":
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid numerical evidence")
            if field == "cosine" and abs(value) > 1 + 1e-12:
                raise ValueError("invalid cosine")
            if field != "cosine" and (value < 0 or (bitwise and value != 0)):
                raise ValueError("inconsistent numerical error")
        if rule["kind"] == "CosineL2" and output["passed"] != cosine_l2_passes(output, rule):
            raise ValueError("inconsistent CosineL2 verdict")
    return tuple(hashes)


def _spread(samples: list[float], runs: int) -> tuple[float, float]:
    if not isinstance(samples, list) or len(samples) != runs:
        raise ValueError("unbalanced sample counts")
    if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in samples):
        raise ValueError("expected positive finite timings")
    p50 = median(samples)
    return p50, median(abs(t - p50) for t in samples)


def clears_threshold(base: dict, candidate: dict, min_gain: float) -> bool:
    """Require an improvement larger than the policy floor and both median absolute deviations."""
    limit = min(base["p50_ms"] * (1 - min_gain), base["p50_ms"] - max(base["mad_ms"], candidate["mad_ms"]))
    return candidate["p50_ms"] < limit


def review(doc: dict, report: dict, expected: dict) -> dict:
    """Use raw timings for every load order. Recompute percentiles instead of trusting summaries."""
    protocol = Protocol(**doc["protocol"])
    if (
        report.get("benchmark_id") != digest(doc)
        or report.get("target") != protocol.target
        or report.get("frequency_hz") != protocol.frequency_hz
        or report.get("protocol") != doc["protocol"]
        or not report.get("runtime")
        or not report.get("host")
    ):
        raise ValueError("benchmark identity, protocol or target mismatch")
    contract = doc["contract"]
    samples = contract["samples"]
    labels = doc["order"]
    if "current" not in labels or len(set(labels)) != len(labels) or set(labels) != set(doc["variants"]):
        raise ValueError("invalid benchmark variants")
    native_failures = []

    def validate(name: str, case: str, values: list[dict]) -> tuple[str, ...]:
        failures = native_failures if name == "native" and not protocol.require_native_accuracy else None
        return _numerics(values, expected[case], contract, name, case, failures)

    orders = {(r, reverse) for r in range(protocol.repeats) for reverse in (False, True)}
    measured = {name: [] for name in labels}
    outputs = {}
    rows = []
    for order in report["orders"]:
        repeat, reverse = order["repeat"], order["reverse"]
        if type(repeat) is not int or type(reverse) is not bool or (repeat, reverse) not in orders:
            raise ValueError("unexpected or duplicate measurement order")
        orders.remove((repeat, reverse))
        if set(order["ms"]) != set(labels) or set(order["reference"]) != set(labels):
            raise ValueError("missing benchmark variant")
        row = {}
        for name in labels:
            values = validate(name, samples[0], order["reference"][name])
            if outputs.setdefault(name, values) != values:
                raise ValueError(f"non-deterministic output for {name}")
            timings = order["ms"][name]
            p50, mad = _spread(timings, protocol.runs)
            row[name] = dict(p50_ms=p50, mad_ms=mad)
            measured[name].extend(timings)
        rows.append(dict(repeat=repeat, reverse=reverse, metrics=row))
    if orders or set(report["holdouts"]) != set(samples[1:]):
        raise ValueError("missing load order or holdout")
    for label, results in report["holdouts"].items():
        if set(results) != set(labels):
            raise ValueError("missing holdout variant")
        for name, values in results.items():
            validate(name, label, values)

    rows.sort(key=lambda row: (row["repeat"], row["reverse"]))
    medians = {name: median(values) for name, values in measured.items()}
    variants = {}
    eligible = []
    native_ok = "native" in labels and not native_failures
    for name in labels:
        passes = [clears_threshold(row["metrics"]["current"], row["metrics"][name], protocol.min_gain) for row in rows]
        p50 = medians[name]
        if name not in ("current", "native") and all(passes) and p50 < medians["current"] * (1 - protocol.min_gain):
            eligible.append(name)
        cuts = quantiles(measured[name], n=10, method="inclusive")
        valid = name != "native" or native_ok
        variants[name] = dict(
            **doc["variants"][name],
            samples=len(measured[name]),
            p10_ms=cuts[0],
            p50_ms=p50,
            p90_ms=cuts[-1],
            gain_vs_current=1 - p50 / medians["current"] if valid else None,
            gain_vs_hmcc=1 - p50 / medians["native"] if native_ok else None,
            cleared_orders=passes if valid else [],
        )
    if doc["schema"] == "tiiny.benchmark/1":
        # Previously archived graphs identify the winner of the original V1 rule.
        winner = "current"
        for name in eligible:
            if medians[name] < medians[winner] * (1 - protocol.min_gain):
                winner = name
    else:
        eligible.sort(key=lambda name: (medians[name], variants[name]["bundle_id"]))
        winner = eligible[0] if eligible else "current"
    # Picking a trial for graph validation does not establish superiority over every other eligible trial.
    comparisons = {
        name: [clears_threshold(row["metrics"][name], row["metrics"][winner], protocol.min_gain) for row in rows]
        for name in eligible
        if name != winner
    }
    return dict(
        schema=doc["schema"],
        benchmark_id=report["benchmark_id"],
        task_id=doc["task_id"],
        variants=variants,
        orders=rows,
        status="standalone_gain" if winner != "current" else "keep_current",
        winner=winner,
        winner_trial_id=variants[winner]["trial_id"],
        eligible=eligible,
        winner_cleared_orders_vs=comparisons,
        indistinguishable=[name for name, passed in comparisons.items() if not all(passed)],
        native_accuracy_failed=bool(native_failures),
        native_diagnostics=native_failures,
        next_action="verify_in_graph" if winner != "current" else "retain_current",
    )
