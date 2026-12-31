"""Pair a model owner's validation results with one measured kernel and its graph baseline."""

from __future__ import annotations

from math import fsum
from statistics import median

from .benchmark import Protocol
from .selection import _spread, clears_threshold


def _weighted_order(buckets: dict, weights: dict, order: str, min_gain: float) -> dict:
    """Compare the request mix in one load order, retaining the weighted MAD of each path as a noise floor."""
    metrics = {}
    for role in ("current", "candidate"):
        metrics[role] = {
            key: fsum(weight * buckets[name]["orders"][order][role][key] for name, weight in weights.items())
            for key in ("p50_ms", "mad_ms")
        }
    base, candidate = metrics["current"], metrics["candidate"]
    return dict(
        current_ms=base["p50_ms"],
        candidate_ms=candidate["p50_ms"],
        gain_vs_current=1 - candidate["p50_ms"] / base["p50_ms"],
        noise_ms=max(base["mad_ms"], candidate["mad_ms"]),
        cleared=clears_threshold(base, candidate, min_gain),
    )


def qualify(decision: dict, protocol: dict, graph: dict) -> dict:
    """A model runner owns its acceptance criteria. The optimizer owns the timing comparison."""
    if decision["status"] != "standalone_gain":
        raise ValueError("qualification requires a standalone candidate")
    candidate = decision["variants"][decision["winner"]]
    if (
        graph.get("schema") != "tiiny.graph/1"
        or graph.get("trial_id") != candidate["trial_id"]
        or graph.get("bundle_id") != candidate["bundle_id"]
        or graph.get("target") != protocol["target"]
        or graph.get("frequency_hz") != protocol["frequency_hz"]
        or not graph.get("model")
    ):
        raise ValueError("graph trial, bundle or device differs from the selected candidate")
    checks = graph["checks"]
    if not checks or any(type(item["passed"]) is not bool for item in checks.values()):
        raise ValueError("missing model accuracy checks")
    failed = [name for name, check in checks.items() if not check["passed"]]
    if not graph["buckets"] or type(graph["runs"]) is not int or graph["runs"] < 8:
        raise ValueError("expected model buckets with at least eight timed runs per order")
    policy = Protocol(**protocol)
    legacy = decision.get("schema") == "tiiny.benchmark/1"
    min_gain = policy.min_gain if legacy else policy.graph_min_gain
    weights = policy.graph_weights or dict.fromkeys(graph["buckets"], 1.0)
    if set(weights) != set(graph["buckets"]):
        raise ValueError("graph buckets must match the declared graph weights, including zero-weight buckets")
    scale = max(weights.values())
    total = fsum(w / scale for w in weights.values())
    weights = {name: weight / scale / total for name, weight in weights.items()}
    results = {}
    regressions = []
    for name, orders in graph["buckets"].items():
        if set(orders) != {"forward", "reverse"}:
            raise ValueError(f"{name} requires both graph load orders")
        evidence = {}
        combined = {"current": [], "candidate": []}
        for order in ("forward", "reverse"):
            samples = orders[order]
            metrics = {}
            for role in combined:
                p50, mad = _spread(samples[role], graph["runs"])
                metrics[role] = dict(p50_ms=p50, mad_ms=mad)
                combined[role].extend(samples[role])
            base, candidate_metrics = metrics["current"], metrics["candidate"]
            allowance = max(policy.graph_max_regression * base["p50_ms"], base["mad_ms"], candidate_metrics["mad_ms"])
            regression = candidate_metrics["p50_ms"] > base["p50_ms"] + allowance
            if regression:
                regressions.append(dict(bucket=name, order=order))
            evidence[order] = dict(
                **metrics,
                slowdown_limit_ms=allowance,
                regression=regression,
                cleared=clears_threshold(base, candidate_metrics, min_gain),
            )
        current, proposed = median(combined["current"]), median(combined["candidate"])
        results[name] = dict(
            current_ms=current,
            candidate_ms=proposed,
            gain_vs_current=1 - proposed / current,
            cleared_orders=[m["cleared"] for m in evidence.values()],
            orders=evidence,
        )
    weighted = {order: _weighted_order(results, weights, order, min_gain) for order in ("forward", "reverse")}
    if legacy:
        gain_met = all(all(row["cleared_orders"]) for row in results.values())
    else:
        gain_met = all(row["cleared"] for row in weighted.values())
    passes = not failed and not regressions and gain_met
    return dict(
        status="graph_accuracy_failed" if failed else "graph_gain" if passes else "keep_current",
        model=graph["model"],
        trial_id=candidate["trial_id"],
        native_accuracy_failed=decision.get("native_accuracy_failed", False),
        failed_checks=failed,
        buckets=results,
        graph_min_gain=min_gain,
        graph_max_regression=policy.graph_max_regression,
        weights=weights,
        weighted_orders=weighted,
        gain_met=gain_met,
        regressions=regressions,
        rule="all_buckets" if legacy else "weighted",
        next_action="review_graph_change" if passes else "retain_current",
    )
