"""Dual-track Craft compile policy (native HMCC vs optimized tiiny-kernels) with layout coupling checks.

Normal exports choose a single switch: ``CompilePolicy.native()`` or ``CompilePolicy.optimized()``.
Optional ``disable`` / ``replace`` knobs exist purely for internal bring-up, ablation, and DSL trials.
This module never imports ``tiiny_kernels`` or ``tiiny_ir`` eagerly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal


if TYPE_CHECKING:
    from tiiny_kernels import Kernel
    from tiiny_kernels.ops import KernelOp
    from tiiny_kernels.xh2.weights import WeightLayout


PolicyMode = Literal["native", "optimized"]
Backend = Literal["hmcc", "tk"]


class PolicyConflictError(ValueError):
    """Raised when compile-policy declarations or overrides contradict layout dependencies."""


@dataclass(frozen=True)
class KernelCandidate:
    """One declarative tiiny-kernels substitution candidate owned by a Craft pipeline."""

    key: str
    component: str
    supported: bool
    op_factory: Callable[[], KernelOp | Kernel] | None = None
    reason: str = ""
    requires: tuple[str, ...] = ()
    layout_group: str | None = None
    # None keeps a plain binding. An empty tuple requests only the packing layouts.
    graph_flags: tuple[str, ...] | None = None
    # Only the selecting parent checks target geometry. Workers restore its frozen decision.
    support_check: Callable[[], str | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"KernelCandidate.key must be a nonempty string, got {self.key!r}")
        if not isinstance(self.component, str) or not self.component:
            raise ValueError(f"KernelCandidate.component must be a nonempty string, got {self.component!r}")
        if type(self.supported) is not bool:
            raise TypeError(f"KernelCandidate.supported must be a bool, got {self.supported!r}")
        if self.supported and self.op_factory is None:
            raise ValueError(f"KernelCandidate {self.key!r} is supported=True but missing op_factory")
        if self.op_factory is not None and not callable(self.op_factory):
            raise TypeError(f"KernelCandidate {self.key!r}: op_factory must be callable")
        if self.support_check is not None and not callable(self.support_check):
            raise TypeError(f"KernelCandidate {self.key!r}: support_check must be callable")
        if self.layout_group is not None and (not isinstance(self.layout_group, str) or not self.layout_group):
            raise ValueError(f"KernelCandidate {self.key!r}: layout_group must be None or a nonempty string")
        if self.graph_flags is not None:
            if not isinstance(self.graph_flags, tuple) or any(
                not isinstance(name, str) or not name.isidentifier() for name in self.graph_flags
            ):
                raise ValueError(f"KernelCandidate {self.key!r}: expected a tuple of graph flag names")
        object.__setattr__(self, "requires", tuple(self.requires))


@dataclass(frozen=True)
class CompilePolicy:
    """Two-track Craft compilation policy: pure native HMCC or optimized tiiny-kernels."""

    mode: PolicyMode = "native"
    disable: tuple[str, ...] = ()
    replace: Mapping[str, KernelOp | Kernel] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("native", "optimized"):
            raise ValueError(f"CompilePolicy.mode must be 'native' or 'optimized', got {self.mode!r}")
        disable = tuple(dict.fromkeys(self.disable))
        if any(not isinstance(item, str) or not item for item in disable):
            raise ValueError("CompilePolicy.disable entries must be nonempty strings")
        replace_map = dict(self.replace)
        if any(not isinstance(k, str) or not k for k in replace_map):
            raise ValueError("CompilePolicy.replace keys must be nonempty strings")
        if self.mode == "native" and (disable or replace_map):
            raise ValueError("CompilePolicy.native() does not accept disable or replace overrides")
        overlap = sorted(set(disable).intersection(replace_map))
        if overlap:
            raise PolicyConflictError(f"CompilePolicy cannot both disable and replace: {overlap}")
        object.__setattr__(self, "disable", disable)
        object.__setattr__(self, "replace", replace_map)

    @classmethod
    def native(cls) -> CompilePolicy:
        """Pure Craft / HMCC compilation with zero tiiny-kernels compilation."""
        return cls(mode="native")

    @classmethod
    def optimized(
        cls,
        *,
        disable: Iterable[str] = (),
        replace: Mapping[str, KernelOp | Kernel] | None = None,
    ) -> CompilePolicy:
        """Enable all supported tiiny-kernels candidates with optional debug disable/replace."""
        return cls(mode="optimized", disable=tuple(disable), replace=dict(replace or {}))

    @classmethod
    def from_flag(cls, use_tiiny_kernels: bool) -> CompilePolicy:
        """Map the single boolean export switch to the matching policy track."""
        return cls.optimized() if use_tiiny_kernels else cls.native()


@dataclass(frozen=True)
class RouteDecision:
    """Auditable backend selection for one declared candidate."""

    key: str
    component: str
    backend: Backend
    reason: str
    replaced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "component": self.component,
            "backend": self.backend,
            "reason": self.reason,
            "replaced": self.replaced,
        }


@dataclass(frozen=True)
class ResolvedKernelBinding:
    """Frozen, JSON-serializable binding tying a logical key to the parent-resolved backend and archive."""

    key: str
    component: str
    backend: Backend
    reason: str
    bundle_dir: str | None = None
    bundle_digest: str | None = None
    recipe_sha256: str | None = None
    kernel_name: str | None = None
    weight_layouts: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    replaced: bool = False
    packed_layouts: tuple[tuple[str, WeightLayout], ...] = ()
    graph_flags: tuple[tuple[str, bool], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"ResolvedKernelBinding.key must be a nonempty string, got {self.key!r}")
        if not isinstance(self.component, str) or not self.component:
            raise ValueError(f"ResolvedKernelBinding.component must be a nonempty string, got {self.component!r}")
        if self.backend not in ("hmcc", "tk"):
            raise ValueError(f"ResolvedKernelBinding.backend must be 'hmcc' or 'tk', got {self.backend!r}")
        if self.backend == "tk" and (not isinstance(self.bundle_dir, str) or not self.bundle_dir):
            raise ValueError(f"ResolvedKernelBinding {self.key!r} with backend='tk' requires bundle_dir")
        if self.backend == "hmcc" and self.bundle_dir is not None:
            raise ValueError(f"ResolvedKernelBinding {self.key!r} with backend='hmcc' must not have bundle_dir")
        object.__setattr__(
            self,
            "weight_layouts",
            MappingProxyType({str(k): str(v) for k, v in self.weight_layouts.items()}),
        )
        if self.packed_layouts and {k: layout.fingerprint for k, layout in self.packed_layouts} != self.weight_layouts:
            raise ValueError(f"Packed weight layout mismatch for {self.key!r}")
        if any(type(value) is not bool for _, value in self.graph_flags):
            raise ValueError(f"Expected boolean graph flags for {self.key!r}")

    def to_dict(self) -> dict[str, Any]:
        result = {
            "key": self.key,
            "component": self.component,
            "backend": self.backend,
            "reason": self.reason,
            "bundle_dir": self.bundle_dir,
            "bundle_digest": self.bundle_digest,
            "recipe_sha256": self.recipe_sha256,
            "kernel_name": self.kernel_name,
            "weight_layouts": dict(self.weight_layouts),
            "replaced": self.replaced,
        }
        if self.packed_layouts:
            result["packed_layouts"] = {name: layout.to_dict() for name, layout in self.packed_layouts}
        if self.graph_flags:
            result["graph_flags"] = dict(self.graph_flags)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResolvedKernelBinding:
        if not isinstance(data, Mapping):
            raise TypeError(f"ResolvedKernelBinding.from_dict expects a mapping, got {type(data).__name__}")
        raw_layouts = data.get("weight_layouts") or {}
        if not isinstance(raw_layouts, Mapping):
            raise ValueError("ResolvedKernelBinding.weight_layouts must be a mapping")
        packed = data.get("packed_layouts", {})
        flags = data.get("graph_flags", {})
        if not isinstance(packed, Mapping) or not isinstance(flags, Mapping):
            raise ValueError("Expected mappings for packed_layouts and graph_flags")
        layouts = ()
        if packed:
            from tiiny_kernels.xh2.weights import WeightLayout

            layouts = tuple((k, WeightLayout.from_dict(v)) for k, v in packed.items())
        return cls(
            key=data["key"],
            component=data["component"],
            backend=data["backend"],
            reason=str(data.get("reason", "")),
            bundle_dir=data.get("bundle_dir"),
            bundle_digest=data.get("bundle_digest"),
            recipe_sha256=data.get("recipe_sha256"),
            kernel_name=data.get("kernel_name"),
            weight_layouts={str(k): str(v) for k, v in raw_layouts.items()},
            replaced=bool(data.get("replaced", False)),
            packed_layouts=layouts,
            graph_flags=tuple(flags.items()),
        )


@dataclass(frozen=True)
class ResolvedKernelPolicy:
    """Jointly validated routing outcome for a pipeline's candidates."""

    mode: PolicyMode
    decisions: dict[str, RouteDecision]
    selected_kernels: dict[str, KernelOp | Kernel]

    def uses(self, key: str) -> bool:
        """Return True when ``key`` is routed to tiiny-kernels."""
        decision = self.decisions.get(key)
        return decision is not None and decision.backend == "tk"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "decisions": {key: decision.to_dict() for key, decision in self.decisions.items()},
        }

    def summary(self) -> str:
        """Format a compact one-line-per-key routing report."""
        lines = [f"CompilePolicy(mode={self.mode})"]
        for key, decision in self.decisions.items():
            suffix = " [replaced]" if decision.replaced else ""
            lines.append(f"  {key} ({decision.component}) -> {decision.backend}{suffix}: {decision.reason}")
        return "\n".join(lines)


def _match_override(mapping: Mapping[str, Any], candidate: KernelCandidate) -> tuple[bool, Any]:
    if candidate.key in mapping:
        return True, mapping[candidate.key]
    if candidate.component in mapping:
        return True, mapping[candidate.component]
    return False, None


def _is_disabled(disable: set[str], candidate: KernelCandidate) -> bool:
    return candidate.key in disable or candidate.component in disable


def resolve_kernel_policy(
    candidates: Sequence[KernelCandidate],
    policy: CompilePolicy,
) -> ResolvedKernelPolicy:
    """Resolve candidate backends with directed ``requires`` and symmetric ``layout_group`` checks."""
    by_key: dict[str, KernelCandidate] = {}
    for candidate in candidates:
        if candidate.key in by_key:
            raise PolicyConflictError(f"Duplicate KernelCandidate key: {candidate.key!r}")
        by_key[candidate.key] = candidate

    for candidate in by_key.values():
        for req in candidate.requires:
            if req not in by_key:
                raise PolicyConflictError(f"KernelCandidate {candidate.key!r} requires unknown key {req!r}")

    # Phase 1: tentative per-candidate routing.
    decisions: dict[str, RouteDecision] = {}
    replaced_ops: dict[str, KernelOp | Kernel] = {}
    if policy.mode == "native":
        for key, candidate in by_key.items():
            decisions[key] = RouteDecision(
                key=key,
                component=candidate.component,
                backend="hmcc",
                reason="native policy",
            )
    else:
        disable_set = set(policy.disable)
        # Reject disabling and replacing the same candidate via mixed key/component selectors.
        for candidate in by_key.values():
            has_replace, _ = _match_override(policy.replace, candidate)
            if has_replace and _is_disabled(disable_set, candidate):
                raise PolicyConflictError(
                    f"CompilePolicy cannot both disable and replace candidate {candidate.key!r} "
                    f"({candidate.component!r})"
                )

        for key, candidate in by_key.items():
            has_replace, replacement = _match_override(policy.replace, candidate)
            if _is_disabled(disable_set, candidate):
                decisions[key] = RouteDecision(
                    key=key,
                    component=candidate.component,
                    backend="hmcc",
                    reason="disabled by policy",
                )
            elif has_replace:
                decisions[key] = RouteDecision(
                    key=key,
                    component=candidate.component,
                    backend="tk",
                    reason="replaced by policy",
                    replaced=True,
                )
                replaced_ops[key] = replacement
            else:
                reason = None
                if not candidate.supported:
                    reason = candidate.reason or "unsupported"
                elif candidate.support_check is not None:
                    reason = candidate.support_check()
                    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
                        raise TypeError(f"KernelCandidate {key!r}: support_check must return a reason or None")
                decisions[key] = RouteDecision(
                    key=key,
                    component=candidate.component,
                    backend="tk" if reason is None else "hmcc",
                    reason=reason or "supported",
                )

    # Phase 2: fixed-point propagation over directed `requires` and symmetric `layout_group`.
    groups: dict[str, list[str]] = {}
    for key, candidate in by_key.items():
        if candidate.layout_group is not None:
            groups.setdefault(candidate.layout_group, []).append(key)

    changed = True
    while changed:
        changed = False
        for key, candidate in by_key.items():
            decision = decisions[key]
            if decision.backend != "tk":
                continue
            for req in candidate.requires:
                req_decision = decisions[req]
                if req_decision.backend == "hmcc":
                    if decision.replaced:
                        raise PolicyConflictError(
                            f"Replaced candidate {key!r} requires {req!r}, "
                            f"which fell back to hmcc ({req_decision.reason})"
                        )
                    decisions[key] = RouteDecision(
                        key=key,
                        component=candidate.component,
                        backend="hmcc",
                        reason=f"cascade: required {req} fell back to hmcc ({req_decision.reason})",
                    )
                    changed = True
                    break
            if decisions[key].backend != "tk" or candidate.layout_group is None:
                continue
            for peer in groups[candidate.layout_group]:
                if peer == key:
                    continue
                peer_decision = decisions[peer]
                if peer_decision.backend == "hmcc":
                    if decision.replaced:
                        raise PolicyConflictError(
                            f"Replaced candidate {key!r} shares layout_group {candidate.layout_group!r} "
                            f"with {peer!r}, which fell back to hmcc ({peer_decision.reason})"
                        )
                    decisions[key] = RouteDecision(
                        key=key,
                        component=candidate.component,
                        backend="hmcc",
                        reason=(
                            f"cascade: layout_group {candidate.layout_group} peer {peer} "
                            f"fell back to hmcc ({peer_decision.reason})"
                        ),
                    )
                    changed = True
                    break

    # Phase 3: materialize selected KernelOps / Kernels without swallowing factory errors.
    selected_kernels: dict[str, KernelOp | Kernel] = {}
    if policy.mode != "native":
        for key, decision in decisions.items():
            if decision.backend != "tk":
                continue
            if key in replaced_ops:
                selected_kernels[key] = replaced_ops[key]
            else:
                factory = by_key[key].op_factory
                assert factory is not None
                selected_kernels[key] = factory()

    return ResolvedKernelPolicy(mode=policy.mode, decisions=decisions, selected_kernels=selected_kernels)
