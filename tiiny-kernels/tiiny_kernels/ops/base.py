"""Named operator factories. The built-in catalog is registered by the ops package."""

from collections.abc import Callable
from typing import Any

from ..kernel_op import KernelOp


OpFactory = Callable[..., KernelOp]
_REGISTRY: dict[str, OpFactory] = {}


def register_op(name: str, factory: OpFactory) -> None:
    """Register a KernelOp class or factory returning a KernelOp instance."""
    if not callable(factory):
        raise TypeError("Operator factory must be callable")
    _REGISTRY[name] = factory


def get_op(name: str) -> OpFactory:
    """Look up a registered KernelOp class/factory by canonical name."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown operator {name!r}. Registered: {known}") from exc


def create_op(name: str, *args: Any, **kwargs: Any) -> KernelOp:
    """Instantiate a registered operator and enforce the KernelOp contract."""
    op = get_op(name)(*args, **kwargs)
    if not isinstance(op, KernelOp):
        raise TypeError(f"Operator factory {name!r} returned {type(op).__name__}, expected KernelOp")
    return op


def list_ops() -> tuple[str, ...]:
    """Return sorted canonical names of all registered KernelOp operators."""
    return tuple(sorted(_REGISTRY))
