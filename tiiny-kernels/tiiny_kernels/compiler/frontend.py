"""Parse the statically checked subset of the Python kernel language."""

import ast
import inspect
import operator
import textwrap
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from types import FunctionType
from typing import Never

from .. import language


@dataclass(frozen=True)
class Expr:
    """One immutable SSA instruction. Argument indices point to earlier instructions."""

    op: str
    args: tuple[int, ...] = ()
    value: float | int | None = None
    line: int | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Program:
    """Tensor parameters, immutable SSA instructions and result indices in declaration order."""

    names: tuple[str, ...]
    nodes: tuple[Expr, ...]
    results: tuple[int, ...]

    def live(self, outputs: Iterable[int] | None = None, *, stop: Collection[int] = ()) -> list[int]:
        """Instructions in dependency order for one phase of a fused kernel."""
        pending = list(self.results if outputs is None else outputs)
        live = set()
        while pending:
            index = pending.pop()
            if index not in live and index not in stop:
                live.add(index)
                pending.extend(self.nodes[index].args)
        return sorted(live)


_BINARY = {
    ast.Add: ("add", operator.add),
    ast.Sub: ("sub", operator.sub),
    ast.Mult: ("mul", operator.mul),
    ast.Div: ("div", operator.truediv),
}
_UNARY = {"exp", "relu", "sigmoid", "silu", "gelu", "tanh", "abs", "sqrt", "rsqrt", "sum", "mean", "max", "softmax"}
_NORMS = {"rms_norm": 2, "layer_norm": 3, "residual_rms_norm": 3}
REDUCTIONS = frozenset({"sum", "mean", "max", "dot"})
ROW_OPS = REDUCTIONS.union(_NORMS, {"softmax"})


class Parser:
    """Read a kernel definition and build its program without executing the function."""

    def __init__(self, fn: FunctionType) -> None:
        self.fn = fn
        self.filename = inspect.getsourcefile(fn)
        closure_vars = inspect.getclosurevars(fn)
        self.nonlocals = closure_vars.nonlocals
        self.globals = closure_vars.globals
        self.nodes: list[Expr] = []
        self.indices: dict[Expr, int] = {}
        self.env: dict[str, int] = {}

    def error(self, node: ast.expr | ast.stmt, message: str) -> Never:
        raise ValueError(f"{self.filename}:{self.line + node.lineno - 1}:{node.col_offset + 1}: {message}")

    def emit(self, op: str, *args: int, value: float | int | None = None, at: ast.expr | None = None) -> int:
        expr = Expr(op, args, value, self.line + at.lineno - 1 if at else None)
        if expr not in self.indices:
            self.indices[expr] = len(self.nodes)
            self.nodes.append(expr)
        return self.indices[expr]

    def parse(self) -> Program:
        try:
            lines, self.line = inspect.getsourcelines(self.fn)
        except (OSError, TypeError) as exc:
            raise ValueError("kernel source is unavailable. Define the kernel in a Python source file") from exc
        node = ast.parse(textwrap.dedent("".join(lines))).body[0]
        sig = inspect.signature(self.fn)
        if not 1 <= len(sig.parameters) <= 6 or any(
            p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) or p.default is not p.empty
            for p in sig.parameters.values()
        ):
            self.error(node, "expected one to six positional tensor parameters without defaults")
        for i, name in enumerate(sig.parameters):
            self.env[name] = self.emit("input", value=i)
        if not isinstance(node, ast.FunctionDef) or not isinstance(node.body[-1], ast.Return):
            self.error(node, "expected a function ending with return")
        for i, stmt in enumerate(node.body[:-1]):
            if (
                i == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                self.env[stmt.targets[0].id] = self.lower(stmt.value)
            else:
                self.error(stmt, "use local assignments and one final return")
        result = node.body[-1].value
        if result is None or (isinstance(result, ast.Tuple) and not 1 <= len(result.elts) <= 4):
            self.error(node.body[-1], "expected one to four tensor results")
        outputs = result.elts if isinstance(result, ast.Tuple) else [result]
        results = tuple(self.lower(value) for value in outputs)
        program = Program(tuple(sig.parameters), tuple(self.nodes), results)
        for expr, index in zip(outputs, results, strict=True):
            if not any(i < len(sig.parameters) for i in program.live((index,))):
                self.error(expr, "each result must depend on a tensor parameter")
        return program

    def number(self, node: ast.expr) -> int | float | None:
        """Fold scalar Python arithmetic before FP16 vector or FP32 row lowering."""
        value = None
        if isinstance(node, ast.Constant):
            value = node.value
        elif isinstance(node, ast.Name):
            if node.id in self.env:
                expr = self.nodes[self.env[node.id]]
                return expr.value if expr.op == "splat" else None
            if node.id in self.nonlocals:
                value = self.nonlocals[node.id]
            else:
                value = self.globals.get(node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self.number(node.operand)
            return -operand if operand is not None else None
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left = self.number(node.left)
            right = self.number(node.right)
            if left is None or right is None:
                return None
            try:
                return _BINARY[type(node.op)][1](left, right)
            except (ZeroDivisionError, OverflowError) as exc:
                self.error(node, f"invalid constant expression: {exc}")
        return value if type(value) is int or type(value) is float else None

    def lower(self, node: ast.expr) -> int:
        if isinstance(node, ast.Name) and node.id in self.env:
            return self.env[node.id]
        number = self.number(node)
        if number is not None:
            if not abs(number) <= 65504:
                self.error(node, "expected a finite scalar in the FP16 range")
            return self.emit("splat", value=float(number))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.emit("sub", self.emit("splat", value=0.0), self.lower(node.operand), at=node)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return self.emit(_BINARY[type(node.op)][0], self.lower(node.left), self.lower(node.right), at=node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            obj = node.func.value
            if isinstance(obj, ast.Name) and obj.id not in self.env:
                if self.nonlocals.get(obj.id, self.fn.__globals__.get(obj.id)) is language:
                    return self.intrinsic(node)
        self.error(node, f"unsupported kernel expression: {ast.unparse(node)}")

    def intrinsic(self, node: ast.Call) -> int:
        if not isinstance(node.func, ast.Attribute):
            self.error(node, "expected a language intrinsic")
        name = node.func.attr
        if name in _NORMS:
            count = _NORMS[name]
            operands, extra = node.args[:count], node.args[count:]
            if len(node.keywords) == 1 and node.keywords[0].arg == "eps":
                extra.append(node.keywords[0].value)
            elif node.keywords:
                self.error(node, "only eps may be passed by keyword")
            if len(operands) != count or len(extra) > 1:
                self.error(node, f"{name} expects {count} tensors and optional eps")
            eps = 1e-6
            if extra:
                value = self.number(extra[0])
                if value is None or not 1e-30 <= value <= 1:
                    self.error(node, "eps must be a finite constant in [1e-30, 1]")
                eps = float(value)
            return self.emit(name, *(self.lower(arg) for arg in operands), value=eps, at=node)
        if not node.keywords:
            if name in ("minimum", "maximum", "linear", "dot") and len(node.args) == 2:
                return self.emit(name, *(self.lower(a) for a in node.args), at=node)
            if name in _UNARY and len(node.args) == 1:
                x = self.lower(node.args[0])
                if name == "relu":
                    return self.emit("maximum", x, self.emit("splat", value=0.0, at=node), at=node)
                return self.emit(name, x, at=node)
        self.error(node, f"unsupported intrinsic or signature: {ast.unparse(node)}")
