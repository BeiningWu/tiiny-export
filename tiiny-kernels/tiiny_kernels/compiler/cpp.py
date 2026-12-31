"""Render XH2 C++ templates and preserve the DSL node attached to each generated statement."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template
from textwrap import dedent

from ..recipe import Kernel
from ..spec import KernelSpec, KernelSpecV2
from .frontend import Program


Line = tuple[str, int | None]  # C++ statement and optional DSL node index.
Block = tuple[Line, ...]


def statement(text: str, *, node: int | None = None) -> Block:
    if "\n" in text or "\r" in text:
        raise ValueError("use a template block for multiline C++ so each source line can be mapped")
    return ((text, node),)


@lru_cache(maxsize=64)
def _parse(pattern: str) -> tuple[Template | str, ...]:
    """Reuse literal lines and template fields across specializations."""
    rows = dedent(pattern).strip("\n").splitlines()
    return tuple(Template(row) if "$" in row else row for row in rows)


def template(pattern: str, **fields: str | int | Block) -> Block:
    """Substitute inline values and indent whole-line $blocks, including their node annotations."""
    values = {name: value for name, value in fields.items() if not isinstance(value, tuple)}
    blocks = {f"${name}": value for name, value in fields.items() if isinstance(value, tuple)}
    lines = []
    for row in _parse(pattern):
        if isinstance(row, str):
            lines.append((row, None))
            continue
        slot = row.template.lstrip()
        if slot in blocks:
            indent = row.template.removesuffix(slot)
            for text, node in blocks[slot]:
                lines.append((indent + text if text else "", node))
        else:
            lines.extend(statement(row.substitute(values)))
    return tuple(lines)


def render(entry: Block) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Resolve expression locations after all template blocks have been composed."""
    source = "\n".join(text for text, _ in entry) + "\n"
    locations = tuple((i, node) for i, (_, node) in enumerate(entry, 1) if node is not None)
    return source, locations


@dataclass(frozen=True)
class KernelSource:
    """One RV0 entry. Resolve line numbers only after composing all nested templates."""

    header: str
    body: Block

    def recipe(self, spec: KernelSpec | KernelSpecV2, kind: str, variant: str, lut: Path | bytes | None) -> Kernel:
        entry = template(
            """
            #include <tiiny/$header>

            TK_KERNEL() {
                $body
            }
            """,
            header=self.header,
            body=self.body,
        )
        source, locations = render(entry)
        return Kernel.from_spec(
            spec, source, op_kind=kind, variant=variant, lut=lut, rv0_safe=True, source_map=locations
        )


def vector_loop(span: int | str, body: Block) -> Block:
    """Visit one 32-lane FP16 vector per iteration. The span and offset are in bytes."""
    return template(
        """
        for (size_t offset = 0; offset < $span; offset += 64) {
            $body
        }
        """,
        span=span,
        body=body,
    )


def fill_bank(span: int | str, bank: str, compute: Block, result: int) -> Block:
    """Materialize a vector expression for a subsequent in-place lookup or row operation."""
    return vector_loop(span, compute + statement(f"tiiny::vec::write({bank} + offset, v{result});"))


def vectors(
    program: Program,
    outputs: Sequence[int],
    *,
    load_inputs: bool = False,
    available: Collection[int] = (),
    slot_map: Mapping[int, int] | None = None,
    row_scalars: Collection[int] = (),
) -> Block:
    """Declare live vector expressions in dependency order, skipping values already in registers."""
    lines = []
    for index in program.live(outputs, stop=available):
        expr = program.nodes[index]
        if expr.op == "input":
            if not load_inputs:
                continue
            slot = index if slot_map is None else slot_map[index]
            if index in row_scalars:
                # Keep the vector in this scope, especially inside noinline row reductions.
                scalar = f"tiiny::vec::lane(tiiny::vec::read({slot} * tiiny::bank_bytes), 0)"
                value = f"tiiny::vec::splat({scalar})"
            else:
                value = f"tiiny::vec::read({slot} * tiiny::bank_bytes + offset)"
        else:
            args = f"{expr.value}f" if expr.op == "splat" else ", ".join(f"v{arg}" for arg in expr.args)
            value = f"tiiny::vec::{expr.op}({args})"
        lines.append((f"const tiiny::vec::Half v{index} = {value};", index))
    return tuple(lines)
