"""Multi-translation-unit kernel build recipes."""

from __future__ import annotations

import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from .spec import KernelSpec, KernelSpecV2, Port, _writable_inputs


if TYPE_CHECKING:
    import numpy as np
    import tiiny_ir as tir

    from .xh2.execution import ExecutionPlan
    from .xh2.resources import SmLayout


def normalize_generated_header_name(name: str) -> str:
    """Validate and return a canonical relative POSIX path for a generated header."""
    if (
        not isinstance(name, str)
        or not name
        or name.startswith("/")
        or name.endswith("/")
        or "\\" in name
        or "\x00" in name
        or "\n" in name
        or "\r" in name
    ):
        raise ValueError(f"Invalid generated header filename: {name!r}")
    norm = posixpath.normpath(name)
    if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/"):
        raise ValueError(f"Invalid generated header filename: {name!r}")
    if norm != name:
        raise ValueError(f"Generated header path must be canonical relative POSIX path: {name!r}")
    # Tiiny IR opens this log in the compilation directory before launching HDPL.
    if name.partition("/")[0] == "build.log":
        raise ValueError(f"Generated header {name!r} collides with the compiler build.log")
    return norm


def _normalize_generated_headers(
    headers: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    source: str | None = None,
) -> tuple[tuple[str, str], ...]:
    items = headers.items() if isinstance(headers, Mapping) else headers
    merged: dict[str, str] = {}
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("generated_headers entries must be (filename, content) tuples")
        raw_name, content = entry
        name = normalize_generated_header_name(raw_name)
        if not isinstance(content, str):
            raise TypeError(f"Generated header {name!r} content must be a str")
        if name in merged and merged[name] != content:
            raise ValueError(f"Conflicting generated header content for {name!r}")
        merged[name] = content
    if source is not None:
        stem = source.removesuffix(".cpp")
        reserved = {source, f"{stem}.d", f"{stem}.o", f"{stem}.device.o"}
        for name in merged:
            if name.partition("/")[0] in reserved:
                raise ValueError(f"Generated header {name!r} collides with a build artifact for {stem!r}")
    for name in merged:
        for parent in PurePosixPath(name).parents:
            if str(parent) in merged:
                raise ValueError(f"Generated header path conflict between file {str(parent)!r} and directory {name!r}")
    return tuple(sorted(merged.items()))


def _merge_generated_headers(
    *groups: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    return _normalize_generated_headers([entry for group in groups for entry in group])


@dataclass(frozen=True)
class TranslationUnit:
    """One C++ device translation unit compiled to an object file and linked into block.a."""

    name: str
    source: str
    defines: tuple[tuple[str, str], ...] = ()
    include_dirs: tuple[Path, ...] = ()
    is_entry: bool = False
    generated_headers: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.name in (".", "..")
            or "/" in self.name
            or "\\" in self.name
            or "\x00" in self.name
            or any(ch.isspace() for ch in self.name)
        ):
            raise ValueError(f"Invalid translation unit name: {self.name!r}")
        object.__setattr__(self, "defines", tuple((str(k), str(v)) for k, v in self.defines))
        object.__setattr__(self, "include_dirs", tuple(Path(p).resolve() for p in self.include_dirs))
        headers = _normalize_generated_headers(self.generated_headers, source=f"{self.name}.cpp")
        object.__setattr__(self, "generated_headers", headers)

    def define_flags(self) -> list[str]:
        """Emit the unit's definitions in declaration order."""
        return [f"-D{key}={value}" if value != "" else f"-D{key}" for key, value in self.defines]

    def include_flags(self) -> list[str]:
        """Emit the unit's ordered include search paths."""
        flags: list[str] = []
        for directory in self.include_dirs:
            flags.extend(("-I", str(directory)))
        return flags

    @classmethod
    def from_file(
        cls,
        name: str,
        path: Path,
        *,
        defines: tuple[tuple[str, str], ...] = (),
        include_dirs: tuple[Path, ...] = (),
        is_entry: bool = False,
        generated_headers: tuple[tuple[str, str], ...] = (),
    ) -> TranslationUnit:
        """Read a source file and search its directory first for local headers."""
        file_path = Path(path).resolve()
        dirs = (file_path.parent, *tuple(Path(p).resolve() for p in include_dirs))
        unique_dirs = tuple(dict.fromkeys(dirs))
        return cls(
            name=name,
            source=file_path.read_text(),
            defines=defines,
            include_dirs=unique_dirs,
            is_entry=is_entry,
            generated_headers=generated_headers,
        )


def _merge_defines(*groups: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    """Merge macro definitions in order; later groups override earlier definitions of the same key."""
    merged: dict[str, str] = {}
    for group in groups:
        for key, value in group:
            merged[key] = value
    return tuple(merged.items())


def _merge_dirs(*groups: tuple[Path, ...]) -> tuple[Path, ...]:
    """Merge include directories preserving order and removing duplicates."""
    seen: list[Path] = []
    for group in groups:
        for directory in group:
            if directory not in seen:
                seen.append(directory)
    return tuple(seen)


@dataclass(frozen=True)
class Kernel:
    """Source-backed single- or multi-TU XH2 kernel recipe. Precompiled ops only need KernelSpec."""

    name: str
    source: str
    inputs: tuple[Port, ...]
    output: Port
    dependency: Path | None = None
    lut: Path | bytes | None = None
    # Compare descriptors for equality, but hash the immutable LUT payload or path.
    lut_header: dict | None = field(default=None, hash=False)
    units: tuple[TranslationUnit, ...] = ()
    include_dirs: tuple[Path, ...] = ()
    defines: tuple[tuple[str, str], ...] = ()
    ncore: int = 2
    op_kind: str | None = None
    variant: str | None = None
    contract: KernelSpecV2 | None = None
    check_rvv: bool | None = None
    rv0_safe: bool = False
    # Generated entry line -> expression index. Diagnostics do not affect the emitted object.
    source_map: tuple[tuple[int, int], ...] = field(default=(), compare=False, repr=False)
    writable_inputs: tuple[int, ...] = ()
    generated_headers: tuple[tuple[str, str], ...] = ()
    sm_layout: SmLayout | None = field(default=None, compare=False, repr=False)
    execution: ExecutionPlan | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_spec(cls, spec: KernelSpec | KernelSpecV2, source: str, **kwargs) -> Kernel:
        """Pair a V1 or V2 contract with an entry source and optional build dependencies."""
        if not isinstance(spec, (KernelSpec, KernelSpecV2)):
            raise TypeError("from_spec expects a KernelSpec or KernelSpecV2")
        return cls(
            spec.name,
            source,
            spec.inputs,
            spec.output,
            ncore=spec.ncore,
            contract=spec if isinstance(spec, KernelSpecV2) else None,
            lut_header=spec.lut_header,
            writable_inputs=spec.writable_inputs,
            **kwargs,
        )

    def with_spec(self, spec: KernelSpec | KernelSpecV2) -> Kernel:
        """Return a copy of this recipe carrying a new V1 or V2 contract."""
        if not isinstance(spec, (KernelSpec, KernelSpecV2)):
            raise TypeError("with_spec expects a KernelSpec or KernelSpecV2")
        if not set(self.writable_inputs).issubset(spec.writable_inputs):
            raise ValueError("with_spec cannot discard existing writable_inputs")
        has_generated = bool(self.generated_headers) or any(u.generated_headers for u in self.units)
        if has_generated and replace(self.spec, name=spec.name) != spec:
            raise ValueError(
                "with_spec cannot change ABI ports, weights, workspaces or core count on a kernel "
                "with generated_headers; rebuild from the operator plan"
            )
        return replace(
            self,
            name=spec.name,
            inputs=spec.inputs,
            output=spec.output,
            ncore=spec.ncore,
            lut_header=spec.lut_header,
            contract=spec if isinstance(spec, KernelSpecV2) else None,
            writable_inputs=spec.writable_inputs,
        )

    def __post_init__(self) -> None:
        if type(self.rv0_safe) is not bool:
            raise TypeError("rv0_safe must be a bool")
        if self.sm_layout is not None:
            self.sm_layout.validate_lifetimes()
            if self.execution is not None:
                self.execution.validate_layout(self.sm_layout)
        object.__setattr__(self, "inputs", tuple(self.inputs))
        indices = _writable_inputs(self.writable_inputs, len(self.inputs))
        if self.contract is not None:
            if indices and indices != self.contract.writable_inputs:
                raise ValueError("writable_inputs disagrees with V2 contract")
            indices = self.contract.writable_inputs
        object.__setattr__(self, "writable_inputs", indices)
        object.__setattr__(self, "units", tuple(self.units))
        object.__setattr__(self, "include_dirs", tuple(Path(p).resolve() for p in self.include_dirs))
        object.__setattr__(self, "defines", tuple((str(k), str(v)) for k, v in self.defines))
        entry = next((u.name for u in self.units if u.is_entry), "entry")
        headers = _normalize_generated_headers(self.generated_headers, source=f"{entry}.cpp")
        object.__setattr__(self, "generated_headers", headers)

    @classmethod
    def from_file(
        cls,
        name: str | KernelSpec | KernelSpecV2,
        path: Path,
        inputs: tuple[Port, ...] | None = None,
        output: Port | None = None,
        *,
        dependency: Path | None = None,
        lut: Path | bytes | None = None,
        lut_header: dict | None = None,
        units: tuple[TranslationUnit, ...] = (),
        include_dirs: tuple[Path, ...] = (),
        defines: tuple[tuple[str, str], ...] = (),
        ncore: int = 2,
        op_kind: str | None = None,
        variant: str | None = None,
        check_rvv: bool | None = None,
        rv0_safe: bool = False,
        writable_inputs: tuple[int, ...] = (),
        generated_headers: tuple[tuple[str, str], ...] = (),
        sm_layout: SmLayout | None = None,
        execution: ExecutionPlan | None = None,
    ) -> Kernel:
        """Build a V1 or V2 recipe from a C++ file with local header lookup."""
        file_path = Path(path).resolve()
        dirs = tuple(dict.fromkeys((file_path.parent, *(Path(p).resolve() for p in include_dirs))))
        options = dict(
            dependency=dependency,
            lut=lut,
            units=units,
            include_dirs=dirs,
            defines=defines,
            op_kind=op_kind,
            variant=variant,
            check_rvv=check_rvv,
            rv0_safe=rv0_safe,
            generated_headers=generated_headers,
            sm_layout=sm_layout,
            execution=execution,
        )
        if isinstance(name, (KernelSpec, KernelSpecV2)):
            if inputs is not None or output is not None:
                raise ValueError("Do not pass inputs or output when providing a KernelSpec or KernelSpecV2")
            if lut_header is not None and lut_header != name.lut_header:
                raise ValueError("lut_header disagrees with spec.lut_header")
            if writable_inputs:
                raise ValueError("Declare writable_inputs in the supplied spec")
            return cls.from_spec(name, file_path.read_text(), **options)
        if inputs is None or output is None:
            raise ValueError("Kernel.from_file requires inputs and output when given a string name")
        return cls(
            name,
            file_path.read_text(),
            inputs,
            output,
            lut_header=lut_header,
            ncore=ncore,
            writable_inputs=writable_inputs,
            **options,
        )

    @property
    def spec(self) -> KernelSpec | KernelSpecV2:
        """Validate and return the graph contract without running the toolchain."""
        if self.lut is not None and not self.lut_header:
            raise ValueError("Missing LUT descriptor")
        if self.lut_header is not None and not self.lut:
            raise ValueError("Missing LUT payload")
        if self.contract is not None:
            spec = self.contract
            if (self.name, self.inputs, self.output, self.ncore) != (spec.name, spec.inputs, spec.output, spec.ncore):
                raise ValueError("V2 recipe and contract disagree")
            if self.lut_header != spec.lut_header:
                raise ValueError("V2 LUT descriptor mismatch")
            return spec
        return KernelSpec(
            self.name,
            self.inputs,
            self.output,
            self.lut_header,
            ncore=self.ncore,
            writable_inputs=self.writable_inputs,
        )

    @property
    def translation_units(self) -> tuple[TranslationUnit, ...]:
        """Return all C++ translation units in link order with unified ABI macro and include normalization."""
        port_defs = self.spec.port_defines()
        reserved = dict(port_defs)
        reserved.setdefault("TIINY_NUM_DATA_INPUTS", str(len(self.inputs)))
        reserved.setdefault("TIINY_NUM_OUTPUTS", "1")
        if not self.units:
            raw_units: tuple[TranslationUnit, ...] = (TranslationUnit(name="entry", source=self.source, is_entry=True),)
        elif self.source:
            raw_units = (TranslationUnit(name="entry", source=self.source, is_entry=True), *self.units)
        else:
            raw_units = self.units

        entries = [u for u in raw_units if u.is_entry]
        if len(entries) != 1:
            raise ValueError(f"Kernel {self.name!r} must declare exactly one entry translation unit")
        names = [u.name for u in raw_units]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate translation unit names in kernel {self.name!r}")

        normalized: list[TranslationUnit] = []
        for unit in raw_units:
            if unit.is_entry:
                # Check each layer before merging so a later override cannot hide a conflicting slot.
                for key, value in (*self.defines, *unit.defines):
                    if key in reserved and value != reserved[key]:
                        raise ValueError(
                            f"{self.name}: port macros must match the kernel contract, "
                            f"expected {key}={reserved[key]}, got {value!r}"
                        )
                defines = _merge_defines(port_defs, self.defines, unit.defines)
                generated_headers = _merge_generated_headers(self.generated_headers, unit.generated_headers)
            else:
                defines = unit.defines
                generated_headers = unit.generated_headers
            include_dirs = _merge_dirs(unit.include_dirs, self.include_dirs)
            normalized.append(
                TranslationUnit(
                    name=unit.name,
                    source=unit.source,
                    defines=defines,
                    include_dirs=include_dirs,
                    is_entry=unit.is_entry,
                    generated_headers=generated_headers,
                )
            )
        return tuple(normalized)

    def metadata(self, symbol: str) -> dict:
        """Return SDK port and model metadata for a linker symbol."""
        return self.spec.metadata(symbol)

    def key(self, tools: list) -> str:
        """Hash the recipe and literal header dependencies without invoking HDPL."""
        from .xh2.compiler import cache_key

        return cache_key(self, tools)

    def compile(self, cache: str | Path, *, debug: bool = False, strict_odr: bool = False) -> Path:
        """Compile or reuse the verified archive and return its directory."""
        from .xh2.compiler import compile_kernel

        return compile_kernel(self, Path(cache).expanduser().resolve(), debug=debug, strict_odr=strict_odr)

    def verify(self, directory: str | Path) -> Path:
        """Check that a compiled archive matches this recipe, its ABI and its checksums."""
        from .xh2.bundle import verify_bundle

        path = Path(directory).expanduser().resolve()
        verify_bundle(path, self)
        return path

    def bind(
        self, directory: str | Path, *, reference: tir.Stage | None = None, name: str | None = None
    ) -> tir.ExternalStage:
        """Verify and attach a compiled archive, optionally using a different graph label."""
        from .xh2.craft import bind

        return bind(directory, kernel=self, reference=reference, name=name)

    def export(
        self,
        output_dir: str | Path,
        *,
        cache: str | Path,
        weights: Mapping[str, np.ndarray] | None = None,
        input_names: Sequence[str] | None = None,
    ) -> tir.Artifact:
        """Export one standalone HMM. For private layouts pass already packed arrays by weight name.

        The exporter checks shape and dtype and binds each array's bytes to that named layout.
        Use Craft's registered PackedWeight for validation against logical SSFP operands.
        """
        from .xh2.craft import Registry, _array_bindings

        spec = self.spec
        expected = dict(spec.weights) if isinstance(spec, KernelSpecV2) else {}
        if weights is None:
            weights = {}
        if set(weights) != set(expected):
            raise ValueError(f"expected weights {list(expected)}")
        for name, port in expected.items():
            value = weights[name]
            if getattr(value, "shape", None) != port.shape or value.dtype != port.dtype:
                raise ValueError(f"{name} requires a {port.dtype} array of shape {port.shape}")
        if input_names is None:
            input_names = tuple(f"arg{i}" for i in range(len(self.inputs)))
        if len(input_names) != len(self.inputs) or len(set(input_names)) != len(self.inputs):
            raise ValueError("expected one unique name per data input")

        import tiiny_ir as tir

        registry = Registry(cache)
        graph = tir.GraphBuilder(dict(zip(input_names, (p.spec() for p in self.inputs), strict=True)))
        bindings, values = _array_bindings(expected, weights, getattr(spec, "weight_layouts", ()))
        call = registry.bind_graph(graph, self, weights=bindings)
        result = call(*graph.inputs)
        prepared = registry.prepare(graph.build(result), Path(cache), ncore=self.ncore)
        if values:
            return prepared.export(Path(output_dir), values.__getitem__)
        return prepared.export(Path(output_dir))

    def export_case(
        self,
        inputs: Sequence[np.ndarray],
        reference: np.ndarray | tuple[np.ndarray, ...],
        output_dir: str | Path,
        *,
        cache: str | Path,
        weights: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """Export a standalone graph and explicit test data for offline device validation."""
        from .testing import export_case

        return export_case(self, inputs, reference, output_dir, cache=cache, weights=weights)
