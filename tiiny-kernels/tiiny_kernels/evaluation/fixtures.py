"""Deterministic fixtures and references. Keep arrays external to the JSON experiment ledger."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..testing import _port_arrays
from .storage import digest, key


if TYPE_CHECKING:
    import numpy as np

    from ..task import Task
    from ..xh2.weights import WeightLayout


def _freeze(value: np.ndarray) -> np.ndarray:
    import numpy as np

    if not isinstance(value, np.ndarray) or value.dtype.kind not in "if":
        raise TypeError("expected numeric NumPy arrays")
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def freeze_samples(samples: Mapping) -> Mapping:
    if not samples or any(not isinstance(k, str) or not k.isidentifier() for k in samples):
        raise ValueError("expected at least one named sample")
    return MappingProxyType(
        {
            label: MappingProxyType({name: _freeze(value) for name, value in sample.items()})
            for label, sample in samples.items()
        }
    )


def array_hash(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


@dataclass(frozen=True)
class Case:
    name: str
    inputs: tuple[np.ndarray, ...]
    weights: Mapping[str, np.ndarray]
    expected: tuple[np.ndarray, ...]

    def arrays(self) -> dict:
        return {
            **{f"input{i}": value for i, value in enumerate(self.inputs)},
            **{f"weight_{name}": value for name, value in self.weights.items()},
            **{f"output{i}": value for i, value in enumerate(self.expected)},
        }


@dataclass(frozen=True)
class Fixtures:
    """All candidate implementations use one frozen set of arrays and one acceptance rule."""

    _contract: dict
    cases: tuple[Case, ...]
    _tables: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def contract(self) -> dict:
        return deepcopy(self._contract)

    @classmethod
    def create(cls, task: Task) -> Fixtures:
        import numpy as np

        samples = task.samples
        if samples is None:
            if task.weights or any(not p.dtype.startswith("float") for p in task.inputs.values()):
                raise ValueError("provide explicit samples for weights and integer inputs")
            rng = np.random.default_rng(task.seed)
            samples = freeze_samples(
                {"generated": {name: rng.standard_normal(p.shape).astype(p.dtype) for name, p in task.inputs.items()}}
            )
        cases = []
        for label, values in samples.items():
            names = (*task.inputs, *task.weights)
            if set(values) != set(names):
                raise ValueError(f"{label}: expected named data and weights {names}")
            inputs = _port_arrays("input", [values[k] for k in task.inputs], tuple(task.inputs.values()))
            weights = {name: values[name] for name in task.weights}
            _port_arrays("weight", tuple(weights.values()), tuple(task.weights.values()))
            result = task.reference(**{name: values[name] for name in names})
            if isinstance(result, Mapping):
                if result.keys() != task.outputs.keys():
                    raise ValueError(f"{label}: reference must return outputs {list(task.outputs)}")
                result = tuple(result[name] for name in task.outputs)
            if not isinstance(result, tuple):
                result = (result,)
            expected = _port_arrays("output", result, tuple(task.outputs.values()))
            cases.append(Case(label, inputs, MappingProxyType(weights), tuple(_freeze(a) for a in expected)))
        return cls(task.describe(), tuple(cases))

    def for_device(self, layouts: tuple[tuple[str, WeightLayout], ...]) -> Fixtures:
        """Materialize only layout-backed matrices. Keep reference inputs and outputs untouched."""
        if not layouts:
            return self
        from ..xh2.weights import pack_logical_weight

        contract = self.contract
        # Distinct source matrices can quantize to identical device bytes.
        contract["logical_task_id"] = self.task_id
        ports = {port["name"]: port for port in contract["weights"]}
        for name, layout in layouts:
            ports[name].update(**asdict(layout.port), layout_fingerprint=layout.fingerprint)
        cases = []
        for case in self.cases:
            weights = dict(case.weights)
            for name, layout in layouts:
                source = weights[name]
                key = (layout, source.dtype.str, self._hashes[case.name][f"weight_{name}"])
                if key not in self._tables:
                    self._tables[key] = _freeze(pack_logical_weight(layout, source))
                weights[name] = self._tables[key]
            cases.append(replace(case, weights=MappingProxyType(weights)))
        return Fixtures(contract, tuple(cases))

    @cached_property
    def _hashes(self) -> dict:
        return {case.name: {k: array_hash(a) for k, a in case.arrays().items()} for case in self.cases}

    def describe(self) -> dict:
        return dict(contract=self.contract, hashes=deepcopy(self._hashes))

    @cached_property
    def task_id(self) -> str:
        return digest(self.describe())

    def save(self, root: Path) -> Path:
        """Keep one pickle-free copy of each case across candidates."""
        import numpy as np

        dest = root / "fixtures" / self.task_id
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                staged = Path(tmp) / "cases"
                staged.mkdir()
                for case in self.cases:
                    np.savez(staged / f"{case.name}.npz", **case.arrays())
                try:
                    staged.rename(dest)
                    return dest
                except OSError:
                    if not dest.is_dir():
                        raise
        self.load(root, self.task_id, self.describe())
        return dest

    @classmethod
    def load(cls, root: Path, task_id: str, description: dict) -> Fixtures:
        """Replay from saved arrays without importing or executing the task module."""
        import numpy as np

        if digest(description) != key(task_id):
            raise ValueError("task identity mismatch")
        contract = deepcopy(description["contract"])
        cases = []
        for label in contract["samples"]:
            if not label.isidentifier():
                raise ValueError("invalid sample identifier")
            with np.load(root / "fixtures" / task_id / f"{label}.npz", allow_pickle=False) as archive:

                def read(name: str, port: dict) -> np.ndarray:
                    value = archive[name]
                    if value.dtype != port["dtype"] or value.shape != tuple(port["shape"]):
                        raise ValueError(f"fixture type mismatch for {label}.{name}")
                    if array_hash(value) != description["hashes"][label][name]:
                        raise ValueError(f"fixture checksum mismatch for {label}.{name}")
                    return _freeze(value)

                inputs = tuple(read(f"input{i}", p) for i, p in enumerate(contract["inputs"]))
                weights = {p["name"]: read("weight_" + p["name"], p) for p in contract["weights"]}
                outputs = tuple(read(f"output{i}", p) for i, p in enumerate(contract["outputs"]))
                cases.append(Case(label, inputs, MappingProxyType(weights), outputs))
        return cls(contract, tuple(cases))
