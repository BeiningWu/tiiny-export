"""Cache roles are part of the kernel contract even when the storage ABI matches."""

from dataclasses import replace

import pytest

import tiiny_kernels as tk
from tiiny_kernels.xh2.bundle import load_bundle, verify_bundle, write_manifest


SHAPE = (1, 4, 256, 128)
BLOCK = (1, 1, 1, 128)
K = tk.Port(SHAPE, "128C", BLOCK, "int8", axis=3, cache_role="k")
V = tk.Port(SHAPE, "128C", BLOCK, "int8", axis=2, cache_role="v")
TAIL = tk.Port((1, 4, 64, 128), "128C", BLOCK, cache_role="v_tail")
ROW = tk.Port((1, 128), "128C", (1, 128))


@pytest.mark.parametrize(
    "spec",
    [
        tk.KernelSpec("read", (K, V, TAIL), ROW),
        tk.KernelSpecV2(
            name="append",
            inputs=(ROW, K, V, TAIL),
            outputs=(ROW, TAIL),
            writable_inputs=(1, 2, 3),
        ),
    ],
)
def test_cache_roles_round_trip(tmp_path, spec):
    plain = replace(spec, inputs=tuple(replace(p, cache_role=None) for p in spec.inputs))
    if isinstance(spec, tk.KernelSpecV2):
        plain = replace(plain, outputs=tuple(replace(p, cache_role=None) for p in spec.outputs))
    assert tk.Kernel.from_spec(plain, "// entry").key([]) != tk.Kernel.from_spec(spec, "// entry").key([])
    metadata = spec.metadata(spec.name)
    legacy = plain.metadata(plain.name)
    assert "tiiny_cache_roles" not in legacy["model.json"]
    assert legacy["abi.json"] == metadata["abi.json"]
    assert legacy["model.json"]["Model"] == metadata["model.json"]["Model"]
    (tmp_path / "block.a").write_bytes(b"!<arch>\n")
    for declared, document, wrong in ((spec, metadata, plain), (plain, legacy, spec)):
        write_manifest(tmp_path, document)
        assert load_bundle(tmp_path).spec == declared
        with pytest.raises(ValueError, match="Unexpected kernel ABI"):
            verify_bundle(tmp_path, wrong)


def test_cache_role_validation(tmp_path):
    with pytest.raises(ValueError, match="packing axis"):
        replace(K, cache_role="v")
    with pytest.raises(ValueError, match="V cache tail"):
        replace(TAIL, shape=SHAPE)
    metadata = tk.KernelSpec("read", (K,), ROW).metadata("entry")
    metadata["model.json"]["tiiny_cache_roles"]["arg1"] = "v_tail"  # Scratch is never a public cache.
    (tmp_path / "block.a").write_bytes(b"!<arch>\n")
    write_manifest(tmp_path, metadata)
    with pytest.raises(ValueError, match="Unexpected kernel ABI"):
        load_bundle(tmp_path)


def test_cache_roles_at_external_stage_boundary(tmp_path):
    tir = pytest.importorskip("tiiny_ir")
    from tiiny_export.exporters.common.craft import ResolvedKernelBinding, bind_resolved_kernel

    spec = tk.KernelSpecV2(name="append", inputs=(ROW, K, V, TAIL), outputs=(ROW,), writable_inputs=(1, 2, 3))
    plain = replace(spec, inputs=tuple(replace(port, cache_role=None) for port in spec.inputs))
    binding = ResolvedKernelBinding("a", "a", "tk", "declared", bundle_dir=str(tmp_path))
    (tmp_path / "block.a").write_bytes(b"!<arch>\n")
    write_manifest(tmp_path, plain.metadata("entry"))
    with pytest.raises(ValueError, match="ABI mismatch"):
        bind_resolved_kernel(binding, expected_spec=spec)
    write_manifest(tmp_path, spec.metadata("entry"))
    loaded, stage = bind_resolved_kernel(binding, expected_spec=spec)
    assert loaded.inputs[3].spec().role == "v_tail"
    assert stage.inputs[1:3] == (K.spec(), V.spec())
    assert stage.inputs[3] == tir.TensorSpec(TAIL.shape, "float16")
