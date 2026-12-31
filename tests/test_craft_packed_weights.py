"""Check metadata-only SSFP registration, packed caching and per-layer read-only audit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file


tir = pytest.importorskip("tiiny_ir")
pytest.importorskip("mlir_hmcc")


def _weights(*, layers=1, layout=None, factor=None):
    from tiiny_craft.parameter_binding import CheckpointBinding, OperandBinding, TensorTransform
    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.common.craft import PackedWeight
    from tiiny_kernels.xh2.weights import WeightLayout

    layout = layout or WeightLayout.linear(1280, 512)
    registry = BindingRegistry()
    for layer in range(layers):
        key = f"layers.{layer}.{layout.role}.weight"
        transforms = () if factor is None else (TensorTransform.scale(factor),)
        plan = CheckpointBinding(key, transforms, absolute=True)
        operands = {}
        for part, shape, dtype in (
            ("mantissa", layout.mantissa_shape, "int8"),
            ("scale", layout.scale_shape, "float16"),
        ):
            operands[f"{key}.{part}"] = OperandBinding(
                part,
                key,
                tir.TensorSpec(shape, dtype),
                tir.TensorSpec(layout.logical_shape, "float16"),
                plan,
                "ssfp_linear" if len(layout.logical_shape) == 2 else "ssfp_experts",
                part,
                layout.bits,
            )
        registry.register_bound_parameter(operands)
    registry.bind({k: v.spec for k, v in registry.operand_bindings.items()})
    return registry, tuple(PackedWeight(group, layout, i, layout.role) for i, group in enumerate(registry.catalog()))


def test_packed_samples_and_manifest_are_checkpoint_free(tmp_path):
    import json

    from tiiny_export.exporters.common.craft import CraftCompileSamples, CraftWeightResolver, PackedWeight

    registry, declarations = _weights(layers=2, factor=2.0)
    resolver = CraftWeightResolver(tmp_path, registry, cache_dir=tmp_path / "real")
    samples = CraftCompileSamples(resolver, tmp_path / "samples")
    for item in declarations:
        restored = PackedWeight.from_dict(json.loads(json.dumps(item.to_dict())), registry)
        resolver.register_packed(restored)
        assert restored == item
        assert samples(item.key).shape == item.layout.port.shape
        assert samples.fingerprint(item.key, item.layout.port.spec())
        info = resolver.describe(item.key)["packed_weight"]
        assert info["source_layer"] == item.source_layer
        assert info["quantization"]["checkpoint_binding"]["transforms"][0]["operation"] == "scale"
    assert declarations[0].key != declarations[1].key
    assert len(list((tmp_path / "samples").glob("*.npy"))) == 1
    assert not resolver.reads and not list((tmp_path / "real").iterdir())
    with pytest.raises(ValueError, match="registered"):
        PackedWeight.from_dict(declarations[0].to_dict(), _weights()[0])


def test_packed_materialization_cache_tracks_content_and_transforms(tmp_path, monkeypatch):
    from tiiny_export.exporters.common.craft import CraftWeightResolver
    from tiiny_kernels.xh2.weights import pack_weights

    registry, (item,) = _weights()
    path = tmp_path / "model.safetensors"
    name = item.group.source.name
    data = np.random.default_rng(21).normal(0, 0.1, item.group.source.shape).astype("f2")
    save_file({name: data}, path)

    def materialize(registry, item):
        resolver = CraftWeightResolver(tmp_path, registry, cache_dir=tmp_path / "cache")
        resolver.register_packed(item)
        return resolver, resolver(item.key).tobytes()

    cold, result = materialize(registry, item)
    expected = pack_weights(item.layout, *(cold(key) for key in item.operands))
    assert result == expected.tobytes()
    assert cold.reads[name] == 1
    with monkeypatch.context() as ctx:
        ctx.setattr("tiiny_kernels.xh2.weights.pack_weights", lambda *_a, **_kw: pytest.fail("repacked on cache hit"))
        warm, cached = materialize(registry, item)
        assert not warm.reads and cached == result
    other, (changed,) = _weights(factor=2.0)
    assert changed.key != item.key
    assert materialize(other, changed)[1] != result
    save_file({name: -data}, path)
    assert materialize(registry, item)[1] != result
    assert len(list((tmp_path / "cache").glob("*.packed.npy"))) == 3


def test_native_and_packed_graphs_share_the_same_resolver(tmp_path):
    from tiiny_export.exporters.common.craft import CraftGraphSpec, CraftWeightResolver

    registry, (item,) = _weights()
    resolver = CraftWeightResolver(tmp_path, registry)
    resolver.register_packed(item)
    native = CraftGraphSpec("linear", 1, "native", "shared", SimpleNamespace(), registry, tir.BuildOptions())
    managed = replace(native, name="packed", packed_weights=(item,))
    sources = tuple(
        SimpleNamespace(checkpoint_key=name, shape=plane.shape, dtype=plane.dtype)
        for name, plane in zip(item.operands, (item.group.mantissa, item.group.scale), strict=True)
    )
    req = SimpleNamespace(program_id=0, transform_id="planes", sources=sources)
    compiled = SimpleNamespace(weight_requirements=[req])
    assert native.audit_weights(resolver, compiled) == {"parameter_sources": 2, "transform_recipes": 1}
    with pytest.raises(ValueError, match="lost replaceable"):
        managed.audit_weights(resolver, compiled)
    with pytest.raises(ValueError, match="lost replaceable"):
        resolver.validate_compiled_weights(compiled)
    req.sources = sources[:1]
    with pytest.raises(ValueError, match="lost replaceable"):
        native.audit_weights(resolver, compiled)


def test_reject_swapped_expert_planes_and_same_size_layout(tmp_path):
    from tiiny_export.exporters.common.craft import CraftWeightResolver
    from tiiny_kernels.xh2.weights import WeightLayout

    registry, (gate,) = _weights(layout=WeightLayout.expert("gate"))
    _, (up,) = _weights(layout=WeightLayout.expert("up"))
    assert gate.layout.port == up.layout.port
    spec = SimpleNamespace(weights=(("w", up.layout.port),), weight_layouts=(("w", up.layout.fingerprint),))
    with pytest.raises(ValueError, match="kernel weight layout"):
        gate.binding(spec, "w")
    with pytest.raises(ValueError, match="SSFP projection"):
        replace(gate, layout=up.layout)
    with pytest.raises(ValueError, match="SSFP projection"):
        replace(gate, group=replace(gate.group, bits=8))
    resolver = CraftWeightResolver(tmp_path, registry)
    with pytest.raises(ValueError, match="registered SSFP"):
        resolver.register_packed(replace(gate, group=replace(gate.group, scale=up.group.scale)))
    assert not resolver.reads


def test_shared_expert_binds_linear_sources_to_distinct_weight_ports(tmp_path):
    from tiiny_export.exporters.common.craft import CraftWeightResolver, PackedWeight
    from tiiny_kernels.xh2.weights import WeightLayout

    layouts = tuple(WeightLayout.shared(role) for role in ("gate", "up", "down"))
    spec = SimpleNamespace(
        weights=tuple((layout.role, layout.port) for layout in layouts),
        weight_layouts=tuple((layout.role, layout.fingerprint) for layout in layouts),
    )
    for layout in layouts:
        registry, (item,) = _weights(layout=layout)
        assert item.group.kind == "linear" and item.group.experts is None
        assert PackedWeight.from_dict(item.to_dict(), registry) == item
        resolver = CraftWeightResolver(tmp_path, registry)
        resolver.register_packed(item)
        assert item.binding(spec, layout.role).key == item.key
        for other in layouts:
            if other != layout:
                assert other.port == layout.port
                with pytest.raises(ValueError, match="kernel weight layout"):
                    item.binding(spec, other.role)
                with pytest.raises(ValueError, match="SSFP projection"):
                    replace(item, layout=other)
        with pytest.raises(ValueError, match="SSFP projection"):
            replace(item, group=replace(item.group, bits=4))
        assert not resolver.reads


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires LayerBinding")
def test_audit_checks_row_order_slots_and_packed_sources(tmp_path):
    from tiiny_export.exporters.common.craft import CraftWeightResolver
    from tiiny_kernels.ops.linear import LinearOp, LinearProblem

    registry, declarations = _weights(layers=2)
    resolver = CraftWeightResolver(tmp_path, registry)
    spec = LinearOp(LinearProblem(512, 1280, 512)).weighted_spec()
    for item in declarations:
        resolver.register_packed(item)
    rows = tuple(declarations[i].binding(spec) for i in (1, 0, 1))
    readonly = ((tir.NamedPort("column", rows[0].spec), tir.LayerBinding(rows)),)
    reqs = []
    for i, row in enumerate(rows):
        src = SimpleNamespace(checkpoint_key=row.key, shape=row.spec.shape, dtype=row.spec.dtype, slot="column")
        reqs.append(
            SimpleNamespace(
                sources=(src,),
                table_slot=i,
                layer=i,
                physical_layout=None,
                byte_size=row.spec.shape[-1],
                program_id=None,
                transform_id=row.key,
            )
        )
    compiled = SimpleNamespace(weight_requirements=reqs)
    assert resolver.validate_compiled_weights(compiled, readonly=readonly) == {
        "parameter_sources": 4,
        "transform_recipes": 2,
    }
    with pytest.raises(ValueError, match="invalid raw"):
        resolver.validate_compiled_weights(compiled)
    with pytest.raises(ValueError, match="length"):
        resolver.validate_compiled_weights(SimpleNamespace(weight_requirements=reqs[:-1]), readonly=readonly)
    req = reqs[1]
    for obj, field, bad in (
        (req, "layer", 0),
        (req, "table_slot", 2),
        (req, "byte_size", 256),
        (req.sources[0], "slot", "other"),
        (req.sources[0], "checkpoint_key", rows[0].key),
        (req.sources[0], "dtype", "float16"),
    ):
        old = getattr(obj, field)
        setattr(obj, field, bad)
        with pytest.raises(ValueError):
            resolver.validate_compiled_weights(compiled, readonly=readonly)
        setattr(obj, field, old)
    assert not resolver.reads


@pytest.mark.parametrize("layout_fn", ["expert_padded", "linear_w4_padded"])
def test_parameterized_w4_packed_weight_resolver_round_trip(tmp_path, layout_fn):
    from tiiny_export.exporters.common.craft import CraftWeightResolver, PackedWeight
    from tiiny_kernels.xh2.weights import WeightLayout, pack_weights, unpack_weights

    layout = (
        WeightLayout.expert("gate", (4, 704, 256)) if layout_fn == "expert_padded" else WeightLayout.linear_w4(256, 192)
    )
    registry, (item,) = _weights(layout=layout)
    path = tmp_path / "model.safetensors"
    name = item.group.source.name
    data = np.random.default_rng(37).normal(0, 0.05, item.group.source.shape).astype("f2")
    save_file({name: data}, path)

    resolver = CraftWeightResolver(tmp_path, registry, cache_dir=tmp_path / "cache")
    restored = PackedWeight.from_dict(item.to_dict(), registry)
    resolver.register_packed(restored)
    packed = resolver(restored.key)
    m, s = (resolver(key) for key in restored.operands)
    np.testing.assert_array_equal(packed, pack_weights(layout, m, s))
    if layout_fn == "expert_padded":
        out_m, out_s = unpack_weights(layout, packed, expert_id=3)
        np.testing.assert_array_equal(out_m, m[3])
        np.testing.assert_array_equal(out_s.view(np.uint16), s[3].view(np.uint16))
    else:
        out_m, out_s = unpack_weights(layout, packed)
        np.testing.assert_array_equal(out_m, m)
        np.testing.assert_array_equal(out_s.view(np.uint16), s.view(np.uint16))


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires Tiiny IR LayerBinding")
def test_replace_packed_component_in_two_layer_craft_loop(tmp_path, monkeypatch):
    import tiiny_kernels as tk
    from tiiny_craft import Tensor, component, define, nn, program, silu
    from tiiny_export.exporters.common.craft import (
        CraftGraphSpec,
        CraftWeightResolver,
        replace_packed_component,
    )
    from tiiny_kernels.xh2.weights import WeightLayout, unpack_weights

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)

    class _Layer(nn.Model):
        def __init__(self):
            self.gate = nn.Linear(256, 192, bits=4, bias=False)
            self.down = nn.Linear(192, 256, bits=4, bias=False)

        @component
        def forward(self, hidden: Tensor) -> Tensor:
            return self.down(silu(self.gate(hidden)))

    class _Norm(nn.RMSNorm):
        @component
        def forward(self, hidden: Tensor) -> Tensor:
            return super().forward(hidden)

    class _TwoLayerModel(nn.Module):
        def __init__(self):
            self.layers = nn.ModuleList((_Layer(), _Layer()), checkpoint="model.layers")
            self.head_norm = _Norm(256)

        @program
        def forward(self, hidden: Tensor) -> dict[str, Tensor]:
            for layer in self.layers:
                hidden = layer(hidden)
            return {"out": self.head_norm(hidden)}

    x_spec = tir.TensorSpec((1, 2, 256))
    definition = define(_TwoLayerModel(), x_spec)
    gate_layout = WeightLayout.linear_w4(256, 192)
    down_layout = WeightLayout.linear_w4(192, 256)
    data_port = tk.Port((1, 2, 256), "128C", (1, 1, 128))
    kernel_spec = tk.KernelSpecV2(
        name="w4_mlp",
        inputs=(data_port,),
        outputs=(data_port,),
        weights=(("gate", gate_layout.port), ("down", down_layout.port)),
        weight_layouts=(("gate", gate_layout.fingerprint), ("down", down_layout.fingerprint)),
    )
    stage = tk.ops.bind(tmp_path, kernel=kernel_spec)
    updated, packed_weights = replace_packed_component(
        definition,
        "layers.0",
        stage,
        spec=kernel_spec,
        weight_layouts={"gate": gate_layout, "down": down_layout},
        sources={
            "gate": ("layers.0.gate.weight", "layers.1.gate.weight"),
            "down": ("layers.0.down.weight", "layers.1.down.weight"),
        },
    )
    assert len(packed_weights) == 4

    # Materialize real checkpoint weights and verify bit-exact round-trip through resolver.
    rng = np.random.default_rng(101)
    tensors = {"head_norm.weight": np.ones((256,), dtype=np.float16)}
    for layer in range(2):
        tensors[f"model.layers.{layer}.gate.weight"] = rng.normal(0, 0.05, (192, 256)).astype(np.float16)
        tensors[f"model.layers.{layer}.down.weight"] = rng.normal(0, 0.05, (256, 192)).astype(np.float16)
    save_file(tensors, tmp_path / "model.safetensors")

    resolver = CraftWeightResolver(tmp_path, updated.weight_registry, cache_dir=tmp_path / "cache")
    for item in packed_weights:
        resolver.register_packed(item)
        packed = resolver(item.key)
        m, s = (resolver(op_key) for op_key in item.operands)
        out_m, out_s = unpack_weights(item.layout, packed)
        np.testing.assert_array_equal(out_m, m)
        np.testing.assert_array_equal(out_s.view(np.uint16), s.view(np.uint16))

    # Verify dataflow loop, LayerBinding readonly ports, and write validation.
    from tiiny_kernels.xh2.craft import validate_writes

    validate_writes(updated.program)
    flow = updated.program.dataflow
    (loop_op,) = (op for op in flow.body if isinstance(op, tir.FlowLoop))
    assert loop_op.steps == 2
    loop_call = loop_op.calls[0]
    assert loop_call.layer_index == loop_op.index
    assert updated.program.following[loop_call.stage].capacity == 2
    assert updated.program.following[loop_call.stage].weight_layouts == kernel_spec.weight_layouts
    assert len(flow.readonly) == 2
    assert all(isinstance(binding, tir.LayerBinding) and len(binding.rows) == 2 for _, binding in flow.readonly)

    # Mock compiled weight audit: 1 native RMSNorm weight + 4 packed LayerBinding rows.
    reqs = [
        SimpleNamespace(
            program_id=0,
            transform_id="head_norm",
            sources=(SimpleNamespace(checkpoint_key="head_norm.weight", shape=(256,), dtype="float16"),),
        )
    ]
    table_slot = 0
    for port, binding in updated.program.dataflow.readonly:
        for layer, row in enumerate(binding.rows):
            reqs.append(
                SimpleNamespace(
                    program_id=None,
                    transform_id=row.key,
                    table_slot=table_slot,
                    layer=layer,
                    physical_layout=None,
                    byte_size=row.spec.shape[-1],
                    sources=(
                        SimpleNamespace(
                            checkpoint_key=row.key,
                            shape=row.spec.shape,
                            dtype=row.spec.dtype,
                            slot=port.name,
                        ),
                    ),
                )
            )
            table_slot += 1
    graph_spec = CraftGraphSpec(
        "llm",
        2,
        "replaced_two_layer",
        "llm",
        updated.program,
        updated.weight_registry,
        tir.BuildOptions(),
        packed_weights=packed_weights,
    )
    audit = graph_spec.audit_weights(resolver, SimpleNamespace(weight_requirements=reqs))
    assert audit["parameter_sources"] == 9  # 1 norm + 4 * (mantissa, scale)
    assert audit["transform_recipes"] == 5  # 1 norm + 4 packed

    # Overlapping extra_bindings must be rejected.
    with pytest.raises(ValueError, match="extra_bindings overlaps"):
        replace_packed_component(
            definition,
            "layers.0",
            stage,
            spec=kernel_spec,
            weight_layouts={"gate": gate_layout, "down": down_layout},
            sources={
                "gate": ("layers.0.gate.weight", "layers.1.gate.weight"),
                "down": ("layers.0.down.weight", "layers.1.down.weight"),
            },
            extra_bindings={"gate": tir.ConstantBinding("x", gate_layout.port.spec())},
        )


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires Tiiny IR LayerBinding")
def test_pack_layer_weights_with_padded_moe_experts():
    import tiiny_kernels as tk
    from tiiny_export.exporters.common.craft import pack_layer_weights
    from tiiny_kernels.xh2.weights import WeightLayout

    gate_layout = WeightLayout.expert("gate", (4, 704, 256))
    up_layout = WeightLayout.expert("up", (4, 704, 256))
    down_layout = WeightLayout.expert("down", (4, 256, 704))
    reg_g, _ = _weights(layers=2, layout=gate_layout)
    reg_u, _ = _weights(layers=2, layout=up_layout)
    reg_d, _ = _weights(layers=2, layout=down_layout)

    # Combine all 3 roles into one BindingRegistry.
    from tiiny_craft.weights.registry import BindingRegistry

    combined = BindingRegistry()
    for reg in (reg_g, reg_u, reg_d):
        seen = set()
        for entry in reg.catalog():
            params = {}
            for op_key in (entry.mantissa.logical, entry.scale.logical):
                if op_key not in seen:
                    params[op_key] = reg.operand_bindings[op_key]
                    seen.add(op_key)
            combined.register_bound_parameter(params)
    combined.bind({k: v.spec for k, v in combined.operand_bindings.items()})

    layouts = {"gate": gate_layout, "up": up_layout, "down": down_layout}
    sources = {role: (f"layers.0.{role}.weight", f"layers.1.{role}.weight") for role in layouts}
    x_port = tk.Port((1, 4, 256), "128C", (1, 1, 128))
    spec = tk.KernelSpecV2(
        name="moe",
        inputs=(x_port,),
        outputs=(x_port,),
        weights=tuple((role, layout.port) for role, layout in layouts.items()),
        weight_layouts=tuple((role, layout.fingerprint) for role, layout in layouts.items()),
    )
    bindings, packed = pack_layer_weights(combined, spec=spec, weight_layouts=layouts, sources=sources)
    assert len(packed) == 6
    assert len({d.key for d in packed}) == 6
    assert all(isinstance(b, tir.LayerBinding) and len(b.rows) == 2 for b in bindings.values())

    with pytest.raises(ValueError, match="same weight names"):
        pack_layer_weights(combined, spec=spec, weight_layouts=layouts, sources={"gate": sources["gate"]})
    with pytest.raises(ValueError, match="expected a registered SSFP"):
        pack_layer_weights(
            combined,
            spec=spec,
            weight_layouts=layouts,
            sources={**sources, "gate": ("missing.0", "missing.1")},
        )
