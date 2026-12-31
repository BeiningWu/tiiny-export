"""Graph-only tests of explicit kernel replacements. No checkpoint or device required."""

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest


tir = pytest.importorskip("tiiny_ir")
pytest.importorskip("mlir_hmcc")
pytestmark = pytest.mark.skipif(not hasattr(tir, "ExternalStageV2"), reason="requires Tiiny IR ExternalStageV2")


def test_registry_accepts_declaration_or_recipe_and_checks_alias(tmp_path, monkeypatch):
    import tiiny_kernels as tk
    from tiiny_kernels import language as tl
    from tiiny_kernels.xh2.bundle import write_manifest
    from tiiny_kernels.xh2.compiler import archive_metadata

    @tk.kernel
    def norm(x, scale):
        return tl.rms_norm(x, scale)

    op = norm.specialize((1, 1, 128))
    recipe = op.build()
    (tmp_path / "block.a").write_bytes(b"binary")
    write_manifest(tmp_path, archive_metadata(recipe, "symbol"))
    registry = tk.Registry(tmp_path)
    monkeypatch.setattr(tk.Kernel, "compile", lambda self, cache: tmp_path)
    for declaration in (op, recipe):
        assert registry.compile(declaration) == tmp_path
        assert registry.stage(declaration, name="alias").name == "alias"
        assert declaration.bind(tmp_path, name="label").name == "label"
        graph = tir.GraphBuilder({"x": recipe.inputs[0].spec()})
        weights = {"scale": tir.ConstantBinding("gamma", recipe.spec.weights[0][1].spec())}
        call = registry.bind_graph(graph, declaration, weights=weights)
        program = graph.build(call(*graph.inputs))
        assert program.following[0].name == "norm"
        assert program.dataflow.readonly[0][1].key == "gamma"
    with pytest.raises(TypeError, match="specialize"):
        registry.compile(norm)
    add_op = tk.ops.AddOp()
    add_spec = add_op.spec()
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    (v1_dir / "block.a").write_bytes(b"binary")
    v1_recipe = tk.Kernel.from_spec(add_spec, "TK_KERNEL() {}")
    write_manifest(v1_dir, archive_metadata(v1_recipe, "symbol"))
    monkeypatch.setattr(tk.Kernel, "compile", lambda self, cache: v1_dir if self is v1_recipe else tmp_path)
    v1_graph = tir.GraphBuilder({"a": add_spec.inputs[0].spec(), "b": add_spec.inputs[1].spec()})
    v1_call = registry.bind_graph(v1_graph, v1_recipe)
    assert v1_call(*v1_graph.inputs) is not None
    v1_program = v1_graph.build(v1_call(*v1_graph.inputs))
    assert v1_program.following[0].name == "rvv_add"
    with pytest.raises(ValueError, match="V1"):
        registry.bind_graph(v1_graph, v1_recipe, weights={"w": tir.ConstantBinding("g", add_spec.inputs[0].spec())})
    with pytest.raises(ValueError, match="V1"):
        registry.bind_graph(v1_graph, v1_recipe, workspaces=())
    with pytest.raises(ValueError, match="number of data"):
        v1_call(v1_graph.inputs[0])
    with pytest.raises(TypeError, match="ExternalStage"):
        tk.bind_graph(v1_graph, object())
    with pytest.raises(ValueError, match="implementation mismatch"):
        registry.stage(tk.Kernel.from_spec(recipe.spec, "different"), name="norm")


def test_graph_binding_preserves_storage_roles(tmp_path, monkeypatch):
    import tiiny_kernels as tk
    from tiiny_kernels.xh2.craft import bind

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    scale = tk.Port((128,), "128C", (128,))
    buf = tk.Port((1, 1, 256), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(name="pair", inputs=(x,), outputs=(x, x), weights=(("scale", scale),), workspaces=(buf,))
    stage = bind(tmp_path, kernel=spec)
    graph = tir.GraphBuilder(dict(x=x.spec()))
    with pytest.raises(ValueError, match="weight names"):
        tk.bind_graph(graph, stage)
    with pytest.raises(ValueError, match="weight spec"):
        tk.bind_graph(graph, stage, weights={"scale": tir.ConstantBinding("bad", x.spec())})
    op = tk.bind_graph(graph, stage, weights={"scale": tir.ConstantBinding("gamma", scale.spec())})
    with pytest.raises(ValueError, match="number of data"):
        op(*graph.inputs, *graph.inputs)
    a, b = op(*graph.inputs)
    program = graph.build(dict(residual=a, normalized=b))
    flow = program.dataflow
    assert len(flow.arguments) == len(flow.buffers) == len(flow.readonly) == 1
    assert flow.result_names == ("residual", "normalized")
    assert flow.readonly[0][1].key == "gamma"
    assert flow.body[0].inputs == ("x", flow.readonly[0][0].name, flow.buffers[0].name)
    assert program.following[0].outputs == (x.spec(), x.spec())


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires Tiiny IR LayerBinding")
@pytest.mark.parametrize("reuse", [False, True])
def test_serial_stages_only_share_explicit_workspaces(tmp_path, monkeypatch, reuse):
    import tiiny_kernels as tk

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr(tk.Kernel, "compile", lambda self, cache: tmp_path)
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    ws = tk.Port((1, 1, 256), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(name="weighted", inputs=(x,), outputs=(x,), weights=(("w", x),), workspaces=(ws,))
    kernel = tk.Kernel.from_spec(spec, "TK_KERNEL() {}")
    graph = tir.GraphBuilder({"x": x.spec()})
    buffers = (graph.buffer(ws.spec()),) if reuse else None
    rows = tuple(tir.ConstantBinding(f"layer{i}", x.spec()) for i in range(3))
    registry = tk.Registry(tmp_path)
    first = registry.bind_graph(graph, kernel, weights={"w": rows[0]}, workspaces=buffers)
    column = tir.LayerBinding(rows[1:])
    later = tk.bind_graph(graph, registry.stage(kernel), weights={"w": column}, workspaces=buffers)
    y = first(*graph.inputs, stage_name="first")
    with graph.loop(2) as layer:
        later(y, layer=layer, outputs=(y,), stage_name="later")
    flow = graph.build(y).dataflow
    assert len(flow.buffers) == (1 if reuse else 2)
    (single, binding), (weights, layers) = flow.readonly
    assert binding == rows[0] and layers == column
    initial, loop = flow.body
    assert initial.inputs[1:] == (single.name, flow.buffers[0].name)
    assert loop.calls[0].inputs[1:] == (weights.name, flow.buffers[-1].name)
    assert loop.calls[0].layer_index == loop.index


def test_explicit_workspace_contract(tmp_path, monkeypatch):
    import tiiny_kernels as tk

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    ws = tk.Port((1, 1, 256), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(name="pair", inputs=(x,), outputs=(x,), workspaces=(ws, ws))
    stage = tk.ops.bind(tmp_path, kernel=spec)
    graph = tir.GraphBuilder({"x": x.spec()})
    scratch = graph.buffer(ws.spec())
    foreign = tir.GraphBuilder({"x": x.spec()}).buffer(ws.spec())
    with pytest.raises(ValueError, match="number of V2 workspaces"):
        tk.bind_graph(graph, stage, workspaces=(scratch,))
    with pytest.raises(TypeError, match="GraphBuilder"):
        tk.bind_graph(graph, stage, workspaces=(scratch, foreign))
    with pytest.raises(ValueError, match="workspace spec"):
        tk.bind_graph(graph, stage, workspaces=(scratch, graph.buffer(x.spec())))
    with pytest.raises(ValueError, match="distinct buffers"):
        tk.bind_graph(graph, stage, workspaces=(scratch, scratch))


def test_replace_component_preserves_named_edges_and_rejects_ambiguous_calls(tmp_path, monkeypatch):
    import tiiny_kernels as tk

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    stage = tk.ops.bind(tmp_path, kernel=tk.KernelSpec("external", (x,), x))
    graph = tir.GraphBuilder({"x": x.spec()})
    middle = graph.call(lambda a: a, *graph.inputs, stage_name="first")
    tail = graph.call(lambda a: a, middle, stage_name="last")
    original = graph.build({"out": tail})
    changed = tk.replace_component(original, "first", stage)
    assert original.following[0].name == "first"
    assert changed.following == (stage, original.following[1])
    assert original.dataflow == changed.dataflow
    with pytest.raises(ValueError, match="single-call"):
        tk.replace_component(changed, "external", stage)
    with pytest.raises(ValueError, match="exactly one"):
        tk.replace_component(original, "missing", stage)
    duplicate = replace(original, following=(original.following[0], replace(original.following[1], name="first")))
    with pytest.raises(ValueError, match="exactly one"):
        tk.replace_component(duplicate, "first", stage)
    with pytest.raises(ValueError, match="input spec mismatch"):
        tk.replace_component(original, "first", replace(stage, inputs=(tir.TensorSpec((1, 1, 128)),)))
    with pytest.raises(ValueError, match="output count"):
        tk.replace_component(original, "first", replace(stage, inputs=(x.spec(), x.spec())))
    # Unweighted stateless component inside a FlowLoop succeeds and keeps loop metadata.
    graph = tir.GraphBuilder({"x": x.spec()})
    with graph.loop(2):
        graph.call(lambda a: a, *graph.inputs, outputs=graph.inputs, stage_name="body")
    loop_program = graph.build(graph.inputs[0])
    replaced_loop = tk.replace_component(loop_program, "body", stage)
    assert replaced_loop.following[0].capacity == 2 and replaced_loop.following[0].steps == 2
    assert replaced_loop.dataflow.body[0].calls[0].layer_index == loop_program.dataflow.body[0].calls[0].layer_index
    # V2 component with private workspace inside a FlowLoop allocates the buffer once outside the loop.
    ws = tk.Port((1, 1, 256), "NativeLayout", (1, 1, 1))
    v2_ws_stage = tk.ops.bind(
        tmp_path, kernel=tk.KernelSpecV2(name="ws_loop", inputs=(x,), outputs=(x,), workspaces=(ws,))
    )
    replaced_ws_loop = tk.replace_component(loop_program, "body", v2_ws_stage)
    assert len(replaced_ws_loop.dataflow.buffers) == 1
    from tiiny_ir.xh2.compile.external_stage import _validate_external_roles

    _validate_external_roles(replaced_ws_loop.dataflow, replaced_ws_loop.following)

    # A fixed checkpoint key cannot stand in for a column of layer weights.
    @dataclass
    class _LayerW:
        w: tir.ConstantBinding

    layer_stage = tir.stage(
        lambda a, p: a,
        name="layer_norm",
        capacity=2,
        constants=(_LayerW(tir.ConstantBinding("l0.w", x.spec())), _LayerW(tir.ConstantBinding("l1.w", x.spec()))),
    )
    loop_w_graph = tir.GraphBuilder({"x": x.spec()})
    with loop_w_graph.loop(2):
        loop_w_graph.call(layer_stage, *loop_w_graph.inputs, outputs=loop_w_graph.inputs)
    loop_w_program = loop_w_graph.build(loop_w_graph.inputs[0])
    v2_w_stage = tk.ops.bind(
        tmp_path, kernel=tk.KernelSpecV2(name="w_loop", inputs=(x,), outputs=(x,), weights=(("w", x),))
    )
    with pytest.raises(ValueError, match="per-layer weights inside a loop"):
        tk.replace_component(loop_w_program, "layer_norm", v2_w_stage, weights={"w": "l0.w"})
    # Repeated call referencing the same stage index must be rejected.
    dup_call_graph = tir.GraphBuilder({"x": x.spec()})
    twice = tir.stage(lambda a: a, name="twice")
    t1 = dup_call_graph.call(twice, *dup_call_graph.inputs)
    t2 = dup_call_graph.call(twice, t1)
    dup_built = dup_call_graph.build({"out": t2})
    dup_program = replace(
        dup_built,
        following=(dup_built.following[0],),
        dataflow=replace(
            dup_built.dataflow,
            body=(dup_built.dataflow.body[0], replace(dup_built.dataflow.body[1], stage=0)),
        ),
    )
    with pytest.raises(ValueError, match="single-call"):
        tk.replace_component(dup_program, "twice", stage)
    with pytest.raises(TypeError, match="dataflow program"):
        tk.replace_component(graph, "body", stage)


def test_replace_component_validates_intermediate_specs(tmp_path, monkeypatch):
    import tiiny_kernels as tk

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    y = tk.Port((1, 1, 128), "128C", (1, 1, 128))
    upstream = tk.ops.bind(tmp_path, kernel=tk.KernelSpec("upstream", (x,), x))
    wrong_in = tk.ops.bind(tmp_path, kernel=tk.KernelSpec("bad_in", (y,), y))
    wrong_out = tk.ops.bind(tmp_path, kernel=tk.KernelSpec("bad_out", (x,), y))
    downstream = tk.ops.bind(tmp_path, kernel=tk.KernelSpec("downstream", (x,), x))

    graph = tir.GraphBuilder({"x": x.spec()})
    h1 = graph.call(upstream, *graph.inputs)
    h2 = graph.call(lambda a: a, h1, stage_name="middle")
    program = graph.build({"out": h2})
    with pytest.raises(ValueError, match="data input spec mismatch"):
        tk.replace_component(program, "middle", wrong_in)

    graph2 = tir.GraphBuilder({"x": x.spec()})
    m = graph2.call(lambda a: a, *graph2.inputs, stage_name="middle")
    out = graph2.call(downstream, m)
    # Force an intermediate spec conflict where downstream consumes `middle`'s output.
    # Build a graph with an external stage whose output matches `middle`'s output name.
    program2 = graph2.build({"out": out})
    flow2 = program2.dataflow
    # Replacing `middle` with wrong_out changes its output spec; verify against known buffer spec.
    bad_buf_program = replace(
        program2,
        dataflow=replace(flow2, buffers=(tir.NamedPort(flow2.body[0].outputs[0], x.spec()),)),
    )
    with pytest.raises(ValueError, match="data output spec mismatch"):
        tk.replace_component(bad_buf_program, "middle", wrong_out)


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires Tiiny IR LayerBinding")
def test_replace_layer_fields_preserves_indices_and_shared_bindings(tmp_path, monkeypatch):
    import tiiny_kernels as tk

    @dataclass
    class Parameters:
        scale: tir.ConstantBinding
        shift: tir.ConstantBinding

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    data = tk.Port((1, 1, 128), "128C", (1, 1, 128))
    weight = tk.Port((128,), "128C", (128,))
    workspace = tk.Port(data.shape, "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(
        name="pair",
        inputs=(data,),
        outputs=(data, data),
        weights=(("bias", weight), ("gamma", weight)),
        workspaces=(workspace,),
    )
    stage = tk.ops.bind(tmp_path, kernel=spec)
    fields = {"gamma": "scale", "bias": "shift"}
    shared = tir.ConstantBinding("shared", weight.spec())

    def program(transform="identity"):
        rows = tuple(
            Parameters(
                tir.ConstantBinding("scale", weight.spec(), tir.WeightRecipe(key, weight.spec(), op)),
                shared,
            )
            for key, op in (("scale0", "identity"), ("scale1", transform))
        )
        graph = tir.GraphBuilder({"x": data.spec()})
        (x,) = graph.inputs
        component = tir.stage(lambda x, p: (x, x), name="body", capacity=2, constants=rows)
        with graph.loop(2) as layer:
            with graph.loop(3):
                graph.call(component, x, outputs=(x, "other"), layer=layer)
        return graph.build(x)

    original = program()
    changed = tk.replace_component(original, "body", stage, weight_fields=fields)
    flow = changed.dataflow
    (bias, binding), (gamma, column) = flow.readonly
    assert binding == shared and [row.key for row in column.rows] == ["scale0", "scale1"]
    assert all(row.recipe is None for row in column.rows)
    (scratch,) = flow.buffers
    (outer,) = flow.body
    call = outer.calls[0].calls[0]
    assert call.layer_index == outer.index and call.inputs == ("x", bias.name, gamma.name, scratch.name)
    assert call.outputs == ("x", "other")
    assert changed.following[0].capacity == 2 and not original.dataflow.readonly
    with pytest.raises(ValueError, match="every original constant field"):
        tk.replace_component(original, "body", stage, weight_fields={"gamma": "scale", "bias": "scale"})
    with pytest.raises(ValueError, match="dense identity"):
        tk.replace_component(program("transpose"), "body", stage, weight_fields=fields)
    with pytest.raises(ValueError, match="choose"):
        tk.replace_component(original, "body", stage, weights={}, weight_fields=fields)
    packed_stage = tk.ops.bind(tmp_path, kernel=replace(spec, weight_layouts=(("gamma", "a" * 64),)))
    with pytest.raises(ValueError, match="packed weights require"):
        tk.replace_component(original, "body", packed_stage, weight_fields=fields)
    monkeypatch.delattr(tir, "LayerBinding")
    with pytest.raises(RuntimeError, match="LayerBinding support"):
        tk.replace_component(original, "body", stage, weight_fields=fields)


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires Tiiny IR LayerBinding")
def test_managed_bindings_validate_each_layout_before_writing_the_graph(tmp_path, monkeypatch):
    import tiiny_kernels as tk
    from tiiny_kernels.xh2.craft import packed_weight_key, packed_weight_layout

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    op = tk.ops.LinearOp(tk.ops.LinearProblem(512, 2048, 2048))
    spec = op.weighted_spec()
    stage = tk.ops.bind(tmp_path, kernel=spec)
    layout = dict(spec.weight_layouts)["weight"]
    key = packed_weight_key(layout, "b" * 64)
    assert packed_weight_layout(key) == layout and packed_weight_layout("tk_packed_bias") is None
    with pytest.raises(ValueError, match="SHA-256"):
        packed_weight_layout("tk_packed.invalid")
    graph = tir.GraphBuilder({"x": stage.inputs[0]})
    (x,) = graph.inputs
    valid = tir.ConstantBinding(key, stage.inputs[1])
    for bad in ("unregistered", packed_weight_key("c" * 64, "b" * 64)):
        column = tir.LayerBinding((valid, replace(valid, key=bad)))
        with pytest.raises(ValueError, match="layout mismatch"):
            tk.bind_graph(graph, stage, weights={"weight": column})
    call = tk.bind_graph(graph, stage, weights={"weight": tir.LayerBinding((valid, valid))})
    with graph.loop(2) as index:
        call(x, layer=index, outputs=(x,))
    program = graph.build(x)
    assert len(program.dataflow.readonly) == 1
    assert program.following[0].weight_layouts == spec.weight_layouts


def test_replace_weighted_pair_preserves_logical_source_and_private_workspace(tmp_path, monkeypatch):
    import tiiny_kernels as tk

    @dataclass
    class Parameters:
        weight: tir.ConstantBinding

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    x = tk.Port((1, 2, 128), "128C", (1, 1, 128))
    scale = tk.Port((128,), "128C", (128,))
    workspace = tk.Port((1, 1, 256), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(
        name="pair", inputs=(x,), outputs=(x, x), weights=(("scale", scale),), workspaces=(workspace,)
    )
    stage = tk.ops.bind(tmp_path, kernel=spec)

    def original(transform):
        recipe = tir.WeightRecipe("model.gamma", scale.spec(), transform)
        params = Parameters(tir.ConstantBinding("slot", scale.spec(), recipe))
        target = tir.stage(lambda a, p: (a, a), name="norm", constants=(params,))
        graph = tir.GraphBuilder({"x": x.spec()})
        a, b = graph.call(target, *graph.inputs, outputs=2)
        return graph.build({"normalized": a, "residual": b})

    program = original("identity")
    weights = {"scale": "model.gamma"}
    changed = tk.replace_component(program, "norm", stage, weights=weights)
    flow = changed.dataflow
    assert changed.following == (stage,)
    assert flow.arguments == program.dataflow.arguments
    assert flow.results == program.dataflow.results
    assert flow.result_names == ("normalized", "residual")
    assert len(flow.readonly) == len(flow.buffers) == 1
    port, binding = flow.readonly[0]
    assert binding == tir.ConstantBinding("model.gamma", scale.spec())
    assert flow.buffers[0].spec == workspace.spec()
    assert flow.body[0].inputs == ("x", port.name, flow.buffers[0].name)
    assert not program.dataflow.readonly and not program.dataflow.buffers
    with pytest.raises(ValueError, match="map every original weight"):
        tk.replace_component(program, "norm", stage)
    with pytest.raises(ValueError, match="weight names"):
        tk.replace_component(program, "norm", stage, weights={"gamma": "model.gamma"})
    with pytest.raises(ValueError, match="dense identity"):
        tk.replace_component(original("transpose"), "norm", stage, weights=weights)
    with pytest.raises(ValueError, match="output count"):
        tk.replace_component(program, "norm", replace(stage, outputs=(x.spec(),)), weights=weights)


@pytest.mark.parametrize(("dtype", "width", "bytes_per_item"), [("float16", 128, 2), ("int8", 256, 1)])
def test_raw_weight_resolver_rejects_partial_or_wrong_layout(tmp_path, dtype, width, bytes_per_item):
    import numpy as np

    from tiiny_craft import BindingRegistry
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

    registry = BindingRegistry()
    if dtype == "int8":
        # A packed byte table is a derived constant. Craft retains quantization
        # metadata for logical int8 weights and disallows raw register_weight.
        payload = SimpleNamespace(build=lambda: np.zeros(width, dtype=dtype))
        registry.register_constant("gamma", shape=(width,), dtype=dtype, builder=payload)
        registry.bind({})
    else:
        registry.register_weight("gamma")
        registry.bind({"gamma": tir.TensorSpec((width,), dtype)})
    resolver = CraftWeightResolver(tmp_path, registry)
    source = SimpleNamespace(checkpoint_key="gamma", shape=(width,), dtype=dtype, slot=None)
    requirement = SimpleNamespace(
        transform_id="dense",
        program_id=None,
        physical_layout=None,
        layer=None,
        byte_size=width * bytes_per_item,
        sources=[source],
    )
    compiled = SimpleNamespace(weight_requirements=[requirement])
    audit = resolver.validate_compiled_weights(compiled)
    assert audit == {"parameter_sources": int(dtype == "float16"), "transform_recipes": 1}
    if dtype == "int8":
        assert resolver("gamma").shape == (width,)
    requirement.byte_size -= 1
    with pytest.raises(ValueError, match="invalid raw"):
        resolver.validate_compiled_weights(compiled)
    requirement.byte_size += 1
    source.shape = (2, width // 2)
    with pytest.raises(ValueError, match="invalid raw"):
        resolver.validate_compiled_weights(compiled)
    source.shape = (1, width)
    with pytest.raises(ValueError, match="differs"):
        resolver.validate_compiled_weights(compiled)


@pytest.mark.parametrize(("layers", "tied"), [(1, False), (2, True), (4, True)])
def test_qwen3_explicit_replacement(tmp_path, monkeypatch, layers, tied):
    import tiiny_kernels as tk
    import tiiny_kernels.language as tl
    from tiiny_export.exporters.llm.qwen3.craft.export import Qwen3CraftPipeline

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)
    config = dict(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=256,
        max_position_embeddings=4096,
        rope_theta=1000000.0,
        tie_word_embeddings=tied,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    kwargs = dict(model_dir=tmp_path, model_name="Qwen3-Test", context_length=512, input_sequence_lengths=(256, 1))
    native = Qwen3CraftPipeline(**kwargs)
    unresolved = Qwen3CraftPipeline(**kwargs, use_tiiny_kernels=True)
    with pytest.raises(ValueError, match="prepared kernel"):
        unresolved.build_graph_for_length(1)
    (tmp_path / "bundle").mkdir(exist_ok=True)
    bundles = {"head_norm": str(tmp_path / "bundle")}
    custom = Qwen3CraftPipeline(**kwargs, use_tiiny_kernels=True, kernel_bundles=bundles)
    worker = Qwen3CraftPipeline(**custom.worker_kwargs())
    assert worker.resolved_kernels() == bundles and worker.use_tiiny_kernels
    for length in (1, 256):
        default = native.build_graph_for_length(length)
        replacement = worker.build_graph_for_length(length)
        assert default.name == replacement.name
        assert default.program.dataflow.result_names == replacement.program.dataflow.result_names == ("logits",)
        assert default.program.dataflow.arguments == replacement.program.dataflow.arguments
        assert default.registry.catalog() == replacement.registry.catalog()
        assert not any(isinstance(s, tir.ExternalStage) for s in default.program.following)
        assert default.program.dataflow.body[:-1] == replacement.program.dataflow.body[:-2]
        decoders = replacement.program.following[:-2]
        assert sum(stage.capacity for stage in decoders) == layers
        for left, right in zip(default.program.following[:-1], decoders, strict=True):
            assert (left.name, left.layer_ports, left.shared_ports) == (
                right.name,
                right.layer_ports,
                right.shared_ports,
            )
            assert left.constants.rows == right.constants.rows
        assert default.program.following[-1].name == "head"
        assert replacement.program.following[-1].name == "head.lm_head"
        (stage,) = [s for s in replacement.program.following if isinstance(s, tir.ExternalStageV2)]
        assert stage.weight_names == ("weight",) and stage.outputs == (tir.TensorSpec((1, 1, 128)),)
        (binding,) = replacement.program.dataflow.readonly
        assert binding[1].key == "head.norm.weight"
        norm, projection = replacement.program.dataflow.body[-2:]
        assert norm.inputs == (*default.program.dataflow.body[-1].inputs, binding[0].name)
        assert norm.outputs == projection.inputs
        assert projection.outputs == replacement.program.dataflow.results

    class CustomHeadPipeline(Qwen3CraftPipeline):
        def declare_kernels(self):
            @tk.kernel
            def my_norm(x, weight):
                return tl.rms_norm(x, weight)

            return {"head_norm": my_norm.specialize((1, 1, self.config.hidden_size))}

    custom_graph = CustomHeadPipeline(**custom.worker_kwargs()).build_graph_for_length(1)
    (stage,) = [s for s in custom_graph.program.following if isinstance(s, tir.ExternalStageV2)]
    assert stage.name == "my_norm"

    class WrongShapePipeline(Qwen3CraftPipeline):
        def declare_kernels(self):
            return {"head_norm": super().declare_kernels()["head_norm"].function.specialize((1, 2, 128))}

    with pytest.raises(ValueError, match="gathered row"):
        WrongShapePipeline(**custom.worker_kwargs()).build_graph_for_length(1)


def test_external_port_layout_checks_physical_storage():
    from tiiny_kernels.xh2.craft import storage_layout

    source = dict(
        shape=[1, 8, 128],
        strides=[0, 256, 2],
        layout_block_shape=[1, 1, 128],
        dtype=dict(bits=16, code="float"),
        mem_size=2048,
        mem_type="DEV0",
        format="ND",
    )
    target = dict(source, strides=[2048, 256, 2], layout_block_shape=[1, 1, 1])
    assert storage_layout(source) == storage_layout(target)
    for edit in (dict(strides=[0, 512, 2]), dict(mem_size=4096), dict(dtype=dict(bits=8, code="int"))):
        assert storage_layout(source) != storage_layout({**target, **edit})


@pytest.mark.parametrize(("axis", "aligned", "start"), [(3, False, 67), (2, True, 64)])
def test_craft_packed_cache_and_shard(axis, aligned, start):
    import torch

    import tiiny_craft as craft
    from tiiny_kernels.craft import packed_kv_cache, shard

    class Append(craft.nn.Model):
        def forward(
            self, x: craft.Tensor, cache: craft.Tensor, valid: craft.Tensor, count: craft.Tensor
        ) -> craft.Tensor:
            packed = craft.pack_hmfp8(shard(x, axis=2), axis=axis)
            return packed_kv_cache(
                packed, cache, valid_length=valid, current_length=count, bfp_axis=axis, floor64=aligned
            )

    x = torch.ones(1, 1, 64, 128)
    cache = torch.zeros(1, 1, 128, 128)
    graph = tir.GraphBuilder(
        dict(
            x=tir.TensorSpec(tuple(x.shape)),
            cache=tir.TensorSpec(tuple(cache.shape), "int8", packing=tir.Hmfp8Packing(axis=axis)),
            valid=tir.TensorSpec((1,), "int32"),
            count=tir.TensorSpec((1,), "int32"),
        )
    )
    stage = craft.nn.ModelBindings().bind_component(Append())
    program = graph.build(graph.call(stage, *graph.inputs))
    ir = "\n".join(block.mlir for block in tir.lower_program(program).blocks)
    assert '"hmint.pseudo"' in ir and "sharding_axis = 2" in ir
    assert '"xh2.kv_cache"' in ir and f"bfp_axis = {axis}" in ir
    assert ("floor64" in ir) == aligned
    session = craft.Session(craft.WeightStore({}), dtype=torch.float32)

    def run(count):
        inputs = (cache, torch.tensor([67], dtype=torch.int32), torch.tensor([count], dtype=torch.int32))
        return session.run(program, x, data_inputs=inputs)

    expected = cache.clone()
    expected[:, :, start : start + 11, :] = x[:, :, :11, :]
    torch.testing.assert_close(run(11), expected)
    torch.testing.assert_close(cache, expected)
    with pytest.raises(ValueError, match="bounds"):
        run(65)
    with pytest.raises(ValueError, match="packing axis"):
        mismatched = tir.GraphBuilder(
            dict(
                x=tir.TensorSpec(tuple(x.shape)),
                cache=tir.TensorSpec(tuple(cache.shape), "int8", packing=tir.Hmfp8Packing(axis=5 - axis)),
                valid=tir.TensorSpec((1,), "int32"),
                count=tir.TensorSpec((1,), "int32"),
            )
        )
        tir.lower_program(mismatched.build(mismatched.call(stage, *mismatched.inputs)))


@pytest.mark.skipif(not hasattr(tir, "LayerBinding"), reason="requires Tiiny IR LayerBinding")
def test_replace_component_with_packed_weight_bindings(tmp_path, monkeypatch):
    import tiiny_kernels as tk
    from tiiny_kernels.xh2.craft import packed_weight_key
    from tiiny_kernels.xh2.weights import WeightLayout

    monkeypatch.setattr("tiiny_kernels.xh2.craft.verify_bundle", lambda directory, spec: None)
    monkeypatch.setattr("tiiny_kernels.xh2.bundle.verify_bundle", lambda directory, spec: None)

    layout = WeightLayout.linear_w4(256, 192)
    x_port = tk.Port((1, 2, 256), "128C", (1, 1, 128))
    y_port = tk.Port((1, 2, 192), "128C", (1, 1, 128))
    ws_port = tk.Port((1, 1, 128), "NativeLayout", (1, 1, 1))
    spec = tk.KernelSpecV2(
        name="packed_proj",
        inputs=(x_port,),
        outputs=(y_port,),
        weights=(("w", layout.port),),
        weight_layouts=(("w", layout.fingerprint),),
        workspaces=(ws_port,),
    )
    stage = tk.ops.bind(tmp_path, kernel=spec)
    v1_stage = tk.ops.bind(tmp_path, kernel=tk.KernelSpec("v1_proj", inputs=(x_port,), output=y_port))
    row0 = tir.ConstantBinding(packed_weight_key(layout.fingerprint, "1" * 64), layout.port.spec())
    row1 = tir.ConstantBinding(packed_weight_key(layout.fingerprint, "2" * 64), layout.port.spec())
    bad_row = tir.ConstantBinding(packed_weight_key("f" * 64, "2" * 64), layout.port.spec())

    # Top-level single-call ConstantBinding replacement.
    g_top = tir.GraphBuilder({"x": x_port.spec()})
    comp_top = tir.stage(lambda x: x, name="proj", capacity=1)
    top_prog = g_top.build(g_top.call(comp_top, *g_top.inputs))
    replaced_top = tk.replace_component(top_prog, "proj", stage, weight_bindings={"w": row0})
    assert len(replaced_top.dataflow.readonly) == 1
    assert replaced_top.dataflow.readonly[0][1] == row0
    assert len(replaced_top.dataflow.buffers) == 1
    assert replaced_top.following[0].weight_layouts == spec.weight_layouts

    # Two-layer FlowLoop LayerBinding replacement with private workspace.
    loop_spec = replace(spec, outputs=(x_port,))
    loop_stage = tk.ops.bind(tmp_path, kernel=loop_spec)
    g_loop = tir.GraphBuilder({"x": x_port.spec()})
    (hx,) = g_loop.inputs
    comp_loop = tir.stage(lambda x: x, name="body", capacity=2)
    with g_loop.loop(2) as layer:
        g_loop.call(comp_loop, hx, outputs=(hx,), layer=layer)
    loop_prog = g_loop.build(hx)
    layer_col = tir.LayerBinding((row0, row1))
    replaced_loop = tk.replace_component(loop_prog, "body", loop_stage, weight_bindings={"w": layer_col})
    flow = replaced_loop.dataflow
    (w_port, w_bind) = flow.readonly[0]
    (ws_buf,) = flow.buffers
    (loop_op,) = flow.body
    call = loop_op.calls[0]
    assert w_bind == layer_col
    assert ws_buf.spec == ws_port.spec()
    assert call.layer_index == loop_op.index
    assert call.inputs == ("x", w_port.name, ws_buf.name)
    assert replaced_loop.following[0].capacity == 2
    assert replaced_loop.following[0].weight_layouts == loop_spec.weight_layouts

    # Validation / error paths.
    with pytest.raises(ValueError, match="choose only one"):
        tk.replace_component(top_prog, "proj", stage, weights={"w": "a"}, weight_bindings={"w": row0})
    with pytest.raises(ValueError, match="choose only one"):
        tk.replace_component(top_prog, "proj", stage, weight_fields={"w": "a"}, weight_bindings={"w": row0})
    with pytest.raises(ValueError, match="ExternalStageV2"):
        tk.replace_component(top_prog, "proj", v1_stage, weight_bindings={"w": row0})
    with pytest.raises(ValueError, match="active layer loop"):
        tk.replace_component(top_prog, "proj", stage, weight_bindings={"w": layer_col})
    with pytest.raises(ValueError, match="row count"):
        tk.replace_component(loop_prog, "body", loop_stage, weight_bindings={"w": tir.LayerBinding((row0,))})
    with pytest.raises(ValueError, match="layout mismatch"):
        tk.replace_component(loop_prog, "body", loop_stage, weight_bindings={"w": tir.LayerBinding((row0, bad_row))})
