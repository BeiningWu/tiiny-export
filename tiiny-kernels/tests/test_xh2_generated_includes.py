"""Check that generated-header lookup agrees with HDPL and invalidates stale bundles."""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from tiiny_kernels.kernel_op import KernelPlan
from tiiny_kernels.recipe import Kernel, TranslationUnit
from tiiny_kernels.spec import KernelSpec, KernelSpecV2, Port
from tiiny_kernels.xh2.config_gen import ConfigHeader, SmAllocation, SmLayout
from tiiny_kernels.xh2.dependencies import DependencyCache
from tiiny_kernels.xh2.includes import DynamicIncludeError


def test_generated_entry_derives_slots_and_assertions_from_the_full_abi():
    p = Port((128,), "128C", (128,))
    spec = KernelSpecV2(
        name="weighted",
        inputs=(p,),
        weights=(("bias", p),),
        workspaces=(Port((128,), "NativeLayout", (1,)),),
        outputs=(p, p),
    )
    fields = dict(
        filename="params.h",
        namespace="tiiny::example",
        input_names=("Input",),
        weight_names={"bias": "Offset"},
        workspace_names=("Temporary",),
        output_names=("Result", "State"),
        sm=SmLayout((SmAllocation("Batch", 0, 256),)),
    )
    header = ConfigHeader.from_spec(spec, input_aliases={"Residual": "Input"}, **fields)
    assert header.entry_scoped and header.spec is spec
    assert dict(header.slots.items) == {
        "Input": 0,
        "Offset": 1,
        "Temporary": 2,
        "Scratch": 3,
        "Result": 4,
        "State": 5,
        "Residual": 0,
    }
    for field, macro in (
        ("Offset", "WEIGHT"),
        ("Temporary", "WORKSPACE"),
        ("Result", "OUTPUT"),
        ("Scratch", "SCRATCH"),
    ):
        assert f"Config::PortSlots::{field} == TIINY_{macro}_SLOT" in header.abi_checks
    with pytest.raises(ValueError, match="data input"):
        ConfigHeader.from_spec(spec, input_aliases={"Residual": "Offset"}, **fields)


def test_plan_shares_configuration_without_entry_flags(tmp_path):
    p = Port((128,), "128C", (128,))
    spec = KernelSpec("shared", (p,), p)
    cfg = ConfigHeader.from_spec(
        spec,
        filename="shared.h",
        namespace="tiiny::shared",
        input_names=("Input",),
        sm=SmLayout((SmAllocation("A", 0, 256),)),
        entry_scoped=False,
    )
    plan = KernelPlan(spec, config=cfg, defines=(("COMMON", "2"),))
    source = tmp_path / "helper.cpp"
    source.write_text('#include "shared.h"\n#include "role.h"\n')
    unit = plan.unit_from_file(
        source, name="helper", defines=(("ROLE", "1"),), generated_headers=(("role.h", "constexpr int value = 1;"),)
    )
    recipe = plan.from_source('#include "shared.h"\n', units=(unit,))
    entry, helper = recipe.translation_units
    assert entry.is_entry and not helper.is_entry
    assert entry.generated_headers == (cfg.as_tuple(),)
    assert cfg.as_tuple() in helper.generated_headers
    assert helper.defines == (("COMMON", "2"), ("ROLE", "1"))
    assert helper.include_dirs == (tmp_path.resolve(),)
    override = plan.unit_from_file(source, name="alternate", defines=(("COMMON", "3"),))
    assert override.defines == (("COMMON", "3"),)
    changed = replace(helper, generated_headers=(cfg.as_tuple(), ("role.h", "constexpr int value = 2;")))
    assert replace(recipe, units=(changed,)).key([]) != recipe.key([])
    with pytest.raises(ValueError, match="Conflicting generated"):
        plan.unit_from_file(source, name="helper", generated_headers=(("shared.h", "stale"),))
    with pytest.raises(ValueError, match="entry_scoped"):
        replace(plan, config=replace(cfg, entry_scoped=True)).unit_from_file(source, name="helper")


def test_generated_file_conflicts_with_nonadjacent_descendant():
    headers = (("dir/cfg", ""), ("dir/cfg.h", ""), ("dir/cfg/sub.h", ""))
    with pytest.raises(ValueError, match="path conflict"):
        TranslationUnit("entry", "", generated_headers=headers)


def test_generated_kernel_preserves_v1_abi_and_layout_diagnostics(tmp_path):
    source = tmp_path / "kernel.cpp"
    source.write_text('#include "cfg.h"\n')
    port = Port((1, 64), "64C", (1, 64))
    spec = KernelSpec("test", (port,), port)
    layout = SmLayout((SmAllocation("BufA", 0, 256),))
    kernel = Kernel.from_file(spec, source, generated_headers=(("cfg.h", ""),), sm_layout=layout)
    plain = replace(kernel, sm_layout=None)
    assert kernel == plain and hash(kernel) == hash(plain)
    assert kernel.key([]) == plain.key([])
    assert kernel.with_spec(replace(spec, name="alias")).sm_layout is layout
    with pytest.raises(ValueError, match="generated_headers"):
        kernel.with_spec(replace(spec, ncore=1))
    with pytest.raises(ValueError, match="generated_headers"):
        kernel.with_spec(replace(spec, writable_inputs=(0,)))


@pytest.mark.parametrize("path", ["a.cpp/x.h", "a.d/x.h", "a.o/x.h", "a.device.o/x.h", "build.log", "build.log/x.h"])
def test_generated_header_cannot_shadow_build_artifacts(path, tmp_path):
    with pytest.raises(ValueError, match="collides"):
        TranslationUnit("a", "", generated_headers=((path, ""),))
    with pytest.raises(ValueError, match="collides"):
        DependencyCache(tmp_path, []).resolve("a.cpp", "", [], generated={path: ""})


def _kernel(include_dirs: tuple[Path, ...], wrapper: str) -> Kernel:
    port = Port((1, 64), "64C", (1, 64))
    return Kernel(
        "lookup",
        '#include <tiiny/xh2/core/device.h>\n#include "dir/wrapper.h"\n'
        "HDPL_KEYWORD_DEVICE void TIINY_ENTRY(Context &) { volatile int x = OFFSET; (void)x; }\n",
        (port,),
        port,
        include_dirs=include_dirs,
        generated_headers=(("dir/wrapper.h", wrapper), ("cfg.h", "#define OFFSET 23\n")),
    )


@pytest.mark.parametrize(
    ("directive", "uses_disk"),
    [
        ('#include "../cfg.h"', False),
        ('#include "../dir/../cfg.h"', False),
        ('#include "cfg.h"', True),
        ("#include <cfg.h>", True),
    ],
)
def test_nested_generated_header_lookup(tmp_path, directive, uses_disk):
    header = tmp_path / "cfg.h"
    header.write_text("#define OFFSET 41\n")
    kernel = _kernel((tmp_path,), directive)
    before = kernel.key([])
    header.write_text("#define OFFSET 42\n")
    assert (kernel.key([]) != before) == uses_disk


def _paired_roots(base: Path) -> Kernel:
    left, right = base / "left", base / "right"
    for root, value in ((left, 2), (right, 3)):
        root.mkdir(parents=True)
        (root / "factor.h").write_text(f"#define FACTOR {value}\n")
        (root / f"{root.name}.h").write_text(
            f'#include "factor.h"\nconstexpr int {root.name} = FACTOR;\n#undef FACTOR\n'
        )
    return _kernel((left, right), '#include "left.h"\n#include "right.h"\n#define OFFSET (left - right)\n')


def _swap_factors(kernel: Kernel) -> None:
    left, right = (folder / "factor.h" for folder in kernel.include_dirs)
    first, second = left.read_text(), right.read_text()
    left.write_text(second)
    right.write_text(first)


def test_same_named_headers_have_portable_root_identities(tmp_path, monkeypatch):
    monkeypatch.setenv("CPATH", str(tmp_path / "unrelated"))
    kernel = _paired_roots(tmp_path / "original")
    before = kernel.key([])
    assert _paired_roots(tmp_path / "relocated").key([]) == before
    _swap_factors(kernel)
    assert kernel.key([]) != before


@pytest.mark.parametrize("ambient", [False, True], ids=["two-roots", "cpath"])
def test_verify_rejects_stale_header_bindings(tmp_path, monkeypatch, ambient):
    if not shutil.which("hdplc++"):
        pytest.skip("Requires HDPL")
    pytest.importorskip("tiiny_ir")
    cache = tmp_path / "cache"
    if ambient:
        include = tmp_path / "ambient"
        include.mkdir()
        monkeypatch.setenv("CPATH", str(include))
        factor = include / "factor.h"
        factor.write_text("#define OFFSET 2\n")
        kernel = _kernel((), '#include "factor.h"\n')
        with pytest.raises(DynamicIncludeError, match="Environment-dependent"):
            kernel.key([])
    else:
        kernel = _paired_roots(tmp_path)
    old = kernel.compile(cache)
    kernel.verify(old)
    if ambient:
        factor.write_text("#define OFFSET 3\n")
    else:
        _swap_factors(kernel)
    for check in (kernel.verify, kernel.bind):
        with pytest.raises(ValueError, match="implementation mismatch"):
            check(old)
    new = kernel.compile(cache)
    assert new != old
    kernel.verify(new)
    assert kernel.compile(cache) == new


def test_nonexistent_generated_directory_falls_through_to_disk(tmp_path):
    (tmp_path / "sub").mkdir()
    header = tmp_path / "cfg.h"
    header.write_text("#define OFFSET 41\n")
    kernel = replace(_kernel((tmp_path,), ""), source='#include "sub/../cfg.h"\n')
    before = kernel.key([])
    header.write_text("#define OFFSET 42\n")
    assert kernel.key([]) != before


def test_search_inventory_includes_empty_directories(tmp_path):
    cpp = shutil.which("c++")
    if not cpp:
        pytest.skip("Requires a C++ preprocessor")
    first, second = tmp_path / "first", tmp_path / "second"
    for directory in (first, second):
        directory.mkdir()
        (directory / "cfg.h").touch()
    (second / "sub").mkdir()
    command = [cpp, "-I", str(first), "-I", str(second)]

    def resolve():
        cache = DependencyCache(tmp_path / "cache", [])
        deps = cache.resolve("entry.cpp", "#include <sub/../cfg.h>\n", command)
        return {Path(name).resolve() for name in deps.files}

    assert second / "cfg.h" in resolve()
    (first / "sub").mkdir()
    assert first / "cfg.h" in resolve()


def test_cache_under_include_directory_does_not_change_implementation(tmp_path):
    cpp = shutil.which("c++")
    if not cpp:
        pytest.skip("Requires a C++ preprocessor")
    include = tmp_path / "include"
    include.mkdir()
    leaf = include / "cfg.h"
    leaf.write_text("#define OFFSET 41\n")
    command = [cpp, "-I", str(include), '-DHEADER="cfg.h"']

    def resolve(cache):
        return DependencyCache(cache, []).resolve("entry.cpp", "#include HEADER\n", command)

    built = resolve(include / "cache")
    checked = resolve(tmp_path / "verify")
    assert built.manifest.stem != checked.manifest.stem
    assert built.key == checked.key
    leaf.write_text("#define OFFSET 42\n")
    assert resolve(tmp_path / "verify").key != built.key


def test_preprocessing_tracks_existence_without_invalidating_unrelated_objects(tmp_path):
    cpp = shutil.which("c++")
    if not cpp:
        pytest.skip("Requires a C++ preprocessor")
    include = tmp_path / "include"
    include.mkdir()
    source = '#if __has_include("optional.h")\nint value = 42;\n#else\nint value = 19;\n#endif\n'

    def resolve():
        return DependencyCache(tmp_path / "cache", []).resolve("entry.cpp", source, [cpp, "-I", str(include)])

    initial = resolve()
    (include / "unrelated.h").touch()
    unrelated = resolve()
    assert unrelated.manifest != initial.manifest and unrelated.key == initial.key
    (include / "optional.h").touch()
    selected = resolve()
    assert selected.files == initial.files and selected.key != initial.key


def test_generated_has_include_cannot_verify_old_bundle(tmp_path):
    inc = tmp_path / "inc"
    inc.mkdir()
    wrapper = '#if __has_include("optional.h")\n#define OFFSET 42\n#else\n#define OFFSET 19\n#endif\n'
    kernel = _kernel((inc,), wrapper)
    with pytest.raises(DynamicIncludeError, match="__has_include"):
        kernel.key([])
    if not shutil.which("hdplc++"):
        pytest.skip("Requires HDPL")
    pytest.importorskip("tiiny_ir")
    bundle = kernel.compile(inc / "cache")
    kernel.verify(bundle)
    (inc / "unrelated.h").touch()
    assert kernel.compile(inc / "cache") == bundle
    (inc / "optional.h").touch()
    with pytest.raises(ValueError, match="implementation mismatch"):
        kernel.verify(bundle)
    assert kernel.compile(inc / "cache") != bundle


def test_quoted_header_beside_symlink_is_tracked_offline(tmp_path):
    inc = tmp_path / "inc"
    inc.mkdir()
    (tmp_path / "outer.h").write_text('#include "cfg.h"\n')
    (inc / "outer.h").symlink_to(tmp_path / "outer.h")
    alias_leaf = inc / "cfg.h"
    real_leaf = tmp_path / "cfg.h"
    alias_leaf.write_text("#define OFFSET 41\n")
    real_leaf.write_text("#define OFFSET 51\n")
    kernel = _kernel((inc,), "#include <outer.h>\n")
    before = kernel.key([])
    real_leaf.write_text("#define OFFSET 52\n")
    assert kernel.key([]) == before
    alias_leaf.write_text("#define OFFSET 42\n")
    assert kernel.key([]) != before


def test_include_next_requires_depfile_and_rejects_stale_bundle(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "next.h").write_text("#include_next <next.h>\n")
    selected = second / "next.h"
    selected.write_text("#define OFFSET 41\n")
    kernel = _kernel((first, second), "#include <next.h>\n")
    with pytest.raises(DynamicIncludeError, match="include_next"):
        kernel.key([])

    if not shutil.which("hdplc++"):
        pytest.skip("Requires HDPL")
    pytest.importorskip("tiiny_ir")
    bundle = kernel.compile(first / "cache")
    kernel.verify(bundle)
    selected.write_text("#define OFFSET 42\n")
    with pytest.raises(ValueError, match="implementation mismatch"):
        kernel.verify(bundle)
    assert kernel.compile(first / "cache") != bundle
