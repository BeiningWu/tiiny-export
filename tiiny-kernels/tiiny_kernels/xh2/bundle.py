"""Read, inspect and publish XH2 bundles independently of the SDK."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..recipe import Kernel
from ..spec import KernelSpec, KernelSpecV2, Port, _writable_inputs
from .target import COMPAT_VERSION


@dataclass(frozen=True)
class BundleInfo:
    """Physical inputs include shared constants, private buffers and SDK scratch."""

    symbol: str
    ncore: int
    has_lut: bool
    input_count: int
    output_count: int
    name: str | None = None
    recipe_sha256: str | None = None
    rv0_safe: bool = False
    writable_inputs: tuple[int, ...] = ()
    rvv_audit: str | None = None
    compat_version: int | None = None


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_bundle(directory: Path) -> BundleInfo:
    """Read high-level identity from model.json and lut.npy without re-verifying checksums."""
    directory = Path(directory).resolve()
    document = json.loads((directory / "model.json").read_bytes())
    model = document["Model"]
    identity = document.get("tiiny_kernel", {})
    if "tiiny_kernel" in document and (
        not isinstance(identity, dict)
        or not isinstance(identity.get("name"), str)
        or not identity["name"]
        or not isinstance(identity.get("recipe_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", identity["recipe_sha256"])
        or type(identity.get("rv0_safe", False)) is not bool
        or ("rvv_audit" in identity and not isinstance(identity["rvv_audit"], str))
    ):
        raise ValueError("Invalid kernel implementation identity")
    # Earlier archives did not record the fixed V2 launcher version.
    if "compat_version" in identity:
        version = identity["compat_version"]
        if type(version) is not int or version != COMPAT_VERSION:
            raise ValueError(f"Unsupported XH2 compatibility version {version!r}, expected {COMPAT_VERSION}")
    return BundleInfo(
        symbol=model["model_name"],
        ncore=model["ncore"],
        has_lut=(directory / "lut.npy").exists(),
        input_count=len(model["inputs"]),
        output_count=len(model["outputs"]),
        name=identity.get("name"),
        recipe_sha256=identity.get("recipe_sha256"),
        rv0_safe=identity.get("rv0_safe", False),
        rvv_audit=identity.get("rvv_audit"),
        compat_version=identity.get("compat_version"),
        # Exclude scratch here. The V2 contract also excludes constants and private buffers.
        writable_inputs=_writable_inputs(document.get("tiiny_writable_inputs", ()), len(model["inputs"]) - 1),
    )


def write_manifest(directory: Path, metadata: dict) -> None:
    for name, value in metadata.items():
        (directory / name).write_text(json.dumps(value))
    tracked = set(metadata) | {"block.a"}
    if (directory / "lut.npy").exists():
        tracked.add("lut.npy")
    hashes = {name: sha(directory / name) for name in sorted(tracked)}
    (directory / "checksums.json").write_text(json.dumps(hashes))


def verify(directory: Path, metadata: dict, lut: bool) -> None:
    expected = set(metadata) | {"block.a"}
    if lut:
        expected.add("lut.npy")
    hashes = json.loads((directory / "checksums.json").read_text())
    if hashes != {name: sha(directory / name) for name in expected}:
        raise ValueError("Kernel cache checksum mismatch")
    for name, data in metadata.items():
        if json.loads((directory / name).read_text()) != json.loads(json.dumps(data)):
            raise ValueError(f"Unexpected kernel ABI in {name}")


def bundle_digest(directory: str | Path) -> str:
    """Return the SHA-256 digest of a published bundle's checksums.json."""
    return sha(Path(directory).resolve() / "checksums.json")


def verify_bundle(directory: Path, spec: KernelSpec | KernelSpecV2 | Kernel) -> None:
    """Verify the recipe when supplied. A bare port spec explicitly checks only ABI and file integrity."""
    info = inspect_bundle(directory)
    recipe = spec if isinstance(spec, Kernel) else None
    if recipe is not None:
        spec = recipe.spec
    metadata = spec.metadata(info.symbol)
    if info.name is not None:
        metadata["model.json"]["tiiny_kernel"] = {"name": info.name, "recipe_sha256": info.recipe_sha256}
        if info.rv0_safe:
            metadata["model.json"]["tiiny_kernel"]["rv0_safe"] = True
        if info.rvv_audit is not None:
            metadata["model.json"]["tiiny_kernel"]["rvv_audit"] = info.rvv_audit
        if info.compat_version is not None:
            metadata["model.json"]["tiiny_kernel"]["compat_version"] = info.compat_version
    verify(directory, metadata, lut=spec.lut_header is not None)
    if recipe is not None:
        from .compiler import implementation_key
        from .rvv import verify_audit

        if info.recipe_sha256 is None:
            raise ValueError(f"{spec.name}: missing kernel implementation identity, recompile the bundle")
        if (
            info.name != recipe.name
            or info.rv0_safe != recipe.rv0_safe
            or info.recipe_sha256 != implementation_key(recipe)
        ):
            raise ValueError(
                f"Kernel implementation mismatch for {recipe.name!r}: "
                f"got {info.name!r} ({info.recipe_sha256}), check the formula and schedule"
            )
        verify_audit(recipe, info.rvv_audit)


@dataclass(frozen=True)
class VerifiedBundle:
    """An archive whose physical descriptors agree with a reconstructed V1 or V2 contract."""

    directory: Path
    info: BundleInfo
    spec: KernelSpec | KernelSpecV2
    model_doc: dict
    abi_doc: dict
    digest: str


def _read_port(desc: dict, layout: str, cache_roles: dict) -> Port:
    dtype = desc["dtype"]
    decode = dtype.get("decode", {})
    port = Port(
        tuple(desc["shape"]),
        layout,
        tuple(desc["layout_block_shape"]),
        f"{dtype['code']}{dtype['bits']}",
        axis=decode.get("axis"),
        cache_role=cache_roles.get(desc["name"]),
    )
    if port.dtype not in ("float16", "float32", "int32", "int8"):
        raise ValueError(f"Unsupported XH2 port dtype {dtype}")
    if list(port.describe(0, "port")["strides"]) != desc["strides"]:
        port = replace(port, strides=tuple(desc["strides"]))
    return port


def load_bundle(directory: str | Path) -> VerifiedBundle:
    """Read a standalone archive using the same contract and integrity checks as Craft."""
    root = Path(directory).expanduser().resolve()
    try:
        info = inspect_bundle(root)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", info.symbol):
            raise ValueError("Invalid XH2 entry symbol")
        if type(info.ncore) is not int or info.ncore not in (1, 2):
            raise ValueError(f"Unsupported XH2 core count: {info.ncore}")
        doc = json.loads((root / "model.json").read_bytes())
        abi = json.loads((root / "abi.json").read_bytes())
        version = abi["version"]
        if abi["target"] != "xh2" or type(version) is not int or version not in (1, 2):
            raise ValueError(f"Unsupported XH2 kernel ABI: {abi}")
        model = doc["Model"]
        # A legacy archive without this field has plain tensor ports. A matching
        # packing axis alone does not establish cache ownership.
        cache_roles = doc.get("tiiny_cache_roles", {})
        if not isinstance(cache_roles, dict):
            raise ValueError("Expected a cache role map in model.json")
        in_layouts = json.loads((root / "input_layouts.json").read_bytes())
        out_layouts = json.loads((root / "output_layouts.json").read_bytes())
        # The SDK layout vector ends with the scratch layout and a sentinel.
        operands = tuple(
            _read_port(p, layout, cache_roles) for p, layout in zip(model["inputs"][:-1], in_layouts[:-2], strict=True)
        )
        outputs = tuple(
            _read_port(p, layout, cache_roles) for p, layout in zip(model["outputs"], out_layouts, strict=True)
        )
        constants = model["kernels"][0]["constants"]
        lut_header = None
        if constants:
            lut_header = dict(constants[0])
            lut_header.pop("file_path")
        if bool(constants) != info.has_lut:
            raise ValueError("Kernel LUT and constant descriptors disagree")
        name = info.name or info.symbol
        if version == 1:
            if not operands or len(outputs) != 1:
                raise ValueError("V1 requires data inputs and one output")
            spec = KernelSpec(name, operands, outputs[0], lut_header, info.ncore, writable_inputs=info.writable_inputs)
        else:
            names, workspace_count = abi["weights"], abi["workspaces"]
            if not isinstance(names, list) or type(workspace_count) is not int or workspace_count < 0:
                raise ValueError("Invalid kernel weights or workspace count")
            workspace_start = len(operands) - workspace_count
            data_count = workspace_start - len(names)
            if data_count < 1:
                raise ValueError("V2 requires at least one data input")
            spec = KernelSpecV2(
                name=name,
                inputs=operands[:data_count],
                outputs=outputs,
                weights=tuple(zip(names, operands[data_count:workspace_start], strict=True)),
                weight_layouts=tuple(doc.get("tiiny_weight_layouts", {}).items()),
                workspaces=operands[workspace_start:],
                ncore=info.ncore,
                lut_header=lut_header,
                writable_inputs=info.writable_inputs,
            )
        verify_bundle(root, spec)
        if not (root / "block.a").stat().st_size:
            raise ValueError("Empty kernel archive")
        return VerifiedBundle(root, info, spec, doc, abi, bundle_digest(root))
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Malformed XH2 kernel bundle at {root}: {exc}") from exc
