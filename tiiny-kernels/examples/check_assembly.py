"""Compare generated and handwritten Add and fused objects, including relocations."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import manual
from pointwise import add, fused_add_mul

from tiiny_kernels import Schedule
from tiiny_kernels.ops import AddOp
from tiiny_kernels.xh2.compiler import compile_unit, hdpl_toolchain_fingerprint


def disassemble(kernel: object, directory: Path) -> str:
    flags, _ = hdpl_toolchain_fingerprint()
    obj = compile_unit(kernel.translation_units[0], directory, flags, output_name="map.o", symbol="probe")
    objdump = Path(flags[0]).with_name("llvm-objdump")
    return subprocess.check_output([objdump, "-dr", obj], text=True)


def main() -> None:
    with TemporaryDirectory() as tmp:
        for rows, width in [(2, 128), (128, 128), (512, 512)]:
            original = disassemble(AddOp(rows, width).build(), Path(tmp))
            generated = disassemble(add.build((1, rows, width)), Path(tmp))
            if "vfadd" not in original or original != generated:
                raise RuntimeError(f"Add disassembly mismatch for {rows} x {width}")
            print(rows, width, "identical Add disassembly with relocations")
        fused = disassemble(fused_add_mul.build((1, 128, 128)), Path(tmp))
        if "vfadd" not in fused or "vfmul" not in fused:
            raise RuntimeError("Expected vector addition and multiplication in fused kernel")
        for stripes, schedule in ((None, Schedule(chunk=32768)), (16, Schedule()), (16, Schedule(stripes=16))):
            shape = (1, 512, 4096)
            original = disassemble(manual.fused_add_mul(shape, stripes=stripes), Path(tmp))
            generated = disassemble(fused_add_mul.build(shape, schedule=schedule), Path(tmp))
            if original != generated:
                raise RuntimeError(f"Fused disassembly mismatch for stripes={stripes}")
            print(shape, schedule, "identical fused disassembly with relocations")


if __name__ == "__main__":
    main()
