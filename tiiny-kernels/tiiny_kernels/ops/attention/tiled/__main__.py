"""Build verified Q384 window archives from the installed wheel and XH2 toolchain."""

import argparse
from pathlib import Path

from ..profile import Q384_PROFILE
from .archive import build_base, build_callbacks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New archive directory")
    parser.add_argument("--capacity", type=int, default=Q384_PROFILE.capacity)
    args = parser.parse_args()

    base = args.output / "base.a"
    build_base(base, capacity=args.capacity)
    print(build_callbacks(args.output, base=base))


if __name__ == "__main__":
    main()
