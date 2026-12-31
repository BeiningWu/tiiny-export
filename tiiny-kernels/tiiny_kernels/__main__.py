"""Allow python -m tiiny_kernels without a console script installation."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
