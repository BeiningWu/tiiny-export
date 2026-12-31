"""Source-backed kernels and compatibility re-exports. Precompiled operators only need KernelSpec."""

from .recipe import Kernel, TranslationUnit
from .spec import KernelSpec, Port
from .xh2.bundle import sha, verify
from .xh2.craft import Registry


__all__ = ["Kernel", "KernelSpec", "Port", "Registry", "TranslationUnit", "sha", "verify"]
