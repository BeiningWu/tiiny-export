"""XH2 device compatibility shared by compilation, direct simulation and replay."""

import os
import re
import threading
from collections.abc import Mapping


# The Tiiny IR XH2 deployment path links with --hmcc-march=v2. This version
# describes the device code contract, independent of the external-stage ABI.
COMPAT_VERSION = 2

# The native runner temporarily installs its settings in os.environ. Readers
# must take this same lock when deriving defaults or copying a worker environment.
_ENV_LOCK = threading.RLock()


def resolve_subtarget(extra_env: Mapping[str, str] | None = None) -> str:
    """Pin ISIM's cached subtarget before loading the library, without changing the parent environment."""
    if extra_env and "RUN_ON_SUBTARGET" in extra_env:
        value = str(extra_env["RUN_ON_SUBTARGET"])
    else:
        with _ENV_LOCK:
            value = os.environ.get("RUN_ON_SUBTARGET", str(COMPAT_VERSION))
    # Python int(..., 0) also accepts e.g. 0b10 and underscores that the native
    # simulator's strtoul does not interpret as the same version.
    try:
        if not re.fullmatch(r"[0-9]+|0[xX][0-9a-fA-F]+", value):
            raise ValueError
        version = int(value, 16 if value[:2].lower() == "0x" else 10)
    except ValueError:
        raise ValueError(f"Invalid RUN_ON_SUBTARGET={value!r}, expected {COMPAT_VERSION}") from None
    if version != COMPAT_VERSION:
        raise ValueError(f"XH2 V{COMPAT_VERSION} kernels require RUN_ON_SUBTARGET={COMPAT_VERSION}, got {value!r}")
    return str(version)
