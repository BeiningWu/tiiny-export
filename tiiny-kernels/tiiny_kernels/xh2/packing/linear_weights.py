"""Pack a pair of XH2 quantized weight planes without SDK or checkpoint dependencies."""

if __package__:
    from ..linear import ZERO_PAGE_BYTES
    from ..linear import weight_bytes as weight_bytes
else:
    # The FFN board probes also copy this file alone, without the tiiny_kernels package.
    ZERO_PAGE_BYTES = 73728

    def weight_bytes(depth: int, columns: int) -> int:
        steps = (depth + 1023) // 1024
        return 2 * depth * columns + 8 * (columns // 256) * steps * 4 * 1152 + ZERO_PAGE_BYTES


def macro_map(tile, step, macro, *, single_macro=True, groups):
    """Return output group, physical WB slots and logical 64-element K groups."""
    import numpy as np

    # The short first iteration broadcasts across two feature rows.
    tail = step == 0 and groups % 16 != 0
    span = 1 if tail and single_macro else 2
    output = ((tile * 4) % (8 * span) + macro) // span
    # WB rows are read high, middle, low. GM stores high, low, middle.
    local = (np.array([0, 2, 1])[:, None] * 3 * span + macro % span * 3 + np.arange(3)).ravel()
    live = local < (groups % 16 if tail else 16)
    return output, live, local[live] + ((groups - 1) // 16 - step) * 16


def pack_macros(cores, depth, columns, *, metadata_only=False, single_macro=True):
    """Arrange the exponent and scale bytes in hardware macro order."""
    import numpy as np

    cores = tuple(cores)
    if len(cores) != 2:
        raise ValueError("Expected two XH2 core partitions")
    if depth <= 1024 or depth % 1024 not in (0, 256) or columns <= 0 or columns % 256:
        raise ValueError("Unsupported projection dimensions")
    expected = (depth * columns, depth * columns // 64, depth * columns // 32)
    for core in cores:
        if len(core) != 3 or any(a.dtype != np.uint8 or a.size != n for a, n in zip(core, expected)):
            raise ValueError("Expected uint8 mantissa, exponent and scale planes matching the projection")
    offset = 18432 if metadata_only else 0
    blocks, groups = columns // 256, depth // 64
    iterations = (groups + 15) // 16
    out = np.zeros((2, 4, blocks, iterations, 4, 19584 - offset), np.uint8)
    for core, (weight, exp, scale) in enumerate(cores):
        # Quantization constants use tile-major 4W64C storage, unlike the mantissa.
        fields = (
            (0, weight.reshape(blocks * 8, groups, 2048)),
            (18688, exp.reshape(4, blocks * 2, groups, 32).transpose(1, 0, 2, 3).reshape(blocks * 8, groups, 32)),
            (19008, scale.reshape(4, blocks * 2, groups, 64).transpose(1, 0, 2, 3).reshape(blocks * 8, groups, 64)),
        )
        for tile in range(4):
            for step in range(iterations):
                for macro in range(4):
                    group, live, k = macro_map(tile, step, macro, single_macro=single_macro, groups=groups)
                    oc = np.arange(blocks) * 8 + group
                    # The unused K groups, bias and the exponent alignment gap stay zero.
                    for start, data in fields:
                        if start < offset:
                            continue
                        start -= offset
                        width = data.shape[-1]
                        view = out[core, tile, :, step, macro, start : start + 9 * width].reshape(blocks, 9, width)
                        view[:, live] = data[oc[:, None], k]
    return out.reshape(1, 1, -1).view(np.int8)


def pack_weights(cores, depth: int, columns: int, *, single_macro=True):
    """Pack two (mantissa, exponent, scale) byte triples. Columns are per core."""
    import numpy as np

    cores = tuple(cores)
    fields = pack_macros(cores, depth, columns, metadata_only=True, single_macro=single_macro)
    mantissas = [w.ravel().view(np.int8) for w, _, _ in cores]
    return np.concatenate((*mantissas, fields.ravel(), np.zeros(ZERO_PAGE_BYTES, np.int8))).reshape(1, 1, -1)
