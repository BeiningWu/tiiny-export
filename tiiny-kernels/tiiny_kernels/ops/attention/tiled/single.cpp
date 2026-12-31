// Six inputs plus scratch. The control bitset is supplied by the caller, one bit per KV block.
TK_KERNEL() {
    using namespace tiled;
    const int raw         = static_cast<int>(readScalarInGm(ctx, Spaces::Blocks, 4, 0, true, 4, Capacity / 1024));
    const unsigned blocks = raw < 1 ? 1 : (raw > int(Capacity / 1024) ? Capacity / 1024 : raw);
    const auto zeros      = readScalarInGm(ctx, Spaces::ZeroMask, 8, 0, false, 8, 0);
    const auto saved      = ctx.numOfInput;
    ctx.numOfInput        = BlockSlots::Inputs;
    window<384>(ctx, ctx.variableMemSpaces, 0, blocks, zeros);
    ctx.numOfInput = saved;
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
