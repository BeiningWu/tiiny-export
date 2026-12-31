namespace tiles {
using Ports          = Config::PortSlots;
using Sm             = Config::Sm;
constexpr uint32_t R = Config::Rows, C = Config::Width, D = Config::Width;
static_assert(Config::Heads % 2 == 0 && Config::Capacity % 256 == 0);
static_assert(R == 64 && C == 128);
constexpr unsigned G32E8 = 1, TensorEngine = 7, VectorProcessor = 8;
constexpr auto sm = static_cast<uint32_t>(MemSpaceKind::SM);

TK_DEVICE TensorDesc desc(unsigned addr, bool packed) {
    Layout layout(std::array<Component, 1>{Component({8, -1})});
    unsigned step = packed ? 64 : 128;
    return TensorDesc{{1, R, D}, {R * step, step, step}, layout, addr, sm, packed ? Dtype::INT8 : Dtype::FP16, AddrMode::UNIVERSAL};
}

TK_DEVICE void pack(Context &ctx, unsigned src, unsigned dst) {
    std::array<TensorDesc, 2> tensors{desc(dst, true), desc(src, false)};
    primitive_xh2_bfp_cast(ctx, KernelConfig{}, tensors, G32E8, 2, 0);
    syncUnit(ctx, VectorProcessor);
    barrier::rvWaitForSyncCmdDone(ctx);
}

TK_DEVICE void product(Context &ctx, unsigned a) {
    const Layout i8(std::array<Component, 1>{Component({8, -1})});
    const Layout f16(std::array<Component, 1>{Component({7, -1})});
    TensorDesc y{{1, R, C}, {R * 64, 64, 64}, f16, Sm::Piece, sm, Dtype::FP16, AddrMode::UNIVERSAL};
    TensorDesc w{{1, 1, D, C}, {D * 64, D * 64, 64, 64}, i8, Sm::Weight, sm, Dtype::INT8, AddrMode::UNIVERSAL};
    std::array<TensorDesc, 3> tensors{y, desc(a, true), w};
    std::array<WorkspaceDesc, 1> ws{WorkspaceDesc{Sm::Workspace, 4 * Config::WorkspaceBytes, 1, sm}};
    int64_t segments[] = {1, 1, 0, 0, 0, 0, 0, 0}, kernel[] = {1, 1, D, C}, stride[] = {1, 1}, padding[] = {0, 0};
    barrier::alignRvInThisCore(ctx, true);
    tiiny::tensor::issue(ctx, KernelConfig{}, tensors, ws, segments, kernel, stride, padding);
    syncUnit(ctx, TensorEngine);
    barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace tiles
