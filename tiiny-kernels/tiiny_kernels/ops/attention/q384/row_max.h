// Q384 x KV1024 FP16 scores. Each VP reduces three groups of 32 queries.
// The control and buffer fields both encode SM addresses in 16-byte units.
namespace row_max {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;

template<unsigned Group, unsigned VP, unsigned Signal, uint64_t DstBase = 3006464 / 16>
TK_DEVICE_INLINE void issue() {
    static_assert(Group < 12 && VP < 4 && Signal < 512);
    constexpr uint64_t src        = Group * (32 * 1024 * 2 / 16);
    constexpr uint64_t dst        = DstBase + Group * (32 * 2 / 16);
    constexpr uint64_t completion = Signal ? VectorCmd::Sync | Signal : 0;
    constexpr uint64_t control    = VectorCmd::addresses(src, dst) | VectorCmd::Input | completion;
    constexpr uint64_t buffers    = VectorCmd::buffers(src, dst);
    tiiny::vector::issueSplit<VP>(VectorCmd::Maximum, control, VectorLayout<1, 1024, 4, 4>::bits, buffers, 0);
}

// The regular and streamed paths issue one group per VP in each round.
// Streaming reserves 210..217 for the V transpose, so its completions start at 231.
template<unsigned Index, unsigned First = 210, uint64_t DstBase = 3006464 / 16>
TK_DEVICE_INLINE void roundRobin() {
    static_assert(Index < 12 && (First == 210 || First == 231));
    constexpr unsigned vp = Index % 4;
    issue<vp * 3 + Index / 4, vp, Index >= 8 ? First + vp : 0, DstBase>();
}

// The split DMA makes groups 0..7 available before groups 8..11.
template<unsigned Group>
TK_DEVICE_INLINE void split() {
    constexpr unsigned vp = Group % 4;
    issue<Group, vp, Group >= 8 ? 210 + vp : 0>();
}
} // namespace row_max
