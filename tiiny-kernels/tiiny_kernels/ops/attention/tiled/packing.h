// Inlined into the Q384 block archive. The scheduler owns the conversion and receive waits.
#include <tiiny/xh2/core/hdpl.h>

namespace pv {
template<unsigned Slice>
TK_DEVICE_INLINE void pack() {
    static_assert(Slice < 6);
    constexpr unsigned ready = Slice == 0 ? 239 : 257 + (Slice - 1) * 34;
    constexpr uint64_t src   = 98304 + (Slice % 2) * 8192;
    constexpr uint64_t dst   = 114688 + (Slice % 2) * 4096;
    tiiny::hmfp8::pack32x1024<0, src, dst, ready>();
    tiiny::hmfp8::pack32x1024<2, src + 4096, dst + 2048, ready + 1>();
}

template<unsigned Slice>
TK_DEVICE_INLINE void packVp4() {
    static_assert(Slice < 6);
    constexpr unsigned ready = Slice == 0 ? 235 : 253 + (Slice - 1) * 34;
    constexpr uint64_t src   = 98304 + (Slice % 2) * 8192;
    constexpr uint64_t dst   = 114688 + (Slice % 2) * 4096;
    tiiny::hmfp8::pack16x1024<0, src + 0, dst + 0, ready + 0>();
    tiiny::hmfp8::pack16x1024<1, src + 2048, dst + 1024, ready + 1>();
    tiiny::hmfp8::pack16x1024<2, src + 4096, dst + 2048, ready + 2>();
    tiiny::hmfp8::pack16x1024<3, src + 6144, dst + 3072, ready + 3>();
}

constexpr unsigned arrival_base(unsigned slice) {
    return slice == 5 ? 411 : 259 + slice * 34;
}

template<unsigned Slice, unsigned Sender, unsigned Target>
TK_DEVICE_INLINE void send(Context &ctx) {
    static_assert(Slice < 6 && Sender < 4 && Target < 4);
    constexpr unsigned done = arrival_base(Slice) + Sender;
    constexpr uint64_t src  = 114688 + (Slice % 2) * 4096 + Target * 4;
    constexpr uint64_t dst  = 49152 + (Sender * 6 + Slice) * 1024;
    constexpr unsigned mask = Target == Sender ? 0 : 1u << Target;
    tiiny::dma::copyStripes<src, dst, mask, done>(ctx);
}

template<unsigned Slice, unsigned Sender>
TK_DEVICE_INLINE void exchange(Context &ctx) {
    // Pinned order avoids sending all four stripes to the same receiver at once.
    constexpr unsigned order[4][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}};
    send<Slice, Sender, order[Sender][0]>(ctx);
    send<Slice, Sender, order[Sender][1]>(ctx);
    send<Slice, Sender, order[Sender][2]>(ctx);
    send<Slice, Sender, order[Sender][3]>(ctx);
}

// The last local SMS covers the three preceding source reads on this SM2SM pipe.
// Each tile waits for its own SMS and three incoming SMDs before reusing the slot.
template<unsigned Slice, unsigned Sender>
TK_DEVICE_INLINE void exchange_local_last(Context &ctx) {
    send<Slice, Sender, (Sender + 1) % 4>(ctx);
    send<Slice, Sender, (Sender + 2) % 4>(ctx);
    send<Slice, Sender, (Sender + 3) % 4>(ctx);
    send<Slice, Sender, Sender>(ctx);
}
} // namespace pv
