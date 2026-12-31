#pragma once
// SM2SM, transpose and SM2WB shared command fields and layout descriptors.
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>
#include <tiiny/xh2/isa/buffer.h>
#include <tiiny/xh2/isa/format.h>
#include <tiiny/xh2/isa/route.h>
#include <tiiny/xh2/isa/sync.h>
#include <tiiny/xh2/isa/tensor_layout.h>

namespace tiiny::cmd {
struct SmDmaCmd {
    static constexpr uint64_t Local = SyncCmd::SMS, Remote = SyncCmd::SMD;
    static constexpr uint64_t RemoteSource = SyncCmd::DMS;
    static constexpr uint64_t AddressMask  = SmWord::Index::MAX;

    static constexpr uint64_t Transpose       = 4;
    static constexpr uint64_t RemoteTranspose = Transpose | Field<18, 2>::pack(1);
    static constexpr uint64_t C16x16          = Field<30, 5>::pack(layout_code<16, 16>());
    static constexpr uint64_t Fp16Layout      = Field<30, 5>::pack(layout_code<32, 16>());
    static constexpr uint64_t Fp16CSplit      = Field<30, 5>::pack(layout_code<32, 16, true>());

    // A secondary SM address must be 64-byte aligned. For an unaligned
    // half-stripe keep the entire copy in the primary buffer instead.
    static constexpr uint64_t primary_words(unsigned alignment) {
        return SmBuffer::Length::pack(SmBuffer::MAX_LENGTH + 1 - alignment);
    }

    static constexpr uint64_t row_buffers(uint64_t src, uint64_t dst) {
        return SmBuffer::row(SmWord{src}) | (SmBuffer::row(SmWord{dst}) << 32);
    }

    static constexpr uint64_t route(uint64_t targets, uint64_t chips) {
        return Field<48, 8>::masked(targets) | Field<56, 8>::masked(chips);
    }

    static constexpr uint64_t route(PhysicalMask targets, uint64_t chips) {
        return Field<48, 8>::pack(targets.value) | Field<56, 8>::pack(chips);
    }

    static constexpr uint64_t addresses(uint64_t src, uint64_t dst) {
        return Field<12, 18>::masked(src) | Field<38, 18>::masked(dst);
    }

    static constexpr uint64_t addresses(SmWord src, SmWord dst) {
        return addresses(src.value, dst.value);
    }

    static constexpr uint64_t buffers(uint64_t src, uint64_t dst) {
        return SmBuffer::Secondary::masked(src) | Field<46, 18>::masked(dst);
    }

    static constexpr uint64_t buffers(SmWord src, SmWord dst) {
        return buffers(src.value, dst.value);
    }

    static HDPL_KEYWORD_DEVICE inline void setSource(uint64_t src, uint64_t &control, uint64_t &buffer) {
        control |= addresses(src, 0);
        buffer |= buffers(src, 0);
    }

    static HDPL_KEYWORD_DEVICE inline void setDestination(uint64_t dst, uint64_t &control, uint64_t &buffer) {
        control |= addresses(0, dst);
        buffer |= buffers(0, dst);
    }
};

// Four tiles interleave 16 lines each into one 64-line output on Writer.
// The sender supplies a bitmap of output positions and a 2-bit tile ID per line.
template<unsigned Sender, unsigned Writer>
struct InterleavedTranspose64 {
    static_assert(Sender < 4 && Writer < 4);
    static constexpr bool WRITES        = Sender == Writer;
    static constexpr uint64_t OP        = SmDmaCmd::Transpose | Field<18, 2>::pack(2) |
                                          Field<16, 2>::pack(WRITES ? 2 : 0) |
                                          Field<10, 6>::pack(64 - 1) | Field<5, 5>::pack(16 - 1);
    static constexpr uint64_t INPUT     = TensorLayout<1, 16, 4, 4>::bits;
    static constexpr uint64_t OUTPUT    = WRITES ? TensorLayout<1, 64, 4, 4>::bits : linearLayout(4);
    static constexpr uint64_t POSITIONS = [] {
        uint64_t positions = 0;
        for (unsigned i = Sender; i < 64; i += 4) {
            positions |= 1ULL << i;
        }
        return positions;
    }();
    static constexpr uint64_t DESTINATIONS = [] {
        uint64_t ids = 0;
        for (unsigned shift = 0; shift < 64; shift += 2) {
            ids |= uint64_t(Writer) << shift;
        }
        return ids;
    }();
};

// SM2WB addresses and ring lengths count 16-byte words within a weight bank.
struct WeightBufferCmd {
    static constexpr uint64_t target(unsigned bank, unsigned macro) {
        constexpr unsigned SM_TO_WB = 1;
        tiiny::ct_assert(bank < 2 && macro < 4);
        return SM_TO_WB | (bank << 5) | (1U << (6 + macro));
    }

    static constexpr uint64_t control(SmWord src, WbWord dst, unsigned signal,
                                      WeightFormat format = WeightFormat::I8, bool sender_sync = false) {
        // SmWord and WbWord carry plan-checked indices. Re-masking both in this
        // unrolled path would add two scalar instructions per projection load.
        return (src.value << 12) | Field<30, 8>::pack(uint64_t(format)) | (dst.value << 38) |
               SmDmaCmd::Remote | (sender_sync ? SmDmaCmd::Local : 0) | SyncCmd::Indicator::pack(signal);
    }

    static constexpr uint64_t control(uint64_t src, uint64_t dst, unsigned signal) {
        return control(SmWord{src}, WbWord{dst}, signal);
    }

    static constexpr uint64_t buffer(SmWord src, unsigned words = 0) {
        return SmBuffer::encode(src, words);
    }

    static constexpr uint64_t buffer(uint64_t src, unsigned words = 0) {
        return buffer(SmWord{src}, words);
    }
};

// Row owners send one 64-channel group per 256 columns. SM2SM uses
// an 8/12/4 shape here, distinct from the tensor engine's channel widths.
template<unsigned Rows, unsigned Stripe, unsigned Shard>
struct RowTo256C {
    static_assert(Rows && Rows % 4 == 0 && Rows / 4 <= 256);
    static_assert(Stripe && Stripe % 256 == 0 && Stripe / 256 <= 4096);
    static_assert(Shard && Shard % Stripe == 0);
    static constexpr unsigned GroupUnits = 64 / 16;
    static constexpr uint64_t shape      = TensorShape<Rows / 4, Stripe / 256, GroupUnits, 4, 8>::bits;
    static constexpr uint64_t input      = tensor_layout(shape, TensorStrides<16, Stripe / 16, Consecutive::Channels>::bits);
    static constexpr uint64_t output     = tensor_layout(shape, TensorStrides<GroupUnits, Shard / 16, Consecutive::Channels>::bits);
    static constexpr unsigned RowUnits   = Shard / 64;
    static constexpr uint64_t Mode       = SmDmaCmd::Fp16Layout;
};

// Gather 64-byte rows at a 256-byte pitch into contiguous SM. All sizes count 16-byte units.
template<unsigned Rows>
struct StripeCopy {
    static_assert(Rows == 256 || Rows == 512);
    static constexpr uint64_t input  = TensorLayout<1, Rows, 4, 16>::bits;
    static constexpr uint64_t output = linearLayout(Rows * 4);
};

template<unsigned Rows>
struct Fp16Transpose1024 {
    static_assert(Rows == 64 || Rows == 128);
    static constexpr uint64_t control    = SmDmaCmd::Fp16Layout | SmDmaCmd::Local;
    static constexpr uint64_t dst_layout = Layout<{
        .h      = Rows / 32,
        .w      = 32,
        .c      = 128,
        .first  = 128,
        .second = 4096,
        .axis   = Consecutive::Width,
    }>::bits;
    static constexpr uint64_t src_layout = TensorLayout<Rows / 32, 32, 128, 128, 4096>::bits;
};

template<unsigned Blocks>
struct Fp16Transpose32x32 {
    static_assert(Blocks > 0 && Blocks <= 16);
    static constexpr uint64_t op      = SmDmaCmd::Transpose;
    static constexpr uint64_t control = SmDmaCmd::Fp16Layout | SmDmaCmd::Local;
    static constexpr uint64_t shape   = TensorShape<Blocks, 1, 128, 16, 4>::bits;
    static constexpr uint64_t native  = tensor_layout(shape, TensorStrides<4, 128, Consecutive::Width>::bits);
    static constexpr uint64_t trans   = tensor_layout(shape, TensorStrides<128, 128, Consecutive::Channels>::bits);
};
} // namespace tiiny::cmd
