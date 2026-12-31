#pragma once
// XH2 vector modes used by FP16 attention and projections. SM addresses and strides count 16-byte units.
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>
#include <tiiny/xh2/isa/address.h>
#include <tiiny/xh2/isa/format.h>
#include <tiiny/xh2/isa/sync.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#endif

namespace tiiny::cmd {
enum class FloatRound : unsigned {
    RNE,
    RTZ,
    RDN,
    RUP,
    RMM,
};
enum class IntRound : unsigned {
    RNU,
    RNE,
    RDN,
    ROD,
};

struct VectorCvt {
    using ValidChannels    = Field<54, 6>;
    FloatRound float_round = FloatRound::RNE;
    IntRound int_round     = IntRound::RNU;
    uint16_t replace_inf   = 0x7bff;
    uint16_t replace_nan   = 0;

    consteval uint64_t bits() const {
        tiiny::ct_assert(float_round <= FloatRound::RMM);
        return 7 | Field<14, 3>::pack(uint64_t(float_round)) | Field<62, 2>::pack(uint64_t(int_round)) |
               Field<21, 16>::pack(replace_inf) | Field<37, 16>::pack(replace_nan);
    }

    // G32E8 uses 128-byte input blocks. Valid channels count the final block on this tile.
    consteval uint64_t hmbfp(unsigned valid_channels = 64, unsigned max_exp_boost = 0) const {
        return bits() | Field<8, 1>::pack(1) | Field<53, 1>::pack(1) |
               ValidChannels::pack(valid_channels - 1) | Field<17, 4>::pack(max_exp_boost);
    }
};

template<unsigned H, unsigned W, unsigned C, unsigned Row = 0, unsigned Plane = 0,
         Consecutive Axis = Consecutive::Channels, unsigned ChannelBits = 0>
using VectorLayout = TensorLayout<H, W, C, Row, Plane, Axis, ChannelBits>;

struct VectorCmd {
    // Layout and format fields for 32C FP16, 32C signed masks and G32E8.
    static constexpr uint64_t Input      = vector_input(VectorFormat::FP16);
    static constexpr uint64_t FP16       = Input | vector_output(VectorFormat::FP16);
    static constexpr uint64_t FP16Attr   = 3ULL << 37;
    static constexpr uint64_t FP32Acc    = 1ULL << 45;
    static constexpr uint64_t FP32Output = vector_output(VectorFormat::FP32);
    static constexpr uint64_t MaskToFp16 = vector_input(VectorFormat::I16) | vector_output(VectorFormat::FP16);
    static constexpr uint64_t Compare    = Input | vector_output(VectorFormat::I16);
    static constexpr uint64_t Select     = vector_input(VectorFormat::I16) | vector_output(VectorFormat::I16);
    static constexpr uint64_t Packed     = Input | vector_output(VectorFormat::HMFP8);
    static constexpr uint64_t Sync = SyncCmd::SMS, Capture = 1ULL << 8;
    static constexpr uint64_t Add = 16 | Capture, Sub = Add | (1ULL << 7), Mul = 18 | Capture;
    static constexpr uint64_t Div             = 19 | Capture;
    static constexpr uint64_t BroadcastScalar = Field<17, 2>::pack(2);
    static constexpr uint64_t Convert         = VectorCvt{.replace_inf = 0}.bits();
    // Fixed add without capture, used to complete a preceding conversion or Top-K.
    static constexpr uint64_t AddZero     = 9;
    static constexpr uint64_t ShiftScalar = AddZero | Capture;
    static constexpr uint64_t OneMinus    = ShiftScalar | Field<17, 2>::pack(2) | Field<19, 32>::pack(0x3c00);
    static constexpr uint64_t ScaleScalar = 10 | Capture | FP16Attr;
    static constexpr uint64_t Square      = 8 | Capture;
    static constexpr uint64_t Rsqrt       = 13 | (1ULL << 7);
    // Multiply a fixed-address signed input by a zero int16 scalar to clear a field.
    static constexpr uint64_t SignedBytes = vector_input(VectorFormat::I8) | vector_output(VectorFormat::I8);
    static constexpr uint64_t FixedInput  = 3ULL << 5;
    static constexpr uint64_t Int16Attr   = 1ULL << 37;
    static constexpr uint64_t ClearBytes  = 10 | FixedInput | Capture | Int16Attr;
    static constexpr uint64_t CompareMax  = 20 | (5ULL << 7);
    static constexpr uint64_t MaskAdd = 16, MaskSub = 16 | (1ULL << 7), MaskMul = 18;

    // The FP16 infinity replacement is 65504. Packing preserves all 64 valid channels.
    static constexpr uint64_t Saturate   = VectorCvt{}.bits();
    static constexpr uint64_t Pack       = VectorCvt{}.hmbfp();
    static constexpr uint64_t Reciprocal = 11 | Capture | (0x3c00ULL << 17) | (1ULL << 49);
    using LastLength                     = Field<39, 6>;
    static constexpr uint64_t Last32     = LastLength::pack(32 - 1);
    static constexpr uint64_t Maximum    = 6 | Last32;
    static constexpr uint64_t Sum        = 3 | (1ULL << 7) | (3ULL << 23) | Last32;
    static constexpr uint64_t Mean64     = Sum | (6ULL << 46);
    static constexpr uint64_t DotFP16    = 0x15 | FP16Attr | Last32;
    static constexpr uint64_t DotFP32    = DotFP16 | FP32Acc;

    static constexpr uint64_t AddressMask = SmWord::Index::MAX;

    static constexpr uint64_t pack_channels(unsigned valid_channels) {
        return VectorCvt{}.hmbfp(1) | VectorCvt::ValidChannels::pack(valid_channels - 1);
    }

    // The last FP16 block contains 1..32 lanes. Whole-row reductions use
    // m_data_type=1 for max and accu_mode=0 for sum, unlike channel reductions.
    static constexpr uint64_t last_fp16(unsigned valid_channels) {
        tiiny::ct_assert(valid_channels <= 32);
        return LastLength::pack(valid_channels - 1);
    }

    static constexpr uint64_t whole_row_max(unsigned valid_channels) {
        return 6 | Field<9, 1>::pack(1) | last_fp16(valid_channels);
    }

    static constexpr uint64_t whole_row_sum(unsigned valid_channels) {
        return 3 | Field<23, 2>::pack(3) | last_fp16(valid_channels);
    }

    static constexpr uint64_t addresses(uint64_t src, uint64_t dst) {
        return Field<12, 18>::pack(src) | Field<38, 18>::pack(dst);
    }

    static constexpr uint64_t buffers(uint64_t src, uint64_t dst) {
        return Field<14, 18>::pack(src) | Field<46, 18>::pack(dst);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void binary_strided(
        uint64_t op, uint64_t left, uint64_t right, uint64_t dst, uint64_t dst_shape, uint64_t lhs_shape,
        uint64_t rhs_shape, uint64_t mode = FP16, uint64_t done = 0) {
        right &= AddressMask;
        vector::issueBinary<VP>(op | (right << 19), mode | addresses(left, dst) | done, dst_shape, lhs_shape,
                                rhs_shape, right << 14, buffers(left, dst), 0);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void binary(
        uint64_t op, uint64_t left, uint64_t right, uint64_t dst, uint64_t shape, uint64_t rhsShape,
        uint64_t mode = FP16, uint64_t done = 0) {
        binary_strided<VP>(op, left, right, dst, shape, shape, rhsShape, mode, done);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void shiftScalar(
        uint64_t src, uint64_t dst, uint16_t scalarBits, uint64_t shape, uint64_t done = 0) {
        vector::issueSplit<VP>(ShiftScalar | (uint64_t(scalarBits) << 19), FP16 | addresses(src, dst) | done, shape,
                               shape, buffers(src, dst));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void square(
        uint64_t src, uint64_t dst, uint64_t shape, uint64_t done = 0) {
        vector::issueSplit<VP>(Square, FP16 | addresses(src, dst) | done, shape, shape, buffers(src, dst));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void sumMean64(
        uint64_t src, uint64_t dst, uint64_t inShape, uint64_t outShape, uint64_t done = 0) {
        vector::issue<VP>(Mean64, FP16 | addresses(src, dst) | done, outShape, inShape, buffers(src, dst));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void rsqrt(
        uint64_t src, uint64_t dst, uint64_t shape, uint64_t done = 0) {
        vector::issueSplit<VP>(Rsqrt, FP16 | addresses(src, dst) | done, shape, shape, buffers(src, dst));
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void scaleScalar(
        uint64_t src, uint64_t dst, uint16_t scalarBits, uint64_t shape, uint64_t done = 0) {
        vector::issueBinary<VP>(ScaleScalar, FP16 | addresses(src, dst) | done, shape, shape, scalarBits, buffers(src, dst), 0, 0);
    }

    // The accumulator applies the power-of-two divisor before rounding to FP16.
    template<unsigned VP, unsigned ExponentShift = 0>
    static TK_DEVICE_INLINE void dotFP16(
        uint64_t left, uint64_t right, uint64_t dst, uint64_t shape, uint64_t done = 0) {
        static_assert(ExponentShift < 32);
        right &= AddressMask;
        const auto op = DotFP16 | Field<46, 5>::pack(ExponentShift) | (right << 19);
        vector::issueBinary<VP>(op, FP16 | addresses(left, dst) | done, shape, shape, right << 14, buffers(left, dst), 0, 0);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void clear_bytes(
        uint64_t addr, uint64_t shape, uint64_t signal) {
        vector::issueBinary<VP>(ClearBytes, SignedBytes | Sync | addresses(addr, addr) | signal, shape, shape, 0,
                                buffers(addr, addr), 0, 0);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void dotFP32(
        uint64_t left, uint64_t right, uint64_t dst, uint64_t shape, uint64_t done = 0) {
        right &= AddressMask;
        const uint64_t op      = DotFP32 | (right << 19);
        const uint64_t control = Input | FP32Output | addresses(left, dst) | done;
        vector::issueBinary<VP>(op, control, shape, shape, right << 14, buffers(left, dst), 0, 0);
    }

    template<unsigned VP>
    static TK_DEVICE_INLINE void saturate(
        uint64_t addr, uint64_t shape, uint64_t signal, bool notify = true) {
        const uint64_t done = notify ? Sync | signal : 0;
        vector::issueSplit<VP>(Saturate, FP16 | addresses(addr, addr) | done, shape, shape, buffers(addr, addr));
    }

    template<unsigned VP, unsigned Rows>
    static TK_DEVICE_INLINE void pack1024(uint64_t control, uint64_t buffer) {
        static_assert(Rows == 16 || Rows == 32 || Rows == 64);
        vector::issueSplit<VP>(Pack, control, VectorLayout<1, Rows, 64, 64>::bits,
                               VectorLayout<1, Rows, 128, 128>::bits, buffer);
    }
};
} // namespace tiiny::cmd
