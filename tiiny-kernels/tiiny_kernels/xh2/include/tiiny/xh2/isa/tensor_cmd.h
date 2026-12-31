#pragma once
// XH2 1x1 tensor products. All SM addresses and strides count 16-byte units.
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/address.h>
#include <tiiny/xh2/isa/format.h>
#include <tiiny/xh2/isa/sync.h>
#include <tiiny/xh2/isa/tensor_layout.h>

namespace tiiny::cmd {
struct TensorWeights {
    bool scale          = false;
    bool high_precision = false;

    constexpr uint64_t bits() const {
        return Field<10, 1>::pack(scale) | Field<11, 1>::pack(high_precision);
    }
};

struct TensorOperand {
    uint64_t address, strides;

    constexpr bool fits() const {
        return SmWord::Index::fits(address) && (strides >> 34) < uint64_t(Consecutive::Invalid);
    }
};

struct TensorCmd {
    uint64_t control, feature, layout, shape, residual, buffers;

    static constexpr uint64_t mapping(uint64_t enabled) {
        return Field<6, 1>::pack(enabled);
    }

    static HDPL_KEYWORD_DEVICE inline void setInput(uint64_t src, uint64_t &control, uint64_t &feature) {
        control |= (src & 0x3ffffULL) << 39;
        feature |= (src & 0x3ffffULL) << 12;
    }

    static HDPL_KEYWORD_DEVICE inline void setOutput(uint64_t dst, uint64_t &feature, uint64_t &buffers) {
        feature |= (dst & 0x3ffffULL) << 38;
        buffers |= (dst & 0x3ffffULL) << 46;
    }

    // Both address fields point to the same SM slot for these non-wrapping products.
    template<unsigned Kernels, TensorInput In, TensorOutput Out, TensorWeights Weights = TensorWeights{}>
    static constexpr TensorCmd encode(
        uint64_t inputShape, TensorOperand input, TensorOperand output,
        TensorOperand add = {0, 0}, bool autoMap = false, unsigned bank = 0) {
        static_assert(Kernels > 0 && Kernels <= 32);
        tiiny::ct_assert(Field<0, 28>::fits(inputShape) && input.fits() && output.fits() && add.fits());
        const auto src = input.address, dst = output.address, addend = add.address;
        // An empty operand disables residual addition. Address zero is a valid SM slot.
        const bool accumulate          = add.strides != 0;
        const uint64_t addStrides      = accumulate ? add.strides : TensorStrides<0, 0, Consecutive::Channels>::bits;
        constexpr uint64_t unitStrides = (1ULL << 8) | (1ULL << 11);
        constexpr uint64_t signal      = SyncCmd::SMS | SyncCmd::Indicator::pack(signals::kTensorDone);
        constexpr uint64_t formats     = Field<30, 8>::pack(uint64_t(In)) | Field<56, 8>::pack(uint64_t(Out));
        return {
            unitStrides | ((Kernels - 1ULL) << 14) | (src << 39) | bankBit(bank) | (uint64_t(accumulate) << 62),
            signal | Weights.bits() | formats | (src << 12) | (dst << 38),
            (output.strides << 28) | mapping(autoMap),
            inputShape | (input.strides << 28),
            (addend << 36) | addStrides,
            (dst << 46) | (addend << 14),
        };
    }

    // Existing projections specify only the scale-plane flag.
    template<unsigned Kernels, TensorInput In, TensorOutput Out, bool WeightScale>
    static constexpr TensorCmd encode(
        uint64_t inputShape, TensorOperand input, TensorOperand output,
        TensorOperand add = {0, 0}, bool autoMap = false, unsigned bank = 0) {
        return encode<Kernels, In, Out, TensorWeights{.scale = WeightScale}>(
            inputShape, input, output, add, autoMap, bank);
    }

    static constexpr uint64_t bankBit(uint64_t bank) {
        // The issue loop already alternates banks 0 and 1.
        tiiny::ct_assert(Field<57, 1>::fits(bank));
        return bank << 57;
    }

    // Bind the input of an otherwise constant descriptor encoded at SM word zero.
    // As in encode(), the caller validates the 18-bit address before issue.
    template<bool Grouped = false>
    TK_DEVICE_INLINE void issue_from(uint64_t src) const {
        issue<Grouped>(control | (src << 39), feature | (src << 12), layout, shape, residual, buffers);
    }

    // Publish the control pair last to start the tensor engine.
    template<bool Grouped = false>
    static TK_DEVICE_INLINE void issue(
        uint64_t control, uint64_t feature, uint64_t layout, uint64_t shape, uint64_t residual, uint64_t buffers) {
        if constexpr (Grouped) {
            asm volatile("xh2_tensor_2 %0, %1\nxh2_tensor_1 %2, %3\nxh2_tensor_0 %4, %5" ::"r"(residual), "r"(buffers), "r"(layout), "r"(shape), "r"(control), "r"(feature) : "memory");
        } else {
            asm volatile("xh2_tensor_2 %0, %1\n" : : "r"(residual), "r"(buffers) : "memory");
            asm volatile("xh2_tensor_1 %0, %1\n" : : "r"(layout), "r"(shape) : "memory");
            asm volatile("xh2_tensor_0 %0, %1\n" : : "r"(control), "r"(feature) : "memory");
        }
    }
};
} // namespace tiiny::cmd
