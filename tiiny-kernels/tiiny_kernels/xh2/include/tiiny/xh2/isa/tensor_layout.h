#pragma once
// Shared XH2 tensor shape and pitch fields for the tensor and vector engines.
#include <cstdint>
#include <tiiny/xh2/isa/fields.h>

namespace tiiny::cmd {
enum class Consecutive : uint64_t { Height,
                                    Channels,
                                    Width,
                                    Invalid };

struct Hwc {
    unsigned h, w, c;
};

constexpr unsigned MAX_TENSOR_STRIDE = Field<0, 17>::MAX;

constexpr unsigned axis_bits(unsigned extent) {
    if (extent <= 256) {
        return extent <= 16 ? 4 : 8;
    }
    return extent <= 4096 ? 12 : 16;
}

constexpr unsigned channel_bits_for_width(unsigned width, unsigned height_bits = 4) {
    const unsigned used = height_bits + axis_bits(width);
    return used <= 20 ? 24 - used : 0;
}

constexpr bool can_encode_shape(Hwc shape, unsigned channel_bits, unsigned height_bits = 4) {
    if (height_bits < 4 || height_bits > 16 || height_bits % 4 || channel_bits < 4 || channel_bits > 16 ||
        channel_bits % 4 || height_bits + channel_bits > 20) {
        return false;
    }
    return shape.h && shape.h <= (1U << height_bits) && shape.w && shape.w <= (1U << (24 - height_bits - channel_bits)) &&
           shape.c && shape.c <= (1U << channel_bits);
}

constexpr bool can_encode_shape(Hwc shape) {
    const unsigned height_bits = axis_bits(shape.h);
    return can_encode_shape(shape, channel_bits_for_width(shape.w, height_bits), height_bits);
}

// H, W and C occupy 24 bits. The selector stores H and C widths in nibbles.
// Runtime callers bound the extents before issuing commands.
constexpr uint64_t tensor_shape(unsigned h, unsigned w, unsigned c, unsigned channel_bits,
                                unsigned height_bits = 4) {
    tiiny::ct_assert(can_encode_shape({h, w, c}, channel_bits, height_bits));
    const unsigned selector = ((height_bits / 4 - 1) << 2) | (channel_bits / 4 - 1);
    return (selector << 24) | ((h - 1) << (24 - height_bits)) | ((w - 1) << channel_bits) | (c - 1);
}

constexpr uint64_t tensor_strides(uint64_t first, uint64_t second, Consecutive axis) {
    tiiny::ct_assert(first <= MAX_TENSOR_STRIDE && second <= MAX_TENSOR_STRIDE && axis <= Consecutive::Width);
    return first | (second << 17) | (uint64_t(axis) << 34);
}

// Automatic encoding minimizes H and W and gives the remaining bits to C.
// Supplying ChannelBits preserves the existing explicit 4-bit H default.
template<unsigned H, unsigned W, unsigned C, unsigned ChannelBits = 0,
         unsigned HeightBits = ChannelBits ? 4 : axis_bits(H)>
struct TensorShape {
    static constexpr unsigned CHANNEL_BITS = ChannelBits ? ChannelBits : channel_bits_for_width(W, HeightBits);
    static_assert(can_encode_shape({H, W, C}, CHANNEL_BITS, HeightBits), "Unrepresentable XH2 HWC shape");
    static constexpr unsigned MAX_WIDTH = 1U << (24 - HeightBits - CHANNEL_BITS);
    static constexpr uint64_t bits      = tensor_shape(H, W, C, CHANNEL_BITS, HeightBits);

    static constexpr bool fits_width(unsigned width) {
        return width > 0 && width <= MAX_WIDTH;
    }

    // Check the runtime extent with fits_width at the schedule boundary, outside the issue loop.
    template<unsigned MaxWidth = MAX_WIDTH>
    static constexpr uint64_t with_width(unsigned width) {
        static_assert(W == 1 && MaxWidth > 0 && MaxWidth <= MAX_WIDTH);
        tiiny::ct_assert(width > 0 && width <= MaxWidth);
        return bits | (uint64_t(width - 1) << CHANNEL_BITS);
    }

    static constexpr bool try_with_width(unsigned width, uint64_t &result) {
        if (!fits_width(width)) {
            return false;
        }
        result = with_width(width);
        return true;
    }
};

template<unsigned First, unsigned Second, Consecutive Axis = Consecutive::Height>
struct TensorStrides {
    static_assert(First <= MAX_TENSOR_STRIDE && Second <= MAX_TENSOR_STRIDE && Axis <= Consecutive::Width);
    static constexpr uint64_t bits = tensor_strides(First, Second, Axis);
};

// DMA and VP share a shape and two pitches in one register. TE passes its shape separately.
constexpr uint64_t tensor_layout(uint64_t shape, uint64_t strides) {
    tiiny::ct_assert(Field<0, 28>::fits(shape) && Field<28, 36>::fits(strides));
    return shape | (strides << 28);
}

template<unsigned H, unsigned W, unsigned C, unsigned First = 0, unsigned Second = 0,
         Consecutive Axis = Consecutive::Channels, unsigned ChannelBits = 0,
         unsigned HeightBits = ChannelBits ? 4 : axis_bits(H)>
struct TensorLayout {
    using Shape                       = TensorShape<H, W, C, ChannelBits, HeightBits>;
    static constexpr uint64_t strides = tensor_layout(0, TensorStrides<First, Second, Axis>::bits);
    static constexpr uint64_t bits    = Shape::bits | strides;

    template<unsigned MaxWidth = Shape::MAX_WIDTH>
    static constexpr uint64_t with_width(unsigned width) {
        return Shape::template with_width<MaxWidth>(width) | strides;
    }

    static constexpr bool try_with_width(unsigned width, uint64_t &result) {
        if (!Shape::fits_width(width)) {
            return false;
        }
        result = with_width(width);
        return true;
    }
};

struct LayoutSpec {
    unsigned h            = 1;
    unsigned w            = 1;
    unsigned c            = 1;
    unsigned first        = 0;
    unsigned second       = 0;
    Consecutive axis      = Consecutive::Channels;
    unsigned channel_bits = 0;
    unsigned height_bits  = 0;

    constexpr unsigned resolved_height_bits() const {
        if (height_bits) {
            return height_bits;
        }
        return channel_bits ? 4 : axis_bits(h);
    }
};

template<LayoutSpec Config>
using Layout = TensorLayout<Config.h, Config.w, Config.c, Config.first, Config.second, Config.axis,
                            Config.channel_bits, Config.resolved_height_bits()>;

// The consecutive axis has no explicit pitch. Prefer a moving axis, then a singleton.
// C counts layout blocks here. Pitches and the consecutive step use the same units.
constexpr Consecutive consecutive_axis(Hwc shape, Hwc strides, unsigned step = 1) {
    if (shape.h > 1 && strides.h == step) {
        return Consecutive::Height;
    }
    if (shape.c > 1 && strides.c == step) {
        return Consecutive::Channels;
    }
    if (shape.w > 1 && strides.w == step) {
        return Consecutive::Width;
    }
    if (shape.h == 1 && strides.h <= step) {
        return Consecutive::Height;
    }
    if (shape.c == 1 && strides.c <= step) {
        return Consecutive::Channels;
    }
    return shape.w == 1 && strides.w <= step ? Consecutive::Width : Consecutive::Invalid;
}

constexpr bool can_encode_strides(Hwc shape, Hwc strides, unsigned step = 1) {
    return step && can_encode_shape(shape) && strides.h <= MAX_TENSOR_STRIDE &&
           strides.w <= MAX_TENSOR_STRIDE && strides.c <= MAX_TENSOR_STRIDE &&
           consecutive_axis(shape, strides, step) != Consecutive::Invalid;
}

template<Hwc Shape, Hwc Strides, unsigned Step = 1>
struct AutoStrides {
    static_assert(can_encode_strides(Shape, Strides, Step), "Unrepresentable XH2 tensor pitches");
    static constexpr Consecutive AXIS = consecutive_axis(Shape, Strides, Step);
    static constexpr unsigned FIRST   = AXIS == Consecutive::Channels ? Strides.w : Strides.c;
    static constexpr unsigned SECOND  = AXIS == Consecutive::Height ? Strides.w : Strides.h;
    static constexpr uint64_t bits    = TensorStrides<FIRST, SECOND, AXIS>::bits;
};

// Contiguous 1D layout descriptor for DMA and NL commands (units = element groups).
constexpr uint64_t linearLayout(unsigned units) {
    tiiny::ct_assert(units > 0 && units <= (1U << 16));
    return (1ULL << 62) | (3ULL << 24) | (uint64_t(units) - 1);
}
} // namespace tiiny::cmd
