#pragma once
#include <tiiny/tile.h>
#include <tiiny/xh2/core/bit.h>
#include <tiiny/xh2/isa/vector_cmd.h>

namespace tiiny::row {
enum class Reduction { Sum,
                       Mean,
                       Maximum,
                       MeanSquare };

namespace detail {
template<unsigned Id, size_t Width>
HDPL_KEYWORD_DEVICE inline void issue_dot(size_t left, size_t right, size_t result) {
    using Cmd                       = cmd::VectorCmd;
    constexpr uint64_t VECTOR_SHAPE = cmd::VectorLayout<1, 1, Width / 8>::bits;
    Cmd::dotFP32<Id>(left / 16, right / 16, result / 16, VECTOR_SHAPE, Cmd::Sync | (signals::kVectorReduceBase + Id));
}

HDPL_KEYWORD_DEVICE inline float read_float(size_t result) {
    const vec::Half pair     = vec::read(result);
    const uint32_t low_bits  = vec::lane_bits(pair, 0);
    const uint32_t high_bits = vec::lane_bits(pair, 1);
    return tiiny::bit_cast<float>(low_bits | (high_bits << 16));
}
} // namespace detail

// One VP dot of two contiguous rows with a 32-bit accumulator. All three
// addresses are tile-local byte offsets. Reserve a distinct 64-byte line
// for the result, and read the two halves without RVV FP32 arithmetic.
template<size_t Width, size_t Left, size_t Right, size_t Result = 4 * bank_bytes>
HDPL_KEYWORD_DEVICE inline float dot(Context &ctx) {
    static_assert(Width && Width % 32 == 0 && Width <= bank_bytes / 2);
    static_assert((Left | Right | Result) % 64 == 0 && Result + 64 <= 4 * 1024 * 1024);
    static_assert(Left + Width * 2 <= 4 * 1024 * 1024 && Right + Width * 2 <= 4 * 1024 * 1024);
    static_assert(Left + Width * 2 <= Result || Left >= Result + 64);
    static_assert(Right + Width * 2 <= Result || Right >= Result + 64);
    device::barrier::rvWaitForRvvDone(ctx);
    detail::issue_dot<0, Width>(Left, Right, Result);
    sync::wait(signals::kVectorReduceBase);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    return detail::read_float(Result);
}

HDPL_KEYWORD_DEVICE inline float inverse_root(float variance) {
    float root;
    asm volatile("fsqrt.s %0, %1" : "=f"(root) : "f"(variance));
    return 1.f / root;
}

// Widening an RVV register to e32 is unsafe on XH2. Keep FP32 reductions
// scalar, with the live vector contained in this leaf function.
template<size_t Width, Reduction Kind, typename F>
HDPL_KEYWORD_DEVICE __attribute__((noinline)) float reduce(F read) {
    static_assert(Width == 1 || (Width > 0 && Width % vec::lanes == 0));
    if constexpr (Width == 1) {
        return vec::lane(read(0), 0);
    }
    // Past 2^(24-11) same-exponent FP16 values an FP32 sum can lose low bits.
    // Use Kahan summation across vectors before LayerNorm subtracts the mean.
    constexpr bool WIDE_MEAN = Kind == Reduction::Mean && Width > (1u << (24 - 11));
    float result             = Kind == Reduction::Maximum ? -65504.f : 0.f;
    float correction         = 0.f;
    for (size_t offset = 0; offset < 2 * Width; offset += 64) {
        const auto values = read(offset);
        float partial     = 0.f;
        for (size_t i = 0; i < vec::lanes; ++i) {
            const float x = vec::lane(values, i);
            if constexpr (Kind == Reduction::Maximum) {
                result = result > x ? result : x;
            } else if constexpr (Kind == Reduction::MeanSquare) {
                result += x * x;
            } else if constexpr (WIDE_MEAN) {
                partial += x;
            } else {
                result += x;
            }
        }
        if constexpr (WIDE_MEAN) {
            const float adjusted = partial - correction;
            const float next     = result + adjusted;
            correction           = (next - result) - adjusted;
            result               = next;
        }
    }
    if constexpr (Kind == Reduction::Mean || Kind == Reduction::MeanSquare) {
        return result / Width;
    }
    return result;
}

namespace detail {
template<size_t Width>
HDPL_KEYWORD_DEVICE inline float normalization_factor(size_t row, float sum_squares, float epsilon) {
    float variance = sum_squares / Width;
    // A VP dot returns FP32, but tiny products can lose precision before accumulation.
    // Below RMS 1/64, recover the mean square from the original FP16 lanes in FP32.
    if (variance < 0x1p-12f) {
        variance = reduce<Width, Reduction::MeanSquare>([row](size_t offset) {
            return vec::read(row + offset);
        });
    }
    return inverse_root(variance + epsilon);
}
} // namespace detail

template<size_t Rows, size_t Width, unsigned TotalOperands, unsigned BroadcastMask, unsigned RowScalarMask,
         bool Table = false, typename F>
HDPL_KEYWORD_DEVICE inline void for_each_layout(Context &ctx, F body) {
    static_assert(Width && Width % 64 == 0 && Width * 2 <= bank_bytes && Rows);
    static_assert(TIINY_NCORE == 2 && TotalOperands > 0 && TotalOperands <= 6);
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const size_t tile = ctx.coreId * 4 + ctx.tileId;
    if (tile >= Rows) {
        return;
    }
    if constexpr (Table) {
        nl::init(ctx);
    }
    constexpr unsigned BASE = signals::kPipelineLoadBase;
    constexpr unsigned ALL  = (1u << TotalOperands) - 1;
    static_assert(BASE + TotalOperands <= signals::kNlActivateDone);
    static_assert((BroadcastMask & RowScalarMask) == 0 && (BroadcastMask | RowScalarMask) <= ALL);
    for (size_t row = tile; row < Rows; row += 8) {
        // Broadcast operands stay resident after the first row on this tile.
        const unsigned loads = row == tile ? ALL : ALL & ~BroadcastMask;
        for (unsigned i = 0; i < TotalOperands; ++i) {
            const unsigned bit = 1u << i;
            if (loads & bit) {
                const size_t stride = RowScalarMask & bit ? 256 : Width * 2;
                const size_t offset = BroadcastMask & bit ? 0 : row * stride;
                dma::load(ctx, i, offset, i * bank_bytes, stride, BASE + i);
            }
        }
        for (unsigned i = 0; i < TotalOperands; ++i) {
            if (loads & (1u << i)) {
                sync::wait(BASE + i);
            }
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);
        body(row);
    }
}

template<size_t Width, bool Center, size_t SrcBank, size_t DstBank, size_t DotResult = 8 * bank_bytes>
HDPL_KEYWORD_DEVICE inline void normalize_bank(Context &ctx, float epsilon) {
    constexpr size_t ROW_BYTES = 2 * Width;
    if constexpr (Center) {
        const float mean = reduce<Width, Reduction::Mean>([](size_t offset) {
            return vec::read(SrcBank + offset);
        });
        // Preserve sub-ULP variance when a row has a large common offset.
        const float rounded       = static_cast<float16_t>(mean);
        const vec::Half mean_high = vec::splat(rounded);
        const vec::Half mean_low  = vec::splat(mean - rounded);
        for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
            vec::write(DstBank + offset, vec::sub(vec::sub(vec::read(SrcBank + offset), mean_high), mean_low));
        }
    } else if constexpr (SrcBank != DstBank) {
        for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
            vec::write(DstBank + offset, vec::read(SrcBank + offset));
        }
    }
    const float sum_squares = dot<Width, DstBank, DstBank, DotResult>(ctx);
    float inverse           = detail::normalization_factor<Width>(DstBank, sum_squares, epsilon);
    for (unsigned step = 0; step < 4 && inverse > 65504.f; ++step) {
        for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
            vec::write(DstBank + offset, vec::mul(vec::read(DstBank + offset), vec::splat(1024.f)));
        }
        inverse /= 1024.f;
    }
    const vec::Half factor = vec::splat(inverse);
    for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
        vec::write(DstBank + offset, vec::mul(vec::read(DstBank + offset), factor));
    }
}

template<size_t Width, size_t SrcBank, size_t DstBank>
HDPL_KEYWORD_DEVICE inline void softmax_bank(Context &ctx) {
    constexpr size_t ROW_BYTES = 2 * Width;
    const float peak           = reduce<Width, Reduction::Maximum>([](size_t offset) {
        return vec::read(SrcBank + offset);
    });
    const vec::Half peak_vec   = vec::splat(peak);
    for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
        vec::write(DstBank + offset, vec::sub(vec::read(SrcBank + offset), peak_vec));
    }
    nl::apply(ctx, DstBank, ROW_BYTES);
    const float sum             = reduce<Width, Reduction::Sum>([](size_t offset) {
        return vec::read(DstBank + offset);
    });
    const vec::Half inverse_sum = vec::splat(1.f / sum);
    for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
        vec::write(DstBank + offset, vec::mul(vec::read(DstBank + offset), inverse_sum));
    }
}

template<size_t Rows, size_t Width, unsigned Inputs, unsigned Weights = 0, bool Table = false, typename F>
HDPL_KEYWORD_DEVICE inline void for_each(Context &ctx, F body) {
    static_assert(Inputs + Weights <= 4 && Inputs > 0);
    constexpr unsigned BROADCAST = ((1u << Weights) - 1) << Inputs;
    for_each_layout<Rows, Width, Inputs + Weights, BROADCAST, 0, Table>(ctx, body);
}

namespace detail {
template<size_t Rows, size_t Width>
constexpr unsigned batch_rows() {
    for (unsigned n = 32; n >= 4; n /= 2) {
        if (Rows % (8 * n) == 0 && Width * 2 * n <= bank_bytes) {
            return n;
        }
    }
    return 1;
}

// Entire contiguous batches fit a single bank. Use four VPs for both the
// residual and the dot products, then scale each row with its own factor.
template<size_t Rows, size_t Width, bool Residual, unsigned Batch>
struct BatchedRms {
    static_assert(Batch >= 4 && Batch % 4 == 0 && Batch <= 32 && Rows % (8 * Batch) == 0);
    static_assert(TIINY_NCORE == 2 && Width && Width % 64 == 0 && Rows);
    using Cmd                             = cmd::VectorCmd;
    static constexpr unsigned INPUT_COUNT = Residual ? 2 : 1;
    static constexpr size_t ROW_BYTES     = Width * 2;
    static constexpr size_t BATCH_BYTES   = ROW_BYTES * Batch;
    static constexpr size_t WEIGHT_BANK   = INPUT_COUNT * bank_bytes;
    static constexpr size_t SUM_BANK      = 4 * bank_bytes;
    static_assert(BATCH_BYTES <= bank_bytes);

    template<unsigned Id>
    static HDPL_KEYWORD_DEVICE void add() {
        constexpr uint64_t VECTOR_OFFSET = Id * BATCH_BYTES / 64;
        constexpr uint64_t VECTOR_SHAPE  = cmd::VectorLayout<1, 1, BATCH_BYTES / 64>::bits;
        Cmd::binary<Id>(Cmd::MaskAdd, VECTOR_OFFSET, bank_bytes / 16 + VECTOR_OFFSET, VECTOR_OFFSET, VECTOR_SHAPE, VECTOR_SHAPE, Cmd::FP16,
                        Cmd::Sync | (signals::kVectorReduceBase + Id));
    }

    template<unsigned Id>
    static HDPL_KEYWORD_DEVICE void square(size_t i) {
        const size_t row = i * ROW_BYTES;
        issue_dot<Id, Width>(row, row, SUM_BANK + i * 64);
    }

    template<unsigned Id>
    static HDPL_KEYWORD_DEVICE void scale(size_t i, uint16_t factor) {
        const uint64_t row_offset       = i * Width / 8;
        constexpr uint64_t VECTOR_SHAPE = cmd::VectorLayout<1, 1, Width / 8>::bits;
        Cmd::scaleScalar<Id>(row_offset, row_offset, factor, VECTOR_SHAPE);
        Cmd::binary<Id>(Cmd::MaskMul, row_offset, WEIGHT_BANK / 16, row_offset, VECTOR_SHAPE, VECTOR_SHAPE, Cmd::FP16,
                        Cmd::Sync | (signals::kVectorReduceBase + Id));
    }

    static HDPL_KEYWORD_DEVICE void run(Context &ctx, float epsilon) {
        if (ctx.hartId % 4 != 0) {
            return;
        }
        const size_t tile = ctx.coreId * 4 + ctx.tileId;
        dma::load(ctx, INPUT_COUNT, 0, WEIGHT_BANK, ROW_BYTES, signals::kInputLoadDone);
        sync::wait(signals::kInputLoadDone);
        for (size_t start = tile * BATCH_BYTES; start < Rows * ROW_BYTES; start += 8 * BATCH_BYTES) {
            tiiny::detail::load_banks<INPUT_COUNT>(ctx, start, BATCH_BYTES);
            if constexpr (Residual) {
                add<0>();
                add<1>();
                add<2>();
                add<3>();
                sync::waitAll<signals::kVectorReduceBase, 4>();
                device::barrier::rvWaitForSyncCmdDone(ctx);
                dma::store_blocking(ctx, TIINY_OUTPUT_SLOT, start, 0, BATCH_BYTES, signals::kStoreDone);
            }
            for (size_t i = 0; i < Batch; i += 4) {
                square<0>(i);
                square<1>(i + 1);
                square<2>(i + 2);
                square<3>(i + 3);
                sync::waitAll<signals::kVectorReduceBase, 4>();
            }
            device::barrier::rvWaitForSyncCmdDone(ctx);
            // VP and RVV share execution resources. Finish every RVV read before issuing the first VP scale.
            uint16_t factors[Batch];
            for (size_t i = 0; i < Batch; ++i) {
                const float sum_squares = read_float(SUM_BANK + i * 64);
                const float inverse     = normalization_factor<Width>(i * ROW_BYTES, sum_squares, epsilon);
                factors[i]              = tiiny::bit_cast<uint16_t>(static_cast<float16_t>(inverse));
            }
            device::barrier::rvWaitForRvvDone(ctx);
            for (size_t i = 0; i < Batch; i += 4) {
                scale<0>(i, factors[i]);
                scale<1>(i + 1, factors[i + 1]);
                scale<2>(i + 2, factors[i + 2]);
                scale<3>(i + 3, factors[i + 3]);
                sync::waitAll<signals::kVectorReduceBase, 4>();
            }
            device::barrier::rvWaitForSyncCmdDone(ctx);
            dma::store_blocking(ctx, TIINY_OUTPUT_SLOT + unsigned(Residual), start, 0, BATCH_BYTES, signals::kStoreDone);
        }
    }
};
} // namespace detail

template<size_t Rows, size_t Width, bool Residual, bool Center, unsigned Batch = detail::batch_rows<Rows, Width>()>
HDPL_KEYWORD_DEVICE inline void normalize(Context &ctx, float epsilon) {
    if constexpr (!Center && Batch > 1) {
        // Smaller epsilons may require intermediate rescaling to represent the inverse in FP16.
        if (epsilon >= 1e-9f) {
            return detail::BatchedRms<Rows, Width, Residual, Batch>::run(ctx, epsilon);
        }
    }
    constexpr size_t ROW_BYTES     = 2 * Width;
    constexpr unsigned INPUT_COUNT = Residual ? 2 : 1;
    constexpr size_t SCALE_BANK    = INPUT_COUNT * bank_bytes;
    for_each<Rows, Width, INPUT_COUNT, Center ? 2 : 1>(ctx, [&](size_t row) {
        if constexpr (Residual) {
            for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
                vec::write(offset, vec::add(vec::read(offset), vec::read(bank_bytes + offset)));
            }
            dma::store_blocking(ctx, TIINY_OUTPUT_SLOT, row * ROW_BYTES, 0, ROW_BYTES, signals::kStoreDone);
        }
        if constexpr (Center) {
            const float mean = reduce<Width, Reduction::Mean>([](size_t offset) {
                return vec::read(offset);
            });
            // A row with a large common offset may have sub-ULP variance around the
            // rounded FP16 mean. Preserve that offset with a second subtraction.
            const float rounded = static_cast<float16_t>(mean);
            for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
                vec::write(offset, vec::sub(vec::sub(vec::read(offset), vec::splat(rounded)), vec::splat(mean - rounded)));
            }
        }
        const float sum_squares = dot<Width, 0, 0>(ctx);
        float inverse           = detail::normalization_factor<Width>(0, sum_squares, epsilon);
        // A tiny epsilon can give a finite FP32 inverse outside the FP16 range.
        // eps >= 1e-30, so four rescalings cover the full supported domain.
        for (unsigned step = 0; step < 4 && inverse > 65504.f; ++step) {
            for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
                vec::write(offset, vec::mul(vec::read(offset), vec::splat(1024.f)));
            }
            inverse /= 1024.f;
        }
        const vec::Half factor = vec::splat(inverse);
        for (size_t offset = 0; offset < ROW_BYTES; offset += 64) {
            vec::Half normalized = vec::mul(vec::mul(vec::read(offset), factor), vec::read(SCALE_BANK + offset));
            if constexpr (Center) {
                normalized = vec::add(normalized, vec::read(SCALE_BANK + bank_bytes + offset));
            }
            vec::write(offset, normalized);
        }
        dma::store_blocking(ctx, TIINY_OUTPUT_SLOT + unsigned(Residual), row * ROW_BYTES, 0, ROW_BYTES, signals::kStoreDone);
    });
}

template<size_t Rows, size_t Width>
HDPL_KEYWORD_DEVICE inline void softmax(Context &ctx) {
    constexpr size_t ROW_BYTES = 2 * Width;
    for_each<Rows, Width, 1, 0, true>(ctx, [&](size_t row) {
        softmax_bank<Width, 0, 0>(ctx);
        dma::store_blocking(ctx, TIINY_OUTPUT_SLOT, row * ROW_BYTES, 0, ROW_BYTES, signals::kStoreDone);
    });
}
} // namespace tiiny::row
