#pragma once
#include <cstdint>

namespace tiiny::cmd {
// Context::chipVersion is detected at launch. compatVersion is the compiled contract.
struct Target {
    unsigned chip_version;
    unsigned compat_version;

    template<typename T_context>
    static constexpr Target from(const T_context &ctx) {
        return {ctx.chipVersion, ctx.compatVersion};
    }

    constexpr bool compatible() const {
        return (chip_version == 1 && compat_version <= 1) ||
               (chip_version == 2 && (compat_version == 1 || compat_version == 2));
    }

    // V2 maps FP16 output into the FP32 residual layout only on the final conversion.
    constexpr bool auto_map(bool fp32_residual_to_fp16) const {
        return fp32_residual_to_fp16 || (chip_version != 2 && compat_version < 2);
    }

    // General TE default. A schedule with proven lane independence can override it.
    constexpr bool cfg_enabled() const {
        return chip_version != 2 || compat_version >= 2;
    }

    constexpr bool needs_vp_pair() const {
        return compat_version < 2;
    }
};
} // namespace tiiny::cmd
