#pragma once
#include <tiiny/xh2/isa/gm_layout.h>

namespace tiled {
// Full KV is addressed statically. Split-KV callbacks take the head bytes and
// strides from the live segment's private slots instead.
template<unsigned Capacity>
struct KvLayout {
    static constexpr uint64_t HeadBytes   = uint64_t(Capacity) * 128;
    static constexpr uint64_t KeyStride   = tiiny::cmd::gm_rows(128, Capacity);
    static constexpr uint64_t ValueStride = tiiny::cmd::gm_rows(512, Capacity);
};

using Schedule               = KvLayout<WindowConfig::Capacity>;
constexpr uint64_t HeadBytes = Schedule::HeadBytes;
} // namespace tiled
