#pragma once

namespace tiiny::attention {
// Private callback ABI. These slots replace Context::variableMemSpaces only
// inside the block loop, independent of the graph's input and output slots.
struct BlockSlots {
    static constexpr unsigned HeadBytes     = 0;
    static constexpr unsigned Key           = 1;
    static constexpr unsigned Value         = 2;
    static constexpr unsigned KeyStride     = 3;
    static constexpr unsigned Mask          = 4;
    static constexpr unsigned ValueStride   = 5;
    static constexpr unsigned NextKeyStride = 6;
    static constexpr unsigned ZeroMask      = 7;
    static constexpr unsigned StreamMode    = 8;
    static constexpr unsigned NextKey       = 9;
    static constexpr unsigned SoftmaxMode   = 10;
    static constexpr unsigned Flags         = 11;
    static constexpr unsigned NextHeadBytes = 12;

    static constexpr unsigned Count = 12, Inputs = 11;
    static constexpr unsigned SplitCount = 13, SplitInputs = 13;

    static constexpr unsigned memspace(unsigned slot) {
        return 100000 + slot;
    }
};
} // namespace tiiny::attention
