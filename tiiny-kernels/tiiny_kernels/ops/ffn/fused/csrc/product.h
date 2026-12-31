#pragma once
#include <tiiny/xh2/tile/activation.h>

namespace tiiny::ffn {
template<uint64_t Gate, unsigned Bytes, unsigned ChunkUnits>
using SiluProduct = tiiny::tile::LutGatedProduct<Gate, Bytes, ChunkUnits>;
} // namespace tiiny::ffn
