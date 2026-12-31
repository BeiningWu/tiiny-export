#pragma once

// Shared by the device callbacks and output DMA. Addresses in 16-byte units.
namespace tiled_output {
using Sm                 = tiled::WindowConfig::Sm;
constexpr unsigned First = Sm::FirstOutput / 16, Second = Sm::SecondOutput / 16;
constexpr unsigned Size = 4 * 384 * 4;
static_assert(First + Size <= Second);
} // namespace tiled_output
