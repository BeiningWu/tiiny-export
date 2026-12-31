#pragma once

namespace streaming {
using Ports     = Config::PortSlots;
using Sm        = Config::Sm;
constexpr int D = Config::Width, Rows = Config::Rows, Page = Config::Page, N = Config::Lanes;
static_assert(Config::Capacity % Page == 0 && Config::Heads % 8 == 0);
} // namespace streaming
