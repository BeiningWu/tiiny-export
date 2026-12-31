#pragma once
#include <tiiny/xh2/core/device.h>

namespace stripe {
HDPL_KEYWORD_DEVICE void run(Context &);
}

namespace pv {
template<unsigned Index>
HDPL_KEYWORD_DEVICE void transpose();
}
