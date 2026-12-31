#pragma once
// Device ABI for hand-issued XH2 commands.
#ifndef TARGET_XH2
#define TARGET_XH2 true
#endif
#include "DeviceContext.h"
#include "DeviceMemSpaceKind.h"
#include "BarrierUtils.h"
#include "BarrierUtilsNew.h"
#include "DeviceInstrument.h"
#include "hmir/CmdOpsUtils.h"
#include "xh2/Xh2CmdFieldUtils.h"
#include <tiiny/xh2/core/hdpl.h>

using device::Context;
namespace barrier = device::barrier;
