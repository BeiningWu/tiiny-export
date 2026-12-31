#pragma once
// Device emitters need the HDPL attribute even when included before the Context ABI.
#if defined(HDPL_CC) && !defined(HDPL_KEYWORD_DEVICE)
#include <device/DeviceDefs.h>
#endif

#ifndef TK_ALWAYS_INLINE
#define TK_ALWAYS_INLINE __attribute__((always_inline)) inline
#endif

#ifndef TK_DEVICE
#define TK_DEVICE HDPL_KEYWORD_DEVICE
#endif

#ifndef TK_DEVICE_INLINE
#define TK_DEVICE_INLINE TK_DEVICE TK_ALWAYS_INLINE
#endif
