// Standalone XH2 launcher. The host supplies the bundle symbol and synchronizing hart set.
#define TARGET_XH2 (true)
#include "CppInclude.h"

HDPL_KEYWORD_DEVICE void TK_ISIM_ENTRY(device::Context &ctx);

extern "C" __global__ void kernel_entry(
    uint64_t var_table_addr,
    uint64_t var_count,
    uint64_t const_table_addr,
    uint64_t const_count,
    uint64_t ncore,
    uint64_t num_inputs) {
    RISCV_FENCE_I;
    const auto active_info = device::target::getActiveInfo();
    const uint8_t hart_id  = static_cast<uint8_t>(device::target::getHartId());
    ::device::Context ctx{};
    ctx.deviceId             = 0;
    ctx.chipId               = 0;
    ctx.corePhyId            = active_info.physicalCoreId[active_info.logicalCoreId];
    ctx.coreId               = active_info.logicalCoreId;
    ctx.tileId               = active_info.tileId;
    ctx.hartId               = hart_id;
    ctx.hartLogicId          = static_cast<uint8_t>(hart_id % 16);
    ctx.enabledRvvNumPerTile = 4;
    ctx.enabledVpNumPerTile  = 4;
    ctx.numOfCores           = static_cast<uint8_t>(ncore);
    ctx.numOfMpus            = 0;
    ctx.numOfMpuGroup        = 0;
    ctx.numOfInput           = static_cast<uint32_t>(num_inputs);
    ctx.enableProfile        = false;
    ctx.enableProfileHartMap = 0;
    ctx.compatVersion        = TK_ISIM_COMPAT_VERSION;
    ctx.setChipVersion();
    ctx.activeInfo = const_cast<void *>(static_cast<const void *>(&active_info));

    alignas(16) uint64_t variables[TK_ISIM_MAX_VARS];
    const uint64_t *variable_table = reinterpret_cast<const uint64_t *>(var_table_addr);
    for (uint64_t i = 0; i < var_count && i < TK_ISIM_MAX_VARS; ++i) {
        variables[i] = variable_table[i];
    }
    ctx.variableMemSpaces = variables;

    alignas(16) uint64_t constants[TK_ISIM_MAX_CONSTS];
    if (const_count > 0 && const_table_addr != 0) {
        const uint64_t *constant_table = reinterpret_cast<const uint64_t *>(const_table_addr);
        for (uint64_t i = 0; i < const_count && i < TK_ISIM_MAX_CONSTS; ++i) {
            constants[i] = constant_table[i];
        }
        ctx.constantMemSpaces = constants;
    } else {
        ctx.constantMemSpaces = nullptr;
    }

    device::waitForEverythingDoneBeforeKernelEntry(ctx);
    TK_ISIM_ENTRY(ctx);
    device::barrier::rvWaitForAllCmd(ctx);
    device::barrierForTilesInAllCores(ctx, TK_ISIM_ALL_HARTS);
}
