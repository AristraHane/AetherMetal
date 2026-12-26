// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "kernel.h"
#include "../shader_abi.h"

namespace kernel {

static io_connect_t connection;
static GpuInfo facts;

bool connect(io_service_t accelerator) {
    // On this phone the service that Metal is given (IOAcceleratorES) is not the GPU's own.
    kern_return_t opened = IOServiceOpen(accelerator, mach_task_self(), GpuOpenType, &connection);
    if (opened != KERN_SUCCESS) {
        const io_service_t gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("HakiosGPU"));
        if (gpu) {
            opened = IOServiceOpen(gpu, mach_task_self(), GpuOpenType, &connection);
            IOObjectRelease(gpu);
        }
    }
    if (opened != KERN_SUCCESS)
        return false;
    if (call(GpuMethodInfo, nullptr, 0, &facts, sizeof(facts)) == KERN_SUCCESS && facts.chip_id == shader::chipID &&
        facts.uche_trap_base == shader::ucheTrapBase)
        return true;
    IOServiceClose(connection);
    return false;
}

const GpuInfo &info() { return facts; }
const GpuPage *page() { return reinterpret_cast<const GpuPage *>(facts.page); }

kern_return_t call(GpuMethod method, const void *in, size_t inBytes, void *out, size_t outBytes) {
    size_t returned = outBytes;
    kern_return_t result = IOConnectCallMethod(connection, method, nullptr, 0, in, inBytes, nullptr, nullptr, out, out ? &returned : nullptr);
    return result == KERN_SUCCESS && returned != outBytes ? kIOReturnBadMessageID : result;
}

}  // namespace kernel
