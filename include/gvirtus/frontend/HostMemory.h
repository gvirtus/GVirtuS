#pragma once

#include <cstdint>
#include <cstddef>

/**
 * Host memory as seen by the CUDA runtime and driver APIs. It belongs to the
 * client: the backend is involved only for managed memory and when the program
 * asks for the device address of a host block. The error codes are the ones that
 * cudaError_t and CUresult have in common.
 */
namespace gvirtus::frontend::host_memory {
int Allocate(void **pointer, size_t size, unsigned flags);
int Free(void *pointer);
int Register(void *pointer, size_t size, unsigned flags);
int Unregister(void *pointer);
int Flags(unsigned *flags, void *pointer);
int DevicePointer(void **device, void *host);
int AllocateManaged(void **pointer, size_t size, unsigned flags);
/**
 * Kernels can use the address of a pinned block as it is: replaces the ones found
 * among their parameters with the address of the copy in the backend.
 */
/**
 * Memory shared between processes, as a file descriptor. `object` is a memory pool
 * or a generic allocation. Return codes of the CUDA driver.
 */
int ExportShared(int *descriptor, std::uint64_t object, bool pool, unsigned long long flags);
int ImportShared(std::uint64_t *object, int descriptor, bool pool, unsigned long long flags);

void TranslateParameters(char *parameters, size_t size);
/** Starts to follow accesses to memory shared with the device. */
void EnableCoherence();
}  // namespace gvirtus::frontend::host_memory
