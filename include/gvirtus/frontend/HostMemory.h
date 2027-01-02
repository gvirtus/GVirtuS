#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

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
 * Memory shared between processes, as a file descriptor. `object` is a memory pool
 * or a generic allocation. Return codes of the CUDA driver.
 */
int ExportShared(int *descriptor, std::uint64_t object, bool pool, unsigned long long flags);
int ImportShared(std::uint64_t *object, int descriptor, bool pool, unsigned long long flags);

/** False if a kernel of the current server would receive, as a parameter, the address of a GPU of another one. */
bool Reachable(const char *parameters, const std::vector<std::uint32_t> &offsets,
               const std::vector<std::uint32_t> &sizes);
/**
 * Kernels can use the address of a pinned block as it is: replaces the ones among their parameters with the
 * address of the copy in the backend. Only a parameter of the size of a pointer can be one: inside a structure,
 * two numbers side by side may look like an address of the client, and a copy, an offset or a size of a kernel
 * must never change. An address of pinned memory inside a structure is therefore not replaced.
 */
void TranslateParameters(char *parameters, const std::vector<std::uint32_t> &offsets,
                         const std::vector<std::uint32_t> &sizes);
/** For parameters packed by the program, whose layout is unknown: nothing is replaced. */
void TranslateParameters(char *parameters, size_t size);
/** Starts to follow accesses to memory shared with the device. */
void EnableCoherence();
}  // namespace gvirtus::frontend::host_memory
