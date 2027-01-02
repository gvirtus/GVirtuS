/** Shared by the hand-written files of the CUDA runtime client. */
#pragma once
#include <cuda_runtime_api.h>
#include <cudart_declared.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/Servers.h>

#include <memory>
#include <vector>

// The generator recognises this macro and skips the functions it defines.
#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace gvirtus::cudart {
using frontend::Call;
namespace servers = frontend::servers;
struct Layout {
    std::vector<std::uint32_t> offsets, sizes;
    size_t total = 0;
};
cudaError_t status(Call &call);
cudaError_t report(int error);
/** Offsets and sizes of the parameters of a kernel; null on error. */
std::shared_ptr<const Layout> layout_of(const void *function);
void pack(Call &call, const Layout &layout, void **arguments);
cudaError_t wait_stream(bool per_thread, cudaStream_t stream);
/** Appends a host function to a stream that is being captured; false if it is not. */
bool capture_host_function(bool per_thread, cudaStream_t stream, cudaHostFn_t function, void *data, cudaError_t &error);
}  // namespace gvirtus::cudart
