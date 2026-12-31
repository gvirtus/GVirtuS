/** Shared by the hand-written files of the CUDA driver client. */
#pragma once
#include <cuda.h>
#include <cuda_declared.h>
#include <gvirtus/frontend/Call.h>

#include <memory>
#include <vector>

// The generator recognises this macro and skips the functions it defines.
#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace gvirtus::cuda {
using frontend::Call;
struct Layout {
    std::vector<std::uint32_t> offsets, sizes;
    size_t total = 0;
};
CUresult status(Call &call);
/** The same, for the functions that also report the failures of earlier asynchronous work. */
CUresult settled(Call &call);
/** Offsets and sizes of the parameters of a function; null on error. */
std::shared_ptr<const Layout> layout_of(CUfunction function, CUresult &error);
/** Memory that only this process can reach. */
bool is_host(CUdeviceptr address);
/** mode: 1 for a default stream of each thread, plus 2 if asynchronous. */
CUresult copy_3d(int mode, CUDA_MEMCPY3D copy, CUstream stream);
CUresult copy(const char *unified, const char *down, const char *up, CUdeviceptr target, CUdeviceptr source,
              size_t size, bool async, CUstream stream);
/** The operations, with addresses that the device can use. */
std::vector<CUstreamBatchMemOpParams> on_the_device(const CUstreamBatchMemOpParams *list, size_t count);
/** operation 0: add, 1: change a node, 2: change a node of an executable graph */
CUresult host_node(int operation, CUgraphNode *node, void *graph, const CUgraphNode *dependencies, size_t count,
                   CUhostFn function, void *data);
/** Appends a host function to a stream that is being captured; false if it is not. */
bool capture_host_function(bool per_thread, CUstream stream, CUhostFn function, void *data, CUresult &error);
/** Whether this program captures a stream with the driver: then it warns, since graphs keep pageable
 * memory of this process only through the runtime. */
bool capturing();
}  // namespace gvirtus::cuda
