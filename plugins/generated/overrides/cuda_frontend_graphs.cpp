/** Hand-written part of the CUDA driver client: graphs, batches, and what cannot be asked to another machine. */
#include "cuda_client.h"

#include <gvirtus/frontend/HostFunctions.h>
#include <gvirtus/frontend/HostMemory.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "gvirtus_recapture.h"

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ThreadOwned;
using gvirtus::frontend::host_functions::HostFunction;
namespace host_functions = gvirtus::frontend::host_functions;
namespace host_memory = gvirtus::frontend::host_memory;
namespace graph_memory = gvirtus::frontend::graph_memory;
using graph_memory::Links;
using namespace gvirtus::cuda;

namespace {
CUresult refuse(const char *routine, const char *reason) {
    static std::mutex mutex;
    static auto *told = new std::set<std::string>();
    std::lock_guard<std::mutex> lock(mutex);
    if (told->insert(routine).second) Frontend::Warn(std::string(routine) + ": not supported, " + reason);
    return CUDA_ERROR_NOT_SUPPORTED;
}
void *pointer_of(CUdeviceptr p) { return reinterpret_cast<void *>(p); }
}  // namespace

// ---------------------------------------------------------------------------
// Host memory of graphs, see GraphMemory.h
// ---------------------------------------------------------------------------
namespace gvirtus::cuda {
void *graph_address(const void *pointer, size_t size, bool written, Links &links, CUresult &error) {
    const auto address = reinterpret_cast<CUdeviceptr>(pointer);
    const CUdeviceptr device = Call::DeviceAddress(address);
    if (error != CUDA_SUCCESS || device != address || !is_host(address)) return pointer_of(device);
    int code = 0;
    void *result = graph_memory::Make(pointer, size, written, links, code);
    error = static_cast<CUresult>(code);
    return result;
}
CUDA_MEMCPY3D graph_copy(const CUDA_MEMCPY3D &original, Links &links, CUresult &error) {
    CUDA_MEMCPY3D p = original;
    const auto extent = [&](size_t pitch, size_t height, size_t x, size_t y, size_t z) {
        if (pitch == 0) pitch = x + p.WidthInBytes;
        return pitch * std::max(height, y + p.Height) * (z + p.Depth - 1) + pitch * (y + p.Height - 1) + x + p.WidthInBytes;
    };
    if (p.WidthInBytes == 0 || p.Height == 0 || p.Depth == 0) return p;
    const size_t source = extent(p.srcPitch, p.srcHeight, p.srcXInBytes, p.srcY, p.srcZ);
    const size_t target = extent(p.dstPitch, p.dstHeight, p.dstXInBytes, p.dstY, p.dstZ);
    if (p.srcMemoryType == CU_MEMORYTYPE_HOST)
        p.srcHost = graph_address(p.srcHost, source, false, links, error);
    else if (p.srcMemoryType == CU_MEMORYTYPE_UNIFIED)
        p.srcDevice = reinterpret_cast<CUdeviceptr>(graph_address(pointer_of(p.srcDevice), source, false, links, error));
    if (p.dstMemoryType == CU_MEMORYTYPE_HOST)
        p.dstHost = graph_address(p.dstHost, target, true, links, error);
    else if (p.dstMemoryType == CU_MEMORYTYPE_UNIFIED)
        p.dstDevice = reinterpret_cast<CUdeviceptr>(graph_address(pointer_of(p.dstDevice), target, true, links, error));
    return p;
}
}  // namespace gvirtus::cuda
namespace {
void unlink(const void *node, CUdeviceptr &address) {
    void *pointer = pointer_of(address);
    graph_memory::Unlink(node, pointer);
    address = reinterpret_cast<CUdeviceptr>(pointer);
}
/** Only the field that the type selects is an address. */
void unlink(const void *node, CUDA_MEMCPY3D &p) {
    if (p.srcMemoryType == CU_MEMORYTYPE_HOST) {
        void *pointer = const_cast<void *>(p.srcHost);
        graph_memory::Unlink(node, pointer);
        p.srcHost = pointer;
    } else if (p.srcMemoryType == CU_MEMORYTYPE_UNIFIED) {
        unlink(node, p.srcDevice);
    }
    if (p.dstMemoryType == CU_MEMORYTYPE_HOST)
        graph_memory::Unlink(node, p.dstHost);
    else if (p.dstMemoryType == CU_MEMORYTYPE_UNIFIED)
        unlink(node, p.dstDevice);
}
CUresult copy_node(int operation, CUgraphNode *node, void *graph, const CUgraphNode *dependencies, size_t count,
                   const CUDA_MEMCPY3D *copy, CUcontext context) {
    if (copy == nullptr || node == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const servers::Scope scope(servers::Of(graph != nullptr ? graph : *node));
    Links links;
    CUresult error = CUDA_SUCCESS;
    const CUDA_MEMCPY3D p = graph_copy(*copy, links, error);
    if (error != CUDA_SUCCESS) return error;
    Call call("gvirtusDriverCopyNode");
    call.Value<int>(operation);
    call.InOut(node, sizeof(*node));
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value<std::uint64_t>(count);
    call.Value(p);
    call.Value(context);
    call.Invoke();
    error = status(call);
    if (error != CUDA_SUCCESS) return error;
    if (operation == 2)
        graph_memory::AttachExecutable(graph, *node, std::move(links));
    else
        graph_memory::Attach(graph, *node, std::move(links));
    return error;
}
}  // namespace
OVERRIDE(CUresult, cuGraphAddMemcpyNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         size_t count, const CUDA_MEMCPY3D *copy, CUcontext context) {
    return copy_node(0, node, graph, dependencies, count, copy, context);
}
OVERRIDE(CUresult, cuGraphMemcpyNodeSetParams, CUgraphNode node, const CUDA_MEMCPY3D *copy) {
    return copy_node(1, &node, nullptr, nullptr, 0, copy, nullptr);
}
OVERRIDE(CUresult, cuGraphExecMemcpyNodeSetParams, CUgraphExec exec, CUgraphNode node, const CUDA_MEMCPY3D *copy,
         CUcontext context) {
    return copy_node(2, &node, exec, nullptr, 0, copy, context);
}
OVERRIDE(CUresult, cuGraphMemcpyNodeGetParams, CUgraphNode node, CUDA_MEMCPY3D *copy) {
    if (copy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("cuGraphMemcpyNodeGetParams");
    call.Value(node);
    call.InOut(copy, sizeof(*copy));
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) unlink(node, *copy);
    return error;
}

// ---------------------------------------------------------------------------
// Whole graphs
// ---------------------------------------------------------------------------
#undef cuGraphInstantiate
#undef cuGraphInstantiateWithParams
#undef cuGraphExecUpdate
#undef cuGraphLaunch
namespace {
CUresult inherited(Call &call, const void *to, const void *from) {
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::Inherit(to, from);
    return error;
}
CUresult first_instantiate(const char *routine, CUgraphExec *exec, CUgraph graph, CUgraphNode *failed, char *log,
                           size_t size) {
    if (exec == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call(routine);
    call.InOut(exec, sizeof(*exec));
    call.Value(graph);
    call.InOut(failed, sizeof(*failed));
    call.Out(log, size);
    call.Value(size);
    call.Invoke();
    return inherited(call, *exec, graph);
}
CUresult instantiate(const char *routine, CUgraphExec *exec, CUgraph graph, CUDA_GRAPH_INSTANTIATE_PARAMS *p) {
    if (exec == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call(routine);
    call.InOut(exec, sizeof(*exec));
    call.Value(graph);
    call.InOut(p, sizeof(*p));
    call.Invoke();
    return inherited(call, *exec, graph);
}
CUresult destroy(const char *routine, const void *graph) {
    Call call(routine);
    call.Value(graph);
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::Forget(graph);
    return error;
}
CUresult launch(const char *routine, bool per_thread, CUgraphExec exec, CUstream stream) {
    const servers::Scope scope(servers::Of(exec));
    const auto run = [&](Call &call) {
        call.Value(stream);
        graph_memory::NoCapture() ? call.Post() : static_cast<void>(call.Invoke());  // refused during a capture
        return static_cast<int>(settled(call));
    };
    return static_cast<CUresult>(graph_memory::Launch(
        exec,
        [&] {
            Call call(routine);
            call.Value(exec);
            return run(call);
        },
        [&] {
            Call call(per_thread ? "cuStreamSynchronize_ptsz" : "cuStreamSynchronize");
            call.Value(stream);
            call.Invoke();
            return static_cast<int>(settled(call));
        }));
}
}  // namespace
#define INSTANTIATED CUgraphExec *exec, CUgraph graph, CUgraphNode *failed, char *log, size_t size
OVERRIDE(CUresult, cuGraphInstantiate, INSTANTIATED) {
    return first_instantiate("cuGraphInstantiate", exec, graph, failed, log, size);
}
OVERRIDE(CUresult, cuGraphInstantiate_v2, INSTANTIATED) {
    return first_instantiate("cuGraphInstantiate_v2", exec, graph, failed, log, size);
}
OVERRIDE(CUresult, cuGraphInstantiateWithFlags, CUgraphExec *exec, CUgraph graph, unsigned long long flags) {
    if (exec == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("cuGraphInstantiateWithFlags");
    call.InOut(exec, sizeof(*exec));
    call.Value(graph);
    call.Value(flags);
    call.Invoke();
    return inherited(call, *exec, graph);
}
OVERRIDE(CUresult, cuGraphInstantiateWithParams, CUgraphExec *exec, CUgraph graph, CUDA_GRAPH_INSTANTIATE_PARAMS *p) {
    return instantiate("cuGraphInstantiateWithParams", exec, graph, p);
}
OVERRIDE(CUresult, cuGraphInstantiateWithParams_ptsz, CUgraphExec *exec, CUgraph graph,
         CUDA_GRAPH_INSTANTIATE_PARAMS *p) {
    return instantiate("cuGraphInstantiateWithParams_ptsz", exec, graph, p);
}
OVERRIDE(CUresult, cuGraphClone, CUgraph *clone, CUgraph graph) {
    if (clone == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("cuGraphClone");
    call.InOut(clone, sizeof(*clone));
    call.Value(graph);
    call.Invoke();
    return inherited(call, *clone, graph);
}
OVERRIDE(CUresult, cuGraphAddChildGraphNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         size_t count, CUgraph child) {
    if (node == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("cuGraphAddChildGraphNode");
    call.InOut(node, sizeof(*node));
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value(count);
    call.Value(child);
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::Inherit(graph, child, *node);
    return error;
}
OVERRIDE(CUresult, cuGraphExecChildGraphNodeSetParams, CUgraphExec exec, CUgraphNode node, CUgraph child) {
    Call call("cuGraphExecChildGraphNodeSetParams");
    call.Value(exec);
    call.Value(node);
    call.Value(child);
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::Inherit(exec, child, node);
    return error;
}
OVERRIDE(CUresult, cuGraphExecUpdate, CUgraphExec exec, CUgraph graph, CUgraphNode *failed,
         CUgraphExecUpdateResult *result) {
    Call call("cuGraphExecUpdate");
    call.Value(exec);
    call.Value(graph);
    call.InOut(failed, sizeof(*failed));
    call.InOut(result, sizeof(*result));
    call.Invoke();
    return inherited(call, exec, graph);
}
OVERRIDE(CUresult, cuGraphExecUpdate_v2, CUgraphExec exec, CUgraph graph, CUgraphExecUpdateResultInfo *result) {
    Call call("cuGraphExecUpdate_v2");
    call.Value(exec);
    call.Value(graph);
    call.InOut(result, sizeof(*result));
    call.Invoke();
    return inherited(call, exec, graph);
}
OVERRIDE(CUresult, cuGraphDestroy, CUgraph graph) { return destroy("cuGraphDestroy", graph); }
OVERRIDE(CUresult, cuGraphExecDestroy, CUgraphExec exec) { return destroy("cuGraphExecDestroy", exec); }
OVERRIDE(CUresult, cuGraphLaunch, CUgraphExec exec, CUstream stream) {
    return launch("cuGraphLaunch", false, exec, stream);
}
OVERRIDE(CUresult, cuGraphLaunch_ptsz, CUgraphExec exec, CUstream stream) {
    return launch("cuGraphLaunch_ptsz", true, exec, stream);
}

// ---------------------------------------------------------------------------
// Capture of streams
// ---------------------------------------------------------------------------
namespace {
CUresult begin_capture(const char *routine, CUstream stream, const CUstreamCaptureMode *mode) {
    Call call(routine);
    call.Value(stream);
    if (mode != nullptr) call.Value(*mode);
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::CaptureBegins();
    return error;
}
CUresult end_capture(const char *routine, bool per_thread, CUstream stream, CUgraph *graph) {
    unsigned long long id;
    const bool active = graph_memory::Capturing(per_thread, stream, id);
    Call call(routine);
    call.Value(stream);
    call.InOut(graph, sizeof(*graph));
    call.Invoke();
    const CUresult error = status(call);
    graph_memory::CaptureEnds(active, id, error == CUDA_SUCCESS && graph != nullptr ? *graph : nullptr);
    return error;
}
CUresult capture_info(bool per_thread, CUstream stream, CUstreamCaptureStatus *state, cuuint64_t *id, CUgraph *graph,
                      const CUgraphNode **dependencies, const void **edges, size_t *count) {
    // The lists stay valid until the next call of this thread. The part of the server for the runtime does it.
    struct Lists {
        std::vector<CUgraphNode> nodes{std::vector<CUgraphNode>(64)};
        std::vector<std::uint64_t> data{std::vector<std::uint64_t>(64)};
    };
    Lists &lists = ThreadOwned<Lists, Lists>();
    auto &nodes = lists.nodes;
    auto &data = lists.data;
    for (;;) {
        CUstreamCaptureStatus s = CU_STREAM_CAPTURE_STATUS_NONE;
        unsigned long long i = 0;
        CUgraph g = nullptr;
        size_t n = 0;
        const size_t capacity = dependencies == nullptr && edges == nullptr ? 0 : nodes.size();
        Call call("gvirtusCaptureInfo");
        call.Value<int>(per_thread);
        call.Value(stream);
        call.Value<int>(edges != nullptr);
        call.InOut(&s, sizeof(s));
        call.InOut(&i, sizeof(i));
        call.InOut(&g, sizeof(g));
        call.InOut(&n, sizeof(n));
        call.Value<std::uint64_t>(capacity);
        call.InOut(nodes.data(), capacity * sizeof(nodes[0]));
        call.InOut(data.data(), capacity * sizeof(data[0]));
        call.Invoke();
        const CUresult error = status(call);
        if (error == CUDA_SUCCESS && capacity > 0 && n > capacity) {
            nodes.resize(n);
            data.resize(n);
            continue;
        }
        if (state != nullptr) *state = s;
        if (id != nullptr) *id = i;
        if (graph != nullptr) *graph = g;
        if (count != nullptr) *count = n;
        if (dependencies != nullptr) *dependencies = n > 0 ? nodes.data() : nullptr;
        if (edges != nullptr) *edges = n > 0 ? data.data() : nullptr;
        return error;
    }
}
}  // namespace
namespace gvirtus::cuda {
bool capture_host_function(bool per_thread, CUstream stream, CUhostFn function, void *data, CUresult &error) {
    unsigned long long id;
    if (!graph_memory::Capturing(per_thread, stream, id)) return false;
    Call call("gvirtusLaunchHostFunction");
    call.Value<int>(per_thread);
    call.Value(stream);
    call.Opaque(graph_memory::Publish(function, data));
    call.Invoke();
    error = status(call);
    return true;
}
}  // namespace gvirtus::cuda
OVERRIDE(CUresult, cuStreamBeginCapture, CUstream s) { return begin_capture("cuStreamBeginCapture", s, nullptr); }
OVERRIDE(CUresult, cuStreamBeginCapture_ptsz, CUstream s) {
    return begin_capture("cuStreamBeginCapture_ptsz", s, nullptr);
}
OVERRIDE(CUresult, cuStreamBeginCapture_v2, CUstream s, CUstreamCaptureMode mode) {
    return begin_capture("cuStreamBeginCapture_v2", s, &mode);
}
OVERRIDE(CUresult, cuStreamBeginCapture_v2_ptsz, CUstream s, CUstreamCaptureMode mode) {
    return begin_capture("cuStreamBeginCapture_v2_ptsz", s, &mode);
}
OVERRIDE(CUresult, cuStreamEndCapture, CUstream s, CUgraph *graph) {
    return end_capture("cuStreamEndCapture", false, s, graph);
}
OVERRIDE(CUresult, cuStreamEndCapture_ptsz, CUstream s, CUgraph *graph) {
    return end_capture("cuStreamEndCapture_ptsz", true, s, graph);
}
#ifdef GVIRTUS_HAS_cuStreamBeginCaptureToGraph
namespace {
CUresult begin_capture_to(const char *routine, CUstream stream, CUgraph graph, const CUgraphNode *dependencies,
                          const CUgraphEdgeData *edges, size_t count, CUstreamCaptureMode mode) {
    Call call(routine);
    call.Value(stream);
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.In(edges, count * sizeof(*edges));
    call.Value(count);
    call.Value(mode);
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::CaptureBegins();
    return error;
}
}  // namespace
OVERRIDE(CUresult, cuStreamBeginCaptureToGraph, CUstream s, CUgraph g, const CUgraphNode *d, const CUgraphEdgeData *e,
         size_t n, CUstreamCaptureMode mode) {
    return begin_capture_to("cuStreamBeginCaptureToGraph", s, g, d, e, n, mode);
}
OVERRIDE(CUresult, cuStreamBeginCaptureToGraph_ptsz, CUstream s, CUgraph g, const CUgraphNode *d,
         const CUgraphEdgeData *e, size_t n, CUstreamCaptureMode mode) {
    return begin_capture_to("cuStreamBeginCaptureToGraph_ptsz", s, g, d, e, n, mode);
}
#endif
#undef cuStreamGetCaptureInfo
#undef cuStreamGetCaptureInfo_v2
#undef cuStreamGetCaptureInfo_v3
#define CAPTURED CUstream s, CUstreamCaptureStatus *state, cuuint64_t *id
OVERRIDE(CUresult, cuStreamGetCaptureInfo, CAPTURED) {
    return capture_info(false, s, state, id, nullptr, nullptr, nullptr, nullptr);
}
OVERRIDE(CUresult, cuStreamGetCaptureInfo_ptsz, CAPTURED) {
    return capture_info(true, s, state, id, nullptr, nullptr, nullptr, nullptr);
}
OVERRIDE(CUresult, cuStreamGetCaptureInfo_v2, CAPTURED, CUgraph *graph, const CUgraphNode **nodes, size_t *count) {
    return capture_info(false, s, state, id, graph, nodes, nullptr, count);
}
OVERRIDE(CUresult, cuStreamGetCaptureInfo_v2_ptsz, CAPTURED, CUgraph *graph, const CUgraphNode **nodes, size_t *count) {
    return capture_info(true, s, state, id, graph, nodes, nullptr, count);
}
#if CUDA_VERSION >= 12030
OVERRIDE(CUresult, cuStreamGetCaptureInfo_v3, CAPTURED, CUgraph *graph, const CUgraphNode **nodes,
         const CUgraphEdgeData **edges, size_t *count) {
    return capture_info(false, s, state, id, graph, nodes, reinterpret_cast<const void **>(edges), count);
}
OVERRIDE(CUresult, cuStreamGetCaptureInfo_v3_ptsz, CAPTURED, CUgraph *graph, const CUgraphNode **nodes,
         const CUgraphEdgeData **edges, size_t *count) {
    return capture_info(true, s, state, id, graph, nodes, reinterpret_cast<const void **>(edges), count);
}
#endif

// ---------------------------------------------------------------------------
// Batches of operations on memory
// ---------------------------------------------------------------------------
namespace {
CUresult batch(const char *routine, CUstream stream, unsigned count, const CUstreamBatchMemOpParams *list,
               unsigned flags) {
    const auto operations = on_the_device(list, count);
    Call call(routine);
    call.Value(stream);
    call.Value(count);
    call.In(operations.data(), operations.size() * sizeof(operations[0]));
    call.Value(flags);
    call.Invoke();
    return settled(call);
}
CUresult batch_node(int operation, CUgraphNode *node, void *graph, const CUgraphNode *dependencies, size_t count,
                    const CUDA_BATCH_MEM_OP_NODE_PARAMS *p) {
    if (p == nullptr || node == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const auto operations = on_the_device(p->paramArray, p->count);
    Call call("gvirtusBatchNode");
    if (operation != 0) call.Near(*node);
    call.Value<int>(operation);
    call.InOut(node, sizeof(*node));
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value<std::uint64_t>(count);
    call.Value(*p);
    call.In(operations.data(), operations.size() * sizeof(operations[0]));
    call.Invoke();
    return status(call);
}
}  // namespace
#undef cuStreamBatchMemOp
#undef cuStreamBatchMemOp_v2
#define BATCH CUstream s, unsigned n, CUstreamBatchMemOpParams *list, unsigned flags
OVERRIDE(CUresult, cuStreamBatchMemOp, BATCH) { return batch("cuStreamBatchMemOp", s, n, list, flags); }
OVERRIDE(CUresult, cuStreamBatchMemOp_ptsz, BATCH) { return batch("cuStreamBatchMemOp_ptsz", s, n, list, flags); }
OVERRIDE(CUresult, cuStreamBatchMemOp_v2, BATCH) { return batch("cuStreamBatchMemOp_v2", s, n, list, flags); }
OVERRIDE(CUresult, cuStreamBatchMemOp_v2_ptsz, BATCH) { return batch("cuStreamBatchMemOp_v2_ptsz", s, n, list, flags); }
OVERRIDE(CUresult, cuGraphAddBatchMemOpNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         size_t count, const CUDA_BATCH_MEM_OP_NODE_PARAMS *p) {
    return batch_node(0, node, graph, dependencies, count, p);
}
OVERRIDE(CUresult, cuGraphBatchMemOpNodeSetParams, CUgraphNode node, const CUDA_BATCH_MEM_OP_NODE_PARAMS *p) {
    return batch_node(1, &node, nullptr, nullptr, 0, p);
}
OVERRIDE(CUresult, cuGraphExecBatchMemOpNodeSetParams, CUgraphExec exec, CUgraphNode node,
         const CUDA_BATCH_MEM_OP_NODE_PARAMS *p) {
    return batch_node(2, &node, exec, nullptr, 0, p);
}

// ---------------------------------------------------------------------------
// Host functions
// ---------------------------------------------------------------------------
OVERRIDE(CUresult, cuGraphAddHostNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies, size_t count,
         const CUDA_HOST_NODE_PARAMS *p) {
    return p == nullptr || node == nullptr ? CUDA_ERROR_INVALID_VALUE
                                           : host_node(0, node, graph, dependencies, count, p->fn, p->userData);
}
OVERRIDE(CUresult, cuGraphHostNodeSetParams, CUgraphNode node, const CUDA_HOST_NODE_PARAMS *p) {
    return p == nullptr ? CUDA_ERROR_INVALID_VALUE : host_node(1, &node, nullptr, nullptr, 0, p->fn, p->userData);
}
OVERRIDE(CUresult, cuGraphExecHostNodeSetParams, CUgraphExec exec, CUgraphNode node, const CUDA_HOST_NODE_PARAMS *p) {
    return p == nullptr ? CUDA_ERROR_INVALID_VALUE : host_node(2, &node, exec, nullptr, 0, p->fn, p->userData);
}
OVERRIDE(CUresult, cuGraphHostNodeGetParams, CUgraphNode node, CUDA_HOST_NODE_PARAMS *p) {
    if (p == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("cuGraphHostNodeGetParams");
    call.Value(node);
    call.InOut(p, sizeof(*p));
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS && p->userData != nullptr) {
        const auto *f = static_cast<const HostFunction *>(p->userData);
        *p = {f->function, f->data};
    }
    return error;
}
OVERRIDE(CUresult, cuUserObjectCreate, CUuserObject *object, void *data, CUhostFn function, unsigned references,
         unsigned flags) {
    if (object == nullptr || function == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("gvirtusUserObject");
    call.InOut(object, sizeof(*object));
    call.Opaque(graph_memory::Publish(function, data));
    call.Value(references);
    call.Value(flags);
    call.Invoke();
    return status(call);
}
#ifdef GVIRTUS_HAS_cuLogsRegisterCallback
OVERRIDE(CUresult, cuLogsRegisterCallback, CUlogsCallback function, void *data, CUlogsCallbackHandle *handle) {
    if (function == nullptr) return CUDA_ERROR_INVALID_VALUE;
    CUlogsCallbackHandle local = nullptr;
    Call call("gvirtusLogsListen");
    call.Opaque(host_functions::Publish(reinterpret_cast<host_functions::Listener>(function), data));
    call.InOut(&local, sizeof(local));
    call.Invoke();
    if (handle != nullptr) *handle = local;
    return status(call);
}
/** The file is one of this machine. */
OVERRIDE(CUresult, cuLogsDumpToFile, CUlogIterator *iterator, const char *path, unsigned flags) {
    if (path == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::vector<char> content(25600);  // the most that the function returns
    size_t size = content.size();
    const CUresult error = cuLogsDumpToMemory(iterator, content.data(), &size, flags);
    if (error != CUDA_SUCCESS) return error;
    FILE *file = fopen(path, "wb");
    if (file == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const size_t length = strnlen(content.data(), std::min(size, content.size()));
    const bool written = fwrite(content.data(), 1, length, file) == length;
    return fclose(file) == 0 && written ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}
#endif

// ---------------------------------------------------------------------------
// Parameters of a node, with the arrays they point to: these stay valid until the
// next question about the same node.
// ---------------------------------------------------------------------------
namespace {
struct Answer {
    std::vector<std::uint64_t> content;  // aligned for whatever it is
    std::vector<void *> arguments;
};
Answer &answer_of(const void *node) {
    static auto *mutex = new std::mutex();
    static auto *answers = new std::map<const void *, Answer>();  // references stay valid
    std::lock_guard<std::mutex> lock(*mutex);
    return (*answers)[node];
}
template <class T>
CUresult node_params(const char *routine, CUgraphNode node, T *p, Answer &answer) {
    if (p == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::uint64_t room = 0;
    for (;;) {
        std::uint64_t size = room;
        answer.content.assign(room / 8 + 1, 0);
        Call call(routine);
        call.Value(node);
        call.InOut(p, sizeof(*p));
        call.InOut(&size, sizeof(size));
        if (room > 0) call.Out(answer.content.data(), room);
        call.Invoke();
        const CUresult error = status(call);
        if (error != CUDA_SUCCESS || size <= room) return error;
        room = size;
    }
}
/** The array of the addresses of the parameters, as the program would have written it. */
template <class T>
void unpack(T &p, Answer &answer) {
    CUresult error;
    const auto layout = layout_of(p.func != nullptr ? p.func : reinterpret_cast<CUfunction>(p.kern), error);
    answer.arguments.clear();
    if (layout != nullptr)
        for (const auto offset : layout->offsets)
            answer.arguments.push_back(reinterpret_cast<char *>(answer.content.data()) + offset);
    p.kernelParams = answer.arguments.empty() ? nullptr : answer.arguments.data();
    p.extra = nullptr;
}
}  // namespace
OVERRIDE(CUresult, cuGraphKernelNodeGetParams_v2, CUgraphNode node, CUDA_KERNEL_NODE_PARAMS_v2 *p) {
    Answer &answer = answer_of(node);
    const CUresult error = node_params("gvirtusDriverKernelNodeParams", node, p, answer);
    if (error == CUDA_SUCCESS) unpack(*p, answer);
    return error;
}
OVERRIDE(CUresult, cuGraphKernelNodeGetParams, CUgraphNode node, CUDA_KERNEL_NODE_PARAMS_v1 *p) {
    if (p == nullptr) return CUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS_v2 all{};
    const CUresult error = cuGraphKernelNodeGetParams_v2(node, &all);
    if (error == CUDA_SUCCESS) memcpy(p, &all, sizeof(*p));  // the second version only has more fields at the end
    return error;
}
OVERRIDE(CUresult, cuGraphMemAllocNodeGetParams, CUgraphNode node, CUDA_MEM_ALLOC_NODE_PARAMS *p) {
    Answer &answer = answer_of(node);
    const CUresult error = node_params("gvirtusDriverAllocationNodeParams", node, p, answer);
    if (error == CUDA_SUCCESS)
        p->accessDescs = p->accessDescCount > 0 ? reinterpret_cast<CUmemAccessDesc *>(answer.content.data()) : nullptr;
    return error;
}
OVERRIDE(CUresult, cuGraphBatchMemOpNodeGetParams, CUgraphNode node, CUDA_BATCH_MEM_OP_NODE_PARAMS *p) {
    Answer &answer = answer_of(node);
    const CUresult error = node_params("gvirtusBatchNodeParams", node, p, answer);
    if (error == CUDA_SUCCESS) p->paramArray = reinterpret_cast<CUstreamBatchMemOpParams *>(answer.content.data());
    return error;
}
#if CUDA_VERSION >= 13020
namespace {
/** Replaces what belongs to the server: arrays, functions of the program and copies of its memory. */
bool localize([[maybe_unused]] CUgraphNode node, CUgraphNodeParams &p, Answer &answer) {
    void *content = answer.content.data();
    switch (p.type) {
        case CU_GRAPH_NODE_TYPE_KERNEL: unpack(p.kernel, answer); break;
        case CU_GRAPH_NODE_TYPE_MEMCPY: unlink(node, p.memcpy.copyParams); break;
        case CU_GRAPH_NODE_TYPE_HOST:
            if (p.host.userData != nullptr) {
                const auto *f = static_cast<const HostFunction *>(p.host.userData);
                p.host.fn = f->function, p.host.userData = f->data;
            }
            break;
        case CU_GRAPH_NODE_TYPE_MEM_ALLOC:
            p.alloc.accessDescs = p.alloc.accessDescCount > 0 ? static_cast<CUmemAccessDesc *>(content) : nullptr;
            break;
        case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP:
            p.memOp.paramArray = static_cast<CUstreamBatchMemOpParams *>(content);
            break;
        case CU_GRAPH_NODE_TYPE_CONDITIONAL:
            if (p.conditional.phGraph_out != nullptr) p.conditional.phGraph_out = static_cast<CUgraph *>(content);
            break;
#if CUDA_VERSION >= 13050
        case CU_GRAPH_NODE_TYPE_MEMCPY_BATCH: {  // in the order of the server, see Arrays
            auto &list = p.memcpyBatch;
            auto *addresses = static_cast<CUdeviceptr *>(content);
            list.dsts = addresses, list.srcs = addresses + list.count;
            list.sizes = reinterpret_cast<size_t *>(addresses + 2 * list.count);
            list.attrsIdxs = list.numAttrs > 0 ? list.sizes + list.count : nullptr;
            list.attrs = list.numAttrs > 0
                             ? reinterpret_cast<CUmemcpyAttributes *>(list.sizes + list.count + list.numAttrs)
                             : nullptr;
            for (size_t i = 0; i < 2 * list.count; i++) unlink(node, addresses[i]);
            break;
        }
        case CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH:
            p.fabricCpyBatch.opList = static_cast<CUDA_FABRIC_COPY_BATCH_OP *>(content);
            break;
#endif
        default:
            // Newer types hold arrays that are not sent.
            if (static_cast<int>(p.type) > 13) {
                Frontend::Warn("the parameters of this type of node cannot be read");
                return false;
            }
            break;
    }
    return true;
}
}  // namespace
OVERRIDE(CUresult, cuGraphNodeGetParams, CUgraphNode node, CUgraphNodeParams *p) {
    Answer &answer = answer_of(node);
    const CUresult error = node_params("gvirtusDriverNodeParams", node, p, answer);
    return error != CUDA_SUCCESS || localize(node, *p, answer) ? error : CUDA_ERROR_NOT_SUPPORTED;
}
#endif

// ---------------------------------------------------------------------------
// Capture into a graph that exists, whose nodes may change if the program agrees.
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cuStreamBeginRecaptureToGraph
#undef cuStreamBeginRecaptureToGraph
namespace {
struct Listener {
    CUgraphRecaptureCallback function;
    void *data;
};
/** Each capture gives other names to the functions and to the copies of host memory: for the program nothing changed. */
bool same(const CUgraphNodeParams &before, const CUgraphNodeParams &after) {
    if (before.type == CU_GRAPH_NODE_TYPE_HOST && after.type == CU_GRAPH_NODE_TYPE_HOST)
        return before.host.fn == after.host.fn && before.host.userData == after.host.userData;
#if CUDA_VERSION >= 13050
    if (before.type == CU_GRAPH_NODE_TYPE_MEMCPY_BATCH && after.type == CU_GRAPH_NODE_TYPE_MEMCPY_BATCH) {
        const auto &a = before.memcpyBatch, &b = after.memcpyBatch;  // each in one block, see localize
        return a.count == b.count && a.numAttrs == b.numAttrs && memcmp(a.dsts, b.dsts, 3 * a.count * 8) == 0 &&
               (a.numAttrs == 0 || (memcmp(a.attrsIdxs, b.attrsIdxs, a.numAttrs * 8) == 0 &&
                                    memcmp(a.attrs, b.attrs, a.numAttrs * sizeof(*a.attrs)) == 0));
    }
#endif
    return before.type == after.type && after.type == CU_GRAPH_NODE_TYPE_MEMCPY &&
           memcmp(&before.memcpy.copyParams, &after.memcpy.copyParams, sizeof(after.memcpy.copyParams)) == 0;
}
int changed(void *data, int, const char *message, size_t length) {
    using namespace gvirtus::recapture;
    Header header;
    if (length < sizeof(header)) return CUDA_ERROR_NOT_SUPPORTED;
    memcpy(&header, message, sizeof(header));
    const auto node = reinterpret_cast<CUgraphNode>(header.node);
    const auto status = static_cast<CUgraphRecaptureStatus>(header.status);
    const char *next = message + sizeof(header);
    alignas(CUgraphNodeParams) char space[2 * sizeof(CUgraphNodeParams)];  // it has no default constructor
    auto *params = reinterpret_cast<CUgraphNodeParams *>(space);
    Answer answers[2];
    bool present[2];
    for (int i = 0; i < 2; i++) {
        present[i] = extract(header, i, next, message + length, params[i], answers[i].content);
        if (present[i] && !localize(node, params[i], answers[i])) return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (status != CU_GRAPH_RECAPTURE_ERROR && present[0] && present[1] && same(params[0], params[1]))
        return CUDA_SUCCESS;
    const auto *listener = static_cast<const Listener *>(data);
    return listener->function(listener->data, node, present[0] ? &params[0] : nullptr,
                              present[1] ? &params[1] : nullptr, status);
}
CUresult recapture(bool per_thread, CUstream stream, CUstreamCaptureMode mode, CUgraph graph,
                   const Listener& listener) {
    Call call("gvirtusDriverRecapture");
    call.Value<int>(per_thread);
    call.Value(stream);
    call.Value(mode);
    call.Value(graph);
    // Kept for ever: the server may ask at any time.
    call.Opaque(listener.function == nullptr ? nullptr : host_functions::Publish(changed, new Listener(listener)));
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS) graph_memory::RecaptureBegins(graph);
    return error;
}
}  // namespace
OVERRIDE(CUresult, cuStreamBeginRecaptureToGraph, CUstream stream, CUstreamCaptureMode mode, CUgraph graph,
         CUgraphRecaptureCallback function, void *data) {
    return recapture(false, stream, mode, graph, {function, data});
}
OVERRIDE(CUresult, cuStreamBeginRecaptureToGraph_ptsz, CUstream stream, CUstreamCaptureMode mode, CUgraph graph,
         CUgraphRecaptureCallback function, void *data) {
    return recapture(true, stream, mode, graph, {function, data});
}
#endif

// ---------------------------------------------------------------------------
// Notifications about the budget of memory
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cuDeviceRegisterAsyncNotification
namespace {
struct Notified {
    CUasyncCallback function;
    void *data;
};
void notified(void *data, int, char *message, size_t length) {
    CUasyncNotificationInfo info;
    CUasyncCallbackHandle handle;
    if (length != sizeof(info) + sizeof(handle)) return;
    memcpy(&info, message, sizeof(info));
    memcpy(&handle, message + sizeof(info), sizeof(handle));
    const auto *listener = static_cast<const Notified *>(data);
    listener->function(&info, listener->data, handle);
}
}  // namespace
OVERRIDE(CUresult, cuDeviceRegisterAsyncNotification, CUdevice device, CUasyncCallback function, void *data,
         CUasyncCallbackHandle *handle) {
    if (function == nullptr || handle == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("gvirtusNotificationsListen");
    call.Value<int>(1);
    call.Device(device);
    call.Opaque(host_functions::Publish(notified, new Notified{function, data}));
    call.InOut(handle, sizeof(*handle));
    call.Invoke();
    return status(call);
}
#endif

// ---------------------------------------------------------------------------
// Core dumps of the device. The files are written by the server; the listeners are functions of the program.
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cuCoredumpRegisterStartCallback
namespace {
struct Dumped {
    CUcoredumpStatusCallback function;
    void *data;
};
int dumped(void *data, int device, const char *, size_t) {
    const auto *listener = static_cast<const Dumped *>(data);
    listener->function(listener->data, getpid(), device);
    return 0;
}
CUresult listen_to_dumps(int complete, CUcoredumpStatusCallback function, void* data,
                         CUcoredumpCallbackHandle* handle) {
    if (function == nullptr || handle == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("gvirtusCoredumpListen");
    call.Value<int>(complete);
    call.Opaque(host_functions::Publish(dumped, new Dumped{function, data}));
    call.InOut(handle, sizeof(*handle));
    call.Invoke();
    const CUresult error = status(call);
    if (error == CUDA_SUCCESS && complete != 0) {
        static std::once_flag once;
        std::call_once(once, [] {
            atexit([] {
                Call wait("gvirtusCoredumpWait");
                wait.Invoke();
                status(wait);
            });
        });
    }
    return error;
}
}  // namespace
OVERRIDE(CUresult, cuCoredumpRegisterStartCallback, CUcoredumpStatusCallback function, void *data,
         CUcoredumpCallbackHandle *handle) {
    return listen_to_dumps(0, function, data, handle);
}
OVERRIDE(CUresult, cuCoredumpRegisterCompleteCallback, CUcoredumpStatusCallback function, void *data,
         CUcoredumpCallbackHandle *handle) {
    return listen_to_dumps(1, function, data, handle);
}
#endif

// ---------------------------------------------------------------------------
// Copies: between contexts, in batches (see the runtime), and of the first version
// ---------------------------------------------------------------------------
namespace {
CUresult copy_peer(const char *routine, int mode, const CUDA_MEMCPY3D_PEER *p, CUstream stream) {
    if (p == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const auto local = [](CUmemorytype type, CUdeviceptr address) {
        return type == CU_MEMORYTYPE_HOST || (type == CU_MEMORYTYPE_UNIFIED && is_host(address));
    };
    const bool apart =
        p->srcMemoryType != CU_MEMORYTYPE_ARRAY && p->dstMemoryType != CU_MEMORYTYPE_ARRAY &&
        servers::Between(reinterpret_cast<const void *>(p->dstDevice), reinterpret_cast<const void *>(p->srcDevice));
    if (!local(p->srcMemoryType, p->srcDevice) && !local(p->dstMemoryType, p->dstDevice) && !apart) {
        CUDA_MEMCPY3D_PEER q = *p;
        q.srcDevice = Call::DeviceAddress(q.srcDevice), q.dstDevice = Call::DeviceAddress(q.dstDevice);
        Call call(routine);
        call.Near(q.srcMemoryType == CU_MEMORYTYPE_ARRAY ? static_cast<const void *>(q.srcArray)
                                                         : reinterpret_cast<const void *>(q.srcDevice));
        call.Near(q.dstMemoryType == CU_MEMORYTYPE_ARRAY ? static_cast<const void *>(q.dstArray)
                                                         : reinterpret_cast<const void *>(q.dstDevice));
        call.InOut(&q, sizeof(q));
        if (mode >= 2) call.Value(stream);
        call.Invoke();
        return settled(call);
    }
    CUDA_MEMCPY3D q{};  // the memory of the host has no context
    q.srcXInBytes = p->srcXInBytes, q.srcY = p->srcY, q.srcZ = p->srcZ, q.srcLOD = p->srcLOD;
    q.srcMemoryType = p->srcMemoryType, q.srcHost = p->srcHost, q.srcDevice = p->srcDevice, q.srcArray = p->srcArray;
    q.srcPitch = p->srcPitch, q.srcHeight = p->srcHeight;
    q.dstXInBytes = p->dstXInBytes, q.dstY = p->dstY, q.dstZ = p->dstZ, q.dstLOD = p->dstLOD;
    q.dstMemoryType = p->dstMemoryType, q.dstHost = p->dstHost, q.dstDevice = p->dstDevice, q.dstArray = p->dstArray;
    q.dstPitch = p->dstPitch, q.dstHeight = p->dstHeight;
    q.WidthInBytes = p->WidthInBytes, q.Height = p->Height, q.Depth = p->Depth;
    return copy_3d(mode, q, stream);
}
}  // namespace
OVERRIDE(CUresult, cuMemcpy3DPeer, const CUDA_MEMCPY3D_PEER *p) { return copy_peer("cuMemcpy3DPeer", 0, p, nullptr); }
OVERRIDE(CUresult, cuMemcpy3DPeer_ptds, const CUDA_MEMCPY3D_PEER *p) {
    return copy_peer("cuMemcpy3DPeer_ptds", 1, p, nullptr);
}
OVERRIDE(CUresult, cuMemcpy3DPeerAsync, const CUDA_MEMCPY3D_PEER *p, CUstream s) {
    return copy_peer("cuMemcpy3DPeerAsync", 2, p, s);
}
OVERRIDE(CUresult, cuMemcpy3DPeerAsync_ptsz, const CUDA_MEMCPY3D_PEER *p, CUstream s) {
    return copy_peer("cuMemcpy3DPeerAsync_ptsz", 3, p, s);
}

#if CUDA_VERSION >= 12080
namespace {
CUresult copy_batch(bool per_thread, const CUdeviceptr *targets, const CUdeviceptr *sources, const size_t *sizes,
                    size_t count, CUmemcpyAttributes *attributes, size_t *indices, size_t groups, size_t *failed,
                    CUstream stream) {
    if (failed != nullptr) *failed = static_cast<size_t>(-1);
    if (targets == nullptr || sources == nullptr || sizes == nullptr) return CUDA_ERROR_INVALID_VALUE;
    bool local = false;
    for (size_t i = 0; i < count; i++) local = local || is_host(targets[i]) || is_host(sources[i]) ||
                                             servers::Between(reinterpret_cast<const void *>(targets[i]),
                                                              reinterpret_cast<const void *>(sources[i]));
    if (!local) {
        std::vector<CUdeviceptr> to(targets, targets + count), from(sources, sources + count);
        for (auto &address : to) address = Call::DeviceAddress(address);
        for (auto &address : from) address = Call::DeviceAddress(address);
        Call call("gvirtusCopyBatch");
        call.Value<int>(per_thread);
        call.Value<std::uint64_t>(count);
        for (const auto *side : {&to, &from})
            for (const CUdeviceptr address : *side) call.Near(reinterpret_cast<const void *>(address));
        call.In(to.data(), count * sizeof(to[0]));
        call.In(from.data(), count * sizeof(from[0]));
        call.In(sizes, count * sizeof(*sizes));
        call.Value<std::uint64_t>(groups);
        call.In(attributes, groups * sizeof(*attributes));
        call.In(indices, groups * sizeof(*indices));
        call.InOut(failed, sizeof(*failed));
        call.Value(stream);
        call.Invoke();
        return settled(call);
    }
    for (size_t i = 0; i < count; i++) {
        const CUresult error = per_thread
                                   ? copy("cuMemcpyAsync_ptsz", "cuMemcpyDtoHAsync_v2_ptsz",
                                          "cuMemcpyHtoDAsync_v2_ptsz", targets[i], sources[i], sizes[i], true, stream)
                                   : copy("cuMemcpyAsync", "cuMemcpyDtoHAsync_v2", "cuMemcpyHtoDAsync_v2", targets[i],
                                          sources[i], sizes[i], true, stream);
        if (error != CUDA_SUCCESS) return error;
    }
    return CUDA_SUCCESS;
}

/** Size of the elements of the array of a copy; 1 if there is none. */
CUresult element_of(const CUDA_MEMCPY3D_BATCH_OP &op, size_t &size) {
    size = 1;
    const auto &q = op.src.type == CU_MEMCPY_OPERAND_TYPE_ARRAY ? op.src : op.dst;
    if (q.type != CU_MEMCPY_OPERAND_TYPE_ARRAY) return CUDA_SUCCESS;
    CUDA_ARRAY3D_DESCRIPTOR d{};
    const CUresult error = cuArray3DGetDescriptor_v2(&d, q.op.array.array);
    if (error != CUDA_SUCCESS) return error;
    switch (d.Format) {
        case CU_AD_FORMAT_UNSIGNED_INT8:
        case CU_AD_FORMAT_SIGNED_INT8: size = 1; break;
        case CU_AD_FORMAT_UNSIGNED_INT16:
        case CU_AD_FORMAT_SIGNED_INT16:
        case CU_AD_FORMAT_HALF: size = 2; break;
        case CU_AD_FORMAT_UNSIGNED_INT32:
        case CU_AD_FORMAT_SIGNED_INT32:
        case CU_AD_FORMAT_FLOAT: size = 4; break;
        default: return refuse("a batch of copies", "the format of an array");
    }
    size *= d.NumChannels;
    return CUDA_SUCCESS;
}
CUresult copy_3d_batch(bool per_thread, size_t count, CUDA_MEMCPY3D_BATCH_OP *list, size_t *failed,
                       unsigned long long flags, CUstream stream) {
    if (failed != nullptr) *failed = static_cast<size_t>(-1);
    if (list == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const auto outside = [](const CUmemcpy3DOperand &q) {
        return q.type == CU_MEMCPY_OPERAND_TYPE_POINTER && is_host(q.op.ptr.ptr);
    };
    bool local = false;
    for (size_t i = 0; i < count; i++) local = local || outside(list[i].src) || outside(list[i].dst) ||
                                             (list[i].src.type == CU_MEMCPY_OPERAND_TYPE_POINTER &&
                                              list[i].dst.type == CU_MEMCPY_OPERAND_TYPE_POINTER &&
                                              servers::Between(reinterpret_cast<const void *>(list[i].dst.op.ptr.ptr),
                                                               reinterpret_cast<const void *>(list[i].src.op.ptr.ptr)));
    if (!local) {
        std::vector<CUDA_MEMCPY3D_BATCH_OP> all(list, list + count);
        for (auto &op : all)
            for (auto *q : {&op.src, &op.dst})
                if (q->type == CU_MEMCPY_OPERAND_TYPE_POINTER) q->op.ptr.ptr = Call::DeviceAddress(q->op.ptr.ptr);
        Call call("gvirtusCopy3DBatch");
        call.Value<int>(per_thread);
        call.Value<std::uint64_t>(count);
        call.Inside(all.data(), count * sizeof(all[0]));
        call.In(all.data(), count * sizeof(all[0]));
        call.InOut(failed, sizeof(*failed));
        call.Value(flags);
        call.Value(stream);
        call.Invoke();
        return settled(call);
    }
    for (size_t i = 0; i < count; i++) {
        const CUDA_MEMCPY3D_BATCH_OP &op = list[i];
        size_t element;
        CUresult error = element_of(op, element);
        if (error != CUDA_SUCCESS) return error;
        CUDA_MEMCPY3D p{};
        const auto pitch = [&](const CUmemcpy3DOperand &q) {
            return (q.op.ptr.rowLength ? q.op.ptr.rowLength : op.extent.width) * element;
        };
        const auto height = [&](const CUmemcpy3DOperand &q) {
            return q.op.ptr.layerHeight ? q.op.ptr.layerHeight : op.extent.height;
        };
        if (op.src.type == CU_MEMCPY_OPERAND_TYPE_ARRAY) {
            const auto &o = op.src.op.array.offset;
            p.srcMemoryType = CU_MEMORYTYPE_ARRAY, p.srcArray = op.src.op.array.array;
            p.srcXInBytes = o.x * element, p.srcY = o.y, p.srcZ = o.z;
        } else {
            p.srcMemoryType = CU_MEMORYTYPE_UNIFIED, p.srcDevice = op.src.op.ptr.ptr;
            p.srcPitch = pitch(op.src), p.srcHeight = height(op.src);
        }
        if (op.dst.type == CU_MEMCPY_OPERAND_TYPE_ARRAY) {
            const auto &o = op.dst.op.array.offset;
            p.dstMemoryType = CU_MEMORYTYPE_ARRAY, p.dstArray = op.dst.op.array.array;
            p.dstXInBytes = o.x * element, p.dstY = o.y, p.dstZ = o.z;
        } else {
            p.dstMemoryType = CU_MEMORYTYPE_UNIFIED, p.dstDevice = op.dst.op.ptr.ptr;
            p.dstPitch = pitch(op.dst), p.dstHeight = height(op.dst);
        }
        p.WidthInBytes = op.extent.width * element, p.Height = op.extent.height, p.Depth = op.extent.depth;
        error = copy_3d(per_thread ? 3 : 2, p, stream);
        if (error != CUDA_SUCCESS) return error;
    }
    return CUDA_SUCCESS;
}
}  // namespace
#undef cuMemcpyBatchAsync
#undef cuMemcpy3DBatchAsync
#define LISTS                                                                                                \
    CUdeviceptr *targets, CUdeviceptr *sources, size_t *sizes, size_t count, CUmemcpyAttributes *attributes, \
        size_t *indices, size_t groups
OVERRIDE(CUresult, cuMemcpyBatchAsync, LISTS, size_t *failed, CUstream stream) {
    return copy_batch(false, targets, sources, sizes, count, attributes, indices, groups, failed, stream);
}
OVERRIDE(CUresult, cuMemcpyBatchAsync_ptsz, LISTS, size_t *failed, CUstream stream) {
    return copy_batch(true, targets, sources, sizes, count, attributes, indices, groups, failed, stream);
}
OVERRIDE(CUresult, cuMemcpyBatchAsync_v2, LISTS, CUstream stream) {
    return copy_batch(false, targets, sources, sizes, count, attributes, indices, groups, nullptr, stream);
}
OVERRIDE(CUresult, cuMemcpyBatchAsync_v2_ptsz, LISTS, CUstream stream) {
    return copy_batch(true, targets, sources, sizes, count, attributes, indices, groups, nullptr, stream);
}
OVERRIDE(CUresult, cuMemcpy3DBatchAsync, size_t count, CUDA_MEMCPY3D_BATCH_OP *list, size_t *failed,
         unsigned long long flags, CUstream stream) {
    return copy_3d_batch(false, count, list, failed, flags, stream);
}
OVERRIDE(CUresult, cuMemcpy3DBatchAsync_ptsz, size_t count, CUDA_MEMCPY3D_BATCH_OP *list, size_t *failed,
         unsigned long long flags, CUstream stream) {
    return copy_3d_batch(true, count, list, failed, flags, stream);
}
OVERRIDE(CUresult, cuMemcpy3DBatchAsync_v2, size_t count, CUDA_MEMCPY3D_BATCH_OP *list, unsigned long long flags,
         CUstream stream) {
    return copy_3d_batch(false, count, list, nullptr, flags, stream);
}
OVERRIDE(CUresult, cuMemcpy3DBatchAsync_v2_ptsz, size_t count, CUDA_MEMCPY3D_BATCH_OP *list, unsigned long long flags,
         CUstream stream) {
    return copy_3d_batch(true, count, list, nullptr, flags, stream);
}
OVERRIDE(CUresult, cuMemcpy3DWithAttributesAsync, CUDA_MEMCPY3D_BATCH_OP *op, unsigned long long flags,
         CUstream stream) {
    return copy_3d_batch(false, 1, op, nullptr, flags, stream);
}
OVERRIDE(CUresult, cuMemcpy3DWithAttributesAsync_ptsz, CUDA_MEMCPY3D_BATCH_OP *op, unsigned long long flags,
         CUstream stream) {
    return copy_3d_batch(true, 1, op, nullptr, flags, stream);
}
#endif
#ifdef GVIRTUS_HAS_cuMemcpyWithAttributesAsync
namespace {
CUresult copy_with(bool per_thread, CUdeviceptr target, CUdeviceptr source, size_t size, CUmemcpyAttributes *attributes,
                   CUstream stream) {
    if (attributes == nullptr) return CUDA_ERROR_INVALID_VALUE;
    size_t index = 0;
    if (is_host(target) || is_host(source) ||
        servers::Between(reinterpret_cast<const void *>(target), reinterpret_cast<const void *>(source)))
        return copy_batch(per_thread, &target, &source, &size, 1, attributes, &index, 1, nullptr, stream);
    Call call(per_thread ? "cuMemcpyWithAttributesAsync_ptsz" : "cuMemcpyWithAttributesAsync");
    call.Value(Call::DeviceAddress(target));
    call.Value(Call::DeviceAddress(source));
    call.Value(size);
    call.InOut(attributes, sizeof(*attributes));
    call.Value(stream);
    call.Invoke();
    return settled(call);
}
}  // namespace
#undef cuMemcpyWithAttributesAsync
OVERRIDE(CUresult, cuMemcpyWithAttributesAsync, CUdeviceptr d, CUdeviceptr s, size_t n, CUmemcpyAttributes *a,
         CUstream stream) {
    return copy_with(false, d, s, n, a, stream);
}
OVERRIDE(CUresult, cuMemcpyWithAttributesAsync_ptsz, CUdeviceptr d, CUdeviceptr s, size_t n, CUmemcpyAttributes *a,
         CUstream stream) {
    return copy_with(true, d, s, n, a, stream);
}
#endif

// ---------------------------------------------------------------------------
// First version of functions that have a second one: programs built with CUDA 3
// ---------------------------------------------------------------------------
#undef cuLinkCreate
#undef cuLinkAddData
#undef cuLinkAddFile
#undef cuMemHostRegister
#undef cuMemAllocHost
#undef cuMemHostGetDevicePointer
#undef cuMemcpy2D
#undef cuMemcpy2DUnaligned
#undef cuMemcpy2DAsync
#undef cuMemcpy3D
#undef cuMemcpy3DAsync
OVERRIDE(CUresult, cuLinkCreate, unsigned count, CUjit_option *options, void **values, CUlinkState *state) {
    return cuLinkCreate_v2(count, options, values, state);
}
OVERRIDE(CUresult, cuLinkAddData, CUlinkState state, CUjitInputType type, void *data, size_t size, const char *name,
         unsigned count, CUjit_option *options, void **values) {
    return cuLinkAddData_v2(state, type, data, size, name, count, options, values);
}
OVERRIDE(CUresult, cuLinkAddFile, CUlinkState state, CUjitInputType type, const char *path, unsigned count,
         CUjit_option *options, void **values) {
    return cuLinkAddFile_v2(state, type, path, count, options, values);
}
OVERRIDE(CUresult, cuMemHostRegister, void *p, size_t size, unsigned flags) {
    return static_cast<CUresult>(host_memory::Register(p, size, flags));
}
namespace {
/** The driver refuses the first interface in a context created by a later one: only its answer tells. */
CUresult first_interface() {
    unsigned free = 0, total = 0;
    Call call("cuMemGetInfo");
    call.InOut(&free, sizeof(free));
    call.InOut(&total, sizeof(total));
    call.Invoke();
    return settled(call);
}
}  // namespace
OVERRIDE(CUresult, cuMemAllocHost, void **p, unsigned size) {
    const CUresult refused = first_interface();
    if (refused != CUDA_SUCCESS) return refused;
    return static_cast<CUresult>(host_memory::Allocate(p, size, 0));
}
OVERRIDE(CUresult, cuMemHostGetDevicePointer, CUdeviceptr_v1 *device, void *p, unsigned flags) {
    const CUresult refused = first_interface();
    if (refused != CUDA_SUCCESS) return refused;
    CUdeviceptr address = 0;
    const CUresult error = cuMemHostGetDevicePointer_v2(&address, p, flags);
    if (error != CUDA_SUCCESS) return error;
    if (device == nullptr || address > ~0u) return CUDA_ERROR_INVALID_VALUE;  // it has room for 32 bits
    *device = static_cast<CUdeviceptr_v1>(address);
    return error;
}
namespace {
struct Copy2D {  // CUDA_MEMCPY2D_v1, which some versions of the header do not declare
    unsigned srcXInBytes, srcY;
    CUmemorytype srcMemoryType;
    const void *srcHost;
    unsigned srcDevice;
    CUarray srcArray;
    unsigned srcPitch, dstXInBytes, dstY;
    CUmemorytype dstMemoryType;
    void *dstHost;
    unsigned dstDevice;
    CUarray dstArray;
    unsigned dstPitch, WidthInBytes, Height;
};
struct Copy3D {  // CUDA_MEMCPY3D_v1
    unsigned srcXInBytes, srcY, srcZ, srcLOD;
    CUmemorytype srcMemoryType;
    const void *srcHost;
    unsigned srcDevice;
    CUarray srcArray;
    void *reserved0;
    unsigned srcPitch, srcHeight, dstXInBytes, dstY, dstZ, dstLOD;
    CUmemorytype dstMemoryType;
    void *dstHost;
    unsigned dstDevice;
    CUarray dstArray;
    void *reserved1;
    unsigned dstPitch, dstHeight, WidthInBytes, Height, Depth;
};
template <class T>
CUDA_MEMCPY3D widened(const T &p) {
    CUDA_MEMCPY3D q{};
    q.srcXInBytes = p.srcXInBytes, q.srcY = p.srcY, q.srcMemoryType = p.srcMemoryType, q.srcHost = p.srcHost;
    q.srcDevice = p.srcDevice, q.srcArray = p.srcArray, q.srcPitch = p.srcPitch;
    q.dstXInBytes = p.dstXInBytes, q.dstY = p.dstY, q.dstMemoryType = p.dstMemoryType, q.dstHost = p.dstHost;
    q.dstDevice = p.dstDevice, q.dstArray = p.dstArray, q.dstPitch = p.dstPitch;
    q.WidthInBytes = p.WidthInBytes, q.Height = p.Height;
    return q;
}
CUresult first_2d(int mode, const void *copy, CUstream stream) {
    if (copy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const CUresult refused = first_interface();
    if (refused != CUDA_SUCCESS) return refused;
    CUDA_MEMCPY3D q = widened(*static_cast<const Copy2D *>(copy));
    q.srcHeight = q.srcY + q.Height, q.dstHeight = q.dstY + q.Height, q.Depth = 1;
    return copy_3d(mode, q, stream);
}
CUresult first_3d(int mode, const void *copy, CUstream stream) {
    if (copy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const CUresult refused = first_interface();
    if (refused != CUDA_SUCCESS) return refused;
    const auto &p = *static_cast<const Copy3D *>(copy);
    CUDA_MEMCPY3D q = widened(p);
    q.srcZ = p.srcZ, q.srcLOD = p.srcLOD, q.srcHeight = p.srcHeight;
    q.dstZ = p.dstZ, q.dstLOD = p.dstLOD, q.dstHeight = p.dstHeight, q.Depth = p.Depth;
    return copy_3d(mode, q, stream);
}
}  // namespace
OVERRIDE(CUresult, cuMemcpy2D, const CUDA_MEMCPY2D_v1 *p) { return first_2d(0, p, nullptr); }
OVERRIDE(CUresult, cuMemcpy2DUnaligned, const CUDA_MEMCPY2D_v1 *p) { return first_2d(0, p, nullptr); }
OVERRIDE(CUresult, cuMemcpy2DAsync, const CUDA_MEMCPY2D_v1 *p, CUstream s) { return first_2d(2, p, s); }
OVERRIDE(CUresult, cuMemcpy3D, const CUDA_MEMCPY3D_v1 *p) { return first_3d(0, p, nullptr); }
OVERRIDE(CUresult, cuMemcpy3DAsync, const CUDA_MEMCPY3D_v1 *p, CUstream s) { return first_3d(2, p, s); }

// ---------------------------------------------------------------------------
// Checkpoints name a process. The number means nothing on the server, where it could be the one of somebody else.
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cuCheckpointProcessLock
OVERRIDE(CUresult, cuCheckpointProcessCheckpoint, int, CUcheckpointCheckpointArgs *) {
    return refuse("cuCheckpointProcessCheckpoint", "the process is not on the server");
}
OVERRIDE(CUresult, cuCheckpointProcessGetRestoreThreadId, int, int *) {
    return refuse("cuCheckpointProcessGetRestoreThreadId", "the process is not on the server");
}
OVERRIDE(CUresult, cuCheckpointProcessGetState, int, CUprocessState *) {
    return refuse("cuCheckpointProcessGetState", "the process is not on the server");
}
OVERRIDE(CUresult, cuCheckpointProcessLock, int, CUcheckpointLockArgs *) {
    return refuse("cuCheckpointProcessLock", "the process is not on the server");
}
OVERRIDE(CUresult, cuCheckpointProcessRestore, int, CUcheckpointRestoreArgs *) {
    return refuse("cuCheckpointProcessRestore", "the process is not on the server");
}
OVERRIDE(CUresult, cuCheckpointProcessUnlock, int, CUcheckpointUnlockArgs *) {
    return refuse("cuCheckpointProcessUnlock", "the process is not on the server");
}
#endif

#ifdef GVIRTUS_HAS_cuCheckpointOperationComplete
OVERRIDE(CUresult, cuCheckpointOperationComplete, CUcheckpointOperationHandle) {
    return refuse("cuCheckpointOperationComplete", "the process is not on the server");
}
#endif

// ---------------------------------------------------------------------------
// Copies over a fabric: the addresses are in the list.
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cuFabricCpyBatchAsync
#undef cuFabricCpyBatchAsync
namespace {
CUresult copy_over_fabric(const char *name, size_t count, const CUDA_FABRIC_COPY_BATCH_OP *list,
                          unsigned long long flags, CUstream stream) {
    std::vector<CUDA_FABRIC_COPY_BATCH_OP> all;
    if (list != nullptr) all.assign(list, list + count);
    for (auto &one : all)
        for (auto *operand : {&one.src, &one.dst}) {
            if (operand->type != CU_FABRIC_COPY_OPERAND_TYPE_POINTER) continue;
            auto &address = operand->op.ptr.ptr;
            if (is_host(address) && Call::DeviceAddress(address) == address)
                return refuse(name, "memory of the client");
            address = Call::DeviceAddress(address);
        }
    Call call(name);
    call.Value(count);
    call.In(list == nullptr ? nullptr : all.data(), all.size() * sizeof(all[0]));
    call.Value(flags);
    call.Value(stream);
    call.Invoke();
    return settled(call);
}
}  // namespace
OVERRIDE(CUresult, cuFabricCpyBatchAsync, size_t count, CUDA_FABRIC_COPY_BATCH_OP *list, unsigned long long flags,
         CUstream stream) {
    return copy_over_fabric("cuFabricCpyBatchAsync", count, list, flags, stream);
}
OVERRIDE(CUresult, cuFabricCpyBatchAsync_ptsz, size_t count, CUDA_FABRIC_COPY_BATCH_OP *list, unsigned long long flags,
         CUstream stream) {
    return copy_over_fabric("cuFabricCpyBatchAsync_ptsz", count, list, flags, stream);
}
#endif

// ---------------------------------------------------------------------------
// Decompression by the device.
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cuMemBatchDecompressAsync
namespace {
/** The blocks of the client are replaced by copies in memory of the backend, which means waiting for the end. */
CUresult decompress(const char *name, const CUmemDecompressParams *list, size_t count, unsigned flags, size_t *error,
                    CUstream stream) {
    std::vector<CUmemDecompressParams> blocks(list, list + (list == nullptr ? 0 : count));
    graph_memory::Links links;
    int failure = 0;
    const auto replace = [&](auto *&pointer, size_t size, bool written) {
        using Pointer = std::remove_reference_t<decltype(pointer)>;
        const auto address = reinterpret_cast<CUdeviceptr>(pointer);
        if (address == 0) return;
        if (is_host(address))
            pointer = static_cast<Pointer>(graph_memory::Make(pointer, size, written, links, failure));
        else
            pointer = reinterpret_cast<Pointer>(Call::DeviceAddress(address));
    };
    for (CUmemDecompressParams &block : blocks) {
        // The size of the result is only a hint for the driver; here it is needed.
        if (block.dst != nullptr && block.dstNumBytes == 0 && is_host(reinterpret_cast<CUdeviceptr>(block.dst)))
            return refuse(name, "a result of unknown size in host memory");
        replace(block.src, block.srcNumBytes, false);
        replace(block.dst, block.dstNumBytes, true);
        replace(block.dstActBytes, sizeof(*block.dstActBytes), true);
    }
    if (failure != 0) return static_cast<CUresult>(failure);
    // Written blocks too: what the operation leaves alone has to come back as it was.
    for (const auto &link : links) link->Push();
    Call call(name);
    call.In(list == nullptr ? nullptr : blocks.data(), count * sizeof(*list));
    call.Value(count);
    call.Value(flags);
    call.InOut(error, sizeof(*error));
    call.Value(stream);
    call.Invoke();
    CUresult status = settled(call);
    if (status != CUDA_SUCCESS || links.empty()) return status;
    Call wait(strstr(name, "_ptsz") != nullptr ? "cuStreamSynchronize_ptsz" : "cuStreamSynchronize");
    wait.Value(stream);
    wait.Invoke();
    status = settled(wait);
    if (status == CUDA_SUCCESS)
        for (const auto &link : links) link->Pull();
    return status;
}
}  // namespace
OVERRIDE(CUresult, cuMemBatchDecompressAsync, CUmemDecompressParams *list, size_t count, unsigned flags, size_t *error,
         CUstream stream) {
    return decompress("cuMemBatchDecompressAsync", list, count, flags, error, stream);
}
OVERRIDE(CUresult, cuMemBatchDecompressAsync_ptsz, CUmemDecompressParams *list, size_t count, unsigned flags,
         size_t *error, CUstream stream) {
    return decompress("cuMemBatchDecompressAsync_ptsz", list, count, flags, error, stream);
}
#endif
