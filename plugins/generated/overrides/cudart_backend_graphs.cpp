/** Server side of cudart_frontend_graphs.cpp. */
#include <cuda_runtime_api.h>
#include <cudart_declared.h>
#include <gvirtus/backend/Arguments.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;
using Reply = std::shared_ptr<Result>;

extern "C" {
decltype(cudaLaunchHostFunc) cudaLaunchHostFunc_ptsz;
decltype(cudaStreamIsCapturing) cudaStreamIsCapturing_ptsz;
cudaError_t cudaStreamGetCaptureInfo_v2_ptsz(cudaStream_t, cudaStreamCaptureStatus *, unsigned long long *, cudaGraph_t *,
                                             const cudaGraphNode_t **, size_t *);
}

#define ROUTINE(name) Reply name(Buffer &input)

/** Rebuilds the argument array from the packed parameters. */
void **unpack(Arguments &a, const void *function, cudaError_t &error);
void register_graphs(TableHandler::Table &table);

namespace {
// ---------------------------------------------------------------------------
// Host functions: threads of the driver wait here for the client to run them.
// ---------------------------------------------------------------------------
struct Event {
    std::uint64_t function;
    std::uint64_t sequence;
};
using Clock = std::chrono::steady_clock;
std::mutex events_mutex;
std::condition_variable events_ready, events_done;
std::deque<Event> events;
std::set<std::uint64_t> pending;
std::uint64_t next_sequence = 1;
Clock::time_point last_request = Clock::now();
bool serving = false;  // the client is executing a function

std::uint64_t submit(void *function) {
    const std::uint64_t sequence = next_sequence++;
    pending.insert(sequence);
    events.push_back({reinterpret_cast<std::uint64_t>(function), sequence});
    events_ready.notify_all();
    return sequence;
}
void run_in_client(void *function) {
    std::unique_lock<std::mutex> lock(events_mutex);
    const std::uint64_t sequence = submit(function);
    // A client that went away must not leave the device blocked for ever.
    while (pending.count(sequence) != 0) {
        events_done.wait_for(lock, std::chrono::seconds(1));
        if (!serving && Clock::now() - last_request > std::chrono::seconds(10)) return;
    }
}
/** Destructors can run in any thread of the driver, which must not wait. */
void notify_client(void *function) {
    std::lock_guard<std::mutex> lock(events_mutex);
    submit(function);
}

ROUTINE(gvirtusNextCallback) {
    Arguments a(input);
    auto *event = a.Pointer<Event *>();
    std::unique_lock<std::mutex> lock(events_mutex);
    serving = false;
    if (event->sequence != 0 && pending.erase(event->sequence) != 0) events_done.notify_all();
    *event = {0, 0};
    last_request = Clock::now();
    // Returning now and then lets the session notice a closed connection.
    if (events_ready.wait_for(lock, std::chrono::milliseconds(200), [] { return !events.empty(); })) {
        *event = events.front();
        events.pop_front();
        serving = true;
    }
    last_request = Clock::now();
    return a.Finish(cudaSuccess);
}

ROUTINE(gvirtusLaunchHostFunction) {
    Arguments a(input);
    const int per_thread = a.Value<int>();
    const auto stream = a.Value<cudaStream_t>();
    void *function = a.Pointer<void *>();
    return a.Finish((per_thread ? cudaLaunchHostFunc_ptsz : cudaLaunchHostFunc)(stream, run_in_client, function));
}

ROUTINE(gvirtusUserObject) {
    Arguments a(input);
    auto *object = a.Pointer<cudaUserObject_t *>();
    void *function = a.Pointer<void *>();
    const auto references = a.Value<unsigned>();
    const auto flags = a.Value<unsigned>();
    return a.Finish(cudaUserObjectCreate(object, function, notify_client, references, flags));
}

// ---------------------------------------------------------------------------
// Host memory, without waiting for the device
// ---------------------------------------------------------------------------
/** Works while a stream is captured too, when allocations usually are forbidden. */
ROUTINE(gvirtusHostLink) {
    Arguments a(input);
    void **pointer = a.Pointer<void **>();
    const auto size = a.Value<std::uint64_t>();
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    const cudaError_t error = cudaHostAlloc(pointer, size, cudaHostAllocMapped);
    cudaThreadExchangeStreamCaptureMode(&mode);
    return a.Finish(error);
}

ROUTINE(gvirtusHostPoke) {
    Arguments a(input);
    auto *target = reinterpret_cast<void *>(a.Value<std::uint64_t>());
    const auto size = a.Value<std::uint64_t>();
    memcpy(target, a.Pointer<const void *>(), size);
    return a.Finish(cudaSuccess);
}
ROUTINE(gvirtusHostPeek) {
    Arguments a(input);
    const auto *source = reinterpret_cast<const void *>(a.Value<std::uint64_t>());
    const auto size = a.Value<std::uint64_t>();
    memcpy(a.Pointer<void *>(), source, size);
    return a.Finish(cudaSuccess);
}

ROUTINE(gvirtusCaptureState) {
    Arguments a(input);
    const int per_thread = a.Value<int>();
    const auto stream = a.Value<cudaStream_t>();
    auto *state = a.Pointer<int *>();
    auto *id = a.Pointer<unsigned long long *>();
    cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
    cudaError_t error = (per_thread ? cudaStreamIsCapturing_ptsz : cudaStreamIsCapturing)(stream, &s);
    *state = s;
    *id = 0;
    if (error == cudaSuccess && s == cudaStreamCaptureStatusActive)
        error = cudaStreamGetCaptureInfo(stream, &s, id, nullptr, nullptr,
#if CUDART_VERSION >= 13000
                                         nullptr,
#endif
                                         nullptr);
    return a.Finish(error);
}

/** Like cudaStreamGetCaptureInfo, whose lists belong to the library. */
ROUTINE(gvirtusCaptureInfo) {
    Arguments a(input);
    const int per_thread = a.Value<int>();
    auto stream = a.Value<cudaStream_t>();
    if (per_thread && stream == nullptr) stream = cudaStreamPerThread;
    const bool with_edges = a.Value<int>() != 0;
    auto *state = a.Pointer<cudaStreamCaptureStatus *>();
    auto *id = a.Pointer<unsigned long long *>();
    auto *graph = a.Pointer<cudaGraph_t *>();
    auto *count = a.Pointer<size_t *>();
    const auto capacity = a.Value<std::uint64_t>();
    auto *nodes = a.Pointer<cudaGraphNode_t *>();
    auto *edges = a.Pointer<std::uint64_t *>();
    const cudaGraphNode_t *found = nullptr;
    size_t size = 0;
#if CUDART_VERSION >= 13000
    const cudaGraphEdgeData *data = nullptr;
    const cudaError_t error = cudaStreamGetCaptureInfo(stream, state, id, graph, &found, with_edges ? &data : nullptr, &size);
#elif defined(GVIRTUS_HAS_cudaStreamGetCaptureInfo_v3)
    const cudaGraphEdgeData *data = nullptr;
    const cudaError_t error =
        with_edges ? cudaStreamGetCaptureInfo_v3(stream, state, id, graph, &found, &data, &size)
                   : cudaStreamGetCaptureInfo_v2(stream, state, id,
                                                                                                    graph, &found, &size);
#else
    const void *data = nullptr;
    const cudaError_t error = cudaStreamGetCaptureInfo_v2(stream, state, id, graph, &found, &size);
#endif
    *count = size;
    if (error == cudaSuccess && size <= capacity) {
        if (found != nullptr) memcpy(nodes, found, size * sizeof(*nodes));
        if (with_edges && data != nullptr) memcpy(edges, data, size * sizeof(*edges));
    }
    return a.Finish(error);
}

// ---------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------
struct Common {
    int operation;
    cudaGraphNode_t *node;
    void *target;
    const cudaGraphNode_t *dependencies;
    size_t count;

    explicit Common(Arguments &a) {
        operation = a.Value<int>();
        node = a.Pointer<cudaGraphNode_t *>();
        target = a.Pointer<void *>();
        dependencies = a.Pointer<const cudaGraphNode_t *>();
        count = a.Value<std::uint64_t>();
    }
    cudaGraph_t graph() const { return static_cast<cudaGraph_t>(target); }
    cudaGraphExec_t exec() const { return static_cast<cudaGraphExec_t>(target); }
};

ROUTINE(gvirtusKernelNode) {
    Arguments a(input);
    Common c(a);
    auto p = a.Value<cudaKernelNodeParams>();
    cudaError_t error;
    p.kernelParams = unpack(a, reinterpret_cast<const void *>(p.func), error);
    p.extra = nullptr;
    if (error == cudaSuccess) switch (c.operation) {
            case 0: error = cudaGraphAddKernelNode(c.node, c.graph(), c.dependencies, c.count, &p); break;
            case 1: error = cudaGraphKernelNodeSetParams(*c.node, &p); break;
            default: error = cudaGraphExecKernelNodeSetParams(c.exec(), *c.node, &p);
        }
    return a.Finish(error);
}

/** Links are pinned host memory: the driver recognises every address. */
ROUTINE(gvirtusCopyNode) {
    Arguments a(input);
    Common c(a);
    auto p = a.Value<cudaMemcpy3DParms>();
    p.kind = cudaMemcpyDefault;
    switch (c.operation) {
        case 0: return a.Finish(cudaGraphAddMemcpyNode(c.node, c.graph(), c.dependencies, c.count, &p));
        case 1: return a.Finish(cudaGraphMemcpyNodeSetParams(*c.node, &p));
        default: return a.Finish(cudaGraphExecMemcpyNodeSetParams(c.exec(), *c.node, &p));
    }
}

ROUTINE(gvirtusLinearCopyNode) {
    Arguments a(input);
    Common c(a);
    const int type = a.Value<int>();
    void *d = a.Pointer<void *>();
    const void *s = a.Pointer<const void *>();
    const auto n = a.Value<size_t>();
    const auto offset = a.Value<size_t>();
    a.Value<cudaMemcpyKind>();
    const auto kind = cudaMemcpyDefault;
    cudaError_t error;
    if (type == 0)
        error = c.operation == 0   ? cudaGraphAddMemcpyNode1D(c.node, c.graph(), c.dependencies, c.count, d, s, n, kind)
                : c.operation == 1 ? cudaGraphMemcpyNodeSetParams1D(*c.node, d, s, n, kind)
                                   : cudaGraphExecMemcpyNodeSetParams1D(c.exec(), *c.node, d, s, n, kind);
    else if (type == 1)
        error = c.operation == 0 ? cudaGraphAddMemcpyNodeToSymbol(c.node, c.graph(), c.dependencies, c.count, d, s, n, offset, kind)
                : c.operation == 1 ? cudaGraphMemcpyNodeSetParamsToSymbol(*c.node, d, s, n, offset, kind)
                                   : cudaGraphExecMemcpyNodeSetParamsToSymbol(c.exec(), *c.node, d, s, n, offset, kind);
    else
        error = c.operation == 0 ? cudaGraphAddMemcpyNodeFromSymbol(c.node, c.graph(), c.dependencies, c.count, d, s, n, offset, kind)
                : c.operation == 1 ? cudaGraphMemcpyNodeSetParamsFromSymbol(*c.node, d, s, n, offset, kind)
                                   : cudaGraphExecMemcpyNodeSetParamsFromSymbol(c.exec(), *c.node, d, s, n, offset, kind);
    return a.Finish(error);
}

ROUTINE(gvirtusHostNode) {
    Arguments a(input);
    Common c(a);
    const cudaHostNodeParams p{run_in_client, a.Pointer<void *>()};
    switch (c.operation) {
        case 0: return a.Finish(cudaGraphAddHostNode(c.node, c.graph(), c.dependencies, c.count, &p));
        case 1: return a.Finish(cudaGraphHostNodeSetParams(*c.node, &p));
        default: return a.Finish(cudaGraphExecHostNodeSetParams(c.exec(), *c.node, &p));
    }
}

ROUTINE(gvirtusAllocationNode) {
    Arguments a(input);
    Common c(a);
    auto *p = a.Pointer<cudaMemAllocNodeParams *>();
    p->accessDescs = a.Pointer<const cudaMemAccessDesc *>();
    return a.Finish(cudaGraphAddMemAllocNode(c.node, c.graph(), c.dependencies, c.count, p));
}

#ifdef GVIRTUS_HAS_cudaGraphAddNode
ROUTINE(gvirtusAnyNode) {
    Arguments a(input);
    Common c(a);
    const bool with_edges = a.Value<int>() != 0;
    const auto *edges = a.Pointer<const cudaGraphEdgeData *>();
    auto *p = a.Pointer<cudaGraphNodeParams *>();
    cudaError_t error = cudaSuccess;
    cudaGraph_t *bodies = nullptr;
    size_t body_count = 0;
    switch (p->type) {
        case cudaGraphNodeTypeKernel:
            p->kernel.kernelParams = unpack(a, reinterpret_cast<const void *>(p->kernel.func), error);
            p->kernel.extra = nullptr;
            break;
        case cudaGraphNodeTypeMemcpy: p->memcpy.copyParams.kind = cudaMemcpyDefault; break;
        case cudaGraphNodeTypeHost: p->host.fn = run_in_client; break;
        case cudaGraphNodeTypeMemAlloc: p->alloc.accessDescs = a.Pointer<const cudaMemAccessDesc *>(); break;
        case cudaGraphNodeTypeExtSemaphoreSignal:
            p->extSemSignal.extSemArray = a.Pointer<cudaExternalSemaphore_t *>();
            p->extSemSignal.paramsArray = a.Pointer<const cudaExternalSemaphoreSignalParams *>();
            break;
        case cudaGraphNodeTypeExtSemaphoreWait:
            p->extSemWait.extSemArray = a.Pointer<cudaExternalSemaphore_t *>();
            p->extSemWait.paramsArray = a.Pointer<const cudaExternalSemaphoreWaitParams *>();
            break;
#if CUDART_VERSION >= 12040
        case cudaGraphNodeTypeConditional:
            body_count = p->conditional.size;
            bodies = a.Pointer<cudaGraph_t *>();
            p->conditional.phGraph_out = nullptr;
            break;
#endif
        default: break;
    }
    if (error != cudaSuccess) return a.Finish(error);
    if (c.operation == 1)
        error = cudaGraphNodeSetParams(*c.node, p);
    else if (c.operation == 2)
        error = cudaGraphExecNodeSetParams(c.exec(), *c.node, p);
#if CUDART_VERSION >= 13000
    else
        error = cudaGraphAddNode(c.node, c.graph(), c.dependencies, edges, c.count, p);
#else
#ifdef GVIRTUS_HAS_cudaGraphAddNode_v2
    else if (with_edges)
        error = cudaGraphAddNode_v2(c.node, c.graph(), c.dependencies, edges, c.count, p);
#endif
    else
        error = cudaGraphAddNode(c.node, c.graph(), c.dependencies, c.count, p);
#endif
#if CUDART_VERSION >= 12040
    if (error == cudaSuccess && bodies != nullptr && p->conditional.phGraph_out != nullptr)
        memcpy(bodies, p->conditional.phGraph_out, body_count * sizeof(*bodies));
#endif
    return a.Finish(error);
}
#endif
}  // namespace

void register_graphs(TableHandler::Table &table) {
    table["gvirtusNextCallback"] = gvirtusNextCallback;
    table["gvirtusLaunchHostFunction"] = gvirtusLaunchHostFunction;
    table["gvirtusUserObject"] = gvirtusUserObject;
    table["gvirtusHostLink"] = gvirtusHostLink;
    table["gvirtusHostPoke"] = gvirtusHostPoke;
    table["gvirtusHostPeek"] = gvirtusHostPeek;
    table["gvirtusCaptureState"] = gvirtusCaptureState;
    table["gvirtusCaptureInfo"] = gvirtusCaptureInfo;
    table["gvirtusKernelNode"] = gvirtusKernelNode;
    table["gvirtusCopyNode"] = gvirtusCopyNode;
    table["gvirtusLinearCopyNode"] = gvirtusLinearCopyNode;
    table["gvirtusHostNode"] = gvirtusHostNode;
    table["gvirtusAllocationNode"] = gvirtusAllocationNode;
#ifdef GVIRTUS_HAS_cudaGraphAddNode
    table["gvirtusAnyNode"] = gvirtusAnyNode;
#endif
}
