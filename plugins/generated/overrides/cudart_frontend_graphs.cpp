/**
 * CUDA graphs and stream capture. A graph is a recorded computation, so it refers
 * to host memory and host functions that are used every time it runs:
 *
 *  - host memory is replaced by a copy in the backend (a Link), updated before each
 *    launch and copied back after it. A launch that involves links is synchronous;
 *  - host functions are run by a thread of the client, which asks the backend for
 *    the next one to execute.
 */
#include <cudart_declared.h>

#include <gvirtus/frontend/HostFunctions.h>
#include <gvirtus/frontend/HostMemory.h>

#include <atomic>
#include <map>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>

#include "cudart_client.h"
#include "gvirtus_recapture.h"

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;
using namespace gvirtus::cudart;

namespace {
// ---------------------------------------------------------------------------
// Host memory
// ---------------------------------------------------------------------------
struct Link {
    void *host = nullptr;
    void *remote = nullptr;
    size_t size = 0;
    bool written = false;  // by the graph

    ~Link() {
        Call call("cudaFreeHost");
        call.Opaque(remote);
        call.Invoke();
    }
    void Push() const {
        Call call("gvirtusHostPoke");
        call.Value(reinterpret_cast<std::uint64_t>(remote));
        call.Value<std::uint64_t>(size);
        call.In(host, size);
        call.Invoke();
    }
    void Pull() const {
        if (!written) return;
        Call call("gvirtusHostPeek");
        call.Value(reinterpret_cast<std::uint64_t>(remote));
        call.Value<std::uint64_t>(size);
        call.Out(host, size);
        call.Invoke();
    }
};
using Links = std::vector<std::shared_ptr<Link>>;

struct Records {
    std::mutex mutex;
    std::map<const void *, std::map<const void *, Links>> graphs;  // also the executable ones
    std::map<const void *, const void *> owners;                   // node -> graph
    std::map<unsigned long long, Links> captures;
    std::multimap<const void *, Links> running;
    std::set<const void *> recaptured;
};
Records &records() {
    static auto *instance = new Records();
    return *instance;
}

bool is_host(const void *pointer) {
    AddressSpace::Range range;
    return pointer != nullptr &&
           (!AddressSpace::Find(pointer, &range) || range.kind == AddressSpace::Kind::PinnedHost);
}

/**
 * The address a graph can use for `pointer`. The blocks that a node already has, `known`, are used again: the driver
 * refuses to change the memory of a node of an executable graph to the one of another allocation.
 */
void *link(const void *pointer, size_t size, bool written, Links &links, cudaError_t &error, const Links &known = {}) {
    if (error != cudaSuccess || size == 0 || !is_host(pointer)) return const_cast<void *>(pointer);
    for (const auto &l : known)
        if (l->host == pointer && l->size == size && l->written == written) {
            links.push_back(l);
            return l->remote;
        }
    auto entry = std::make_shared<Link>();
    Call call("gvirtusHostLink");
    call.InOut(&entry->remote, sizeof(entry->remote));
    call.Value<std::uint64_t>(size);
    call.Invoke();
    error = status(call);
    if (error != cudaSuccess) return nullptr;
    entry->host = const_cast<void *>(pointer);
    entry->size = size;
    entry->written = written;
    links.push_back(entry);
    return entry->remote;
}

cudaMemcpy3DParms link(const cudaMemcpy3DParms &original, Links &links, cudaError_t &error, const Links &known = {}) {
    cudaMemcpy3DParms p = original;
    const auto extent = [&](const cudaPitchedPtr &q, const cudaPos &position) {
        return q.pitch * std::max<size_t>(q.ysize, position.y + p.extent.height) * (position.z + p.extent.depth);
    };
    if (p.srcArray == nullptr)
        p.srcPtr.ptr = link(p.srcPtr.ptr, extent(p.srcPtr, p.srcPos), false, links, error, known);
    if (p.dstArray == nullptr) p.dstPtr.ptr = link(p.dstPtr.ptr, extent(p.dstPtr, p.dstPos), true, links, error, known);
    return p;
}

void attach(const void *graph, const void *node, Links links) {
    std::lock_guard<std::mutex> lock(records().mutex);
    records().owners[node] = graph;
    if (links.empty())
        records().graphs[graph].erase(node);
    else
        records().graphs[graph][node] = std::move(links);
}
/** Links of `from`, seen through the node `through` or one by one. */
void inherit(const void *to, const void *from, const void *through = nullptr) {
    std::lock_guard<std::mutex> lock(records().mutex);
    auto it = records().graphs.find(from);
    if (it == records().graphs.end()) {
        if (through == nullptr) records().graphs.erase(to);
        return;
    }
    const auto source = it->second;
    auto &target = records().graphs[to];
    if (through == nullptr) {
        target = source;
        return;
    }
    Links all;
    for (const auto &entry : source) all.insert(all.end(), entry.second.begin(), entry.second.end());
    target[through] = all;
}
const void *owner_of(const void *node) {
    std::lock_guard<std::mutex> lock(records().mutex);
    auto it = records().owners.find(node);
    return it == records().owners.end() ? nullptr : it->second;
}
/** Links of a node that is about to change. */
Links links_of(const void *graph, const void *node) {
    if (graph == nullptr) graph = owner_of(node);
    std::lock_guard<std::mutex> lock(records().mutex);
    const auto it = records().graphs.find(graph);
    if (it == records().graphs.end()) return {};
    const auto entry = it->second.find(node);
    return entry == it->second.end() ? Links{} : entry->second;
}
void forget(const void *graph) {
    std::map<const void *, Links> released;  // destroyed without the lock
    std::lock_guard<std::mutex> lock(records().mutex);
    auto it = records().graphs.find(graph);
    if (it == records().graphs.end()) return;
    released.swap(it->second);
    records().graphs.erase(it);
}

// ---------------------------------------------------------------------------
// Host functions
// ---------------------------------------------------------------------------
using gvirtus::frontend::host_functions::HostFunction;
namespace host_functions = gvirtus::frontend::host_functions;

/** The memory of the graphs that run is shared with the functions they call. */
void surround(const std::function<void()> &run) {
    Links links;
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        for (const auto &entry : records().running) links.insert(links.end(), entry.second.begin(), entry.second.end());
    }
    for (const auto &l : links) l->Pull();
    run();
    for (const auto &l : links) l->Push();
}

/** What the backend passes back to name a host function; kept forever. */
void *publish(cudaHostFn_t function, void *data) {
    static std::once_flag once;
    std::call_once(once, [] { gvirtus::frontend::host_functions::SetSurroundings(surround); });
    return gvirtus::frontend::host_functions::Publish(function, data);
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------
std::atomic<int> captures{0};

bool capturing(bool per_thread, cudaStream_t stream, unsigned long long &id) {
    if (captures == 0) return false;
    int state = 0;
    Call call("gvirtusCaptureState");
    call.Value<int>(per_thread);
    call.Value(stream);
    call.InOut(&state, sizeof(state));
    call.InOut(&id, sizeof(id));
    call.Invoke();
    return status(call) == cudaSuccess && state == cudaStreamCaptureStatusActive;
}
}  // namespace

bool gvirtus::cudart::capture_host_function(bool per_thread, cudaStream_t stream, cudaHostFn_t function, void *data,
                                            cudaError_t &error) {
    unsigned long long id;
    if (!capturing(per_thread, stream, id)) return false;
    Call call("gvirtusLaunchHostFunction");
    call.Value<int>(per_thread);
    call.Value(stream);
    call.Opaque(publish(function, data));
    call.Invoke();
    error = status(call);
    return true;
}

namespace {
cudaError_t begin_capture(const char *routine, cudaStream_t stream, cudaStreamCaptureMode mode) {
    Call call(routine);
    call.Value(stream);
    call.Value(mode);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) captures++;
    return error;
}
cudaError_t end_capture(const char *routine, bool per_thread, cudaStream_t stream, cudaGraph_t *graph) {
    unsigned long long id = 0;
    const bool active = capturing(per_thread, stream, id);
    Call call(routine);
    call.Value(stream);
    call.InOut(graph, sizeof(*graph));
    call.Invoke();
    const cudaError_t error = status(call);
    if (active) captures--;
    std::lock_guard<std::mutex> lock(records().mutex);
    // The nodes of a graph that is captured again are all replaced, and with them the memory they use.
    if (active && graph != nullptr && records().recaptured.erase(*graph) != 0) records().graphs.erase(*graph);
    auto it = records().captures.find(id);
    if (active && it != records().captures.end()) {
        for (const auto &l : it->second)
            if (error == cudaSuccess) records().graphs[*graph][l.get()] = {l};
        records().captures.erase(it);
    }
    return error;
}

/** Copies recorded by a capture use links; otherwise nothing special. */
struct Recorded {
    Links links;
    unsigned long long id = 0;
    bool active = false;
    cudaError_t error = cudaSuccess;

    Recorded(bool per_thread, cudaStream_t stream, const void *a, const void *b) {
        if (captures > 0 && (is_host(a) || is_host(b))) active = capturing(per_thread, stream, id);
    }
    void Keep() {
        std::lock_guard<std::mutex> lock(records().mutex);
        auto &all = records().captures[id];
        all.insert(all.end(), links.begin(), links.end());
    }
};

cudaError_t copy(const char *routine, bool per_thread, void *target, const void *source, size_t count,
                 cudaMemcpyKind kind, cudaStream_t stream) {
    Recorded recorded(per_thread, stream, target, source);
    if (!recorded.active)
        if (const auto bulk = Call::Bulk(target, source, count, false, per_thread, true, stream)) return status(*bulk);
    Call call(routine);
    if (recorded.active) {
        source = link(source, count, false, recorded.links, recorded.error);
        target = link(target, count, true, recorded.links, recorded.error);
        if (recorded.error != cudaSuccess) return recorded.error;
        recorded.Keep();
        call.Opaque(target);
        call.Opaque(source);
        kind = cudaMemcpyDefault;
    } else {
        call.CopyTarget(target, count, count, 1, static_cast<int>(kind));
        call.CopySource(source, count, static_cast<int>(kind));
    }
    call.Value(count);
    call.Value(kind);
    call.Value(stream);
    call.Post();
    return status(call);
}
cudaError_t copy_2d(const char *routine, bool per_thread, void *target, size_t target_pitch, const void *source,
                    size_t source_pitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    if (width == 0 || height == 0) return cudaSuccess;
    Recorded recorded(per_thread, stream, target, source);
    const size_t source_size = source_pitch * (height - 1) + width;
    Call call(routine);
    if (recorded.active) {
        source = link(source, source_size, false, recorded.links, recorded.error);
        target = link(target, target_pitch * (height - 1) + width, true, recorded.links, recorded.error);
        if (recorded.error != cudaSuccess) return recorded.error;
        recorded.Keep();
        call.Opaque(target);
        call.Value(target_pitch);
        call.Opaque(source);
        kind = cudaMemcpyDefault;
    } else {
        call.CopyTarget(target, target_pitch, width, height, static_cast<int>(kind));
        call.Value(target_pitch);
        call.CopySource(source, source_size, static_cast<int>(kind));
    }
    call.Value(source_pitch);
    call.Value(width);
    call.Value(height);
    call.Value(kind);
    call.Value(stream);
    call.Post();
    return status(call);
}
}  // namespace

OVERRIDE(cudaError_t, cudaStreamBeginCapture, cudaStream_t stream, cudaStreamCaptureMode mode) {
    return begin_capture("cudaStreamBeginCapture", stream, mode);
}
OVERRIDE(cudaError_t, cudaStreamBeginCapture_ptsz, cudaStream_t stream, cudaStreamCaptureMode mode) {
    return begin_capture("cudaStreamBeginCapture_ptsz", stream, mode);
}
#ifdef GVIRTUS_HAS_cudaStreamBeginCaptureToGraph
namespace {
cudaError_t begin_capture_to(const char *routine, cudaStream_t stream, cudaGraph_t graph,
                             const cudaGraphNode_t *dependencies, const cudaGraphEdgeData *edges, size_t count,
                             cudaStreamCaptureMode mode) {
    Call call(routine);
    call.Value(stream);
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.In(edges, count * sizeof(*edges));
    call.Value(count);
    call.Value(mode);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) captures++;
    return error;
}
}  // namespace
OVERRIDE(cudaError_t, cudaStreamBeginCaptureToGraph, cudaStream_t s, cudaGraph_t g, const cudaGraphNode_t *d,
         const cudaGraphEdgeData *e, size_t n, cudaStreamCaptureMode mode) {
    return begin_capture_to("cudaStreamBeginCaptureToGraph", s, g, d, e, n, mode);
}
OVERRIDE(cudaError_t, cudaStreamBeginCaptureToGraph_ptsz, cudaStream_t s, cudaGraph_t g, const cudaGraphNode_t *d,
         const cudaGraphEdgeData *e, size_t n, cudaStreamCaptureMode mode) {
    return begin_capture_to("cudaStreamBeginCaptureToGraph_ptsz", s, g, d, e, n, mode);
}
#endif
#ifdef GVIRTUS_HAS_cudaLogsRegisterCallback
OVERRIDE(cudaError_t, cudaLogsRegisterCallback, cudaLogsCallback_t function, void *data,
         cudaLogsCallbackHandle *handle) {
    if (function == nullptr) return report(cudaErrorInvalidValue);
    cudaLogsCallbackHandle local = nullptr;
    Call call("gvirtusLogsListen");
    call.Opaque(gvirtus::frontend::host_functions::Publish(
        reinterpret_cast<gvirtus::frontend::host_functions::Listener>(function), data));
    call.InOut(&local, sizeof(local));
    call.Invoke();
    if (handle != nullptr) *handle = local;
    return status(call);
}
#endif
OVERRIDE(cudaError_t, cudaStreamEndCapture, cudaStream_t stream, cudaGraph_t *graph) {
    return end_capture("cudaStreamEndCapture", false, stream, graph);
}
OVERRIDE(cudaError_t, cudaStreamEndCapture_ptsz, cudaStream_t stream, cudaGraph_t *graph) {
    return end_capture("cudaStreamEndCapture_ptsz", true, stream, graph);
}
namespace {
cudaError_t copy_now(const char *routine, bool per_thread, void *target, const void *source, size_t count,
                     cudaMemcpyKind kind) {
    if (const auto bulk = Call::Bulk(target, source, count, false, per_thread, false, nullptr)) return status(*bulk);
    Call call(routine);
    call.CopyTarget(target, count, count, 1, static_cast<int>(kind));
    call.CopySource(source, count, static_cast<int>(kind));
    call.Value(count);
    call.Value(kind);
    call.Post();
    return status(call);
}
}  // namespace
OVERRIDE(cudaError_t, cudaMemcpy, void *d, const void *s, size_t n, cudaMemcpyKind kind) {
    return copy_now("cudaMemcpy", false, d, s, n, kind);
}
OVERRIDE(cudaError_t, cudaMemcpy_ptds, void *d, const void *s, size_t n, cudaMemcpyKind kind) {
    return copy_now("cudaMemcpy_ptds", true, d, s, n, kind);
}
OVERRIDE(cudaError_t, cudaMemcpyAsync, void *d, const void *s, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    return copy("cudaMemcpyAsync", false, d, s, n, kind, stream);
}
namespace {
cudaError_t capture_info(bool per_thread, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
                         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, const void **edges, size_t *count) {
    // The lists stay valid until the next call of this thread.
    static thread_local std::vector<cudaGraphNode_t> nodes(64);
    static thread_local std::vector<std::uint64_t> data(64);
    for (;;) {
        cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
        unsigned long long i = 0;
        cudaGraph_t g = nullptr;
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
        const cudaError_t error = status(call);
        if (error == cudaSuccess && capacity > 0 && n > capacity) {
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
#undef cudaStreamGetCaptureInfo
#if CUDART_VERSION >= 13000
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, const cudaGraphEdgeData **edges, size_t *count) {
    return capture_info(false, stream, state, id, graph, dependencies, reinterpret_cast<const void **>(edges), count);
}
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo_ptsz, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, const cudaGraphEdgeData **edges, size_t *count) {
    return capture_info(true, stream, state, id, graph, dependencies, reinterpret_cast<const void **>(edges), count);
}
#else
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id) {
    return capture_info(false, stream, state, id, nullptr, nullptr, nullptr, nullptr);
}
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo_ptsz, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id) {
    return capture_info(true, stream, state, id, nullptr, nullptr, nullptr, nullptr);
}
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo_v2, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, size_t *count) {
    return capture_info(false, stream, state, id, graph, dependencies, nullptr, count);
}
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo_v2_ptsz, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, size_t *count) {
    return capture_info(true, stream, state, id, graph, dependencies, nullptr, count);
}
#ifdef GVIRTUS_HAS_cudaStreamGetCaptureInfo_v3
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo_v3, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, const cudaGraphEdgeData **edges, size_t *count) {
    return capture_info(false, stream, state, id, graph, dependencies, reinterpret_cast<const void **>(edges), count);
}
OVERRIDE(cudaError_t, cudaStreamGetCaptureInfo_v3_ptsz, cudaStream_t stream, cudaStreamCaptureStatus *state, unsigned long long *id,
         cudaGraph_t *graph, const cudaGraphNode_t **dependencies, const cudaGraphEdgeData **edges, size_t *count) {
    return capture_info(true, stream, state, id, graph, dependencies, reinterpret_cast<const void **>(edges), count);
}
#endif
#endif

OVERRIDE(cudaError_t, cudaMemcpyAsync_ptsz, void *d, const void *s, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    return copy("cudaMemcpyAsync_ptsz", true, d, s, n, kind, stream);
}
OVERRIDE(cudaError_t, cudaMemcpy2DAsync, void *d, size_t dp, const void *s, size_t sp, size_t w, size_t h,
         cudaMemcpyKind kind, cudaStream_t stream) {
    return copy_2d("cudaMemcpy2DAsync", false, d, dp, s, sp, w, h, kind, stream);
}
OVERRIDE(cudaError_t, cudaMemcpy2DAsync_ptsz, void *d, size_t dp, const void *s, size_t sp, size_t w, size_t h,
         cudaMemcpyKind kind, cudaStream_t stream) {
    return copy_2d("cudaMemcpy2DAsync_ptsz", true, d, dp, s, sp, w, h, kind, stream);
}

// ---------------------------------------------------------------------------
// Nodes. `operation` tells the backend what to do with the parameters: add a node,
// change it, or change its instance in an executable graph.
// ---------------------------------------------------------------------------
namespace {
enum Operation { kAdd = 0, kSet = 1, kSetExecutable = 2 };

/** Sends the part of the request common to all the nodes. */
void begin(Call &call, int operation, cudaGraphNode_t *node, const void *graph, const cudaGraphNode_t *dependencies,
           size_t count) {
    call.Value<int>(operation);
    call.InOut(node, sizeof(*node));
    call.Opaque(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value<std::uint64_t>(count);
}
/** Records the links of a node after the backend accepted it. */
void finish(int operation, const void *graph, const void *node, Links links) {
    if (operation == kSet) graph = owner_of(node);
    if (graph == nullptr) return;
    if (operation == kSetExecutable) {
        std::lock_guard<std::mutex> lock(records().mutex);
        records().graphs[graph][node] = std::move(links);
        return;
    }
    attach(graph, node, std::move(links));
}

cudaError_t kernel_node(int operation, cudaGraphNode_t *node, void *graph, const cudaGraphNode_t *dependencies,
                        size_t count, const cudaKernelNodeParams *params) {
    if (params == nullptr || (params->kernelParams == nullptr && params->extra != nullptr))
        return report(cudaErrorInvalidValue);
    const auto layout = layout_of(reinterpret_cast<const void *>(params->func));
    if (layout == nullptr) return report(cudaErrorInvalidDeviceFunction);
    Call call("gvirtusKernelNode");
    begin(call, operation, node, graph, dependencies, count);
    call.Value(*params);
    pack(call, *layout, params->kernelParams);
    call.Invoke();
    return status(call);
}
cudaError_t copy_node(int operation, cudaGraphNode_t *node, void *graph, const cudaGraphNode_t *dependencies,
                      size_t count, const cudaMemcpy3DParms *params) {
    if (params == nullptr) return report(cudaErrorInvalidValue);
    Links links;
    cudaError_t error = cudaSuccess;
    const cudaMemcpy3DParms p =
        link(*params, links, error, operation == kAdd ? Links{} : links_of(graph, *node));
    if (error != cudaSuccess) return error;
    Call call("gvirtusCopyNode");
    begin(call, operation, node, graph, dependencies, count);
    call.Value(p);
    call.Invoke();
    error = status(call);
    if (error == cudaSuccess) finish(operation, graph, *node, links);
    return error;
}
/** kind_of_copy: 0 between addresses, 1 to a symbol, 2 from a symbol. */
cudaError_t linear_node(int operation, int kind_of_copy, cudaGraphNode_t *node, void *graph,
                        const cudaGraphNode_t *dependencies, size_t count, void *target, const void *source, size_t size,
                        size_t offset, cudaMemcpyKind kind) {
    Links links;
    cudaError_t error = cudaSuccess;
    if (kind_of_copy == 1) Call::NeedSymbol(target);
    if (kind_of_copy == 2) Call::NeedSymbol(source);
    const Links known = operation == kAdd ? Links{} : links_of(graph, *node);
    if (kind_of_copy != 2) source = link(source, size, false, links, error, known);
    if (kind_of_copy != 1) target = link(target, size, true, links, error, known);
    if (error != cudaSuccess) return error;
    Call call("gvirtusLinearCopyNode");
    begin(call, operation, node, graph, dependencies, count);
    call.Value<int>(kind_of_copy);
    call.Opaque(target);
    call.Opaque(source);
    call.Value<size_t>(size);
    call.Value<size_t>(offset);
    call.Value(kind);
    call.Invoke();
    error = status(call);
    if (error == cudaSuccess) finish(operation, graph, *node, links);
    return error;
}
cudaError_t host_node(int operation, cudaGraphNode_t *node, void *graph, const cudaGraphNode_t *dependencies,
                      size_t count, const cudaHostNodeParams *params) {
    if (params == nullptr || params->fn == nullptr) return report(cudaErrorInvalidValue);
    Call call("gvirtusHostNode");
    begin(call, operation, node, graph, dependencies, count);
    call.Opaque(publish(params->fn, params->userData));
    call.Invoke();
    return status(call);
}
}  // namespace

#define ADDED cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies, size_t count
OVERRIDE(cudaError_t, cudaGraphAddKernelNode, ADDED, const cudaKernelNodeParams *p) {
    return kernel_node(kAdd, node, graph, dependencies, count, p);
}
OVERRIDE(cudaError_t, cudaGraphKernelNodeSetParams, cudaGraphNode_t node, const cudaKernelNodeParams *p) {
    return kernel_node(kSet, &node, nullptr, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphExecKernelNodeSetParams, cudaGraphExec_t exec, cudaGraphNode_t node,
         const cudaKernelNodeParams *p) {
    return kernel_node(kSetExecutable, &node, exec, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphAddMemcpyNode, ADDED, const cudaMemcpy3DParms *p) {
    return copy_node(kAdd, node, graph, dependencies, count, p);
}
OVERRIDE(cudaError_t, cudaGraphMemcpyNodeSetParams, cudaGraphNode_t node, const cudaMemcpy3DParms *p) {
    return copy_node(kSet, &node, nullptr, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphExecMemcpyNodeSetParams, cudaGraphExec_t exec, cudaGraphNode_t node,
         const cudaMemcpy3DParms *p) {
    return copy_node(kSetExecutable, &node, exec, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphAddMemcpyNode1D, ADDED, void *d, const void *s, size_t n, cudaMemcpyKind kind) {
    return linear_node(kAdd, 0, node, graph, dependencies, count, d, s, n, 0, kind);
}
OVERRIDE(cudaError_t, cudaGraphMemcpyNodeSetParams1D, cudaGraphNode_t node, void *d, const void *s, size_t n,
         cudaMemcpyKind kind) {
    return linear_node(kSet, 0, &node, nullptr, nullptr, 0, d, s, n, 0, kind);
}
OVERRIDE(cudaError_t, cudaGraphExecMemcpyNodeSetParams1D, cudaGraphExec_t exec, cudaGraphNode_t node, void *d,
         const void *s, size_t n, cudaMemcpyKind kind) {
    return linear_node(kSetExecutable, 0, &node, exec, nullptr, 0, d, s, n, 0, kind);
}
OVERRIDE(cudaError_t, cudaGraphAddMemcpyNodeToSymbol, ADDED, const void *symbol, const void *s, size_t n, size_t offset,
         cudaMemcpyKind kind) {
    return linear_node(kAdd, 1, node, graph, dependencies, count, const_cast<void *>(symbol), s, n, offset, kind);
}
OVERRIDE(cudaError_t, cudaGraphMemcpyNodeSetParamsToSymbol, cudaGraphNode_t node, const void *symbol, const void *s,
         size_t n, size_t offset, cudaMemcpyKind kind) {
    return linear_node(kSet, 1, &node, nullptr, nullptr, 0, const_cast<void *>(symbol), s, n, offset, kind);
}
OVERRIDE(cudaError_t, cudaGraphExecMemcpyNodeSetParamsToSymbol, cudaGraphExec_t exec, cudaGraphNode_t node,
         const void *symbol, const void *s, size_t n, size_t offset, cudaMemcpyKind kind) {
    return linear_node(kSetExecutable, 1, &node, exec, nullptr, 0, const_cast<void *>(symbol), s, n, offset, kind);
}
OVERRIDE(cudaError_t, cudaGraphAddMemcpyNodeFromSymbol, ADDED, void *d, const void *symbol, size_t n, size_t offset,
         cudaMemcpyKind kind) {
    return linear_node(kAdd, 2, node, graph, dependencies, count, d, symbol, n, offset, kind);
}
OVERRIDE(cudaError_t, cudaGraphMemcpyNodeSetParamsFromSymbol, cudaGraphNode_t node, void *d, const void *symbol,
         size_t n, size_t offset, cudaMemcpyKind kind) {
    return linear_node(kSet, 2, &node, nullptr, nullptr, 0, d, symbol, n, offset, kind);
}
OVERRIDE(cudaError_t, cudaGraphExecMemcpyNodeSetParamsFromSymbol, cudaGraphExec_t exec, cudaGraphNode_t node, void *d,
         const void *symbol, size_t n, size_t offset, cudaMemcpyKind kind) {
    return linear_node(kSetExecutable, 2, &node, exec, nullptr, 0, d, symbol, n, offset, kind);
}
OVERRIDE(cudaError_t, cudaGraphAddHostNode, ADDED, const cudaHostNodeParams *p) {
    return host_node(kAdd, node, graph, dependencies, count, p);
}
OVERRIDE(cudaError_t, cudaGraphHostNodeSetParams, cudaGraphNode_t node, const cudaHostNodeParams *p) {
    return host_node(kSet, &node, nullptr, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphExecHostNodeSetParams, cudaGraphExec_t exec, cudaGraphNode_t node,
         const cudaHostNodeParams *p) {
    return host_node(kSetExecutable, &node, exec, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphHostNodeGetParams, cudaGraphNode_t node, cudaHostNodeParams *p) {
    if (p == nullptr) return report(cudaErrorInvalidValue);
    Call call("cudaGraphHostNodeGetParams");
    call.Value(node);
    call.InOut(p, sizeof(*p));
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess && p->userData != nullptr) {
        const auto *f = static_cast<const HostFunction *>(p->userData);
        *p = {f->function, f->data};
    }
    return error;
}

OVERRIDE(cudaError_t, cudaGraphAddMemAllocNode, ADDED, cudaMemAllocNodeParams *p) {
    if (p == nullptr) return report(cudaErrorInvalidValue);
    cudaMemAllocNodeParams result = *p;
    Call call("gvirtusAllocationNode");
    begin(call, kAdd, node, graph, dependencies, count);
    call.InOut(&result, sizeof(result));
    call.In(p->accessDescs, p->accessDescCount * sizeof(*p->accessDescs));
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) {
        p->dptr = result.dptr;
        AddressSpace::Add(p->dptr, p->bytesize, AddressSpace::Kind::Device);
    }
    return error;
}

OVERRIDE(cudaError_t, cudaGraphAddChildGraphNode, ADDED, cudaGraph_t child) {
    Call call("cudaGraphAddChildGraphNode");
    call.InOut(node, sizeof(*node));
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value(count);
    call.Value(child);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) inherit(graph, child, *node);
    return error;
}

#ifdef GVIRTUS_HAS_cudaGraphAddNode
namespace {
cudaError_t any_node(int operation, bool edges, cudaGraphNode_t *node, void *graph, const cudaGraphNode_t *dependencies,
                     const void *edge_data, size_t count, cudaGraphNodeParams *params) {
    if (params == nullptr) return report(cudaErrorInvalidValue);
    cudaGraphNodeParams p = *params;
    Links links;
    cudaError_t error = cudaSuccess;
    std::shared_ptr<const Layout> layout;
    static_assert(sizeof(cudaGraphEdgeData) == 8, "copied as such");

    Call call("gvirtusAnyNode");
    begin(call, operation, node, graph, dependencies, count);
    call.Value<int>(edges);
    call.In(edge_data, count * 8);
    std::vector<cudaGraph_t> bodies;
    switch (p.type) {
        case cudaGraphNodeTypeKernel:
            layout = layout_of(reinterpret_cast<const void *>(p.kernel.func));
            if (layout == nullptr || (p.kernel.kernelParams == nullptr && !layout->offsets.empty())) return report(cudaErrorInvalidDeviceFunction);
            break;
        case cudaGraphNodeTypeMemcpy:
            p.memcpy.copyParams =
                link(p.memcpy.copyParams, links, error, operation == kAdd ? Links{} : links_of(graph, *node));
            break;
        case cudaGraphNodeTypeHost: p.host.userData = publish(p.host.fn, p.host.userData); break;
        default:
            // Newer types, not in every header, hold arrays with addresses of the client.
            if (static_cast<int>(p.type) > 13) call.Refuse("this type of node in a graph");
            break;
    }
    if (error != cudaSuccess) return error;
    call.InOut(&p, sizeof(p));
    switch (p.type) {
        case cudaGraphNodeTypeKernel: pack(call, *layout, p.kernel.kernelParams); break;
        case cudaGraphNodeTypeMemAlloc:
            call.In(p.alloc.accessDescs, p.alloc.accessDescCount * sizeof(*p.alloc.accessDescs));
            break;
        case cudaGraphNodeTypeExtSemaphoreSignal:
            call.In(p.extSemSignal.extSemArray, p.extSemSignal.numExtSems * sizeof(*p.extSemSignal.extSemArray));
            call.In(p.extSemSignal.paramsArray, p.extSemSignal.numExtSems * sizeof(*p.extSemSignal.paramsArray));
            break;
        case cudaGraphNodeTypeExtSemaphoreWait:
            call.In(p.extSemWait.extSemArray, p.extSemWait.numExtSems * sizeof(*p.extSemWait.extSemArray));
            call.In(p.extSemWait.paramsArray, p.extSemWait.numExtSems * sizeof(*p.extSemWait.paramsArray));
            break;
#if CUDART_VERSION >= 12040
        case cudaGraphNodeTypeConditional:
            bodies.resize(p.conditional.size);
            call.Out(bodies.data(), bodies.size() * sizeof(bodies[0]));
            break;
#endif
        default: break;
    }
    call.Invoke();
    error = status(call);
    if (error != cudaSuccess) return error;
    switch (p.type) {
        case cudaGraphNodeTypeMemAlloc:
            params->alloc.dptr = p.alloc.dptr;
            AddressSpace::Add(p.alloc.dptr, p.alloc.bytesize, AddressSpace::Kind::Device);
            break;
#if CUDART_VERSION >= 12040
        case cudaGraphNodeTypeConditional: {
            auto *kept = new std::vector<cudaGraph_t>(bodies);  // valid as long as the node
            params->conditional.phGraph_out = kept->data();
            break;
        }
#endif
        case cudaGraphNodeTypeGraph: inherit(graph, p.graph.graph, *node); return error;
        default: break;
    }
    finish(operation, graph, *node, links);
    return error;
}
}  // namespace
#if CUDART_VERSION >= 13000
OVERRIDE(cudaError_t, cudaGraphAddNode, cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
         const cudaGraphEdgeData *edges, size_t count, cudaGraphNodeParams *p) {
    return any_node(kAdd, true, node, graph, dependencies, edges, count, p);
}
#else
OVERRIDE(cudaError_t, cudaGraphAddNode, ADDED, cudaGraphNodeParams *p) {
    return any_node(kAdd, false, node, graph, dependencies, nullptr, count, p);
}
#ifdef GVIRTUS_HAS_cudaGraphAddNode_v2
OVERRIDE(cudaError_t, cudaGraphAddNode_v2, cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
         const cudaGraphEdgeData *edges, size_t count, cudaGraphNodeParams *p) {
    return any_node(kAdd, true, node, graph, dependencies, edges, count, p);
}
#endif
#endif
OVERRIDE(cudaError_t, cudaGraphNodeSetParams, cudaGraphNode_t node, cudaGraphNodeParams *p) {
    return any_node(kSet, false, &node, nullptr, nullptr, nullptr, 0, p);
}
OVERRIDE(cudaError_t, cudaGraphExecNodeSetParams, cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraphNodeParams *p) {
    return any_node(kSetExecutable, false, &node, exec, nullptr, nullptr, 0, p);
}
#endif

// Batches of copies. The backend gets the batch as it is if it can reach all the addresses; copies of memory of
// this process are done one by one, which is allowed since those of a batch have no order. What the attributes
// say about the location and the order of access are hints, once the backend has accepted them.
#if CUDART_VERSION >= 12080
extern "C" decltype(cudaMemcpy3DAsync) cudaMemcpy3DAsync_ptsz;
namespace {
cudaError_t copy_batch(bool per_thread, void *const *targets, const void *const *sources, const size_t *sizes,
                       size_t count, cudaMemcpyAttributes *attributes, size_t *indices, size_t groups, size_t *failed,
                       cudaStream_t stream) {
    if (failed != nullptr) *failed = static_cast<size_t>(-1);
    if (targets == nullptr || sources == nullptr || sizes == nullptr) return report(cudaErrorInvalidValue);
    bool local = false;
    for (size_t i = 0; i < count; i++) local = local || is_host(targets[i]) || is_host(sources[i]);
    if (!local) {
        Call call("gvirtusCopyBatch");
        call.Value<int>(per_thread);
        call.Value<std::uint64_t>(count);
        call.In(targets, count * sizeof(*targets));
        call.In(sources, count * sizeof(*sources));
        call.In(sizes, count * sizeof(*sizes));
        call.Value<std::uint64_t>(groups);
        call.In(attributes, groups * sizeof(*attributes));
        call.In(indices, groups * sizeof(*indices));
        call.InOut(failed, sizeof(*failed));
        call.Value(stream);
        call.Invoke();
        return status(call);
    }
    for (size_t i = 0; i < count; i++) {
        const cudaError_t error = copy(per_thread ? "cudaMemcpyAsync_ptsz" : "cudaMemcpyAsync", per_thread, targets[i],
                                       sources[i], sizes[i], cudaMemcpyDefault, stream);
        if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

/** Size of the elements of the array of a copy; 1 if there is none. */
cudaError_t element_of(const cudaMemcpy3DBatchOp &op, size_t &size) {
    size = 1;
    const auto &q = op.src.type == cudaMemcpyOperandTypeArray ? op.src : op.dst;
    if (q.type != cudaMemcpyOperandTypeArray) return cudaSuccess;
    cudaChannelFormatDesc format{};
    const cudaError_t error = cudaArrayGetInfo(&format, nullptr, nullptr, q.op.array.array);
    size = (format.x + format.y + format.z + format.w) / 8;
    return error;
}
cudaError_t copy_3d_batch(bool per_thread, size_t count, cudaMemcpy3DBatchOp *list, size_t *failed,
                          unsigned long long flags, cudaStream_t stream) {
    if (failed != nullptr) *failed = static_cast<size_t>(-1);
    if (list == nullptr) return report(cudaErrorInvalidValue);
    const auto outside = [](const cudaMemcpy3DOperand &q) {
        return q.type == cudaMemcpyOperandTypePointer && is_host(q.op.ptr.ptr);
    };
    bool local = false;
    for (size_t i = 0; i < count; i++) local = local || outside(list[i].src) || outside(list[i].dst);
    if (!local) {
        Call call("gvirtusCopy3DBatch");
        call.Value<int>(per_thread);
        call.Value<std::uint64_t>(count);
        call.In(list, count * sizeof(*list));
        call.InOut(failed, sizeof(*failed));
        call.Value(flags);
        call.Value(stream);
        call.Invoke();
        return status(call);
    }
    for (size_t i = 0; i < count; i++) {
        const cudaMemcpy3DBatchOp &op = list[i];
        size_t element;
        cudaError_t error = element_of(op, element);
        if (error != cudaSuccess) return error;
        cudaMemcpy3DParms p{};
        const auto place = [&](const cudaMemcpy3DOperand& q, cudaArray_t& array, cudaPos& position,
                               cudaPitchedPtr& linear) {
            if (q.type == cudaMemcpyOperandTypeArray) {
                array = q.op.array.array;
                position = {q.op.array.offset.x, q.op.array.offset.y, q.op.array.offset.z};
                return;
            }
            const size_t row = q.op.ptr.rowLength ? q.op.ptr.rowLength : op.extent.width;
            linear = {q.op.ptr.ptr, row * element, row, q.op.ptr.layerHeight ? q.op.ptr.layerHeight : op.extent.height};
        };
        place(op.src, p.srcArray, p.srcPos, p.srcPtr);
        place(op.dst, p.dstArray, p.dstPos, p.dstPtr);
        p.extent = op.extent;
        p.kind = cudaMemcpyDefault;
        error = per_thread ? cudaMemcpy3DAsync_ptsz(&p, stream) : cudaMemcpy3DAsync(&p, stream);
        if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
}
}  // namespace
#if CUDART_VERSION >= 13000
#define BATCH                                                                            \
    void *const *targets, const void *const *sources, const size_t *sizes, size_t count, \
        cudaMemcpyAttributes *attributes, size_t *indices, size_t groups, cudaStream_t stream
#define BATCH_3D size_t count, cudaMemcpy3DBatchOp *list, unsigned long long flags, cudaStream_t stream
#define FAILED nullptr
#else
#define BATCH                                                                                                      \
    void **targets, void **sources, size_t *sizes, size_t count, cudaMemcpyAttributes *attributes, size_t *indices, \
        size_t groups, size_t *failed, cudaStream_t stream
#define BATCH_3D size_t count, cudaMemcpy3DBatchOp *list, size_t *failed, unsigned long long flags, cudaStream_t stream
#define FAILED failed
#endif
OVERRIDE(cudaError_t, cudaMemcpyBatchAsync, BATCH) {
    return copy_batch(false, targets, sources, sizes, count, attributes, indices, groups, FAILED, stream);
}
OVERRIDE(cudaError_t, cudaMemcpyBatchAsync_ptsz, BATCH) {
    return copy_batch(true, targets, sources, sizes, count, attributes, indices, groups, FAILED, stream);
}
OVERRIDE(cudaError_t, cudaMemcpy3DBatchAsync, BATCH_3D) {
    return copy_3d_batch(false, count, list, FAILED, flags, stream);
}
OVERRIDE(cudaError_t, cudaMemcpy3DBatchAsync_ptsz, BATCH_3D) {
    return copy_3d_batch(true, count, list, FAILED, flags, stream);
}
#endif
#ifdef GVIRTUS_HAS_cudaMemcpyWithAttributesAsync
namespace {
cudaError_t copy_with(bool per_thread, void *target, const void *source, size_t size, cudaMemcpyAttributes *attributes,
                      cudaStream_t stream) {
    if (attributes == nullptr) return report(cudaErrorInvalidValue);
    if (is_host(target) || is_host(source))
        return copy(per_thread ? "cudaMemcpyAsync_ptsz" : "cudaMemcpyAsync", per_thread, target, source, size,
                    cudaMemcpyDefault, stream);
    Call call(per_thread ? "cudaMemcpyWithAttributesAsync_ptsz" : "cudaMemcpyWithAttributesAsync");
    call.Opaque(target);
    call.Opaque(source);
    call.Value(size);
    call.InOut(attributes, sizeof(*attributes));
    call.Value(stream);
    call.Invoke();
    return status(call);
}
}  // namespace
OVERRIDE(cudaError_t, cudaMemcpyWithAttributesAsync, void *d, const void *s, size_t n, cudaMemcpyAttributes *a,
         cudaStream_t stream) {
    return copy_with(false, d, s, n, a, stream);
}
OVERRIDE(cudaError_t, cudaMemcpyWithAttributesAsync_ptsz, void *d, const void *s, size_t n, cudaMemcpyAttributes *a,
         cudaStream_t stream) {
    return copy_with(true, d, s, n, a, stream);
}
OVERRIDE(cudaError_t, cudaMemcpy3DWithAttributesAsync, cudaMemcpy3DBatchOp *op, unsigned long long flags,
         cudaStream_t stream) {
    return copy_3d_batch(false, 1, op, nullptr, flags, stream);
}
OVERRIDE(cudaError_t, cudaMemcpy3DWithAttributesAsync_ptsz, cudaMemcpy3DBatchOp *op, unsigned long long flags,
         cudaStream_t stream) {
    return copy_3d_batch(true, 1, op, nullptr, flags, stream);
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
cudaError_t node_params(const char *routine, cudaGraphNode_t node, T *p, Answer &answer) {
    if (p == nullptr) return report(cudaErrorInvalidValue);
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
        const cudaError_t error = status(call);
        if (error != cudaSuccess || size <= room) return error;
        room = size;
    }
}
/** The array of the addresses of the parameters, as the program would have written it. */
void **unpacked(const void *function, Answer &answer) {
    const auto layout = layout_of(function);
    answer.arguments.clear();
    if (layout == nullptr || layout->offsets.empty()) return nullptr;
    for (const auto offset : layout->offsets)
        answer.arguments.push_back(reinterpret_cast<char *>(answer.content.data()) + offset);
    return answer.arguments.data();
}
/** The address of the program instead of the one of its copy in the backend. */
void unlink(const void *node, void *&address) {
    std::lock_guard<std::mutex> lock(records().mutex);
    const auto found = [&](const Links &links) {
        for (const auto &l : links) {
            const auto offset = reinterpret_cast<std::uintptr_t>(address) - reinterpret_cast<std::uintptr_t>(l->remote);
            if (offset >= l->size) continue;
            address = static_cast<char *>(l->host) + offset;
            return true;
        }
        return false;
    };
    const auto owner = records().owners.find(node);
    if (owner != records().owners.end() && found(records().graphs[owner->second][node])) return;
    // The nodes made by a capture have no owner here.
    for (const auto &capture : records().captures)
        if (found(capture.second)) return;
    for (const auto &graph : records().graphs)
        for (const auto &entry : graph.second)
            if (found(entry.second)) return;
}
void unlink(const void *node, cudaMemcpy3DParms &p) {
    unlink(node, p.srcPtr.ptr);
    unlink(node, p.dstPtr.ptr);
}
}  // namespace
OVERRIDE(cudaError_t, cudaGraphKernelNodeGetParams, cudaGraphNode_t node, cudaKernelNodeParams *p) {
    Answer &answer = answer_of(node);
    const cudaError_t error = node_params("gvirtusKernelNodeParams", node, p, answer);
    if (error == cudaSuccess)
        p->kernelParams = unpacked(reinterpret_cast<const void*>(p->func), answer), p->extra = nullptr;
    return error;
}
OVERRIDE(cudaError_t, cudaGraphMemAllocNodeGetParams, cudaGraphNode_t node, cudaMemAllocNodeParams *p) {
    Answer &answer = answer_of(node);
    const cudaError_t error = node_params("gvirtusAllocationNodeParams", node, p, answer);
    if (error == cudaSuccess)
        p->accessDescs = p->accessDescCount > 0 ? reinterpret_cast<cudaMemAccessDesc*>(answer.content.data()) : nullptr;
    return error;
}
OVERRIDE(cudaError_t, cudaGraphMemcpyNodeGetParams, cudaGraphNode_t node, cudaMemcpy3DParms *p) {
    if (p == nullptr) return report(cudaErrorInvalidValue);
    Call call("cudaGraphMemcpyNodeGetParams");
    call.Value(node);
    call.InOut(p, sizeof(*p));
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) unlink(node, *p);
    return error;
}
#if CUDART_VERSION >= 13020
namespace {
/** Replaces what belongs to the server: arrays, functions of the program and copies of its memory. */
bool localize([[maybe_unused]] cudaGraphNode_t node, cudaGraphNodeParams &p, Answer &answer) {
    void *content = answer.content.data();
    switch (p.type) {
        case cudaGraphNodeTypeKernel:
            p.kernel.kernelParams = unpacked(reinterpret_cast<const void *>(p.kernel.func), answer);
            p.kernel.extra = nullptr;
            break;
        case cudaGraphNodeTypeMemcpy: unlink(node, p.memcpy.copyParams); break;
        case cudaGraphNodeTypeHost:
            if (p.host.userData != nullptr) {
                const auto *f = static_cast<const HostFunction *>(p.host.userData);
                p.host.fn = f->function, p.host.userData = f->data;
            }
            break;
        case cudaGraphNodeTypeMemAlloc:
            p.alloc.accessDescs = p.alloc.accessDescCount > 0 ? static_cast<cudaMemAccessDesc *>(content) : nullptr;
            break;
        case cudaGraphNodeTypeConditional:
            if (p.conditional.phGraph_out != nullptr) p.conditional.phGraph_out = static_cast<cudaGraph_t *>(content);
            break;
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
OVERRIDE(cudaError_t, cudaGraphNodeGetParams, cudaGraphNode_t node, cudaGraphNodeParams *p) {
    Answer &answer = answer_of(node);
    const cudaError_t error = node_params("gvirtusAnyNodeParams", node, p, answer);
    return error != cudaSuccess || localize(node, *p, answer) ? error : cudaErrorNotSupported;
}
#endif

// ---------------------------------------------------------------------------
// Capture into a graph that exists, whose nodes may change if the program agrees.
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cudaStreamBeginRecaptureToGraph
namespace {
struct Listener {
    cudaGraphRecaptureCallback_t function;
    void *data;
};
/** Each capture gives other names to the functions and to the copies of host memory: for the program nothing changed.
 */
bool same(const cudaGraphNodeParams &before, const cudaGraphNodeParams &after) {
    if (before.type == cudaGraphNodeTypeHost && after.type == cudaGraphNodeTypeHost)
        return before.host.fn == after.host.fn && before.host.userData == after.host.userData;
    return before.type == after.type && after.type == cudaGraphNodeTypeMemcpy &&
               memcmp(&before.memcpy.copyParams, &after.memcpy.copyParams, sizeof(after.memcpy.copyParams)) == 0;
}
int changed(void *data, int, const char *message, size_t length) {
    using namespace gvirtus::recapture;
    Header header;
    if (length < sizeof(header)) return cudaErrorNotSupported;
    memcpy(&header, message, sizeof(header));
    const auto node = reinterpret_cast<cudaGraphNode_t>(header.node);
    const auto status = static_cast<cudaGraphRecaptureStatus>(header.status);
    const char *next = message + sizeof(header);
    alignas(cudaGraphNodeParams) char space[2 * sizeof(cudaGraphNodeParams)];  // it has no default constructor
    auto *params = reinterpret_cast<cudaGraphNodeParams *>(space);
    Answer answers[2];
    bool present[2];
    for (int i = 0; i < 2; i++) {
        present[i] = extract(header, i, next, message + length, params[i], answers[i].content);
        if (present[i] && !localize(node, params[i], answers[i])) return cudaErrorNotSupported;
    }
    if (status != cudaGraphRecaptureError && present[0] && present[1] && same(params[0], params[1])) return cudaSuccess;
    const auto *listener = static_cast<const Listener *>(data);
    return listener->function(listener->data, node, present[0] ? &params[0] : nullptr,
                              present[1] ? &params[1] : nullptr, status);
}
cudaError_t recapture(bool per_thread, cudaStream_t stream, cudaStreamCaptureMode mode, cudaGraph_t graph,
                      const Listener& listener) {
    Call call("gvirtusRecapture");
    call.Value<int>(per_thread);
    call.Value(stream);
    call.Value(mode);
    call.Value(graph);
    // Kept for ever: the server may ask at any time.
    call.Opaque(listener.function == nullptr ? nullptr : host_functions::Publish(changed, new Listener(listener)));
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) {
        captures++;
        std::lock_guard<std::mutex> lock(records().mutex);
        records().recaptured.insert(graph);
    }
    return error;
}
}  // namespace
OVERRIDE(cudaError_t, cudaStreamBeginRecaptureToGraph, cudaStream_t stream, cudaStreamCaptureMode mode,
         cudaGraph_t graph, cudaGraphRecaptureCallbackData *data) {
    return recapture(false, stream, mode, graph,
                     data == nullptr ? Listener{} : Listener{data->callbackFunc, data->userData});
}
OVERRIDE(cudaError_t, cudaStreamBeginRecaptureToGraph_ptsz, cudaStream_t stream, cudaStreamCaptureMode mode,
         cudaGraph_t graph, cudaGraphRecaptureCallbackData *data) {
    return recapture(true, stream, mode, graph,
                     data == nullptr ? Listener{} : Listener{data->callbackFunc, data->userData});
}
#endif

// ---------------------------------------------------------------------------
// Notifications about the budget of memory
// ---------------------------------------------------------------------------
#ifdef GVIRTUS_HAS_cudaDeviceRegisterAsyncNotification
namespace {
struct Notified {
    cudaAsyncCallback function;
    void *data;
};
void notified(void *data, int, char *message, size_t length) {
    cudaAsyncNotificationInfo_t info;
    cudaAsyncCallbackHandle_t handle;
    if (length != sizeof(info) + sizeof(handle)) return;
    memcpy(&info, message, sizeof(info));
    memcpy(&handle, message + sizeof(info), sizeof(handle));
    const auto *listener = static_cast<const Notified *>(data);
    listener->function(&info, listener->data, handle);
}
}  // namespace
OVERRIDE(cudaError_t, cudaDeviceRegisterAsyncNotification, int device, cudaAsyncCallback function, void *data,
         cudaAsyncCallbackHandle_t *handle) {
    if (function == nullptr || handle == nullptr) return report(cudaErrorInvalidValue);
    Call call("gvirtusNotificationsListen");
    call.Value<int>(0);
    call.Value<int>(device);
    call.Opaque(host_functions::Publish(notified, new Notified{function, data}));
    call.InOut(handle, sizeof(*handle));
    call.Invoke();
    return status(call);
}
#endif

// ---------------------------------------------------------------------------
// Whole graphs
// ---------------------------------------------------------------------------
namespace {
cudaError_t instantiate(const char *routine, cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags) {
    Call call(routine);
    call.InOut(exec, sizeof(*exec));
    call.Value(graph);
    call.Value(flags);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) inherit(*exec, graph);
    return error;
}
cudaError_t destroy(const char *routine, const void *graph) {
    Call call(routine);
    call.Value(graph);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) forget(graph);
    return error;
}
cudaError_t launch(const char *routine, bool per_thread, cudaGraphExec_t exec, cudaStream_t stream) {
    Links links;
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        auto it = records().graphs.find(exec);
        if (it != records().graphs.end())
            for (const auto &entry : it->second) links.insert(links.end(), entry.second.begin(), entry.second.end());
    }
    const auto submit = [&] {
        Call call(routine);
        call.Value(exec);
        call.Value(stream);
        call.Post();
        return status(call);
    };
    if (links.empty()) return submit();

    // Written blocks too: a copy with gaps must not alter what lies between rows.
    for (const auto &l : links) l->Push();
    std::multimap<const void *, Links>::iterator position;
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        position = records().running.emplace(exec, links);
    }
    cudaError_t error = submit();
    if (error == cudaSuccess) error = wait_stream(per_thread, stream);
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        records().running.erase(position);
    }
    if (error == cudaSuccess)
        for (const auto &l : links) l->Pull();
    return error;
}
}  // namespace
OVERRIDE(cudaError_t, cudaGraphInstantiate, cudaGraphExec_t *exec, cudaGraph_t graph
#if CUDART_VERSION >= 12000
         , unsigned long long flags) {
    return instantiate("cudaGraphInstantiateWithFlags", exec, graph, flags);
}
#endif
OVERRIDE(cudaError_t, cudaGraphInstantiateWithFlags, cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags) {
    return instantiate("cudaGraphInstantiateWithFlags", exec, graph, flags);
}
OVERRIDE(cudaError_t, cudaGraphInstantiateWithParams, cudaGraphExec_t *exec, cudaGraph_t graph,
         cudaGraphInstantiateParams *p) {
    Call call("cudaGraphInstantiateWithParams");
    call.InOut(exec, sizeof(*exec));
    call.Value(graph);
    call.InOut(p, sizeof(*p));
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) inherit(*exec, graph);
    return error;
}
OVERRIDE(cudaError_t, cudaGraphClone, cudaGraph_t *clone, cudaGraph_t graph) {
    Call call("cudaGraphClone");
    call.InOut(clone, sizeof(*clone));
    call.Value(graph);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) inherit(*clone, graph);
    return error;
}
OVERRIDE(cudaError_t, cudaGraphDestroy, cudaGraph_t graph) { return destroy("cudaGraphDestroy", graph); }
OVERRIDE(cudaError_t, cudaGraphExecDestroy, cudaGraphExec_t exec) { return destroy("cudaGraphExecDestroy", exec); }
OVERRIDE(cudaError_t, cudaGraphLaunch, cudaGraphExec_t exec, cudaStream_t stream) {
    return launch("cudaGraphLaunch", false, exec, stream);
}
OVERRIDE(cudaError_t, cudaGraphLaunch_ptsz, cudaGraphExec_t exec, cudaStream_t stream) {
    return launch("cudaGraphLaunch_ptsz", true, exec, stream);
}
OVERRIDE(cudaError_t, cudaGraphExecUpdate, cudaGraphExec_t exec, cudaGraph_t graph,
#if CUDART_VERSION >= 12000
         cudaGraphExecUpdateResultInfo *result) {
#else
         cudaGraphExecUpdateResult *result, cudaGraphNode_t *) {
#endif
    Call call("cudaGraphExecUpdate");
    call.Value(exec);
    call.Value(graph);
    call.InOut(result, sizeof(*result));
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) inherit(exec, graph);
    return error;
}

OVERRIDE(cudaError_t, cudaUserObjectCreate, cudaUserObject_t *object, void *pointer, cudaHostFn_t destructor,
         unsigned references, unsigned flags) {
    if (destructor == nullptr) return report(cudaErrorInvalidValue);
    Call call("gvirtusUserObject");
    call.InOut(object, sizeof(*object));
    call.Opaque(publish(destructor, pointer));
    call.Value(references);
    call.Value(flags);
    call.Invoke();
    return status(call);
}
