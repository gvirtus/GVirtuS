/** Server side of cudart_frontend_graphs.cpp. */
#include <cuda_runtime_api.h>
#include <cudart_declared.h>
#include <dlfcn.h>
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>
#include <gvirtus/common/DeviceStage.h>
#include <gvirtus/common/HostPlaces.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gvirtus_recapture.h"

namespace client_functions = gvirtus::common::client_functions;
namespace host_places = gvirtus::common::host_places;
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
/** The opposite: the parameters of a node, which the driver keeps one by one. Returns their size. */
size_t copy_arguments(const void *function, void *const *arguments, std::vector<char> &packed);
void register_graphs(TableHandler::Table &table);

namespace {
// ---------------------------------------------------------------------------
// Host functions: threads of the driver wait for the client to run them.
// ---------------------------------------------------------------------------
void run_in_client(void *function) { client_functions::Run(function); }
/** Destructors can run in any thread of the driver, which must not wait. */
void notify_client(void *function) { client_functions::Tell(function); }

ROUTINE(gvirtusNextCallback) {
    Arguments a(input);
    client_functions::Next(*a.Pointer<client_functions::Event *>());
    return a.Finish(cudaSuccess);
}

#ifdef GVIRTUS_HAS_cudaLogsRegisterCallback
/** Called by the thread that logs, which may be the one that serves the client: it must not wait. */
void log_to_client(void *function, cudaLogLevel level, char *message, size_t length) {
    client_functions::Tell(function, level, std::string(message, length));
}
ROUTINE(gvirtusLogsListen) {
    Arguments a(input);
    void *function = a.Pointer<void *>();
    auto *handle = a.Pointer<cudaLogsCallbackHandle *>();
    return a.Finish(cudaLogsRegisterCallback(log_to_client, function, handle));
}
#endif
ROUTINE(gvirtusLogMessage) {
    Arguments a(input);
    std::string message;
    if (!client_functions::Message(a.Value<std::uint64_t>(), message)) return a.Finish(cudaErrorInvalidValue);
    memcpy(a.Space(message.size()), message.data(), message.size());
    return a.Finish(cudaSuccess);
}

ROUTINE(gvirtusHostAnswer) {
    Arguments a(input);
    const auto sequence = a.Value<std::uint64_t>();
    size_t size = 0;
    const char *content = a.Content(size);
    return a.Finish(client_functions::Reply(sequence, std::string(content, size)) ? cudaSuccess : cudaErrorInvalidValue);
}

// Listeners of the driver, found by name: older versions do not have them. Some have no equivalent in the runtime,
// and a handle of one interface is not valid for the other.
#ifdef GVIRTUS_HAS_cudaDeviceRegisterAsyncNotification
void budget_to_client(cudaAsyncNotificationInfo_t *info, void *function, cudaAsyncCallbackHandle_t handle) {
    std::string message(reinterpret_cast<const char *>(info), sizeof(*info));
    message.append(reinterpret_cast<const char *>(&handle), sizeof(handle));
    client_functions::Tell(function, 0, std::move(message));
}
ROUTINE(gvirtusNotificationsListen) {
    using Register = int (*)(int, cudaAsyncCallback, void *, void **);
    Arguments a(input);
    const bool driver = a.Value<int>() != 0;
    const int device = a.Value<int>();
    void *function = a.Pointer<void *>();
    void **handle = a.Pointer<void **>();
    const auto listen = reinterpret_cast<Register>(
        dlsym(RTLD_DEFAULT, driver ? "cuDeviceRegisterAsyncNotification" : "cudaDeviceRegisterAsyncNotification"));
    return a.Finish(listen == nullptr ? cudaErrorNotSupported : listen(device, budget_to_client, function, handle));
}
#endif
/** The driver waits for these too. The number of the process is not the one the program knows: it is not sent. */
void dump_to_client(void *function, int, int device) { client_functions::Run(function, device); }

// A program does not end before its dumps are complete. The client is another process, and has to be told.
std::mutex dumps_mutex;
std::condition_variable dumps_done;
int dump_listeners = 0, dumps_running = 0;
void dump_started(void *, int, int) {
    std::lock_guard<std::mutex> lock(dumps_mutex);
    dumps_running += dump_listeners;
}
void end_of_dump_to_client(void *function, int pid, int device) {
    dump_to_client(function, pid, device);
    std::lock_guard<std::mutex> lock(dumps_mutex);
    if (dumps_running > 0) dumps_running--;
    dumps_done.notify_all();
}
ROUTINE(gvirtusCoredumpWait) {
    Arguments a(input);
    std::unique_lock<std::mutex> lock(dumps_mutex);
    // A listener that is no longer registered is not called: do not wait for ever.
    dumps_done.wait_for(lock, std::chrono::seconds(60), [] { return dumps_running == 0; });
    return a.Finish(cudaSuccess);
}
ROUTINE(gvirtusCoredumpListen) {
    using Register = int (*)(void (*)(void *, int, int), void *, void **);
    Arguments a(input);
    const bool complete = a.Value<int>() != 0;
    void *function = a.Pointer<void *>();
    void **handle = a.Pointer<void **>();
    const auto start = reinterpret_cast<Register>(dlsym(RTLD_DEFAULT, "cuCoredumpRegisterStartCallback"));
    const auto end = reinterpret_cast<Register>(dlsym(RTLD_DEFAULT, "cuCoredumpRegisterCompleteCallback"));
    if (start == nullptr || end == nullptr) return a.Finish(cudaErrorNotSupported);
    if (!complete) return a.Finish(start(dump_to_client, function, handle));
    const int error = end(end_of_dump_to_client, function, handle);
    if (error == 0) {
        std::lock_guard<std::mutex> lock(dumps_mutex);
        void *counter = nullptr;
        if (dump_listeners++ == 0) start(dump_started, nullptr, &counter);
    }
    return a.Finish(error);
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
/** At the address that the client uses, if the device can use it too. */
bool place_at(void *address, std::uint64_t size) {
    const auto wanted = reinterpret_cast<std::uint64_t>(address);
    if (!host_places::Take(wanted, size)) return false;
    void *device = nullptr;
    // For all the devices, as what cudaHostAlloc gives always is.
    if (cudaHostRegister(address, size, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
        if (cudaHostGetDevicePointer(&device, address, 0) == cudaSuccess && device == address) return true;
        cudaHostUnregister(address);
    }
    host_places::Return(wanted);
    return false;
}

/**
 * Works while a stream is captured too, when allocations usually are forbidden. The client gives the address that it
 * uses, or null if any is good; the answer may be another one.
 */
ROUTINE(gvirtusHostLink) {
    Arguments a(input);
    void **pointer = a.Pointer<void **>();
    const auto size = a.Value<std::uint64_t>();
    if (pointer == nullptr) return a.Finish(cudaErrorInvalidValue);
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    cudaError_t error = cudaSuccess;
    if (*pointer == nullptr || !place_at(*pointer, size)) error = cudaHostAlloc(pointer, size, cudaHostAllocMapped);
    cudaThreadExchangeStreamCaptureMode(&mode);
    return a.Finish(error);
}
ROUTINE(gvirtusHostUnlink) {
    Arguments a(input);
    void *pointer = a.Pointer<void *>();
    const auto address = reinterpret_cast<std::uint64_t>(pointer);
    if (!host_places::Taken(address)) return a.Finish(cudaFreeHost(pointer));
    const cudaError_t error = cudaHostUnregister(pointer);
    host_places::Return(address);
    return a.Finish(error);
}

/** Memory of the device that graphs use as a work area. Streams can be in a capture, which is not to be disturbed. */
ROUTINE(gvirtusWorkLink) {
    Arguments a(input);
    void **pointer = a.Pointer<void **>();
    const auto size = a.Value<std::uint64_t>();
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    const cudaError_t error = cudaMalloc(pointer, size > 0 ? size : 1);
    cudaThreadExchangeStreamCaptureMode(&mode);
    return a.Finish(error);
}
ROUTINE(gvirtusWorkUnlink) {
    Arguments a(input);
    void *pointer = a.Pointer<void *>();
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    const cudaError_t error = cudaFree(pointer);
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

/**
 * The same for memory of the device. A graph can be running, and wait for the function of the program that needs this
 * content, or streams can be in a capture: the copy has a stream of its own, that depends on nothing else.
 */
cudaError_t copy_apart(void *target, const void *source, size_t size, cudaMemcpyKind kind) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    cudaStream_t stream = nullptr;
    cudaError_t error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error == cudaSuccess) {
        error = cudaMemcpyAsync(target, source, size, kind, stream);
        const cudaError_t end = cudaStreamSynchronize(stream);
        if (error == cudaSuccess) error = end;
        cudaStreamDestroy(stream);
    }
    cudaThreadExchangeStreamCaptureMode(&mode);
    return error;
}
ROUTINE(gvirtusWorkPoke) {
    Arguments a(input);
    auto *target = reinterpret_cast<void *>(a.Value<std::uint64_t>());
    const auto size = a.Value<std::uint64_t>();
    return a.Finish(copy_apart(target, a.Pointer<const void *>(), size, cudaMemcpyHostToDevice));
}
ROUTINE(gvirtusWorkPeek) {
    Arguments a(input);
    const auto *source = reinterpret_cast<const void *>(a.Value<std::uint64_t>());
    const auto size = a.Value<std::uint64_t>();
    return a.Finish(copy_apart(a.Pointer<void *>(), source, size, cudaMemcpyDeviceToHost));
}

/** Work areas with a margin: the allocation that contains each of them. */
struct Margins {
    std::mutex mutex;
    std::unordered_map<void *, void *> allocations;
};
Margins &margins() {
    static Margins value;
    return value;
}

/** See Call::Array(): memory of the client that kernels can use as if they reached it. */
const bool stages_arrays = [] {
    auto &functions = gvirtus::common::device_stage::Functions();
    functions.allocate = [](size_t size, const void *content) -> void * {
        // A work area starts from zero, and has a margin on both sides: the morphology functions of NPP read it
        // before they write it, and beyond the size that NPP itself asks for; those of Harris also what precedes it.
        if (size > PTRDIFF_MAX) return nullptr;  // nonsense from the network
        const size_t margin = content == nullptr ? (std::min<size_t>(size, 1u << 20) + 8191) / 4096 * 4096 : 0;
        size += 2 * margin;
        void *device = nullptr;
        if (cudaMalloc(&device, size > 0 ? size : 1) != cudaSuccess) return nullptr;
        const cudaError_t error = content == nullptr ? cudaMemset(device, 0, size)
                                                     : cudaMemcpy(device, content, size, cudaMemcpyHostToDevice);
        if (error == cudaSuccess && margin > 0) {
            void *area = static_cast<char *>(device) + margin;
            std::lock_guard<std::mutex> lock(margins().mutex);
            margins().allocations[area] = device;
            return area;
        }
        if (error == cudaSuccess) return device;
        cudaFree(device);
        return nullptr;
    };
    functions.wait = [] { return cudaDeviceSynchronize() == cudaSuccess; };
    functions.fetch = [](void *target, const void *device, size_t size) {
        return size == 0 || cudaMemcpy(target, device, size, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    functions.release = [](void *device) {
        {
            std::lock_guard<std::mutex> lock(margins().mutex);
            const auto found = margins().allocations.find(device);
            if (found != margins().allocations.end()) {
                device = found->second;
                margins().allocations.erase(found);
            }
        }
        cudaFree(device);
    };
    return true;
}();

/** What kernels have written for the client, see Call::Result(). */
ROUTINE(gvirtusHostResults) {
    Arguments a(input);
    const cudaError_t error = cudaDeviceSynchronize();
    const auto count = a.Value<std::uint64_t>();
    for (std::uint64_t i = 0; i < count; i++) {
        const auto *source = reinterpret_cast<const void *>(a.Value<std::uint64_t>());
        const auto size = a.Value<std::uint64_t>();
        char *target = a.Space(size);
        if (error == cudaSuccess) memcpy(target, source, size);
    }
    return a.Finish(error);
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

/** An array of `count` elements. */
template <class T>
T *items(Arguments &a, size_t count) {
    if (count == 0) return a.Pointer<T *>();
    size_t size = 0;
    const char *content = a.Content(size);
    if (size / sizeof(T) != count) throw std::string("malformed request");
    return const_cast<T *>(reinterpret_cast<const T *>(content));
}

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

/** Links are pinned host memory: the kind of copy of the program is right for them too. */
ROUTINE(gvirtusCopyNode) {
    Arguments a(input);
    Common c(a);
    auto p = a.Value<cudaMemcpy3DParms>();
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
    const auto kind = a.Value<cudaMemcpyKind>();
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
#if CUDART_VERSION >= 13050
        case cudaGraphNodeTypeMemcpyBatch: {
            auto &batch = p->memcpyBatch;
            batch.dsts = items<void *>(a, batch.count);
            batch.srcs = items<void *>(a, batch.count);
            batch.sizes = items<size_t>(a, batch.count);
            batch.attrs = items<cudaMemcpyAttributes>(a, batch.numAttrs);
            batch.attrsIdxs = items<size_t>(a, batch.numAttrs);
            break;
        }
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

#if CUDART_VERSION >= 12080
extern "C" {
decltype(cudaMemcpyBatchAsync) cudaMemcpyBatchAsync_ptsz;
decltype(cudaMemcpy3DBatchAsync) cudaMemcpy3DBatchAsync_ptsz;
}
ROUTINE(gvirtusCopyBatch) {
    Arguments a(input);
    const bool per_thread = a.Value<int>();
    const auto count = a.Value<std::uint64_t>();
    auto **targets = items<void *>(a, count);
    auto **sources = items<void *>(a, count);
    auto *sizes = items<size_t>(a, count);
    const auto groups = a.Value<std::uint64_t>();
    auto *attributes = items<cudaMemcpyAttributes>(a, groups);
    auto *indices = items<size_t>(a, groups);
    [[maybe_unused]] auto *failed = a.Pointer<size_t *>();
    const auto stream = a.Value<cudaStream_t>();
    // Called by name: their addresses would be needed when this library is loaded, also with an older runtime.
#if CUDART_VERSION >= 13000
#define GVIRTUS_ARGUMENTS targets, sources, sizes, count, attributes, indices, groups, stream
#else
#define GVIRTUS_ARGUMENTS targets, sources, sizes, count, attributes, indices, groups, failed, stream
#endif
    if (per_thread) return a.Finish(cudaMemcpyBatchAsync_ptsz(GVIRTUS_ARGUMENTS));
    return a.Finish(cudaMemcpyBatchAsync(GVIRTUS_ARGUMENTS));
#undef GVIRTUS_ARGUMENTS
}
ROUTINE(gvirtusCopy3DBatch) {
    Arguments a(input);
    const bool per_thread = a.Value<int>();
    const auto count = a.Value<std::uint64_t>();
    auto *list = items<cudaMemcpy3DBatchOp>(a, count);
    [[maybe_unused]] auto *failed = a.Pointer<size_t *>();
    const auto flags = a.Value<unsigned long long>();
    const auto stream = a.Value<cudaStream_t>();
#if CUDART_VERSION >= 13000
#define GVIRTUS_ARGUMENTS count, list, flags, stream
#else
#define GVIRTUS_ARGUMENTS count, list, failed, flags, stream
#endif
    if (per_thread) return a.Finish(cudaMemcpy3DBatchAsync_ptsz(GVIRTUS_ARGUMENTS));
    return a.Finish(cudaMemcpy3DBatchAsync(GVIRTUS_ARGUMENTS));
#undef GVIRTUS_ARGUMENTS
}
#endif

// Parameters of a node: the arrays they point to follow, if the client has said that it has room for them.
/** *size is the room, then what is needed. */
void give(Arguments &a, const void *content, size_t needed) {
    auto *size = a.Pointer<std::uint64_t *>();
    const auto room = *size;
    char *target = room > 0 ? a.Space(room) : nullptr;
    *size = needed;
    if (needed > 0 && needed <= room) memcpy(target, content, needed);
}
ROUTINE(gvirtusKernelNodeParams) {
    Arguments a(input);
    const auto node = a.Value<cudaGraphNode_t>();
    auto *p = a.Pointer<cudaKernelNodeParams *>();
    const cudaError_t error = cudaGraphKernelNodeGetParams(node, p);
    std::vector<char> packed;
    if (error == cudaSuccess) copy_arguments(reinterpret_cast<const void *>(p->func), p->kernelParams, packed);
    give(a, packed.data(), packed.size());
    return a.Finish(error);
}
ROUTINE(gvirtusAllocationNodeParams) {
    Arguments a(input);
    const auto node = a.Value<cudaGraphNode_t>();
    auto *p = a.Pointer<cudaMemAllocNodeParams *>();
    const cudaError_t error = cudaGraphMemAllocNodeGetParams(node, p);
    give(a, p->accessDescs, error == cudaSuccess ? p->accessDescCount * sizeof(*p->accessDescs) : 0);
    return a.Finish(error);
}
#if CUDART_VERSION >= 13020
/** The arrays that the parameters of a node point to. */
struct Arrays {
    const void *content = nullptr;
    size_t size = 0;
    std::vector<char> packed;

    explicit Arrays(const cudaGraphNodeParams *p) {
        if (p != nullptr) switch (p->type) {
                case cudaGraphNodeTypeKernel:
                    size =
                        copy_arguments(reinterpret_cast<const void*>(p->kernel.func), p->kernel.kernelParams, packed);
                    content = packed.data();
                    break;
                case cudaGraphNodeTypeMemAlloc:
                    content = p->alloc.accessDescs, size = p->alloc.accessDescCount * sizeof(*p->alloc.accessDescs);
                    break;
                case cudaGraphNodeTypeConditional:
                    content = p->conditional.phGraph_out;
                    size = content != nullptr ? p->conditional.size * sizeof(cudaGraph_t) : 0;
                    break;
#if CUDART_VERSION >= 13050
                case cudaGraphNodeTypeMemcpyBatch: {
                    const auto &batch = p->memcpyBatch;
                    const auto add = [&](const void *list, size_t bytes) {
                        if (bytes > 0) packed.insert(packed.end(), static_cast<const char *>(list), static_cast<const char *>(list) + bytes);
                    };
                    add(batch.dsts, batch.count * sizeof(void *));
                    add(batch.srcs, batch.count * sizeof(void *));
                    add(batch.sizes, batch.count * sizeof(size_t));
                    add(batch.attrsIdxs, batch.numAttrs * sizeof(size_t));
                    add(batch.attrs, batch.numAttrs * sizeof(*batch.attrs));
                    content = packed.data(), size = packed.size();
                    break;
                }
#endif
                default: break;
            }
    }
};
ROUTINE(gvirtusAnyNodeParams) {
    Arguments a(input);
    const auto node = a.Value<cudaGraphNode_t>();
    auto *p = a.Pointer<cudaGraphNodeParams *>();
    const cudaError_t error = cudaGraphNodeGetParams(node, p);
    const Arrays arrays(error == cudaSuccess ? p : nullptr);
    give(a, arrays.content, arrays.size);
    return a.Finish(error);
}
#endif

#ifdef GVIRTUS_HAS_cudaStreamBeginRecaptureToGraph
extern "C" decltype(cudaStreamBeginRecaptureToGraph) cudaStreamBeginRecaptureToGraph_ptsz;
cudaError_t ask_about_change(void *function, cudaGraphNode_t node, const cudaGraphNodeParams *before,
                             const cudaGraphNodeParams *after, cudaGraphRecaptureStatus status) {
    using gvirtus::recapture::Header;
    std::string message(sizeof(Header), '\0');
    const Header header{reinterpret_cast<std::uint64_t>(node), {}, status};
    memcpy(&message[0], &header, sizeof(header));
    const Arrays old(before), now(after);
    gvirtus::recapture::append(message, 0, before, old.content, old.size);
    gvirtus::recapture::append(message, 1, after, now.content, now.size);
    const std::int64_t answer = client_functions::Run(function, 0, std::move(message));
    return answer == client_functions::kNoAnswer ? cudaErrorUnknown : static_cast<cudaError_t>(answer);
}
ROUTINE(gvirtusRecapture) {
    Arguments a(input);
    const bool per_thread = a.Value<int>() != 0;
    const auto stream = a.Value<cudaStream_t>();
    const auto mode = a.Value<cudaStreamCaptureMode>();
    const auto graph = a.Value<cudaGraph_t>();
    void *function = a.Pointer<void *>();
    // The library reads it until the capture ends, which another thread may do: it is not released.
    auto *asked = function == nullptr ? nullptr : new cudaGraphRecaptureCallbackData{ask_about_change, function};
    // Called by name, see gvirtusCopyBatch.
    if (per_thread) return a.Finish(cudaStreamBeginRecaptureToGraph_ptsz(stream, mode, graph, asked));
    return a.Finish(cudaStreamBeginRecaptureToGraph(stream, mode, graph, asked));
}
#endif
}  // namespace

void register_graphs(TableHandler::Table &table) {
    table["gvirtusNextCallback"] = gvirtusNextCallback;
    table["gvirtusLaunchHostFunction"] = gvirtusLaunchHostFunction;
    table["gvirtusUserObject"] = gvirtusUserObject;
    table["gvirtusLogMessage"] = gvirtusLogMessage;
#ifdef GVIRTUS_HAS_cudaLogsRegisterCallback
    table["gvirtusLogsListen"] = gvirtusLogsListen;
#endif
#ifdef GVIRTUS_HAS_cudaDeviceRegisterAsyncNotification
    table["gvirtusNotificationsListen"] = gvirtusNotificationsListen;
#endif
    table["gvirtusCoredumpListen"] = gvirtusCoredumpListen;
    table["gvirtusCoredumpWait"] = gvirtusCoredumpWait;
#ifdef GVIRTUS_HAS_cudaStreamBeginRecaptureToGraph
    table["gvirtusRecapture"] = gvirtusRecapture;
#endif
    table["gvirtusHostLink"] = gvirtusHostLink;
    table["gvirtusHostUnlink"] = gvirtusHostUnlink;
    table["gvirtusWorkLink"] = gvirtusWorkLink;
    table["gvirtusWorkUnlink"] = gvirtusWorkUnlink;
    table["gvirtusWorkPoke"] = gvirtusWorkPoke;
    table["gvirtusWorkPeek"] = gvirtusWorkPeek;
    table["gvirtusHostPoke"] = gvirtusHostPoke;
    table["gvirtusHostPeek"] = gvirtusHostPeek;
    table["gvirtusHostResults"] = gvirtusHostResults;
    table["gvirtusHostAnswer"] = gvirtusHostAnswer;
    table["gvirtusCaptureState"] = gvirtusCaptureState;
    table["gvirtusCaptureInfo"] = gvirtusCaptureInfo;
    table["gvirtusKernelNode"] = gvirtusKernelNode;
    table["gvirtusCopyNode"] = gvirtusCopyNode;
    table["gvirtusLinearCopyNode"] = gvirtusLinearCopyNode;
    table["gvirtusHostNode"] = gvirtusHostNode;
    table["gvirtusAllocationNode"] = gvirtusAllocationNode;
    table["gvirtusKernelNodeParams"] = gvirtusKernelNodeParams;
    table["gvirtusAllocationNodeParams"] = gvirtusAllocationNodeParams;
#if CUDART_VERSION >= 12080
    table["gvirtusCopyBatch"] = gvirtusCopyBatch;
    table["gvirtusCopy3DBatch"] = gvirtusCopy3DBatch;
#endif
#if CUDART_VERSION >= 13020
    table["gvirtusAnyNodeParams"] = gvirtusAnyNodeParams;
#endif
#ifdef GVIRTUS_HAS_cudaGraphAddNode
    table["gvirtusAnyNode"] = gvirtusAnyNode;
#endif
}
