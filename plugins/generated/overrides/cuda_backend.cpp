/** Server side of the hand-written part of the CUDA driver. */
#include <cuda.h>
#include <cuda_declared.h>
#include <dlfcn.h>
#include <gvirtus/backend/Descriptor.h>
#include <gvirtus/backend/Arguments.h>

#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;
using Reply = std::shared_ptr<Result>;

extern "C" {
decltype(cuLaunchKernel) cuLaunchKernel_ptsz;
decltype(cuLaunchKernelEx) cuLaunchKernelEx_ptsz;
decltype(cuLaunchCooperativeKernel) cuLaunchCooperativeKernel_ptsz;
CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *);
CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *, CUstream);
}

#define ROUTINE(name) Reply name(Buffer &input)

namespace {
/** Options with the log buffers of the caller replaced by the ones of the reply. */
struct Options {
    unsigned count;
    CUjit_option *options;
    void **values;
    char *info, *error;
    std::vector<void *> actual;

    explicit Options(Arguments &a) {
        count = a.Value<unsigned>();
        options = a.Pointer<CUjit_option *>();
        values = a.Pointer<void **>();
        info = a.Pointer<char *>();
        error = a.Pointer<char *>();
        for (unsigned i = 0; i < count; i++)
            actual.push_back(options[i] == CU_JIT_INFO_LOG_BUFFER    ? info
                             : options[i] == CU_JIT_ERROR_LOG_BUFFER ? error
                                                                     : values[i]);
    }
    void Return() {  // sizes and times come back in the values
        for (unsigned i = 0; i < count; i++)
            if (options[i] != CU_JIT_INFO_LOG_BUFFER && options[i] != CU_JIT_ERROR_LOG_BUFFER) values[i] = actual[i];
    }
};

ROUTINE(gvirtusModuleLoad) {
    Arguments a(input);
    auto *module = a.Pointer<CUmodule *>();
    const void *image = a.Pointer<const void *>();
    Options o(a);
    const CUresult r = cuModuleLoadDataEx(module, image, o.count, o.options, o.actual.data());
    o.Return();
    return a.Finish(r);
}

#if CUDA_VERSION >= 12000
ROUTINE(gvirtusLibraryLoad) {
    Arguments a(input);
    auto *library = a.Pointer<CUlibrary *>();
    size_t size = 0;
    const char *content = a.Content(size);
    Options o(a);
    const auto count = a.Value<unsigned>();
    auto *options = a.Pointer<CUlibraryOption *>();
    auto **values = a.Pointer<void **>();
    // The driver may load the library later, in other contexts: keep the image.
    auto *image = new std::string(content, size);
    const CUresult r = cuLibraryLoadData(library, image->data(), o.options, o.actual.data(), o.count, options, values, count);
    o.Return();
    return a.Finish(r);
}
#endif

/** The driver writes the logs of a link while it exists. */
struct Link {
    std::vector<CUjit_option> options;
    std::vector<void *> values;
    std::vector<char> info, error;
    std::string output;
    void Return(char *info_target, char *error_target) const {
        if (info_target != nullptr) memcpy(info_target, info.data(), info.size());
        if (error_target != nullptr) memcpy(error_target, error.data(), error.size());
    }
};
std::mutex links_mutex;
std::unordered_map<CUlinkState, std::shared_ptr<Link>> links;
std::shared_ptr<Link> find_link(CUlinkState state) {
    std::lock_guard<std::mutex> lock(links_mutex);
    auto it = links.find(state);
    if (it == links.end()) throw std::string("unknown link state");
    return it->second;
}

ROUTINE(gvirtusLinkCreate) {
    Arguments a(input);
    auto *state = a.Pointer<CUlinkState *>();
    Options o(a);
    auto link = std::make_shared<Link>();
    for (unsigned i = 0; i < o.count; i++) {
        if (o.options[i] == CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES) link->info.resize(reinterpret_cast<std::uintptr_t>(o.values[i]));
        if (o.options[i] == CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES) link->error.resize(reinterpret_cast<std::uintptr_t>(o.values[i]));
    }
    for (unsigned i = 0; i < o.count; i++) {
        link->options.push_back(o.options[i]);
        link->values.push_back(o.options[i] == CU_JIT_INFO_LOG_BUFFER    ? link->info.data()
                               : o.options[i] == CU_JIT_ERROR_LOG_BUFFER ? link->error.data()
                                                                         : o.values[i]);
    }
    const CUresult r = cuLinkCreate_v2(o.count, link->options.data(), link->values.data(), state);
    if (r == CUDA_SUCCESS) {
        std::lock_guard<std::mutex> lock(links_mutex);
        links[*state] = link;
    }
    return a.Finish(r);
}
ROUTINE(gvirtusLinkAdd) {
    Arguments a(input);
    const auto state = a.Value<CUlinkState>();
    const auto type = a.Value<CUjitInputType>();
    size_t size = 0;
    const char *data = a.Content(size);
    const char *name = a.Pointer<const char *>();
    Options o(a);
    auto *info = a.Pointer<char *>();
    auto *error = a.Pointer<char *>();
    const CUresult r = cuLinkAddData_v2(state, type, const_cast<char *>(data), size, name, o.count, o.options, o.actual.data());
    o.Return();
    find_link(state)->Return(info, error);
    return a.Finish(r);
}
ROUTINE(gvirtusLinkComplete) {
    Arguments a(input);
    const auto state = a.Value<CUlinkState>();
    auto *length = a.Pointer<std::uint64_t *>();
    auto *info = a.Pointer<char *>();
    auto *error = a.Pointer<char *>();
    void *cubin = nullptr;
    size_t size = 0;
    const auto link = find_link(state);
    const CUresult r = cuLinkComplete(state, &cubin, &size);
    if (r == CUDA_SUCCESS) link->output.assign(static_cast<char *>(cubin), size);
    *length = size;
    link->Return(info, error);
    return a.Finish(r);
}
ROUTINE(gvirtusLinkOutput) {
    Arguments a(input);
    const auto link = find_link(a.Value<CUlinkState>());
    memcpy(a.Pointer<char *>(), link->output.data(), link->output.size());
    return a.Finish(CUDA_SUCCESS);
}

ROUTINE(gvirtusFunctionParameters) {
    Arguments a(input);
    const auto function = a.Value<CUfunction>();
    auto *count = a.Pointer<std::uint32_t *>();
    auto *table = a.Pointer<std::uint32_t *>();
    using ParamInfo = CUresult (*)(CUfunction, size_t, size_t *, size_t *);
    static const auto info = reinterpret_cast<ParamInfo>(dlsym(RTLD_DEFAULT, "cuFuncGetParamInfo"));
    static const auto kernel_info = reinterpret_cast<ParamInfo>(dlsym(RTLD_DEFAULT, "cuKernelGetParamInfo"));
    if (info == nullptr) throw std::string("this driver cannot describe kernel parameters: version 550 or later is needed");
    std::uint32_t i = 0;
    for (; i < *count; i++) {
        size_t offset = 0, size = 0;
        CUresult r = info(function, i, &offset, &size);
        if (r == CUDA_ERROR_INVALID_HANDLE && kernel_info != nullptr) r = kernel_info(function, i, &offset, &size);
        if (r == CUDA_ERROR_INVALID_HANDLE) return a.Finish(r);
        if (r != CUDA_SUCCESS) break;
        table[2 * i] = static_cast<std::uint32_t>(offset);
        table[2 * i + 1] = static_cast<std::uint32_t>(size);
    }
    *count = i;
    return a.Finish(CUDA_SUCCESS);
}

ROUTINE(gvirtusDriverLaunch) {
    Arguments a(input);
    const int mode = a.Value<int>();
    const auto function = a.Value<CUfunction>();
    auto c = a.Value<CUlaunchConfig>();
    c.attrs = a.Pointer<CUlaunchAttribute *>();
    auto size = static_cast<size_t>(a.Value<std::uint64_t>());
    void *params = size > 0 ? a.Bytes(size) : nullptr;
    void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, params, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    void **packed = size > 0 ? extra : nullptr;
    CUlaunchAttribute cooperative{};
    if (mode >= 4) {  // the dedicated function does not accept packed parameters
        cooperative.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        cooperative.value.cooperative = 1;
        c.attrs = &cooperative;
        c.numAttrs = 1;
    }
    CUresult r;
    if (mode < 2)
        r = (mode == 1 ? cuLaunchKernel_ptsz : cuLaunchKernel)(function, c.gridDimX, c.gridDimY, c.gridDimZ, c.blockDimX,
                                                               c.blockDimY, c.blockDimZ, c.sharedMemBytes, c.hStream,
                                                               nullptr, packed);
    else
        r = (mode % 2 == 1 ? cuLaunchKernelEx_ptsz : cuLaunchKernelEx)(&c, function, nullptr, packed);
    return a.Finish(r);
}

ROUTINE(gvirtusDriverKernelNode) {
    Arguments a(input);
    const int operation = a.Value<int>();
    auto *node = a.Pointer<CUgraphNode *>();
    void *graph = a.Value<void *>();
    const auto *dependencies = a.Pointer<const CUgraphNode *>();
    const auto count = static_cast<size_t>(a.Value<std::uint64_t>());
    auto p = a.Value<CUDA_KERNEL_NODE_PARAMS_v2>();
    auto size = static_cast<size_t>(a.Value<std::uint64_t>());
    void *params = size > 0 ? a.Bytes(size) : nullptr;
    void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, params, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    p.kernelParams = nullptr;
    p.extra = size > 0 ? extra : nullptr;
    if (operation == 0)
        return a.Finish(cuGraphAddKernelNode_v2(node, static_cast<CUgraph>(graph), dependencies, count, &p));
    if (operation == 1) return a.Finish(cuGraphKernelNodeSetParams_v2(*node, &p));
    return a.Finish(cuGraphExecKernelNodeSetParams_v2(static_cast<CUgraphExec>(graph), *node, &p));
}

#ifdef GVIRTUS_HAS_cuGraphAddNode
ROUTINE(gvirtusDriverNode) {
    Arguments a(input);
    const int operation = a.Value<int>();
    [[maybe_unused]] const bool with_edges = a.Value<int>() != 0;
    auto *node = a.Pointer<CUgraphNode *>();
    void *graph = a.Value<void *>();
    const auto *dependencies = a.Pointer<const CUgraphNode *>();
    [[maybe_unused]] const void *edges = a.Pointer<const void *>();
    const auto count = static_cast<size_t>(a.Value<std::uint64_t>());
    auto *p = a.Pointer<CUgraphNodeParams *>();
    if (p == nullptr) return a.Finish(CUDA_ERROR_INVALID_VALUE);
    size_t size = 0;
    void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, nullptr, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    CUgraph *bodies = nullptr;
    size_t body_count = 0;
    if (p->type == CU_GRAPH_NODE_TYPE_KERNEL) {
        size = static_cast<size_t>(a.Value<std::uint64_t>());
        extra[1] = size > 0 ? a.Bytes(size) : nullptr;
        p->kernel.kernelParams = nullptr;
        p->kernel.extra = size > 0 ? extra : nullptr;
    } else if (p->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
        p->alloc.accessDescs = a.Pointer<const CUmemAccessDesc *>();
    }
#if CUDA_VERSION >= 12030
    else if (p->type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
        body_count = p->conditional.size;
        bodies = a.Pointer<CUgraph *>();
        p->conditional.phGraph_out = nullptr;
    }
#endif
    CUresult error;
    if (operation == 1)
        error = cuGraphNodeSetParams(*node, p);
    else if (operation == 2)
        error = cuGraphExecNodeSetParams(static_cast<CUgraphExec>(graph), *node, p);
#ifdef GVIRTUS_HAS_cuGraphAddNode_v2
    else if (with_edges)
        error = cuGraphAddNode_v2(node, static_cast<CUgraph>(graph), dependencies,
                                  static_cast<const CUgraphEdgeData *>(edges), count, p);
#endif
    else
        error = cuGraphAddNode(node, static_cast<CUgraph>(graph), dependencies, count, p);
#if CUDA_VERSION >= 12030
    if (error == CUDA_SUCCESS && bodies != nullptr && p->conditional.phGraph_out != nullptr)
        memcpy(bodies, p->conditional.phGraph_out, body_count * sizeof(*bodies));
#endif
    return a.Finish(error);
}
#endif

template <CUresult (*F)(int *, CUfunction, const CUlaunchConfig *)>
ROUTINE(clusters) {
    Arguments a(input);
    auto *value = a.Pointer<int *>();
    const auto function = a.Value<CUfunction>();
    auto config = a.Value<CUlaunchConfig>();
    config.attrs = a.Pointer<CUlaunchAttribute *>();
    return a.Finish(F(value, function, &config));
}
ROUTINE(cuOccupancyMaxActiveClusters_) { return clusters<cuOccupancyMaxActiveClusters>(input); }
ROUTINE(cuOccupancyMaxPotentialClusterSize_) { return clusters<cuOccupancyMaxPotentialClusterSize>(input); }

// Memory shared between processes. The driver identifies it with an open file,
// which has no meaning on another machine: the client gets a random name, and the
// session that receives the name asks this one for the file.
socklen_t share_address(sockaddr_un &address, const std::string &name) {
    const std::string path = "gvirtus/shared/" + name;
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    if (path.size() + 1 > sizeof(address.sun_path)) throw std::string("malformed shared handle");
    memcpy(address.sun_path + 1, path.data(), path.size());
    return static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + path.size());
}

ROUTINE(gvirtusExportHandle) {
    Arguments a(input);
    const bool pool = a.Value<int>() != 0;
    const auto handle = a.Value<std::uint64_t>();
    const auto flags = a.Value<unsigned long long>();
    char *name = a.Pointer<char *>();  // 33 bytes
    int file = -1;
    const CUresult error =
        pool ? cuMemPoolExportToShareableHandle(&file, reinterpret_cast<CUmemoryPool>(handle),
                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, flags)
             : cuMemExportToShareableHandle(&file, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, flags);
    if (error != CUDA_SUCCESS) return a.Finish(error);
    std::random_device random;
    snprintf(name, 33, "%08x%08x%08x%08x", random(), random(), random(), random());
    sockaddr_un address;
    const socklen_t length = share_address(address, name);
    const int server = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (server < 0 || bind(server, reinterpret_cast<sockaddr *>(&address), length) != 0 || listen(server, 16) != 0)
        throw std::string("cannot share memory: ") + strerror(errno);
    std::thread([server, file] {
        for (;;) {
            const int peer = accept(server, nullptr, nullptr);
            if (peer < 0 && errno == EINTR) continue;
            if (peer < 0) return;
            gvirtus::backend::send_descriptor(peer, file);
            close(peer);
        }
    }).detach();
    return a.Finish(error);
}

ROUTINE(gvirtusImportHandle) {
    Arguments a(input);
    const bool pool = a.Value<int>() != 0;
    auto *handle = a.Pointer<std::uint64_t *>();
    const std::string name(a.Pointer<const char *>(), 32);
    const auto flags = a.Value<unsigned long long>();
    sockaddr_un address;
    const socklen_t length = share_address(address, name);
    const int peer = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    int file = -1;
    if (peer >= 0 && connect(peer, reinterpret_cast<sockaddr *>(&address), length) == 0)
        file = gvirtus::backend::receive_descriptor(peer);
    if (peer >= 0) close(peer);
    if (file < 0) return a.Finish(CUDA_ERROR_INVALID_HANDLE);  // its owner has ended
    void *os_handle = reinterpret_cast<void *>(static_cast<std::uintptr_t>(file));
    const CUresult error =
        pool ? cuMemPoolImportFromShareableHandle(reinterpret_cast<CUmemoryPool *>(handle), os_handle,
                                                  CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, flags)
             : cuMemImportFromShareableHandle(reinterpret_cast<CUmemGenericAllocationHandle *>(handle), os_handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    close(file);
    return a.Finish(error);
}

ROUTINE(gvirtusDriverCopy) {
    Arguments a(input);
    const int mode = a.Value<int>();
    const auto stream = a.Value<CUstream>();
    auto p = a.Value<CUDA_MEMCPY3D>();
    if (p.srcMemoryType == CU_MEMORYTYPE_HOST) p.srcHost = a.Pointer<const void *>();
    if (p.dstMemoryType == CU_MEMORYTYPE_HOST) p.dstHost = a.Pointer<void *>();
    switch (mode) {
        case 0: return a.Finish(cuMemcpy3D_v2(&p));
        case 1: return a.Finish(cuMemcpy3D_v2_ptds(&p));
        case 2: return a.Finish(cuMemcpy3DAsync_v2(&p, stream));
        default: return a.Finish(cuMemcpy3DAsync_v2_ptsz(&p, stream));
    }
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["gvirtusModuleLoad"] = gvirtusModuleLoad;
#if CUDA_VERSION >= 12000
    table["gvirtusLibraryLoad"] = gvirtusLibraryLoad;
#endif
    table["gvirtusLinkCreate"] = gvirtusLinkCreate;
    table["gvirtusLinkAdd"] = gvirtusLinkAdd;
    table["gvirtusLinkComplete"] = gvirtusLinkComplete;
    table["gvirtusLinkOutput"] = gvirtusLinkOutput;
    table["gvirtusFunctionParameters"] = gvirtusFunctionParameters;
    table["gvirtusDriverLaunch"] = gvirtusDriverLaunch;
    table["gvirtusDriverKernelNode"] = gvirtusDriverKernelNode;
#ifdef GVIRTUS_HAS_cuGraphAddNode
    table["gvirtusDriverNode"] = gvirtusDriverNode;
#endif
    table["cuOccupancyMaxActiveClusters"] = cuOccupancyMaxActiveClusters_;
    table["cuOccupancyMaxPotentialClusterSize"] = cuOccupancyMaxPotentialClusterSize_;
    table["gvirtusExportHandle"] = gvirtusExportHandle;
    table["gvirtusImportHandle"] = gvirtusImportHandle;
    table["gvirtusDriverCopy"] = gvirtusDriverCopy;
}
