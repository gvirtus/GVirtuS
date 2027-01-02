/** Server side of the hand-written part of the CUDA driver. */
#include <cuda.h>
#include <cuda_declared.h>
#include <dlfcn.h>
#include <gvirtus/backend/Descriptor.h>
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>

#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>

#include "gvirtus_images_backend.h"
#include "gvirtus_recapture.h"

namespace client_functions = gvirtus::common::client_functions;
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

using Options = gvirtus::images::Options<CUjit_option>;

#define ROUTINE(name) Reply name(Buffer &input)

namespace {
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

/** Offsets and sizes of the parameters of a function, or of a kernel of a library. */
CUresult describe(CUfunction function, size_t most, std::vector<std::uint32_t> &offsets,
                  std::vector<std::uint32_t> &sizes) {
    using ParamInfo = CUresult (*)(CUfunction, size_t, size_t *, size_t *);
    static const auto info = reinterpret_cast<ParamInfo>(dlsym(RTLD_DEFAULT, "cuFuncGetParamInfo"));
    static const auto kernel_info = reinterpret_cast<ParamInfo>(dlsym(RTLD_DEFAULT, "cuKernelGetParamInfo"));
    if (info == nullptr) throw std::string("this driver cannot describe kernel parameters: version 550 or later is needed");
    ParamInfo get = info;
    for (size_t i = 0; i < most; i++) {
        size_t offset = 0, size = 0;
        CUresult r = get(function, i, &offset, &size);
        // Given a CUkernel, version 570 answers as if the function had no parameters.
        if (i == 0 && r != CUDA_SUCCESS && kernel_info != nullptr) {
            const CUresult other = kernel_info(function, i, &offset, &size);
            if (other == CUDA_SUCCESS || r == CUDA_ERROR_INVALID_HANDLE) r = other, get = kernel_info;
        }
        if (r == CUDA_ERROR_INVALID_HANDLE) return r;
        if (r != CUDA_SUCCESS) break;
        offsets.push_back(static_cast<std::uint32_t>(offset));
        sizes.push_back(static_cast<std::uint32_t>(size));
    }
    return CUDA_SUCCESS;
}
ROUTINE(gvirtusFunctionParameters) {
    Arguments a(input);
    const auto function = a.Value<CUfunction>();
    auto *count = a.Pointer<std::uint32_t *>();
    auto *table = a.Pointer<std::uint32_t *>();
    std::vector<std::uint32_t> offsets, sizes;
    const CUresult error = describe(function, *count, offsets, sizes);
    if (error != CUDA_SUCCESS) return a.Finish(error);
    *count = static_cast<std::uint32_t>(offsets.size());
    for (size_t i = 0; i < offsets.size(); i++) table[2 * i] = offsets[i], table[2 * i + 1] = sizes[i];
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

ROUTINE(gvirtusLaunchTogether) {
    Arguments a(input);
    const auto count = a.Value<unsigned>();
    const auto flags = a.Value<unsigned>();
    std::vector<CUDA_LAUNCH_PARAMS> list;
    std::deque<std::vector<void *>> addresses;  // which stay where they are
    for (unsigned i = 0; i < count; i++) {
        list.push_back(a.Value<CUDA_LAUNCH_PARAMS>());
        size_t listed = 0;
        const auto *offsets = reinterpret_cast<const std::uint32_t *>(a.Content(listed));
        const auto size = static_cast<size_t>(a.Value<std::uint64_t>());
        char *content = static_cast<char *>(a.Bytes(size));
        addresses.emplace_back();
        for (size_t k = 0; k < listed / sizeof(*offsets); k++) {
            if (offsets[k] >= size) throw std::string("malformed request");
            addresses.back().push_back(content + offsets[k]);
        }
        list.back().kernelParams = addresses.back().data();
    }
    return a.Finish(cuLaunchCooperativeKernelMultiDevice(list.data(), count, flags));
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

/** An array of `count` elements. */
template <class T>
T *items(Arguments &a, size_t count) {
    if (count == 0) return a.Pointer<T *>();
    size_t size = 0;
    const char *content = a.Content(size);
    if (size / sizeof(T) != count) throw std::string("malformed request");
    return reinterpret_cast<T *>(const_cast<char *>(content));
}
ROUTINE(gvirtusBatchNode) {
    Arguments a(input);
    const int operation = a.Value<int>();
    auto *node = a.Pointer<CUgraphNode *>();
    void *graph = a.Value<void *>();
    const auto *dependencies = a.Pointer<const CUgraphNode *>();
    const auto count = static_cast<size_t>(a.Value<std::uint64_t>());
    auto p = a.Value<CUDA_BATCH_MEM_OP_NODE_PARAMS>();
    p.paramArray = items<CUstreamBatchMemOpParams>(a, p.count);
    if (operation == 0)
        return a.Finish(cuGraphAddBatchMemOpNode(node, static_cast<CUgraph>(graph), dependencies, count, &p));
    if (operation == 1) return a.Finish(cuGraphBatchMemOpNodeSetParams(*node, &p));
    return a.Finish(cuGraphExecBatchMemOpNodeSetParams(static_cast<CUgraphExec>(graph), *node, &p));
}

ROUTINE(gvirtusDriverCopyNode) {
    Arguments a(input);
    const int operation = a.Value<int>();
    auto *node = a.Pointer<CUgraphNode *>();
    void *graph = a.Value<void *>();
    const auto *dependencies = a.Pointer<const CUgraphNode *>();
    const auto count = static_cast<size_t>(a.Value<std::uint64_t>());
    const auto p = a.Value<CUDA_MEMCPY3D>();
    const auto context = a.Value<CUcontext>();
    if (operation == 0)
        return a.Finish(cuGraphAddMemcpyNode(node, static_cast<CUgraph>(graph), dependencies, count, &p, context));
    if (operation == 1) return a.Finish(cuGraphMemcpyNodeSetParams(*node, &p));
    return a.Finish(cuGraphExecMemcpyNodeSetParams(static_cast<CUgraphExec>(graph), *node, &p, context));
}

// Parameters of a node, see cudart_backend_graphs.cpp.
void give(Arguments &a, const void *content, size_t needed) {
    auto *size = a.Pointer<std::uint64_t *>();
    const auto room = *size;
    char *target = room > 0 ? a.Space(room) : nullptr;
    *size = needed;
    if (needed > 0 && needed <= room) memcpy(target, content, needed);
}
/** The arguments of a kernel, packed: the driver gives them back one by one, or as they were given. */
template <class T>
std::vector<char> packed(const T &p) {
    std::vector<char> result;
    if (p.kernelParams != nullptr) {
        std::vector<std::uint32_t> offsets, sizes;
        if (describe(p.func != nullptr ? p.func : reinterpret_cast<CUfunction>(p.kern), 4096, offsets, sizes) !=
            CUDA_SUCCESS)
            return result;
        for (size_t i = 0; i < offsets.size(); i++) {
            result.resize(std::max<size_t>(result.size(), offsets[i] + sizes[i]));
            memcpy(result.data() + offsets[i], p.kernelParams[i], sizes[i]);
        }
        return result;
    }
    const void *buffer = nullptr;
    size_t size = 0;
    for (void **extra = p.extra; extra != nullptr && *extra != CU_LAUNCH_PARAM_END; extra += 2) {
        if (*extra == CU_LAUNCH_PARAM_BUFFER_POINTER) buffer = extra[1];
        if (*extra == CU_LAUNCH_PARAM_BUFFER_SIZE) size = *static_cast<size_t *>(extra[1]);
    }
    if (buffer != nullptr) result.assign(static_cast<const char *>(buffer), static_cast<const char *>(buffer) + size);
    return result;
}
ROUTINE(gvirtusDriverKernelNodeParams) {
    Arguments a(input);
    const auto node = a.Value<CUgraphNode>();
    auto *p = a.Pointer<CUDA_KERNEL_NODE_PARAMS_v2 *>();
    const CUresult error = cuGraphKernelNodeGetParams_v2(node, p);
    const auto content = error == CUDA_SUCCESS ? packed(*p) : std::vector<char>();
    give(a, content.data(), content.size());
    return a.Finish(error);
}
ROUTINE(gvirtusDriverAllocationNodeParams) {
    Arguments a(input);
    const auto node = a.Value<CUgraphNode>();
    auto *p = a.Pointer<CUDA_MEM_ALLOC_NODE_PARAMS *>();
    const CUresult error = cuGraphMemAllocNodeGetParams(node, p);
    give(a, p->accessDescs, error == CUDA_SUCCESS ? p->accessDescCount * sizeof(*p->accessDescs) : 0);
    return a.Finish(error);
}
ROUTINE(gvirtusBatchNodeParams) {
    Arguments a(input);
    const auto node = a.Value<CUgraphNode>();
    auto *p = a.Pointer<CUDA_BATCH_MEM_OP_NODE_PARAMS *>();
    const CUresult error = cuGraphBatchMemOpNodeGetParams(node, p);
    give(a, p->paramArray, error == CUDA_SUCCESS ? p->count * sizeof(*p->paramArray) : 0);
    return a.Finish(error);
}
#if CUDA_VERSION >= 13020
/** The arrays that the parameters of a node point to. */
struct Arrays {
    const void *content = nullptr;
    size_t size = 0;
    std::vector<char> arguments;

    explicit Arrays(const CUgraphNodeParams *p) {
        if (p != nullptr) switch (p->type) {
                case CU_GRAPH_NODE_TYPE_KERNEL:
                    arguments = packed(p->kernel);
                    content = arguments.data(), size = arguments.size();
                    break;
                case CU_GRAPH_NODE_TYPE_MEM_ALLOC:
                    content = p->alloc.accessDescs, size = p->alloc.accessDescCount * sizeof(*p->alloc.accessDescs);
                    break;
                case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP:
                    content = p->memOp.paramArray, size = p->memOp.count * sizeof(*p->memOp.paramArray);
                    break;
                case CU_GRAPH_NODE_TYPE_CONDITIONAL:
                    content = p->conditional.phGraph_out;
                    size = content != nullptr ? p->conditional.size * sizeof(CUgraph) : 0;
                    break;
#if CUDA_VERSION >= 13050
                case CU_GRAPH_NODE_TYPE_MEMCPY_BATCH: {
                    const auto &list = p->memcpyBatch;
                    const auto add = [&](const void *array, size_t bytes) {
                        const auto *first = static_cast<const char *>(array);
                        if (bytes > 0) arguments.insert(arguments.end(), first, first + bytes);
                    };
                    add(list.dsts, list.count * sizeof(CUdeviceptr));
                    add(list.srcs, list.count * sizeof(CUdeviceptr));
                    add(list.sizes, list.count * sizeof(size_t));
                    add(list.attrsIdxs, list.numAttrs * sizeof(size_t));
                    add(list.attrs, list.numAttrs * sizeof(*list.attrs));
                    content = arguments.data(), size = arguments.size();
                    break;
                }
                case CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH:
                    content = p->fabricCpyBatch.opList;
                    size = p->fabricCpyBatch.numOps * sizeof(*p->fabricCpyBatch.opList);
                    break;
#endif
                default: break;
            }
    }
};
ROUTINE(gvirtusDriverNodeParams) {
    Arguments a(input);
    const auto node = a.Value<CUgraphNode>();
    auto *p = a.Pointer<CUgraphNodeParams *>();
    const CUresult error = cuGraphNodeGetParams(node, p);
    const Arrays arrays(error == CUDA_SUCCESS ? p : nullptr);
    give(a, arrays.content, arrays.size);
    return a.Finish(error);
}
#endif
#ifdef GVIRTUS_HAS_cuStreamBeginRecaptureToGraph
#undef cuStreamBeginRecaptureToGraph
extern "C" {
CUresult cuStreamBeginRecaptureToGraph(CUstream, CUstreamCaptureMode, CUgraph, CUgraphRecaptureCallback, void *);
CUresult cuStreamBeginRecaptureToGraph_ptsz(CUstream, CUstreamCaptureMode, CUgraph, CUgraphRecaptureCallback, void *);
}
CUresult ask_about_change(void *function, CUgraphNode node, const CUgraphNodeParams *before,
                          const CUgraphNodeParams *after, CUgraphRecaptureStatus status) {
    using gvirtus::recapture::Header;
    std::string message(sizeof(Header), '\0');
    const Header header{reinterpret_cast<std::uint64_t>(node), {}, status};
    memcpy(&message[0], &header, sizeof(header));
    const Arrays old(before), now(after);
    gvirtus::recapture::append(message, 0, before, old.content, old.size);
    gvirtus::recapture::append(message, 1, after, now.content, now.size);
    const std::int64_t answer = client_functions::Run(function, 0, std::move(message));
    return answer == client_functions::kNoAnswer ? CUDA_ERROR_UNKNOWN : static_cast<CUresult>(answer);
}
ROUTINE(gvirtusDriverRecapture) {
    Arguments a(input);
    const bool per_thread = a.Value<int>() != 0;
    const auto stream = a.Value<CUstream>();
    const auto mode = a.Value<CUstreamCaptureMode>();
    const auto graph = a.Value<CUgraph>();
    void *function = a.Pointer<void *>();
    if (per_thread)
        return a.Finish(cuStreamBeginRecaptureToGraph_ptsz(stream, mode, graph,
                                                           function == nullptr ? nullptr : ask_about_change, function));
    return a.Finish(cuStreamBeginRecaptureToGraph(stream, mode, graph, function == nullptr ? nullptr : ask_about_change,
                                                  function));
}
#endif

#ifdef GVIRTUS_HAS_cuGraphAddNode
ROUTINE(gvirtusDriverNode) {
    Arguments a(input);
    const int operation = a.Value<int>();
    [[maybe_unused]] const int with_edges = a.Value<int>();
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
    } else if (p->type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
        p->memOp.paramArray = items<CUstreamBatchMemOpParams>(a, p->memOp.count);
    }
#if CUDA_VERSION >= 12030
    else if (p->type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
        body_count = p->conditional.size;
        bodies = a.Pointer<CUgraph *>();
        p->conditional.phGraph_out = nullptr;
    }
#endif
#if CUDA_VERSION >= 13050
    else if (p->type == CU_GRAPH_NODE_TYPE_MEMCPY_BATCH) {
        auto &list = p->memcpyBatch;
        list.dsts = items<CUdeviceptr>(a, list.count);
        list.srcs = items<CUdeviceptr>(a, list.count);
        list.sizes = items<size_t>(a, list.count);
        list.attrs = items<CUmemcpyAttributes>(a, list.numAttrs);
        list.attrsIdxs = items<size_t>(a, list.numAttrs);
    } else if (p->type == CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH) {
        p->fabricCpyBatch.opList = items<CUDA_FABRIC_COPY_BATCH_OP>(a, p->fabricCpyBatch.numOps);
    }
#endif
    CUresult error;
    if (operation == 1)
        error = cuGraphNodeSetParams(*node, p);
    else if (operation == 2)
        error = cuGraphExecNodeSetParams(static_cast<CUgraphExec>(graph), *node, p);
#ifdef GVIRTUS_HAS_cuGraphAddNode_v3
    else if (operation == 3)
        error = cuGraphNodeSetParams_v2(*node, p);
    else if (with_edges == 2)
        error = cuGraphAddNode_v3(node, static_cast<CUgraph>(graph), dependencies,
                                  static_cast<const CUgraphEdgeData *>(edges), count, p);
#endif
#ifdef GVIRTUS_HAS_cuGraphAddNode_v2
    else if (with_edges != 0)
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
    table["gvirtusLaunchTogether"] = gvirtusLaunchTogether;
    table["gvirtusDriverKernelNode"] = gvirtusDriverKernelNode;
    table["gvirtusBatchNode"] = gvirtusBatchNode;
    table["gvirtusDriverCopyNode"] = gvirtusDriverCopyNode;
#ifdef GVIRTUS_HAS_cuStreamBeginRecaptureToGraph
    table["gvirtusDriverRecapture"] = gvirtusDriverRecapture;
#endif
    table["gvirtusBatchNodeParams"] = gvirtusBatchNodeParams;
    table["gvirtusDriverKernelNodeParams"] = gvirtusDriverKernelNodeParams;
    table["gvirtusDriverAllocationNodeParams"] = gvirtusDriverAllocationNodeParams;
#if CUDA_VERSION >= 13020
    table["gvirtusDriverNodeParams"] = gvirtusDriverNodeParams;
#endif
#ifdef GVIRTUS_HAS_cuGraphAddNode
    table["gvirtusDriverNode"] = gvirtusDriverNode;
#endif
    table["cuOccupancyMaxActiveClusters"] = cuOccupancyMaxActiveClusters_;
    table["cuOccupancyMaxPotentialClusterSize"] = cuOccupancyMaxPotentialClusterSize_;
    table["gvirtusExportHandle"] = gvirtusExportHandle;
    table["gvirtusImportHandle"] = gvirtusImportHandle;
    table["gvirtusDriverCopy"] = gvirtusDriverCopy;
}
