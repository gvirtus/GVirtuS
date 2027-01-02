/** Hand-written part of the CUDA driver client. */
#include "cuda_client.h"
#include <dlfcn.h>
#include <gvirtus/frontend/Caches.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/HostFunctions.h>
#include <gvirtus/frontend/HostMemory.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "gvirtus_images.h"

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;
using gvirtus::frontend::Frontend;
namespace host_memory = gvirtus::frontend::host_memory;
namespace graph_memory = gvirtus::frontend::graph_memory;
using graph_memory::Links;
using gvirtus::images::describe;
using gvirtus::images::Image;
using gvirtus::images::read_file;
using Options = gvirtus::images::Options<CUjit_option>;

using namespace gvirtus::cuda;

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{801, 999, 999};
void *pointer_of(CUdeviceptr p) { return reinterpret_cast<void *>(p); }
}
namespace gvirtus::cuda {
CUresult status(Call &call) { return static_cast<CUresult>(call.Status(kErrors)); }
CUresult settled(Call &call) { return static_cast<CUresult>(call.DriverStatus(kErrors)); }
}  // namespace gvirtus::cuda

namespace {
CUresult load_module(CUmodule *module, Image image, Options options) {
    if (module == nullptr || image.data == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("gvirtusModuleLoad");
    call.InOut(module, sizeof(*module));
    call.In(image.data, image.size);
    options.Send(call);
    call.Invoke();
    return status(call);
}
}  // namespace

OVERRIDE(CUresult, cuModuleLoadData, CUmodule *module, const void *image) {
    return load_module(module, describe(image), {0, nullptr, nullptr});
}
OVERRIDE(CUresult, cuModuleLoadDataEx, CUmodule *module, const void *image, unsigned count, CUjit_option *options,
         void **values) {
    return load_module(module, describe(image), {count, options, values});
}
OVERRIDE(CUresult, cuModuleLoadFatBinary, CUmodule *module, const void *image) {
    return load_module(module, describe(image), {0, nullptr, nullptr});
}
OVERRIDE(CUresult, cuModuleLoad, CUmodule *module, const char *path) {
    std::string content;
    if (path == nullptr || !read_file(path, content)) return CUDA_ERROR_FILE_NOT_FOUND;
    return load_module(module, {content.c_str(), content.size() + 1}, {0, nullptr, nullptr});
}

namespace {
CUresult load_library(CUlibrary *library, Image image, Options options, CUlibraryOption *libraryOptions, void **values,
                      unsigned count) {
    if (library == nullptr || image.data == nullptr) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned i = 0; i < count; i++)
        if (libraryOptions[i] == CU_LIBRARY_HOST_UNIVERSAL_FUNCTION_AND_DATA_TABLE) return CUDA_ERROR_NOT_SUPPORTED;
    Call call("gvirtusLibraryLoad");
    call.InOut(library, sizeof(*library));
    call.In(image.data, image.size);
    options.Send(call);
    call.Value<unsigned>(count);
    call.In(libraryOptions, count * sizeof(*libraryOptions));
    call.In(values, count * sizeof(*values));
    call.Invoke();
    return status(call);
}
}  // namespace
OVERRIDE(CUresult, cuLibraryLoadData, CUlibrary *library, const void *code, CUjit_option *options, void **values,
         unsigned count, CUlibraryOption *libraryOptions, void **libraryValues, unsigned libraryCount) {
    return load_library(library, describe(code), {count, options, values}, libraryOptions, libraryValues, libraryCount);
}
OVERRIDE(CUresult, cuLibraryLoadFromFile, CUlibrary *library, const char *path, CUjit_option *options, void **values,
         unsigned count, CUlibraryOption *libraryOptions, void **libraryValues, unsigned libraryCount) {
    std::string content;
    if (path == nullptr || !read_file(path, content)) return CUDA_ERROR_FILE_NOT_FOUND;
    return load_library(library, {content.c_str(), content.size() + 1}, {count, options, values}, libraryOptions,
                        libraryValues, libraryCount);
}

// Linker: the logs passed at creation are filled by the following steps.
namespace {
struct Link {
    Options options;
    std::string output;
};
std::mutex links_mutex;
std::unordered_map<CUlinkState, std::shared_ptr<Link>> links;
std::shared_ptr<Link> find_link(CUlinkState state) {
    std::lock_guard<std::mutex> lock(links_mutex);
    auto it = links.find(state);
    return it == links.end() ? nullptr : it->second;
}
CUresult link_add(CUlinkState state, CUjitInputType type, const void *data, size_t size, const char *name,
                  Options options) {
    const auto link = find_link(state);
    if (link == nullptr) return CUDA_ERROR_INVALID_HANDLE;
    Call call("gvirtusLinkAdd");
    call.Value(state);
    call.Value(type);
    call.In(data, size);
    call.String(name);
    options.Send(call);
    link->options.SendLogs(call);
    call.Invoke();
    return status(call);
}
}  // namespace
OVERRIDE(CUresult, cuLinkCreate_v2, unsigned count, CUjit_option *options, void **values, CUlinkState *state) {
    if (state == nullptr) return CUDA_ERROR_INVALID_VALUE;
    auto link = std::make_shared<Link>(Link{{count, options, values}, {}});
    Call call("gvirtusLinkCreate");
    call.InOut(state, sizeof(*state));
    link->options.Send(call);
    call.Invoke();
    const CUresult result = status(call);
    if (result == CUDA_SUCCESS) {
        std::lock_guard<std::mutex> lock(links_mutex);
        links[*state] = link;
    }
    return result;
}
OVERRIDE(CUresult, cuLinkAddData_v2, CUlinkState state, CUjitInputType type, void *data, size_t size, const char *name,
         unsigned count, CUjit_option *options, void **values) {
    return link_add(state, type, data, size, name, {count, options, values});
}
OVERRIDE(CUresult, cuLinkAddFile_v2, CUlinkState state, CUjitInputType type, const char *path, unsigned count,
         CUjit_option *options, void **values) {
    std::string content;
    if (path == nullptr || !read_file(path, content)) return CUDA_ERROR_FILE_NOT_FOUND;
    if (type == CU_JIT_INPUT_PTX) content.push_back('\0');
    return link_add(state, type, content.data(), content.size(), path, {count, options, values});
}
OVERRIDE(CUresult, cuLinkComplete, CUlinkState state, void **cubin, size_t *size) {
    const auto link = find_link(state);
    if (link == nullptr) return CUDA_ERROR_INVALID_HANDLE;
    std::uint64_t length = 0;
    {
        Call call("gvirtusLinkComplete");
        call.Value(state);
        call.InOut(&length, sizeof(length));
        link->options.SendLogs(call);
        call.Invoke();
        const CUresult result = status(call);
        if (result != CUDA_SUCCESS) return result;
    }
    link->output.resize(length);
    Call call("gvirtusLinkOutput");
    call.Value(state);
    call.Out(&link->output[0], length);
    call.Invoke();
    if (cubin != nullptr) *cubin = &link->output[0];
    if (size != nullptr) *size = length;
    return status(call);
}
OVERRIDE(CUresult, cuLinkDestroy, CUlinkState state) {
    {
        std::lock_guard<std::mutex> lock(links_mutex);
        links.erase(state);
    }
    Call call("cuLinkDestroy");
    call.Value(state);
    call.Invoke();
    return status(call);
}

// ---------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------
namespace {
std::shared_mutex layouts_mutex;
std::unordered_map<CUfunction, std::shared_ptr<const Layout>> layouts;

}  // namespace
namespace gvirtus::cuda {
std::shared_ptr<const Layout> layout_of(CUfunction function, CUresult &error) {
    error = CUDA_SUCCESS;
    {
        std::shared_lock<std::shared_mutex> lock(layouts_mutex);
        auto it = layouts.find(function);
        if (it != layouts.end()) return it->second;
    }
    constexpr std::uint32_t kCapacity = 1100;
    std::vector<std::uint32_t> table(2 * kCapacity);
    std::uint32_t count = kCapacity;
    Call call("gvirtusFunctionParameters");
    call.Value(function);
    call.InOut(&count, sizeof(count));
    call.Out(table.data(), table.size() * sizeof(table[0]));
    call.Invoke();
    error = status(call);
    if (error != CUDA_SUCCESS) return nullptr;
    auto layout = std::make_shared<Layout>();
    for (std::uint32_t i = 0; i < count; i++) {
        layout->offsets.push_back(table[2 * i]);
        layout->sizes.push_back(table[2 * i + 1]);
        layout->total = std::max<size_t>(layout->total, table[2 * i] + table[2 * i + 1]);
    }
    std::unique_lock<std::shared_mutex> lock(layouts_mutex);
    return layouts[function] = layout;
}
}  // namespace gvirtus::cuda
namespace {
/** Appends the parameters, given one by one or already packed by the caller. */
CUresult pack(Call &call, const Layout *layout, void **params, void **extra) {
    if (layout != nullptr && (params != nullptr || extra == nullptr)) {
        call.Value<std::uint64_t>(layout->total);
        char *destination = call.Bytes(layout->total);
        for (size_t i = 0; i < layout->sizes.size(); i++)
            memcpy(destination + layout->offsets[i], params[i], layout->sizes[i]);
        if (!host_memory::Reachable(destination, layout->offsets, layout->sizes))
            return call.Refuse("a kernel with memory of a GPU of another server"), CUDA_SUCCESS;
        host_memory::TranslateParameters(destination, layout->offsets, layout->sizes);
        return CUDA_SUCCESS;
    }
    const void *buffer = nullptr;
    size_t size = 0;
    for (; extra != nullptr && *extra != CU_LAUNCH_PARAM_END; extra += 2) {
        if (*extra == CU_LAUNCH_PARAM_BUFFER_POINTER)
            buffer = extra[1];
        else if (*extra == CU_LAUNCH_PARAM_BUFFER_SIZE)
            size = *static_cast<size_t *>(extra[1]);
        else
            return CUDA_ERROR_INVALID_VALUE;
    }
    call.Value<std::uint64_t>(size);
    if (size > 0) {
        char *destination = call.Bytes(size);
        memcpy(destination, buffer, size);
        // Packed as the layout says: with it, the pointers among them can be told from the rest.
        if (layout != nullptr && layout->total <= size) {
            if (!host_memory::Reachable(destination, layout->offsets, layout->sizes))
                return call.Refuse("a kernel with memory of a GPU of another server"), CUDA_SUCCESS;
            host_memory::TranslateParameters(destination, layout->offsets, layout->sizes);
        } else
            host_memory::TranslateParameters(destination, size);
    }
    return CUDA_SUCCESS;
}

CUresult launch(int mode, const CUlaunchConfig &config, CUfunction function, void **params, void **extra) {
    std::shared_ptr<const Layout> layout;
    if (params != nullptr) {
        CUresult error;
        layout = layout_of(function, error);
        if (layout == nullptr) return error;
    } else if (extra != nullptr && (AddressSpace::HasPinned() || servers::Several())) {
        CUresult error;
        layout = layout_of(function, error);  // only to find the pointers: without it none is replaced
    }
    Call call("gvirtusDriverLaunch");
    call.Value<int>(mode);
    call.Value(function);
    call.Near(config.hStream);
    call.Value(config);
    call.In(config.attrs, config.numAttrs * sizeof(CUlaunchAttribute));
    const CUresult error = pack(call, layout.get(), params, extra);
    if (error != CUDA_SUCCESS) return error;
    call.Post();
    return settled(call);
}
}  // namespace
namespace {
/** operation 0: add, 1: change a node, 2: change a node of an executable graph */
CUresult kernel_node(int operation, CUgraphNode *node, void *graph, const CUgraphNode *dependencies, size_t count,
                     const CUDA_KERNEL_NODE_PARAMS_v2 &params) {
    std::shared_ptr<const Layout> layout;
    if (params.kernelParams != nullptr) {
        CUresult error;
        layout = layout_of(params.func != nullptr ? params.func : reinterpret_cast<CUfunction>(params.kern), error);
        if (layout == nullptr) return error;
    }
    Call call("gvirtusDriverKernelNode");
    if (operation != 0 && node != nullptr) call.Near(*node);
    call.Value<int>(operation);
    call.InOut(node, sizeof(*node));
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value<std::uint64_t>(count);
    call.Value(params);
    const CUresult error = pack(call, layout.get(), params.kernelParams, params.extra);
    if (error != CUDA_SUCCESS) return error;
    call.Invoke();
    return status(call);
}
CUDA_KERNEL_NODE_PARAMS_v2 extended(const CUDA_KERNEL_NODE_PARAMS_v1 *p) {
    CUDA_KERNEL_NODE_PARAMS_v2 result{};
    memcpy(&result, p, sizeof(*p));  // the second version only has more fields at the end
    return result;
}

CUresult clusters(const char *routine, int *value, CUfunction function, const CUlaunchConfig *config) {
    if (value == nullptr || config == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call(routine);
    call.InOut(value, sizeof(*value));
    call.Value(function);
    call.Value(*config);
    call.In(config->attrs, config->numAttrs * sizeof(CUlaunchAttribute));
    call.Invoke();
    return status(call);
}
}  // namespace
OVERRIDE(CUresult, cuGraphAddKernelNode_v2, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         size_t count, const CUDA_KERNEL_NODE_PARAMS_v2 *p) {
    return p == nullptr || node == nullptr ? CUDA_ERROR_INVALID_VALUE
                                           : kernel_node(0, node, graph, dependencies, count, *p);
}
OVERRIDE(CUresult, cuGraphAddKernelNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         size_t count, const CUDA_KERNEL_NODE_PARAMS_v1 *p) {
    return p == nullptr || node == nullptr ? CUDA_ERROR_INVALID_VALUE
                                           : kernel_node(0, node, graph, dependencies, count, extended(p));
}
OVERRIDE(CUresult, cuGraphKernelNodeSetParams_v2, CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS_v2 *p) {
    return p == nullptr ? CUDA_ERROR_INVALID_VALUE : kernel_node(1, &node, nullptr, nullptr, 0, *p);
}
OVERRIDE(CUresult, cuGraphKernelNodeSetParams, CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS_v1 *p) {
    return p == nullptr ? CUDA_ERROR_INVALID_VALUE : kernel_node(1, &node, nullptr, nullptr, 0, extended(p));
}
OVERRIDE(CUresult, cuGraphExecKernelNodeSetParams_v2, CUgraphExec exec, CUgraphNode node,
         const CUDA_KERNEL_NODE_PARAMS_v2 *p) {
    return p == nullptr ? CUDA_ERROR_INVALID_VALUE : kernel_node(2, &node, exec, nullptr, 0, *p);
}
OVERRIDE(CUresult, cuGraphExecKernelNodeSetParams, CUgraphExec exec, CUgraphNode node,
         const CUDA_KERNEL_NODE_PARAMS_v1 *p) {
    return p == nullptr ? CUDA_ERROR_INVALID_VALUE : kernel_node(2, &node, exec, nullptr, 0, extended(p));
}
namespace gvirtus::cuda {
std::vector<CUstreamBatchMemOpParams> on_the_device(const CUstreamBatchMemOpParams *list, size_t count) {
    std::vector<CUstreamBatchMemOpParams> result(list, list == nullptr ? list : list + count);
    for (auto &op : result) switch (op.operation) {
            case CU_STREAM_MEM_OP_WAIT_VALUE_32:
            case CU_STREAM_MEM_OP_WAIT_VALUE_64:
            case CU_STREAM_MEM_OP_WRITE_VALUE_32:
            case CU_STREAM_MEM_OP_WRITE_VALUE_64:
                op.waitValue.address = Call::DeviceAddress(op.waitValue.address);  // the first fields are the same
                break;
#if CUDA_VERSION >= 13000
            case CU_STREAM_MEM_OP_ATOMIC_REDUCTION:
                op.atomicReduction.address = Call::DeviceAddress(op.atomicReduction.address);
                break;
#endif
            default: break;
        }
    return result;
}
/** The handles of a graph are the same for the runtime, whose part of the server has a queue of host functions. */
CUresult host_node(int operation, CUgraphNode *node, void *graph, const CUgraphNode *dependencies, size_t count,
                   CUhostFn function, void *data) {
    if (function == nullptr) return CUDA_ERROR_INVALID_VALUE;
    Call call("gvirtusHostNode");
    if (operation != 0 && node != nullptr) call.Near(*node);
    call.Value<int>(operation);
    call.InOut(node, sizeof(*node));
    call.Opaque(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.Value<std::uint64_t>(count);
    call.Opaque(graph_memory::Publish(function, data));
    call.Invoke();
    return status(call);
}
}  // namespace gvirtus::cuda
#ifdef GVIRTUS_HAS_cuGraphAddNode
namespace {
/** A node of any type. Operations as above, 3 is the second version of 1; edges: the version that takes edge data. */
CUresult any_node(int operation, int edges, CUgraphNode *node, void *graph, const CUgraphNode *dependencies,
                  const void *edge_data, size_t count, CUgraphNodeParams *params) {
    if (params == nullptr || node == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const servers::Scope scope(servers::Of(graph != nullptr ? graph : *node));
    CUgraphNodeParams p = *params;
    std::shared_ptr<const Layout> layout;
    std::vector<CUgraph> bodies;
    std::vector<CUstreamBatchMemOpParams> batch;
    Links links;
    CUresult error = CUDA_SUCCESS;
#if CUDA_VERSION >= 13050
    std::vector<void *> targets, sources;
    std::vector<CUDA_FABRIC_COPY_BATCH_OP> fabric;
#endif

    Call call("gvirtusDriverNode");
    call.Value<int>(operation);
    call.Value<int>(edges);
    call.InOut(node, sizeof(*node));
    call.Value(graph);
    call.In(dependencies, count * sizeof(*dependencies));
    call.In(edge_data, count * 8);
    call.Value<std::uint64_t>(count);
    switch (p.type) {
        case CU_GRAPH_NODE_TYPE_KERNEL:
            if (p.kernel.kernelParams != nullptr) {
                layout = layout_of(p.kernel.func != nullptr ? p.kernel.func : reinterpret_cast<CUfunction>(p.kernel.kern), error);
                if (layout == nullptr) return error;
            }
            break;
        case CU_GRAPH_NODE_TYPE_MEMSET: p.memset.dst = Call::DeviceAddress(p.memset.dst); break;
        case CU_GRAPH_NODE_TYPE_MEMCPY: p.memcpy.copyParams = graph_copy(p.memcpy.copyParams, links, error); break;
#if CUDA_VERSION >= 13050
        case CU_GRAPH_NODE_TYPE_MEMCPY_BATCH: {
            const auto &list = p.memcpyBatch;
            if (list.count > 0 && (list.dsts == nullptr || list.srcs == nullptr || list.sizes == nullptr))
                return CUDA_ERROR_INVALID_VALUE;
            for (size_t i = 0; i < list.count; i++) {
                targets.push_back(graph_address(pointer_of(list.dsts[i]), list.sizes[i], true, links, error));
                sources.push_back(graph_address(pointer_of(list.srcs[i]), list.sizes[i], false, links, error));
            }
            break;
        }
        case CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH:
            if (p.fabricCpyBatch.opList != nullptr)
                fabric.assign(p.fabricCpyBatch.opList, p.fabricCpyBatch.opList + p.fabricCpyBatch.numOps);
            for (auto &one : fabric)
                for (auto *operand : {&one.src, &one.dst})
                    if (operand->type == CU_FABRIC_COPY_OPERAND_TYPE_POINTER) {
                        auto &address = operand->op.ptr.ptr;
                        if (is_host(address) && Call::DeviceAddress(address) == address)
                            call.Refuse("a copy over a fabric of memory of the client");
                        address = Call::DeviceAddress(address);
                    }
            break;
#endif
        case CU_GRAPH_NODE_TYPE_HOST:
            return host_node(operation == 3 ? 1 : operation, node, graph, dependencies, count, p.host.fn,
                             p.host.userData);
        case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL:
            if (p.extSemSignal.numExtSems > 0) call.Refuse("an external semaphore in a graph");
            break;
        case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT:
            if (p.extSemWait.numExtSems > 0) call.Refuse("an external semaphore in a graph");
            break;
        case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: batch = on_the_device(p.memOp.paramArray, p.memOp.count); break;
        default:
            // Newer types, not in every header, hold arrays with addresses of the client.
            if (static_cast<int>(p.type) > 13) call.Refuse("this type of node in a graph");
            break;
    }
    if (error != CUDA_SUCCESS) return error;
    if (p.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) p.alloc.poolProps.location = call.AtPlace(p.alloc.poolProps.location);
    call.InOut(&p, sizeof(p));
    if (p.type == CU_GRAPH_NODE_TYPE_KERNEL) {
        error = pack(call, layout.get(), p.kernel.kernelParams, p.kernel.extra);
        if (error != CUDA_SUCCESS) return error;
    } else if (p.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
        call.Places(p.alloc.accessDescs, p.alloc.accessDescCount * sizeof(*p.alloc.accessDescs));
    } else if (p.type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
        call.In(batch.data(), batch.size() * sizeof(batch[0]));
    }
#if CUDA_VERSION >= 12030
    else if (p.type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
        bodies.resize(p.conditional.size);
        call.Out(bodies.data(), bodies.size() * sizeof(bodies[0]));
    }
#endif
#if CUDA_VERSION >= 13050
    else if (p.type == CU_GRAPH_NODE_TYPE_MEMCPY_BATCH) {
        const auto &list = p.memcpyBatch;
        call.In(targets.data(), targets.size() * sizeof(targets[0]));
        call.In(sources.data(), sources.size() * sizeof(sources[0]));
        call.In(list.sizes, list.count * sizeof(*list.sizes));
        call.In(list.attrs, list.numAttrs * sizeof(*list.attrs));
        call.In(list.attrsIdxs, list.numAttrs * sizeof(*list.attrsIdxs));
    } else if (p.type == CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH) {
        call.In(fabric.data(), fabric.size() * sizeof(fabric[0]));
    }
#endif
    call.Invoke();
    error = status(call);
    if (error != CUDA_SUCCESS) return error;
    if (p.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
        params->alloc.dptr = p.alloc.dptr;
        AddressSpace::Add(reinterpret_cast<void *>(p.alloc.dptr), p.alloc.bytesize, AddressSpace::Kind::Device);
    }
#if CUDA_VERSION >= 12030
    else if (p.type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
        params->conditional.phGraph_out = (new std::vector<CUgraph>(bodies))->data();  // valid as long as the node
        for (const auto body : bodies) graph_memory::Contain(graph, body);
    }
#endif
    if (p.type == CU_GRAPH_NODE_TYPE_GRAPH) {
#if CUDA_VERSION >= 12090
        if (params->graph.ownership == CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE) {
            graph_memory::Contain(graph, params->graph.graph);
            return error;
        }
#endif
        graph_memory::Inherit(graph, params->graph.graph, *node);
    } else if (operation == 2) {
        graph_memory::AttachExecutable(graph, *node, std::move(links));
    } else {
        graph_memory::Attach(graph, *node, std::move(links));
    }
    return error;
}
}  // namespace
OVERRIDE(CUresult, cuGraphAddNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies, size_t count,
         CUgraphNodeParams *p) {
    return any_node(0, 0, node, graph, dependencies, nullptr, count, p);
}
#ifdef GVIRTUS_HAS_cuGraphAddNode_v2
OVERRIDE(CUresult, cuGraphAddNode_v2, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         const CUgraphEdgeData *edges, size_t count, CUgraphNodeParams *p) {
    return any_node(0, 1, node, graph, dependencies, edges, count, p);
}
#endif
#ifdef GVIRTUS_HAS_cuGraphAddNode_v3
OVERRIDE(CUresult, cuGraphAddNode_v3, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         const CUgraphEdgeData *edges, size_t count, CUgraphNodeParams *p) {
    return any_node(0, 2, node, graph, dependencies, edges, count, p);
}
OVERRIDE(CUresult, cuGraphNodeSetParams_v2, CUgraphNode node, CUgraphNodeParams *p) {
    return any_node(3, 0, &node, nullptr, nullptr, nullptr, 0, p);
}
#endif
OVERRIDE(CUresult, cuGraphNodeSetParams, CUgraphNode node, CUgraphNodeParams *p) {
    return any_node(1, 0, &node, nullptr, nullptr, nullptr, 0, p);
}
OVERRIDE(CUresult, cuGraphExecNodeSetParams, CUgraphExec exec, CUgraphNode node, CUgraphNodeParams *p) {
    return any_node(2, 0, &node, exec, nullptr, nullptr, 0, p);
}
OVERRIDE(CUresult, cuGraphAddMemAllocNode, CUgraphNode *node, CUgraph graph, const CUgraphNode *dependencies,
         size_t count, CUDA_MEM_ALLOC_NODE_PARAMS *p) {
    if (p == nullptr) return CUDA_ERROR_INVALID_VALUE;
    CUgraphNodeParams any{};
    any.type = CU_GRAPH_NODE_TYPE_MEM_ALLOC;
    static_assert(sizeof(any.alloc) == sizeof(*p), "same structure");
    memcpy(&any.alloc, p, sizeof(*p));
    const CUresult error = any_node(0, 0, node, graph, dependencies, nullptr, count, &any);
    if (error == CUDA_SUCCESS) p->dptr = any.alloc.dptr;
    return error;
}
#endif
OVERRIDE(CUresult, cuOccupancyMaxActiveClusters, int *value, CUfunction function, const CUlaunchConfig *config) {
    return clusters("cuOccupancyMaxActiveClusters", value, function, config);
}
OVERRIDE(CUresult, cuOccupancyMaxPotentialClusterSize, int *value, CUfunction function, const CUlaunchConfig *config) {
    return clusters("cuOccupancyMaxPotentialClusterSize", value, function, config);
}
/** The search of the driver, done here since the function that gives the size of the shared memory is here. */
OVERRIDE(CUresult, cuOccupancyMaxPotentialBlockSizeWithFlags, int *grid, int *block, CUfunction function,
         CUoccupancyB2DSize shared_of, size_t shared, int limit, unsigned flags) {
    if (block == nullptr || grid == nullptr || function == nullptr) return CUDA_ERROR_INVALID_VALUE;
    CUdevice device = 0;
    int per_processor = 0, per_block = 0, processors = 0, warp = 0, of_function = 0;
    CUresult error = cuCtxGetDevice(&device);
    const std::pair<CUdevice_attribute, int *> wanted[] = {
        {CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, &per_processor},
        {CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, &per_block},
        {CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, &processors},
        {CU_DEVICE_ATTRIBUTE_WARP_SIZE, &warp}};
    for (const auto &w : wanted)
        if (error == CUDA_SUCCESS) error = cuDeviceGetAttribute(w.second, w.first, device);
    if (error == CUDA_SUCCESS)
        error = cuFuncGetAttribute(&of_function, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function);
    if (error != CUDA_SUCCESS) return error;
    limit = std::min({limit == 0 ? per_block : limit, per_block, of_function});
    int best = 0, best_block = 0, best_count = 0;
    for (int size = (limit + warp - 1) / warp * warp; size > 0 && best < per_processor; size -= warp) {
        const int threads = std::min(size, limit);
        int count = 0;
        error = cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            &count, function, threads, shared_of != nullptr ? shared_of(threads) : shared, flags);
        if (error != CUDA_SUCCESS) return error;
        if (threads * count > best) best = threads * count, best_block = threads, best_count = count;
    }
    *block = best_block, *grid = best_count * processors;
    return CUDA_SUCCESS;
}
OVERRIDE(CUresult, cuOccupancyMaxPotentialBlockSize, int *grid, int *block, CUfunction function,
         CUoccupancyB2DSize shared_of, size_t shared, int limit) {
    return cuOccupancyMaxPotentialBlockSizeWithFlags(grid, block, function, shared_of, shared, limit, 0);
}
OVERRIDE(CUresult, cuLaunchCooperativeKernelMultiDevice, CUDA_LAUNCH_PARAMS *list, unsigned count, unsigned flags) {
    if (list == nullptr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    Call call("gvirtusLaunchTogether");
    call.Value(count);
    call.Value(flags);
    for (unsigned i = 0; i < count; i++) {
        CUresult error = CUDA_SUCCESS;
        const auto layout = layout_of(list[i].function, error);
        if (layout == nullptr) return error;
        if (list[i].kernelParams == nullptr && !layout->sizes.empty()) return CUDA_ERROR_INVALID_VALUE;
        call.Near(list[i].hStream);
        call.Value(list[i]);
        call.In(layout->offsets.data(), layout->offsets.size() * sizeof(layout->offsets[0]));
        error = pack(call, layout.get(), list[i].kernelParams, nullptr);
        if (error != CUDA_SUCCESS) return error;
    }
    call.Invoke();
    return settled(call);
}
OVERRIDE(CUresult, cuMemRangeGetAttributes, void **data, size_t *sizes, CUmem_range_attribute *attributes, size_t count,
         CUdeviceptr pointer, size_t size) {
    if (data == nullptr || sizes == nullptr || attributes == nullptr) return CUDA_ERROR_INVALID_VALUE;
    size_t total = 0;
    for (size_t i = 0; i < count; i++) total += sizes[i];
    std::vector<char> all(total);
    // Of the runtime: the numbers of the attributes are the same.
    Call call("gvirtusMemRangeAttributes");
    call.Value<std::uint64_t>(count);
    call.In(sizes, count * sizeof(*sizes));
    call.In(attributes, count * sizeof(*attributes));
    call.Opaque(reinterpret_cast<const void *>(pointer));
    call.Value<std::uint64_t>(size);
    call.Out(all.data(), total);
    call.Invoke();
    const CUresult error = status(call);
    const char *source = all.data();
    for (size_t i = 0; error == CUDA_SUCCESS && i < count; source += sizes[i++]) {
        memcpy(data[i], source, sizes[i]);
        servers::GlobalAttribute(data[i], sizes[i], static_cast<int>(attributes[i]));
    }
    return error;
}

#define LAUNCH_PARAMETERS                                                                                        \
    CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared, \
        CUstream stream, void **params
OVERRIDE(CUresult, cuLaunchKernel, LAUNCH_PARAMETERS, void **extra) {
    return launch(0, {gx, gy, gz, bx, by, bz, shared, stream, nullptr, 0}, f, params, extra);
}
OVERRIDE(CUresult, cuLaunchKernel_ptsz, LAUNCH_PARAMETERS, void **extra) {
    return launch(1, {gx, gy, gz, bx, by, bz, shared, stream, nullptr, 0}, f, params, extra);
}
OVERRIDE(CUresult, cuLaunchKernelEx, const CUlaunchConfig *config, CUfunction f, void **params, void **extra) {
    return config == nullptr ? CUDA_ERROR_INVALID_VALUE : launch(2, *config, f, params, extra);
}
OVERRIDE(CUresult, cuLaunchKernelEx_ptsz, const CUlaunchConfig *config, CUfunction f, void **params, void **extra) {
    return config == nullptr ? CUDA_ERROR_INVALID_VALUE : launch(3, *config, f, params, extra);
}
OVERRIDE(CUresult, cuLaunchCooperativeKernel, LAUNCH_PARAMETERS) {
    return launch(4, {gx, gy, gz, bx, by, bz, shared, stream, nullptr, 0}, f, params, nullptr);
}
OVERRIDE(CUresult, cuLaunchCooperativeKernel_ptsz, LAUNCH_PARAMETERS) {
    return launch(5, {gx, gy, gz, bx, by, bz, shared, stream, nullptr, 0}, f, params, nullptr);
}
OVERRIDE(CUresult, cuModuleUnload, CUmodule module) {
    {
        std::unique_lock<std::shared_mutex> lock(layouts_mutex);
        layouts.clear();  // function handles can be reused
    }
    Call call("cuModuleUnload");
    call.Value(module);
    call.Invoke();
    return status(call);
}

// ---------------------------------------------------------------------------
// Context cache: frameworks select and query the context around every call.
// ---------------------------------------------------------------------------
OVERRIDE(CUresult, cuCtxSetCurrent, CUcontext context) {
    if (Frontend::CurrentContext() == context) return CUDA_SUCCESS;
    Call call("cuCtxSetCurrent");
    call.Value(context);
    call.Invoke();
    const CUresult result = status(call);
    Frontend::ForgetCurrent();
    if (result == CUDA_SUCCESS) servers::Follow(), Frontend::CurrentContext() = context;
    return result;
}
OVERRIDE(CUresult, cuCtxGetCurrent, CUcontext *context) {
    if (context == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (Frontend::CurrentContext() != Frontend::UnknownContext()) {
        *context = static_cast<CUcontext>(Frontend::CurrentContext());
        return CUDA_SUCCESS;
    }
    Call call("cuCtxGetCurrent");
    call.InOut(context, sizeof(*context));
    call.Invoke();
    const CUresult result = status(call);
    // A null context may become current behind our back, when the runtime starts.
    if (result == CUDA_SUCCESS && *context != nullptr) Frontend::CurrentContext() = *context;
    return result;
}

// UCX puts a context on the stack and takes it away for each message that it prepares. Neither can fail, nor has an
// unknown result, if the context was already in use and nothing that may end one was called since.
OVERRIDE(CUresult, cuCtxPushCurrent_v2, CUcontext context) {
    namespace caches = gvirtus::frontend::caches;
    const std::uint64_t moment = caches::Moment();
    const bool good = context != nullptr && caches::GoodContext(context);
    Call call("cuCtxPushCurrent_v2");
    call.Value(context);
    if (good)
        call.Post();
    else
        call.Invoke();
    const CUresult result = status(call);
    if (result != CUDA_SUCCESS) return result;
    if (!good) caches::RememberContext(context, moment);
    auto &covered = Frontend::CoveredContexts();
    if (covered.count == covered.kMost) {
        for (int i = 1; i < covered.kMost; i++) covered.contexts[i - 1] = covered.contexts[i];
        covered.count--;
    }
    covered.contexts[covered.count++] = Frontend::CurrentContext();
    servers::Pushed();
    Frontend::CurrentDevice() = -1;
    Frontend::CurrentContext() = context;
    return result;
}
OVERRIDE(CUresult, cuCtxPopCurrent_v2, CUcontext *context) {
    auto &covered = Frontend::CoveredContexts();
    void *const current = Frontend::CurrentContext();
    const bool known = covered.count > 0 && current != nullptr && current != Frontend::UnknownContext() &&
                       gvirtus::frontend::caches::GoodContext(current);
    Call call("cuCtxPopCurrent_v2");
    call.InOut(known ? nullptr : context, sizeof(*context));
    if (known)
        call.Post();
    else
        call.Invoke();
    const CUresult result = status(call);
    if (result == CUDA_SUCCESS) servers::Popped();
    if (!known) {
        Frontend::ForgetCurrent();
        return result;
    }
    if (result != CUDA_SUCCESS) return result;
    if (context != nullptr) *context = static_cast<CUcontext>(current);
    Frontend::CurrentDevice() = -1;
    Frontend::CurrentContext() = covered.contexts[--covered.count];
    return result;
}
OVERRIDE(CUresult, cuCtxSetFlags, unsigned flags) {
    namespace caches = gvirtus::frontend::caches;
    void *const current = Frontend::CurrentContext();
    // Contexts of two servers can have the same value.
    const bool known = current != nullptr && current != Frontend::UnknownContext() && !servers::Several();
    unsigned set = 0;
    if (known && caches::ContextFlags(current, &set) && set == flags) return CUDA_SUCCESS;
    const std::uint64_t moment = caches::Moment();
    Call call("cuCtxSetFlags");
    call.Value(flags);
    call.Invoke();
    const CUresult result = status(call);
    caches::ForgetPrimaryContexts();
    if (result == CUDA_SUCCESS && known) caches::RememberContextFlags(current, flags, moment);
    return result;
}
OVERRIDE(CUresult, cuDeviceGetAttribute, int *value, CUdevice_attribute attribute, CUdevice device) {
    namespace caches = gvirtus::frontend::caches;
    if (value != nullptr && caches::DeviceAttribute(device, attribute, value)) return CUDA_SUCCESS;
    Call call("cuDeviceGetAttribute");
    call.InOut(value, sizeof(*value));
    call.Value(attribute);
    call.Device(device);
    call.Invoke();
    const CUresult result = status(call);
    if (result != CUDA_SUCCESS || value == nullptr) return result;
    gvirtus::frontend::HideSharedMemory(value, static_cast<int>(attribute));
    caches::RememberDeviceAttribute(device, attribute, *value);
    return result;
}

// Frameworks ask whether the primary context is active around every launch, PyTorch about three times. Once
// active, it stays so until this process releases, resets or changes it: the generated wrappers of those
// functions, and cudaDeviceReset, forget what is kept here.
OVERRIDE(CUresult, cuDevicePrimaryCtxGetState, CUdevice device, unsigned *flags, int *active) {
    if (flags != nullptr && active != nullptr && gvirtus::frontend::caches::ActivePrimaryContext(device, flags)) {
        *active = 1;
        return CUDA_SUCCESS;
    }
    Call call("cuDevicePrimaryCtxGetState");
    call.Device(device);
    call.InOut(flags, sizeof(*flags));
    call.InOut(active, sizeof(*active));
    call.Invoke();
    const CUresult result = status(call);
    if (result == CUDA_SUCCESS && flags != nullptr && active != nullptr && *active != 0)
        gvirtus::frontend::caches::RememberActivePrimaryContext(device, *flags);
    return result;
}

#ifdef GVIRTUS_HAS_cuCtxCreate_v4
OVERRIDE(CUresult, cuCtxCreate_v4, CUcontext *context, CUctxCreateParams *params, unsigned flags, CUdevice device) {
    if (params != nullptr && params->cigParams != nullptr) return CUDA_ERROR_NOT_SUPPORTED;  // Direct3D
    return cuCtxCreate_v3(context, params == nullptr ? nullptr : params->execAffinityParams,
                          params == nullptr ? 0 : params->numExecAffinityParams, flags, device);
}
#endif

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------
OVERRIDE(CUresult, cuModuleGetGlobal_v2, CUdeviceptr *address, size_t *size, CUmodule module, const char *name) {
    CUdeviceptr found = 0;
    size_t extent = 0;
    Call call("cuModuleGetGlobal_v2");
    call.InOut(&found, sizeof(found));
    call.InOut(&extent, sizeof(extent));
    call.Value(module);
    call.String(name);
    call.Invoke();
    const CUresult result = status(call);
    if (result == CUDA_ERROR_NOT_FOUND || result == CUDA_SUCCESS) {
        if (address != nullptr) *address = found;
        if (size != nullptr) *size = extent;
    }
    if (result != CUDA_SUCCESS) return result;
    void *pointer = reinterpret_cast<void *>(found);
    if (AddressSpace::Find(pointer)) return result;
    std::uint64_t managed = 0;
    Call query("cuPointerGetAttribute");
    query.InOut(&managed, sizeof(managed));
    query.Value(CU_POINTER_ATTRIBUTE_IS_MANAGED);
    query.Value(found);
    query.Invoke();
    if (status(query) == CUDA_SUCCESS && (managed & 0xff) != 0) {
        host_memory::EnableCoherence();
        if (!gvirtus::frontend::ManagedMemory::Map(pointer, extent, true))
            Frontend::Warn(std::string(name) + ": the address of this managed variable is in use by the client");
        AddressSpace::Add(pointer, extent, AddressSpace::Kind::Managed);
    } else {
        AddressSpace::Add(pointer, extent, AddressSpace::Kind::Device);
    }
    return result;
}

namespace {
CUresult result(int code) { return static_cast<CUresult>(code); }
}  // namespace
namespace gvirtus::cuda {
bool is_host(CUdeviceptr p) {
    AddressSpace::Range range;
    return !AddressSpace::Find(pointer_of(p), &range) ||
           (range.kind == AddressSpace::Kind::PinnedHost &&
            (range.remote == 0 || (servers::Several() && range.server != servers::Current())));
}
}  // namespace gvirtus::cuda
OVERRIDE(CUresult, cuMemAlloc_v2, CUdeviceptr *pointer, size_t size) {
    // Device memory never at an address that the client uses too: see AllocateDevice.
    const auto allocate = [size](void **p) {
        Call call("cuMemAlloc_v2");
        call.InOut(p, sizeof(CUdeviceptr));
        call.Value(size);
        call.Invoke();
        return call.DriverStatus(kErrors);
    };
    const auto release = [](void *p) {
        Call call("cuMemFree_v2");
        call.Value(Call::DeviceAddress(reinterpret_cast<CUdeviceptr>(p)));
        call.Invoke();
    };
    static_assert(sizeof(CUdeviceptr) == sizeof(void *), "a device address is a pointer");
    return static_cast<CUresult>(
        gvirtus::frontend::AllocateDevice(reinterpret_cast<void **>(pointer), size, allocate, release));
}
OVERRIDE(CUresult, cuMemAllocHost_v2, void **p, size_t size) { return result(host_memory::Allocate(p, size, 0)); }
OVERRIDE(CUresult, cuMemHostAlloc, void **p, size_t size, unsigned flags) {
    return result(host_memory::Allocate(p, size, flags));
}
OVERRIDE(CUresult, cuMemFreeHost, void *p) { return result(host_memory::Free(p)); }
OVERRIDE(CUresult, cuMemHostRegister_v2, void *p, size_t size, unsigned flags) {
    return result(host_memory::Register(p, size, flags));
}
OVERRIDE(CUresult, cuMemHostUnregister, void *p) { return result(host_memory::Unregister(p)); }
OVERRIDE(CUresult, cuMemHostGetFlags, unsigned *flags, void *p) { return result(host_memory::Flags(flags, p)); }
OVERRIDE(CUresult, cuMemHostGetDevicePointer_v2, CUdeviceptr *device, void *p, unsigned) {
    return result(host_memory::DevicePointer(reinterpret_cast<void **>(device), p));
}
OVERRIDE(CUresult, cuMemAllocManaged, CUdeviceptr *device, size_t size, unsigned flags) {
    return result(host_memory::AllocateManaged(reinterpret_cast<void **>(device), size, flags));
}

namespace {
CUresult wait_for(CUstream stream, bool per_thread) {
    Call wait(per_thread ? "cuStreamSynchronize_ptsz" : "cuStreamSynchronize");
    wait.Value(stream);
    wait.Invoke();
    return settled(wait);
}
}  // namespace
namespace gvirtus::cuda {
CUresult copy(const char *unified, const char *down, const char *up, CUdeviceptr target, CUdeviceptr source,
              size_t size, bool async, CUstream stream) {
    const bool per_thread = strstr(unified, "_pt") != nullptr;
    if (servers::Between(pointer_of(target), pointer_of(source))) {
        if (async)
            if (const CUresult error = wait_for(stream, per_thread); error != CUDA_SUCCESS) return error;
        return static_cast<CUresult>(servers::Copy(pointer_of(target), pointer_of(source), {size, 1, 0, 0}, !async));
    }
    if (async && servers::ApartFromCopy(stream, pointer_of(target), pointer_of(source))) {
        if (const CUresult error = wait_for(stream, per_thread); error != CUDA_SUCCESS) return error;
        return per_thread
                   ? copy("cuMemcpy_ptds", "cuMemcpyDtoH_v2_ptds", "cuMemcpyHtoD_v2_ptds", target, source, size, false,
                          nullptr)
                   : copy("cuMemcpy", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2", target, source, size, false, nullptr);
    }
    const int owner = std::max(servers::OfAddress(pointer_of(target)), servers::OfAddress(pointer_of(source)));
    const servers::Scope scope(owner >= 0 ? owner : servers::Of(stream));
    const bool host_target = is_host(target), host_source = is_host(source);
    Recorded recorded(async && (host_target || host_source), per_thread, stream);
    if (recorded.active) {
        Call call(unified);
        void *to = recorded.Address(pointer_of(target), size, true);
        void *from = recorded.Address(pointer_of(source), size, false);
        if (recorded.error != CUDA_SUCCESS) return recorded.error;
        recorded.Keep();
        call.Value(to);
        call.Value(from);
        call.Value(size);
        call.Value(stream);
        call.Post();
        return settled(call);
    }
    if (host_target && host_source) {
        memcpy(pointer_of(target), pointer_of(source), size);
        return CUDA_SUCCESS;
    }
    if (const auto bulk = Call::Bulk(pointer_of(target), pointer_of(source), size, true, per_thread, async, stream))
        return settled(*bulk);
    Call call(host_target ? down : host_source ? up : unified);
    if (host_target)
        call.Out(pointer_of(target), size);
    else
        call.Value(Call::DeviceAddress(target));  // also pinned memory that the device has seen
    if (host_source)
        call.In(pointer_of(source), size);
    else
        call.Value(Call::DeviceAddress(source));
    call.Value(size);
    if (async) call.Value(stream);
    call.Post();
    return settled(call);
}
}  // namespace gvirtus::cuda
OVERRIDE(CUresult, cuMemcpy, CUdeviceptr d, CUdeviceptr s, size_t n) {
    return copy("cuMemcpy", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2", d, s, n, false, nullptr);
}
OVERRIDE(CUresult, cuMemcpy_ptds, CUdeviceptr d, CUdeviceptr s, size_t n) {
    return copy("cuMemcpy_ptds", "cuMemcpyDtoH_v2_ptds", "cuMemcpyHtoD_v2_ptds", d, s, n, false, nullptr);
}
OVERRIDE(CUresult, cuMemcpyAsync, CUdeviceptr d, CUdeviceptr s, size_t n, CUstream stream) {
    return copy("cuMemcpyAsync", "cuMemcpyDtoHAsync_v2", "cuMemcpyHtoDAsync_v2", d, s, n, true, stream);
}
OVERRIDE(CUresult, cuMemcpyAsync_ptsz, CUdeviceptr d, CUdeviceptr s, size_t n, CUstream stream) {
    return copy("cuMemcpyAsync_ptsz", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyHtoDAsync_v2_ptsz", d, s, n, true, stream);
}
namespace {
/** The direction is explicit: the device address may be unknown here, and must still be used as such. */
CUresult one_way_copy(const char *routine, bool upload, bool per_thread, void *host, CUdeviceptr device, size_t size,
                      bool async, CUstream stream) {
    if (async && servers::ApartFromCopy(stream, host, pointer_of(device))) {
        if (const CUresult error = wait_for(stream, per_thread); error != CUDA_SUCCESS) return error;
        const char *const now = upload ? (per_thread ? "cuMemcpyHtoD_v2_ptds" : "cuMemcpyHtoD_v2")
                                       : (per_thread ? "cuMemcpyDtoH_v2_ptds" : "cuMemcpyDtoH_v2");
        return one_way_copy(now, upload, per_thread, host, device, size, false, nullptr);
    }
    const servers::Scope scope(servers::Of(stream));
    Recorded recorded(async && is_host(reinterpret_cast<CUdeviceptr>(host)), per_thread, stream);
    if (recorded.active) {
        void *const copy = recorded.Address(host, size, !upload);
        if (recorded.error != CUDA_SUCCESS) return recorded.error;
        recorded.Keep();
        Call call(routine);
        if (upload)
            call.Value(Call::DeviceAddress(device)), call.Opaque(copy);
        else
            call.Opaque(copy), call.Value(Call::DeviceAddress(device));
        call.Value(size);
        call.Value(stream);
        call.Post();
        return settled(call);
    }
    const void *target = upload ? pointer_of(device) : host, *source = upload ? host : pointer_of(device);
    if (const auto bulk = Call::Bulk(target, source, size, true, per_thread, async, stream)) return settled(*bulk);
    Call call(routine);
    if (upload)
        call.Value(Call::DeviceAddress(device)), call.In(host, size);
    else
        call.Out(host, size), call.Value(Call::DeviceAddress(device));
    call.Value(size);
    if (async) call.Value(stream);
    call.Post();
    return settled(call);
}
}  // namespace
OVERRIDE(CUresult, cuMemcpyHtoD_v2, CUdeviceptr d, const void *s, size_t n) {
    return one_way_copy("cuMemcpyHtoD_v2", true, false, const_cast<void *>(s), d, n, false, nullptr);
}
OVERRIDE(CUresult, cuMemcpyDtoH_v2, void *d, CUdeviceptr s, size_t n) {
    return one_way_copy("cuMemcpyDtoH_v2", false, false, d, s, n, false, nullptr);
}
OVERRIDE(CUresult, cuMemcpyHtoDAsync_v2, CUdeviceptr d, const void *s, size_t n, CUstream stream) {
    return one_way_copy("cuMemcpyHtoDAsync_v2", true, false, const_cast<void *>(s), d, n, true, stream);
}
OVERRIDE(CUresult, cuMemcpyDtoHAsync_v2, void *d, CUdeviceptr s, size_t n, CUstream stream) {
    return one_way_copy("cuMemcpyDtoHAsync_v2", false, false, d, s, n, true, stream);
}
OVERRIDE(CUresult, cuMemcpyHtoD_v2_ptds, CUdeviceptr d, const void *s, size_t n) {
    return one_way_copy("cuMemcpyHtoD_v2_ptds", true, true, const_cast<void *>(s), d, n, false, nullptr);
}
OVERRIDE(CUresult, cuMemcpyDtoH_v2_ptds, void *d, CUdeviceptr s, size_t n) {
    return one_way_copy("cuMemcpyDtoH_v2_ptds", false, true, d, s, n, false, nullptr);
}
OVERRIDE(CUresult, cuMemcpyHtoDAsync_v2_ptsz, CUdeviceptr d, const void *s, size_t n, CUstream stream) {
    return one_way_copy("cuMemcpyHtoDAsync_v2_ptsz", true, true, const_cast<void *>(s), d, n, true, stream);
}
OVERRIDE(CUresult, cuMemcpyDtoHAsync_v2_ptsz, void *d, CUdeviceptr s, size_t n, CUstream stream) {
    return one_way_copy("cuMemcpyDtoHAsync_v2_ptsz", false, true, d, s, n, true, stream);
}

// Pitched copies: both structures are reduced to the three-dimensional one.
namespace {
CUDA_MEMCPY3D to_3d(const CUDA_MEMCPY2D &p) {
    CUDA_MEMCPY3D q{};
    q.srcXInBytes = p.srcXInBytes, q.srcY = p.srcY, q.srcMemoryType = p.srcMemoryType, q.srcHost = p.srcHost;
    q.srcDevice = p.srcDevice, q.srcArray = p.srcArray, q.srcPitch = p.srcPitch, q.srcHeight = p.srcY + p.Height;
    q.dstXInBytes = p.dstXInBytes, q.dstY = p.dstY, q.dstMemoryType = p.dstMemoryType, q.dstHost = p.dstHost;
    q.dstDevice = p.dstDevice, q.dstArray = p.dstArray, q.dstPitch = p.dstPitch, q.dstHeight = p.dstY + p.Height;
    q.WidthInBytes = p.WidthInBytes, q.Height = p.Height, q.Depth = 1;
    return q;
}
/** The fields that count depend on the types: the others may hold anything. */
void near(Call &call, const CUDA_MEMCPY3D &p) {
    if (p.srcMemoryType != CU_MEMORYTYPE_HOST)
        call.Near(p.srcMemoryType == CU_MEMORYTYPE_ARRAY ? static_cast<const void *>(p.srcArray)
                                                         : pointer_of(p.srcDevice));
    if (p.dstMemoryType != CU_MEMORYTYPE_HOST)
        call.Near(p.dstMemoryType == CU_MEMORYTYPE_ARRAY ? static_cast<const void *>(p.dstArray)
                                                         : pointer_of(p.dstDevice));
}

}  // namespace
namespace gvirtus::cuda {
CUresult copy_3d(int mode, CUDA_MEMCPY3D p, CUstream stream) {
    if (p.WidthInBytes == 0 || p.Height == 0 || p.Depth == 0) return CUDA_SUCCESS;
    if (p.srcMemoryType == CU_MEMORYTYPE_UNIFIED && is_host(p.srcDevice)) {
        p.srcMemoryType = CU_MEMORYTYPE_HOST;
        p.srcHost = pointer_of(p.srcDevice);
    }
    if (p.dstMemoryType == CU_MEMORYTYPE_UNIFIED && is_host(p.dstDevice)) {
        p.dstMemoryType = CU_MEMORYTYPE_HOST;
        p.dstHost = pointer_of(p.dstDevice);
    }
    const bool host_source = p.srcMemoryType == CU_MEMORYTYPE_HOST, host_target = p.dstMemoryType == CU_MEMORYTYPE_HOST;
    const bool linear = !host_source && !host_target && p.srcMemoryType != CU_MEMORYTYPE_ARRAY &&
                        p.dstMemoryType != CU_MEMORYTYPE_ARRAY;
    if (linear && servers::Between(pointer_of(p.dstDevice), pointer_of(p.srcDevice))) {
        const size_t to = p.dstPitch != 0 ? p.dstPitch : p.dstXInBytes + p.WidthInBytes;
        const size_t from = p.srcPitch != 0 ? p.srcPitch : p.srcXInBytes + p.WidthInBytes;
        const size_t to_slice = to * (p.dstHeight != 0 ? p.dstHeight : p.dstY + p.Height);
        const size_t from_slice = from * (p.srcHeight != 0 ? p.srcHeight : p.srcY + p.Height);
        if ((mode & 2) != 0) {
            Call wait((mode & 1) != 0 ? "cuStreamSynchronize_ptsz" : "cuStreamSynchronize");
            wait.Value(stream);
            wait.Invoke();
            if (const CUresult error = settled(wait); error != CUDA_SUCCESS) return error;
        }
        return static_cast<CUresult>(servers::Copy(
            pointer_of(p.dstDevice + p.dstZ * to_slice + p.dstY * to + p.dstXInBytes),
            pointer_of(p.srcDevice + p.srcZ * from_slice + p.srcY * from + p.srcXInBytes),
            {p.WidthInBytes, p.Height, to, from}, p.Depth, to_slice, from_slice, (mode & 2) == 0));
    }
    const servers::Scope scope(servers::Of(stream));
    Recorded recorded((mode & 2) != 0 && (host_source || host_target), (mode & 1) != 0, stream);
    if (recorded.active) {
        const CUDA_MEMCPY3D q = graph_copy(p, recorded.links, recorded.error);
        if (recorded.error != CUDA_SUCCESS) return recorded.error;
        recorded.Keep();
        Call call("gvirtusDriverCopy");
        call.Value<int>(mode);
        call.Value(stream);
        near(call, p);
        call.Value(q);
        if (q.srcMemoryType == CU_MEMORYTYPE_HOST) call.Opaque(q.srcHost);
        if (q.dstMemoryType == CU_MEMORYTYPE_HOST) call.Opaque(q.dstHost);
        call.Post();
        return settled(call);
    }
    if (p.srcPitch == 0) p.srcPitch = p.srcXInBytes + p.WidthInBytes;
    if (p.dstPitch == 0) p.dstPitch = p.dstXInBytes + p.WidthInBytes;
    if (p.srcHeight == 0) p.srcHeight = p.srcY + p.Height;
    if (p.dstHeight == 0) p.dstHeight = p.dstY + p.Height;
    const CUDA_MEMCPY3D original = p;
    const size_t source_slice = p.srcPitch * p.srcHeight;
    if (host_source) p.srcY = p.srcZ = 0;
    if (host_target) p.dstY = p.dstZ = 0, p.dstHeight = p.Height;

    Call call("gvirtusDriverCopy");
    call.Value<int>(mode);
    call.Value(stream);
    near(call, p);
    call.Value(p);
    if (host_source) {
        const char *start = static_cast<const char *>(original.srcHost) + original.srcZ * source_slice +
                            original.srcY * p.srcPitch;
        call.In(start, (p.Depth - 1) * source_slice + (p.Height - 1) * p.srcPitch + p.srcXInBytes + p.WidthInBytes);
    }
    std::vector<char> rows(host_target ? p.dstPitch * p.Height * p.Depth : 0);
    if (host_target) call.Out(rows.data(), rows.size());
    call.Post();
    const CUresult error = settled(call);
    if (host_target && error == CUDA_SUCCESS)
        for (size_t z = 0; z < p.Depth; z++)
            for (size_t y = 0; y < p.Height; y++)
                memcpy(static_cast<char *>(original.dstHost) +
                           ((original.dstZ + z) * original.dstHeight + original.dstY + y) * p.dstPitch + p.dstXInBytes,
                       rows.data() + (z * p.Height + y) * p.dstPitch + p.dstXInBytes, p.WidthInBytes);
    return error;
}
}  // namespace gvirtus::cuda
OVERRIDE(CUresult, cuMemcpy2D_v2, const CUDA_MEMCPY2D *p) { return copy_3d(0, to_3d(*p), nullptr); }
OVERRIDE(CUresult, cuMemcpy2D_v2_ptds, const CUDA_MEMCPY2D *p) { return copy_3d(1, to_3d(*p), nullptr); }
OVERRIDE(CUresult, cuMemcpy2DUnaligned_v2, const CUDA_MEMCPY2D *p) { return copy_3d(0, to_3d(*p), nullptr); }
OVERRIDE(CUresult, cuMemcpy2DUnaligned_v2_ptds, const CUDA_MEMCPY2D *p) { return copy_3d(1, to_3d(*p), nullptr); }
OVERRIDE(CUresult, cuMemcpy2DAsync_v2, const CUDA_MEMCPY2D *p, CUstream s) { return copy_3d(2, to_3d(*p), s); }
OVERRIDE(CUresult, cuMemcpy2DAsync_v2_ptsz, const CUDA_MEMCPY2D *p, CUstream s) { return copy_3d(3, to_3d(*p), s); }
OVERRIDE(CUresult, cuMemcpy3D_v2, const CUDA_MEMCPY3D *p) { return copy_3d(0, *p, nullptr); }
OVERRIDE(CUresult, cuMemcpy3D_v2_ptds, const CUDA_MEMCPY3D *p) { return copy_3d(1, *p, nullptr); }
OVERRIDE(CUresult, cuMemcpy3DAsync_v2, const CUDA_MEMCPY3D *p, CUstream s) { return copy_3d(2, *p, s); }
OVERRIDE(CUresult, cuMemcpy3DAsync_v2_ptsz, const CUDA_MEMCPY3D *p, CUstream s) { return copy_3d(3, *p, s); }

namespace {
/** Bytes of an attribute that is the same for a whole block as long as it exists, 0 if it is not or can be changed. */
size_t constant_attribute(CUpointer_attribute attribute) {
    switch (attribute) {
        case CU_POINTER_ATTRIBUTE_CONTEXT:
        case CU_POINTER_ATTRIBUTE_BUFFER_ID:
        case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR:
        case CU_POINTER_ATTRIBUTE_RANGE_SIZE: return 8;
        case CU_POINTER_ATTRIBUTE_MEMORY_TYPE:
        case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
        case CU_POINTER_ATTRIBUTE_IS_MANAGED: return 4;
        default: return 0;
    }
}
/** What a server says of itself, as the program knows it. To be called while the request exists. */
void globally(void *data, CUpointer_attribute attribute) {
    if (!servers::Several()) return;
    void *context = nullptr;
    if (attribute == CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL) servers::GlobalHere(static_cast<int *>(data));
    if (attribute != CU_POINTER_ATTRIBUTE_CONTEXT) return;
    memcpy(&context, data, sizeof(context));
    servers::Own(context);
}
CUresult pointer_attribute(void *data, CUpointer_attribute attribute, CUdeviceptr p) {
    namespace caches = gvirtus::frontend::caches;
    AddressSpace::Range range{};
    const bool found = AddressSpace::Find(pointer_of(p), &range);
    if (const size_t size = found && range.id != 0 ? constant_attribute(attribute) : 0) {
        caches::Answer answer{};
        if (!caches::AboutBlock(range.id, attribute, &answer)) {
            const std::uint64_t moment = caches::Moment();
            // A truth value may be of one byte or of four: those that the driver does not write keep this content.
            constexpr unsigned char kUntouched = 0xa5;
            memset(answer.bytes, kUntouched, sizeof(answer.bytes));
            Call call("cuPointerGetAttribute");
            call.InOut(answer.bytes, 8);
            call.Value(attribute);
            call.Value(p);
            call.Invoke();
            const CUresult result = status(call);
            if (result != CUDA_SUCCESS) return result;
            globally(answer.bytes, attribute);
            for (size_t i = 0; i < size; i++)
                if (attribute != CU_POINTER_ATTRIBUTE_IS_MANAGED || answer.bytes[i] != kUntouched)
                    answer.written |= 1u << i;
            caches::RememberAboutBlock(range.id, attribute, answer, moment);
        }
        answer.Give(data);
        return CUDA_SUCCESS;
    }
    if (!found || range.kind != AddressSpace::Kind::PinnedHost) {
        Call call("cuPointerGetAttribute");
        call.InOut(data, 8);
        call.Value(attribute);
        call.Value(p);
        call.Invoke();
        const CUresult error = status(call);
        if (error == CUDA_SUCCESS) globally(data, attribute);
        return error;
    }
    // A host block of this process, unknown to the driver on the other side.
    switch (attribute) {
        case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: *static_cast<unsigned *>(data) = CU_MEMORYTYPE_HOST; break;
        case CU_POINTER_ATTRIBUTE_HOST_POINTER: *static_cast<void **>(data) = pointer_of(p); break;
        case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: {
            void *device = nullptr;
            const int error = host_memory::DevicePointer(&device, pointer_of(p));
            *static_cast<void **>(data) = device;
            return result(error);
        }
        case CU_POINTER_ATTRIBUTE_IS_MANAGED: *static_cast<unsigned *>(data) = 0; break;
        case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: *static_cast<int *>(data) = range.device; break;
        case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: *static_cast<std::uintptr_t *>(data) = range.base; break;
        case CU_POINTER_ATTRIBUTE_RANGE_SIZE: *static_cast<size_t *>(data) = range.size; break;
        case CU_POINTER_ATTRIBUTE_CONTEXT: return cuCtxGetCurrent(static_cast<CUcontext *>(data));
        default: return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}
}  // namespace
OVERRIDE(CUresult, cuPointerGetAttribute, void *data, CUpointer_attribute attribute, CUdeviceptr p) {
    if (data == nullptr) return CUDA_ERROR_INVALID_VALUE;
    return pointer_attribute(data, attribute, p);
}
OVERRIDE(CUresult, cuPointerGetAttributes, unsigned count, CUpointer_attribute *attributes, void **data,
         CUdeviceptr p) {
    for (unsigned i = 0; i < count; i++)
        if (pointer_attribute(data[i], attributes[i], p) != CUDA_SUCCESS) {
            // Unlike the previous function, unknown addresses are not an error.
            if (attributes[i] == CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL)
                *static_cast<int *>(data[i]) = -2;
            else
                memset(data[i], 0, 4);
        }
    return CUDA_SUCCESS;
}

// Questions about memory of this process must not move it to the device, as Call::DeviceAddress() would: libraries such
// as UCX ask them for the buffers that they give to a network adapter, which does not see the protection of the pages.
OVERRIDE(CUresult, cuMemGetAddressRange_v2, CUdeviceptr *base, size_t *size, CUdeviceptr p) {
    namespace caches = gvirtus::frontend::caches;
    AddressSpace::Range range{};
    caches::Answer answer{};
    struct {
        CUdeviceptr base;
        size_t size;
    } found{};
    static_assert(sizeof(found) == sizeof(answer.bytes), "an address and a size");
    const bool known = AddressSpace::Find(pointer_of(p), &range), block = known && range.id != 0;
    if (known && range.kind == AddressSpace::Kind::PinnedHost) {
        found = {range.base, range.size};
    } else if (block && caches::AboutBlock(range.id, caches::kAddressRange, &answer)) {
        answer.Give(&found);
    } else {
        const std::uint64_t moment = caches::Moment();
        Call call("cuMemGetAddressRange_v2");
        call.InOut(&found.base, sizeof(found.base));
        call.InOut(&found.size, sizeof(found.size));
        call.Value(p);
        call.Invoke();
        const CUresult result = status(call);
        if (result != CUDA_SUCCESS) return result;
        memcpy(answer.bytes, &found, sizeof(found));
        answer.written = 0xffff;
        if (block) caches::RememberAboutBlock(range.id, caches::kAddressRange, answer, moment);
    }
    if (base != nullptr) *base = found.base;
    if (size != nullptr) *size = found.size;
    return CUDA_SUCCESS;
}
// UCX asks it of each address, to know if it was mapped: an ordinary allocation never is.
OVERRIDE(CUresult, cuMemRetainAllocationHandle, CUmemGenericAllocationHandle *handle, void *address) {
    namespace caches = gvirtus::frontend::caches;
    AddressSpace::Range range{};
    caches::Answer answer{};
    const bool known = AddressSpace::Find(address, &range), block = handle != nullptr && known && range.id != 0;
    if (known && range.kind == AddressSpace::Kind::PinnedHost) return CUDA_ERROR_INVALID_VALUE;  // not by cuMemCreate()
    if (block && caches::AboutBlock(range.id, caches::kNotMapped, &answer)) return CUDA_ERROR_INVALID_VALUE;
    const std::uint64_t moment = caches::Moment();
    Call call("cuMemRetainAllocationHandle");
    call.InOut(handle, sizeof(*handle));
    call.Opaque(address);
    call.Invoke();
    const CUresult result = status(call);
    if (block && result == CUDA_ERROR_INVALID_VALUE)
        caches::RememberAboutBlock(range.id, caches::kNotMapped, answer, moment);
    return result;
}

// ---------------------------------------------------------------------------
// Callbacks, see the runtime
// ---------------------------------------------------------------------------
namespace {
CUresult wait_stream(bool per_thread, CUstream stream) {
    Call call(per_thread ? "cuStreamSynchronize_ptsz" : "cuStreamSynchronize");
    call.Value(stream);
    call.Invoke();
    return settled(call);
}
CUresult host_function(bool per_thread, CUstream stream, CUhostFn function, void *data) {
    if (function == nullptr) return CUDA_ERROR_INVALID_VALUE;
    CUresult recorded;
    if (capture_host_function(per_thread, stream, function, data, recorded)) return recorded;
    const CUresult error = wait_stream(per_thread, stream);
    if (error == CUDA_SUCCESS) function(data);
    return error;
}
CUresult callback(bool per_thread, CUstream stream, CUstreamCallback function, void *data) {
    if (function == nullptr) return CUDA_ERROR_INVALID_VALUE;
    function(stream, wait_stream(per_thread, stream), data);
    return CUDA_SUCCESS;
}
}  // namespace
OVERRIDE(CUresult, cuLaunchHostFunc, CUstream s, CUhostFn f, void *d) { return host_function(false, s, f, d); }
OVERRIDE(CUresult, cuLaunchHostFunc_ptsz, CUstream s, CUhostFn f, void *d) { return host_function(true, s, f, d); }
OVERRIDE(CUresult, cuLaunchHostFunc_v2, CUstream s, CUhostFn f, void *d, unsigned) {
    return host_function(false, s, f, d);
}
OVERRIDE(CUresult, cuLaunchHostFunc_v2_ptsz, CUstream s, CUhostFn f, void *d, unsigned) {
    return host_function(true, s, f, d);
}
OVERRIDE(CUresult, cuStreamAddCallback, CUstream s, CUstreamCallback f, void *d, unsigned) {
    return callback(false, s, f, d);
}
OVERRIDE(CUresult, cuStreamAddCallback_ptsz, CUstream s, CUstreamCallback f, void *d, unsigned) {
    return callback(true, s, f, d);
}

// ---------------------------------------------------------------------------
// Entry points obtained by name: they must be the ones of this library.
// ---------------------------------------------------------------------------
namespace {
const std::pair<const char *, const char *> kCurrentNames[] = {
#include "cuda_names.inc"
};
void *self() {
    static void *handle = [] {
        Dl_info info;
        dladdr(reinterpret_cast<void *>(&cuGetExportTable), &info);
        return dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    }();
    return handle;
}
CUresult proc_address(const char *symbol, void **pfn, std::uint64_t flags) {
    if (symbol == nullptr || pfn == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *pfn = nullptr;
    std::string name = symbol;
    for (const auto &entry : kCurrentNames)
        if (name == entry.first) name = entry.second;
    if (flags & 2)  // per-thread default stream
        for (const char *suffix : {"_ptsz", "_ptds"})
            if ((*pfn = dlsym(self(), (name + suffix).c_str())) != nullptr) return CUDA_SUCCESS;
    *pfn = dlsym(self(), name.c_str());
    return *pfn == nullptr ? CUDA_ERROR_NOT_FOUND : CUDA_SUCCESS;
}
}  // namespace
OVERRIDE(CUresult, cuGetProcAddress, const char *symbol, void **pfn, int, cuuint64_t flags) {
    return proc_address(symbol, pfn, flags);
}
// The type of the last parameter is unknown to toolkits before 12.0.
OVERRIDE(CUresult, cuGetProcAddress_v2, const char *symbol, void **pfn, int, cuuint64_t flags,
         CUdriverProcAddressQueryResult *found) {
    const CUresult error = proc_address(symbol, pfn, flags);
    if (found != nullptr) *reinterpret_cast<int *>(found) = error == CUDA_SUCCESS ? 0 : 1;
    return error == CUDA_ERROR_NOT_FOUND ? CUDA_SUCCESS : error;
}

// Private interfaces of the driver, tied to one build of it.
OVERRIDE(CUresult, cuGetExportTable, const void **table, const CUuuid *) {
    static std::once_flag once;
    std::call_once(once, [] {
        Frontend::Warn("this program looks for functions private to the driver, which cannot be forwarded. If it links "
                       "cuBLAS or other CUDA libraries statically, its results may be wrong: link them dynamically");
    });
    if (table != nullptr) *table = nullptr;
    return CUDA_ERROR_INVALID_VALUE;  // as for an unknown table
}

// Only POSIX file descriptors: the other types belong to other systems.
OVERRIDE(CUresult, cuMemExportToShareableHandle, void *shared, CUmemGenericAllocationHandle handle,
         CUmemAllocationHandleType type, unsigned long long flags) {
    if (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_NOT_SUPPORTED;
    return result(host_memory::ExportShared(static_cast<int *>(shared), handle, false, flags));
}
OVERRIDE(CUresult, cuMemImportFromShareableHandle, CUmemGenericAllocationHandle *handle, void *shared,
         CUmemAllocationHandleType type) {
    if (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_NOT_SUPPORTED;
    std::uint64_t object = 0;
    const int error =
        host_memory::ImportShared(&object, static_cast<int>(reinterpret_cast<std::intptr_t>(shared)), false, 0);
    if (error == 0 && handle != nullptr) *handle = object;
    return result(error);
}
OVERRIDE(CUresult, cuMemPoolExportToShareableHandle, void *shared, CUmemoryPool pool, CUmemAllocationHandleType type,
         unsigned long long flags) {
    if (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_NOT_SUPPORTED;
    return result(host_memory::ExportShared(static_cast<int *>(shared), reinterpret_cast<std::uint64_t>(pool), true, flags));
}
OVERRIDE(CUresult, cuMemPoolImportFromShareableHandle, CUmemoryPool *pool, void *shared, CUmemAllocationHandleType type,
         unsigned long long flags) {
    if (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_NOT_SUPPORTED;
    return result(host_memory::ImportShared(reinterpret_cast<std::uint64_t *>(pool),
                                            static_cast<int>(reinterpret_cast<std::intptr_t>(shared)), true, flags));
}
