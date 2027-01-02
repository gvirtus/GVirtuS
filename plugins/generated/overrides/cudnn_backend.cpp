/** Messages of cuDNN for the client. */
#include <cudnn.h>
#include <cudnn_declared.h>
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>

#include <memory>
#include <string>
#include <vector>

namespace client_functions = gvirtus::common::client_functions;
using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
void report(cudnnSeverity_t severity, void *function, const cudnnDebug_t *details, const char *message) {
    std::string text(reinterpret_cast<const char *>(details), sizeof(*details));
    text.append(message, strlen(message) + 1);
    client_functions::Run(function, severity, std::move(text));
}

ROUTINE(gvirtusListenDnn) {
    Arguments a(input);
    const auto mask = a.Value<unsigned>();
    void *function = a.Pointer<void *>();
    return a.Finish(cudnnSetCallback(mask, function, function == nullptr ? nullptr : report));
}
ROUTINE(gvirtusDnnMask) {
    Arguments a(input);
    void *data = nullptr;
    cudnnCallback_t function = nullptr;
    auto *mask = a.Pointer<unsigned *>();
    const bool with_data = a.Value<int>() != 0, with_function = a.Value<int>() != 0;
    return a.Finish(cudnnGetCallback(mask, with_data ? &data : nullptr, with_function ? &function : nullptr));
}

/** A list of tensors for one execution: the client has some in its memory. */
ROUTINE(gvirtusGraphDnn) {
    Arguments a(input);
    const auto operation = a.Value<int>();
    const auto handle = a.Value<cudnnHandle_t>();
    const auto plan = a.Value<cudnnBackendDescriptor_t>();
    [[maybe_unused]] const auto graph = a.Value<cudaGraph_t>();
    cudnnBackendDescriptor_t list = nullptr;
    cudnnStatus_t status = cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &list);
    if (status != CUDNN_STATUS_SUCCESS) return a.Finish(status);
    const std::unique_ptr<void, void (*)(void *)> release(
        list, [](void *d) { cudnnBackendDestroyDescriptor(static_cast<cudnnBackendDescriptor_t>(d)); });
    const auto set = [&](int name, int type, std::int64_t count, const void *content) {
        if (status == CUDNN_STATUS_SUCCESS)
            status = cudnnBackendSetAttribute(list, static_cast<cudnnBackendAttributeName_t>(name),
                                              static_cast<cudnnBackendAttributeType_t>(type), count, content);
    };
    const auto attributes = a.Value<std::uint64_t>();
    for (std::uint64_t i = 0; i < attributes; i++) {  // each one needs input: no limit
        const auto name = a.Value<int>(), type = a.Value<int>();
        const auto count = a.Value<std::int64_t>();
        set(name, type, count, a.Pointer<const void *>());
    }
    const auto tensors = a.Value<std::uint64_t>();
    std::vector<void *> addresses;
    for (std::uint64_t i = 0; i < tensors; i++) addresses.push_back(a.Pointer<void *>());
    if (!addresses.empty())
        set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, addresses.size(), addresses.data());
    if (void *workspace = a.Pointer<void *>())
        set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &workspace);
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnBackendFinalize(list);
    if (status != CUDNN_STATUS_SUCCESS) return a.Finish(status);
    if (operation == 0) return a.Finish(cudnnBackendExecute(handle, plan, list));
#ifdef GVIRTUS_HAS_cudnnBackendPopulateCudaGraph
    if (operation == 1) return a.Finish(cudnnBackendPopulateCudaGraph(handle, plan, list, graph));
#endif
#ifdef GVIRTUS_HAS_cudnnBackendUpdateCudaGraph
    if (operation == 2) return a.Finish(cudnnBackendUpdateCudaGraph(handle, plan, list, graph));
#endif
    return a.Finish(CUDNN_STATUS_NOT_SUPPORTED);
}

/** With some arrays that the client keeps, and that the pack names only for this execution. */
ROUTINE(gvirtusFusedExecute) {
    Arguments a(input);
    const auto handle = a.Value<cudnnHandle_t>();
    const auto plan = a.Value<cudnnFusedOpsPlan_t>();
    const auto pack = a.Value<cudnnFusedOpsVariantParamPack_t>();
    const auto count = a.Value<std::uint64_t>();
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    std::vector<cudnnFusedOpsVariantParamLabel_t> labels;
    for (std::uint64_t i = 0; i < count; i++) {  // each one needs input: no limit
        labels.push_back(static_cast<cudnnFusedOpsVariantParamLabel_t>(a.Value<int>()));
        void *array = a.Pointer<void *>();
        if (status == CUDNN_STATUS_SUCCESS)
            status = cudnnSetFusedOpsVariantParamPackAttribute(pack, labels.back(), array);
    }
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnFusedOpsExecute(handle, plan, pack);
    for (const auto label : labels) cudnnSetFusedOpsVariantParamPackAttribute(pack, label, nullptr);
    return a.Finish(status);
}

#ifdef GVIRTUS_HAS_cudnnGnnAggSimpleForward
template <class Operation>
std::shared_ptr<Result> aggregate(Buffer &input, Operation operation) {
    Arguments a(input);
    const auto stream = a.Value<cudaStream_t>();
    const auto *sent = a.Pointer<const cudnnGnnCscGraph_t *>();
    cudnnGnnCscGraph_t graph = sent == nullptr ? cudnnGnnCscGraph_t{} : *sent;
    for (const void **array : {&graph.cscOffsets, &graph.cscIndices, &graph.mapCscToCoo, &graph.mapRevToCoo})
        *array = a.Pointer<const void *>();
    void *arrays[5];
    for (void *&array : arrays) array = a.Pointer<void *>();
    const auto nodes = a.Value<int>(), edges = a.Value<int>(), others = a.Value<int>();
    const auto type = a.Value<cudnnDataType_t>();
    const auto what = a.Value<cudnnGnnAggOp_t>();
    return a.Finish(operation(stream, sent == nullptr ? nullptr : &graph, arrays[0], arrays[1], arrays[2], arrays[3],
                              arrays[4], nodes, edges, others, type, what));
}
ROUTINE(gvirtusAggregateForward) { return aggregate(input, cudnnGnnAggSimpleForward); }
ROUTINE(gvirtusAggregateBackward) { return aggregate(input, cudnnGnnAggSimpleBackward); }
#endif
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["gvirtusListenDnn"] = gvirtusListenDnn;
    table["gvirtusDnnMask"] = gvirtusDnnMask;
    table["gvirtusGraphDnn"] = gvirtusGraphDnn;
    table["gvirtusFusedExecute"] = gvirtusFusedExecute;
#ifdef GVIRTUS_HAS_cudnnGnnAggSimpleForward
    table["gvirtusAggregateForward"] = gvirtusAggregateForward;
    table["gvirtusAggregateBackward"] = gvirtusAggregateBackward;
#endif
}
