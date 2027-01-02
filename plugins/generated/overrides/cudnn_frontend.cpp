/** Functions whose arguments depend on the content of others. */
#include <cudnn_declared.h>
#include <gvirtus/frontend/HostFunctions.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <unordered_map>

#include "cudnn_client.h"

using namespace gvirtus::frontend;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{3000, 4000, 4000};

/** The probabilities have dimensions time, batch and class. */
bool extents(const cudnnTensorDescriptor_t probabilities, const int *label_lengths, size_t &batch, size_t &labels) {
    int dimensions = 0, sizes[8] = {}, strides[8] = {};
    cudnnDataType_t type;
    if (cudnnGetTensorNdDescriptor(probabilities, 8, &type, &dimensions, sizes, strides) != CUDNN_STATUS_SUCCESS ||
        dimensions < 2 || label_lengths == nullptr)
        return false;
    batch = static_cast<size_t>(sizes[1]);
    labels = 0;
    for (size_t i = 0; i < batch; i++) labels += static_cast<size_t>(label_lengths[i]);
    return true;
}
}  // namespace

OVERRIDE(cudnnStatus_t, cudnnCTCLoss, cudnnHandle_t handle, const cudnnTensorDescriptor_t probsDesc, const void *probs,
         const int *labels, const int *labelLengths, const int *inputLengths, void *costs,
         const cudnnTensorDescriptor_t gradientsDesc, void *gradients, cudnnCTCLossAlgo_t algo,
         cudnnCTCLossDescriptor_t desc, void *workspace, size_t size) {
    size_t batch, count;
    if (!extents(probsDesc, labelLengths, batch, count)) return CUDNN_STATUS_BAD_PARAM;
    Call call("cudnnCTCLoss");
    call.On(handle, dnn::StreamOf);
    call.Value(handle);
    call.Value(probsDesc);
    if (!call.Placed(probs)) call.Array(probs, dnn::Tensor(probsDesc));
    call.In(labels, count * sizeof(int));
    call.In(labelLengths, batch * sizeof(int));
    call.In(inputLengths, batch * sizeof(int));
    if (!call.Placed(costs)) call.Array(costs, dnn::Costs(probsDesc));
    call.Value(gradientsDesc);
    if (!call.Placed(gradients)) call.Array(gradients, dnn::Tensor(gradientsDesc));
    call.Value(algo);
    call.Value(desc);
    if (!call.Placed(workspace)) call.WorkArea(size);
    call.Value(size);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}
OVERRIDE(cudnnStatus_t, cudnnGetCTCLossWorkspaceSize, cudnnHandle_t handle, const cudnnTensorDescriptor_t probsDesc,
         const cudnnTensorDescriptor_t gradientsDesc, const int *labels, const int *labelLengths,
         const int *inputLengths, cudnnCTCLossAlgo_t algo, cudnnCTCLossDescriptor_t desc, size_t *size) {
    size_t batch, count;
    if (!extents(probsDesc, labelLengths, batch, count)) return CUDNN_STATUS_BAD_PARAM;
    Call call("cudnnGetCTCLossWorkspaceSize");
    call.Value(handle);
    call.Value(probsDesc);
    call.Value(gradientsDesc);
    call.In(labels, count * sizeof(int));
    call.In(labelLengths, batch * sizeof(int));
    call.In(inputLengths, batch * sizeof(int));
    call.Value(algo);
    call.Value(desc);
    call.InOut(size, sizeof(*size));
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

// Sizes of the arrays.
namespace {
/** Zero if an element does not take a whole number of bytes, or is not known. */
size_t size_of(cudnnDataType_t type) {
    switch (static_cast<int>(type)) {
        case CUDNN_DATA_DOUBLE: case CUDNN_DATA_INT64: return 8;
        case CUDNN_DATA_FLOAT: case CUDNN_DATA_INT32: return 4;
        case CUDNN_DATA_HALF: case CUDNN_DATA_BFLOAT16: return 2;
        case CUDNN_DATA_INT8: case CUDNN_DATA_UINT8: return 1;
        default: return 0;
    }
}
Extent unknown() { return Line(kUnknown, 1); }

struct Shape {
    cudnnDataType_t type = CUDNN_DATA_FLOAT;
    int dimensions = 0, sizes[CUDNN_DIM_MAX] = {};
};
bool shape(cudnnTensorDescriptor_t descriptor, Shape &s) {
    int strides[CUDNN_DIM_MAX] = {};
    return descriptor != nullptr &&
           cudnnGetTensorNdDescriptor(descriptor, CUDNN_DIM_MAX, &s.type, &s.dimensions, s.sizes,
                                      strides) == CUDNN_STATUS_SUCCESS;
}
bool shape(cudnnFilterDescriptor_t descriptor, Shape &s) {
    cudnnTensorFormat_t format;
    return descriptor != nullptr &&
           cudnnGetFilterNdDescriptor(descriptor, CUDNN_DIM_MAX, &s.type, &format, &s.dimensions,
                                      s.sizes) == CUDNN_STATUS_SUCCESS;
}

struct Transformation {
    Extent theta = unknown(), grid = unknown();
};
std::mutex transformation_mutex;
std::unordered_map<cudnnSpatialTransformerDescriptor_t, Transformation> transformations;
Transformation transformation(cudnnSpatialTransformerDescriptor_t descriptor) {
    std::lock_guard<std::mutex> lock(transformation_mutex);
    const auto found = transformations.find(descriptor);
    return found == transformations.end() ? Transformation{} : found->second;
}
}  // namespace

namespace gvirtus::frontend::dnn {
const void *StreamOf(const void *handle) {
    cudaStream_t stream = nullptr;
    cudnnGetStream(static_cast<cudnnHandle_t>(const_cast<void *>(handle)), &stream);
    return stream;
}

Extent Numbers(std::int64_t n, cudnnDataType_t type) {
    const size_t size = size_of(type);
    return size == 0 ? unknown() : Line(n, size);
}

Extent Tensor(cudnnTensorDescriptor_t descriptor) {
    size_t size = 0;
    const bool known = descriptor != nullptr && cudnnGetTensorSizeInBytes(descriptor, &size) == CUDNN_STATUS_SUCCESS;
    return known ? Line(size, 1) : unknown();
}

Extent Filter(cudnnFilterDescriptor_t descriptor) {
    size_t size = 0;
    const bool known = descriptor != nullptr && cudnnGetFilterSizeInBytes(descriptor, &size) == CUDNN_STATUS_SUCCESS;
    return known ? Line(size, 1) : unknown();
}

Extent Sequences(cudnnRNNDataDescriptor_t descriptor) {
    const int sequences = static_cast<int>(Call::FactorsOf(descriptor).count);  // as the program declared them
    std::vector<int> lengths(std::max(sequences, 1));
    cudnnDataType_t type;
    cudnnRNNDataLayout_t layout;
    int longest = 0, batch = 0, width = 0;
    double fill = 0;
    if (sequences <= 0 || cudnnGetRNNDataDescriptor(descriptor, &type, &layout, &longest, &batch, &width, sequences,
                                                    lengths.data(), &fill) != CUDNN_STATUS_SUCCESS)
        return unknown();
    const std::int64_t steps =
        layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED ? Total(lengths.data(), sequences) : Long(longest) * batch;
    return steps == kUnknown ? unknown() : Numbers(steps * width, type);
}

Extent Sequences(cudnnSeqDataDescriptor_t descriptor) {
    std::vector<int> lengths(std::max<size_t>(Call::FactorsOf(descriptor).count, 1));
    cudnnDataType_t type;
    int dimensions = 0, sizes[CUDNN_SEQDATA_DIM_COUNT] = {};
    cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT] = {};
    size_t found = 0;
    double fill = 0;
    if (descriptor == nullptr ||
        cudnnGetSeqDataDescriptor(descriptor, &type, &dimensions, CUDNN_SEQDATA_DIM_COUNT, sizes, axes, &found,
                                  lengths.size(), lengths.data(), &fill) != CUDNN_STATUS_SUCCESS)
        return unknown();
    std::int64_t numbers = 1;
    for (int i = 0; i < std::min<int>(dimensions, CUDNN_SEQDATA_DIM_COUNT); i++) numbers *= sizes[i];
    return Numbers(numbers, type);
}

Extent Columns(cudnnTensorDescriptor_t image, cudnnFilterDescriptor_t filter,
               cudnnConvolutionDescriptor_t convolution) {
    Shape x, w;
    int y[CUDNN_DIM_MAX] = {};
    if (!shape(image, x) || !shape(filter, w) || x.dimensions != 4 || w.dimensions != 4 ||
        cudnnGetConvolutionNdForwardOutputDim(convolution, image, filter, 4, y) != CUDNN_STATUS_SUCCESS)
        return unknown();
    return Numbers(Long(x.sizes[0]) * y[2] * y[3] * x.sizes[1] * w.sizes[2] * w.sizes[3], x.type);
}

Extent Bias(cudnnFilterDescriptor_t filter) {
    Shape w;
    return shape(filter, w) ? Line(w.sizes[0], sizeof(float)) : unknown();
}

Extent Costs(cudnnTensorDescriptor_t probabilities) {
    Shape p;
    return shape(probabilities, p) && p.dimensions > 1 ? Numbers(p.sizes[1], p.type) : unknown();
}

void Transformer(cudnnSpatialTransformerDescriptor_t descriptor, cudnnDataType_t type, int dimensions,
                 const int *sizes) {
    Transformation t;
    if (dimensions == 4) {  // for each image a matrix 2x3, and for each point of the result its two coordinates
        t.theta = Numbers(Long(sizes[0]) * 2 * 3, type);
        t.grid = Numbers(Long(sizes[0]) * sizes[2] * sizes[3] * 2, type);
    }
    std::lock_guard<std::mutex> lock(transformation_mutex);
    transformations[descriptor] = t;
}
Extent Theta(cudnnSpatialTransformerDescriptor_t descriptor) { return transformation(descriptor).theta; }
Extent Coordinates(cudnnSpatialTransformerDescriptor_t descriptor) { return transformation(descriptor).grid; }
}  // namespace gvirtus::frontend::dnn

// Fused operations. A parameter is a descriptor, a device address or a number in
// host memory, according to its label.
namespace {
bool is_descriptor(cudnnFusedOpsConstParamLabel_t label) {
    switch (static_cast<int>(label)) {
        case 0: case 3: case 6: case 7: case 8: case 10: case 12: case 14: case 16: case 19: case 26: case 28: case 31:
        case 33: case 35: return true;
        default: return false;
    }
}
constexpr int kFirstNumber = 100;  // among the labels of the variant parameters

/** The constant parameter that describes the array with this label; negative if none does. */
int describes(int label) {
    switch (label) {
        case CUDNN_PTR_XDATA: return CUDNN_PARAM_XDESC;
        case CUDNN_PTR_BN_EQSCALE: case CUDNN_PTR_BN_EQBIAS: return CUDNN_PARAM_BN_EQSCALEBIAS_DESC;
        case CUDNN_PTR_WDATA: return CUDNN_PARAM_WDESC;
        case CUDNN_PTR_DWDATA: return CUDNN_PARAM_DWDESC;
        case CUDNN_PTR_YDATA: return CUDNN_PARAM_YDESC;
        case CUDNN_PTR_DYDATA: return CUDNN_PARAM_DYDESC;
        case CUDNN_PTR_YSUM: case CUDNN_PTR_YSQSUM: return CUDNN_PARAM_YSTATS_DESC;
        case CUDNN_PTR_BN_SCALE: case CUDNN_PTR_BN_BIAS: case CUDNN_PTR_BN_SAVED_MEAN: case CUDNN_PTR_BN_SAVED_INVSTD:
        case CUDNN_PTR_BN_RUNNING_MEAN: case CUDNN_PTR_BN_RUNNING_VAR: case CUDNN_PTR_BN_DSCALE:
        case CUDNN_PTR_BN_DBIAS: return CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC;
        case CUDNN_PTR_ZDATA: return CUDNN_PARAM_ZDESC;
        case CUDNN_PTR_BN_Z_EQSCALE: case CUDNN_PTR_BN_Z_EQBIAS: return CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC;
        case CUDNN_PTR_ACTIVATION_BITMASK: return CUDNN_PARAM_ACTIVATION_BITMASK_DESC;
        case CUDNN_PTR_DXDATA: return CUDNN_PARAM_DXDESC;
        case CUDNN_PTR_DZDATA: return CUDNN_PARAM_DZDESC;
        default: return -1;
    }
}

/** What a plan, or the pack of constants it is made from, tells of the arrays: the library copies the descriptors. */
struct Sizes {
    std::map<int, Extent> arrays;  // by constant parameter
    std::int64_t workspace = -1;
};
std::mutex fused_mutex;
std::unordered_map<const void *, Sizes> fused_sizes;                   // of packs of constants, and of plans
std::unordered_map<const void *, std::map<int, void *>> fused_arrays;  // of packs of variants: those in host memory

cudnnStatus_t destroy_fused(const char *routine, const void *object) {
    {
        std::lock_guard<std::mutex> lock(fused_mutex);
        fused_sizes.erase(object);
        fused_arrays.erase(object);
    }
    Call call(routine);
    call.Value(object);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}
}  // namespace

OVERRIDE(cudnnStatus_t, cudnnDestroyFusedOpsConstParamPack, cudnnFusedOpsConstParamPack_t pack) {
    return destroy_fused("cudnnDestroyFusedOpsConstParamPack", pack);
}
OVERRIDE(cudnnStatus_t, cudnnDestroyFusedOpsVariantParamPack, cudnnFusedOpsVariantParamPack_t pack) {
    return destroy_fused("cudnnDestroyFusedOpsVariantParamPack", pack);
}
OVERRIDE(cudnnStatus_t, cudnnDestroyFusedOpsPlan, cudnnFusedOpsPlan_t plan) {
    return destroy_fused("cudnnDestroyFusedOpsPlan", plan);
}

OVERRIDE(cudnnStatus_t, cudnnSetFusedOpsConstParamPackAttribute, cudnnFusedOpsConstParamPack_t pack,
         cudnnFusedOpsConstParamLabel_t label, const void *param) {
    Extent extent = unknown();
    const bool filter = label == CUDNN_PARAM_WDESC || label == CUDNN_PARAM_DWDESC;
    const bool array = is_descriptor(label) && label != CUDNN_PARAM_ACTIVATION_DESC && label != CUDNN_PARAM_CONV_DESC;
    if (array && param != nullptr) {
        void *const descriptor = const_cast<void *>(param);
        extent = filter ? dnn::Filter(static_cast<cudnnFilterDescriptor_t>(descriptor))
                        : dnn::Tensor(static_cast<cudnnTensorDescriptor_t>(descriptor));
    }
    Call call("cudnnSetFusedOpsConstParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    if (is_descriptor(label)) call.Opaque(param); else call.In(param, sizeof(int));
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (array && status == CUDNN_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(fused_mutex);
        fused_sizes[pack].arrays[label] = extent;
    }
    return status;
}

OVERRIDE(cudnnStatus_t, cudnnGetFusedOpsConstParamPackAttribute, const cudnnFusedOpsConstParamPack_t pack,
         cudnnFusedOpsConstParamLabel_t label, void *param, int *isNull) {
    Call call("cudnnGetFusedOpsConstParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    if (is_descriptor(label)) call.Opaque(param); else call.InOut(param, sizeof(int));
    call.InOut(isNull, sizeof(*isNull));
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

OVERRIDE(cudnnStatus_t, cudnnMakeFusedOpsPlan, cudnnHandle_t handle, cudnnFusedOpsPlan_t plan,
         const cudnnFusedOpsConstParamPack_t pack, size_t *size) {
    Call call("cudnnMakeFusedOpsPlan");
    call.Value(handle);
    call.Value(plan);
    call.Value(pack);
    call.InOut(size, sizeof(*size));
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS) return status;
    std::lock_guard<std::mutex> lock(fused_mutex);
    Sizes sizes = fused_sizes[pack];
    if (size != nullptr) sizes.workspace = static_cast<std::int64_t>(*size);
    fused_sizes[plan] = std::move(sizes);
    return status;
}

/** Arrays in host memory stay in the client, which sends them when the operation is executed. */
OVERRIDE(cudnnStatus_t, cudnnSetFusedOpsVariantParamPackAttribute, cudnnFusedOpsVariantParamPack_t pack,
         cudnnFusedOpsVariantParamLabel_t label, void *param) {
    const bool address = static_cast<int>(label) < kFirstNumber;
    const bool ours = address && param != nullptr && !AddressSpace::Find(param);
    Call call("cudnnSetFusedOpsVariantParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    if (address) call.Opaque(ours ? nullptr : param); else call.InOut(param, 8);
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS || !address) return status;
    std::lock_guard<std::mutex> lock(fused_mutex);
    if (ours) {
        fused_arrays[pack][label] = param;
        return status;
    }
    const auto found = fused_arrays.find(pack);
    if (found != fused_arrays.end()) found->second.erase(label);
    return status;
}

OVERRIDE(cudnnStatus_t, cudnnGetFusedOpsVariantParamPackAttribute, const cudnnFusedOpsVariantParamPack_t pack,
         cudnnFusedOpsVariantParamLabel_t label, void *param) {
    Call call("cudnnGetFusedOpsVariantParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    call.InOut(param, 8);  // an address or a number
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (static_cast<int>(label) >= kFirstNumber || param == nullptr || status != CUDNN_STATUS_SUCCESS) return status;
    sparse::OriginalWork(param, sizeof(void *));
    std::lock_guard<std::mutex> lock(fused_mutex);
    const auto found = fused_arrays.find(pack);
    if (found == fused_arrays.end()) return status;
    const auto array = found->second.find(label);
    if (array != found->second.end()) memcpy(param, &array->second, sizeof(void *));
    return status;
}

OVERRIDE(cudnnStatus_t, cudnnFusedOpsExecute, cudnnHandle_t handle, const cudnnFusedOpsPlan_t plan,
         cudnnFusedOpsVariantParamPack_t pack) {
    std::map<int, void *> arrays;
    Sizes sizes;
    {
        std::lock_guard<std::mutex> lock(fused_mutex);
        const auto found = fused_arrays.find(pack);
        if (found != fused_arrays.end()) arrays = found->second;
        if (!arrays.empty()) sizes = fused_sizes[plan];
    }
    Call call(arrays.empty() ? "cudnnFusedOpsExecute" : "gvirtusFusedExecute", "cudnnFusedOpsExecute");
    call.On(handle, dnn::StreamOf);
    call.Value(handle);
    call.Value(plan);
    call.Value(pack);
    if (!arrays.empty()) call.Value<std::uint64_t>(arrays.size());
    for (const auto &array : arrays) {
        call.Value<int>(array.first);
        if (call.Placed(array.second)) continue;  // it was not when the program named it
        if (array.first == CUDNN_PTR_WORKSPACE) {
            call.WorkArea(sizes.workspace);
            continue;
        }
        const auto extent = sizes.arrays.find(describes(array.first));
        // Most are only read, which ones depends on the operation.
        call.Touched(array.second, extent == sizes.arrays.end() ? unknown() : extent->second);
    }
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

OVERRIDE(cudnnStatus_t, cudnnGetRNNDataDescriptor, cudnnRNNDataDescriptor_t descriptor, cudnnDataType_t *type,
         cudnnRNNDataLayout_t *layout, int *maxSeqLength, int *batchSize, int *vectorSize, int arrayLengthRequested,
         int *seqLengthArray, void *paddingFill) {
    cudnnDataType_t actual = CUDNN_DATA_FLOAT;
    char fill[8] = {};
    Call call("cudnnGetRNNDataDescriptor");
    call.Value(descriptor);
    call.InOut(&actual, sizeof(actual));
    call.InOut(layout, sizeof(*layout));
    call.InOut(maxSeqLength, sizeof(*maxSeqLength));
    call.InOut(batchSize, sizeof(*batchSize));
    call.InOut(vectorSize, sizeof(*vectorSize));
    call.Value(arrayLengthRequested);
    call.InOut(seqLengthArray, static_cast<size_t>(arrayLengthRequested) * sizeof(int));
    call.InOut(fill, sizeof(fill));
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS) return status;
    if (type != nullptr) *type = actual;
    if (paddingFill != nullptr)
        memcpy(paddingFill, fill, actual == CUDNN_DATA_DOUBLE ? 8 : actual == CUDNN_DATA_HALF ? 2 : 4);
    return status;
}

// Messages for the program, which hears of a call before it returns, as with the real library.
namespace {
struct Report {
    void *data;
    cudnnCallback_t function;
};
std::mutex report_mutex;
Report report;

void deliver(void *data, int severity, char *message, size_t) {
    const auto *to = static_cast<const Report *>(data);
    cudnnDebug_t details;
    memcpy(&details, message, sizeof(details));
    details.pid = static_cast<unsigned long long>(getpid());  // not the one of the backend
    to->function(static_cast<cudnnSeverity_t>(severity), to->data, &details, message + sizeof(details));
}
}  // namespace

OVERRIDE(cudnnStatus_t, cudnnSetCallback, unsigned mask, void *data, cudnnCallback_t function) {
    void *name = nullptr;
    if (function != nullptr) {
        name = gvirtus::frontend::host_functions::Publish(deliver, new Report{data, function});
        Call::Listen();
    }
    Call call("gvirtusListenDnn");
    call.Value(mask);
    call.Opaque(name);
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status == CUDNN_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(report_mutex);
        report = {data, function};
    }
    return status;
}

OVERRIDE(cudnnStatus_t, cudnnGetCallback, unsigned *mask, void **data, cudnnCallback_t *function) {
    Call call("gvirtusDnnMask");
    call.InOut(mask, sizeof(*mask));
    call.Value<int>(data != nullptr);  // the library reports what is missing
    call.Value<int>(function != nullptr);
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS) return status;
    std::lock_guard<std::mutex> lock(report_mutex);
    *data = report.data;
    *function = report.function;
    return status;
}

#ifdef GVIRTUS_HAS_cudnnGnnAggSimpleForward
// The graph is a structure in host memory, with the addresses of arrays for the kernels.
namespace {
void send(Call &call, const cudnnGnnCscGraph_t *graph) {
    const cudnnGnnCscGraph_t g = graph == nullptr ? cudnnGnnCscGraph_t{} : *graph;
    call.In(graph, sizeof(*graph));
    if (!call.Placed(g.cscOffsets)) call.Array(g.cscOffsets, dnn::Numbers(g.nDstNodes + 1, g.idxType));
    for (const void *array : {g.cscIndices, g.mapCscToCoo, g.mapRevToCoo})
        if (!call.Placed(array)) call.Array(array, dnn::Numbers(g.nIndices, g.idxType));
}
template <class T>
void features(Call &call, T *pointer, std::int64_t rows, std::int64_t columns, cudnnDataType_t type) {
    if (!call.Placed(pointer)) call.Array(pointer, dnn::Numbers(rows * columns, type));
}
const void *itself(const void *stream) { return stream; }
}  // namespace

OVERRIDE(cudnnStatus_t, cudnnGnnAggSimpleForward, cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
         const void *nodeFeatures, const void *edgeFeatures, const void *concatFeatures,
         void *output, void *outPositions,
         int nodeFeatDim, int edgeFeatDim, int concatFeatDim, cudnnDataType_t dataType, cudnnGnnAggOp_t aggOp) {
    const cudnnGnnCscGraph_t g = graph == nullptr ? cudnnGnnCscGraph_t{} : *graph;
    const auto aggregated = Long(nodeFeatDim) + edgeFeatDim;
    Call call("gvirtusAggregateForward", "cudnnGnnAggSimpleForward");
    call.On(stream, itself);
    call.Value(stream);
    send(call, graph);
    features(call, nodeFeatures, g.nSrcNodes, nodeFeatDim, dataType);
    features(call, edgeFeatures, g.nIndices, edgeFeatDim, dataType);
    features(call, concatFeatures, g.nDstNodes, concatFeatDim, dataType);
    features(call, output, g.nDstNodes, aggregated + concatFeatDim, dataType);
    features(call, outPositions, g.nDstNodes, aggregated, g.idxType);
    call.Value(nodeFeatDim);
    call.Value(edgeFeatDim);
    call.Value(concatFeatDim);
    call.Value(dataType);
    call.Value(aggOp);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

OVERRIDE(cudnnStatus_t, cudnnGnnAggSimpleBackward, cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
         const void *gradOutput, const void *outPositions, void *gradNodeFeatures,
         void *gradEdgeFeatures, void *gradConcatFeatures,
         int nodeFeatDim, int edgeFeatDim, int concatFeatDim, cudnnDataType_t dataType, cudnnGnnAggOp_t aggOp) {
    const cudnnGnnCscGraph_t g = graph == nullptr ? cudnnGnnCscGraph_t{} : *graph;
    const auto aggregated = Long(nodeFeatDim) + edgeFeatDim;
    Call call("gvirtusAggregateBackward", "cudnnGnnAggSimpleBackward");
    call.On(stream, itself);
    call.Value(stream);
    send(call, graph);
    features(call, gradOutput, g.nDstNodes, aggregated + concatFeatDim, dataType);
    features(call, outPositions, g.nDstNodes, aggregated, g.idxType);
    features(call, gradNodeFeatures, g.nSrcNodes, nodeFeatDim, dataType);
    features(call, gradEdgeFeatures, g.nIndices, edgeFeatDim, dataType);
    features(call, gradConcatFeatures, g.nDstNodes, concatFeatDim, dataType);
    call.Value(nodeFeatDim);
    call.Value(edgeFeatDim);
    call.Value(concatFeatDim);
    call.Value(dataType);
    call.Value(aggOp);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}
#endif
