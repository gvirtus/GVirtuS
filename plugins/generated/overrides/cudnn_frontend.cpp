/** Functions whose arguments depend on the content of others. */
#include <cudnn.h>
#include <gvirtus/frontend/Call.h>

using gvirtus::frontend::Call;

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
    call.Value(handle);
    call.Value(probsDesc);
    call.Opaque(probs);
    call.In(labels, count * sizeof(int));
    call.In(labelLengths, batch * sizeof(int));
    call.In(inputLengths, batch * sizeof(int));
    call.Opaque(costs);
    call.Value(gradientsDesc);
    call.Opaque(gradients);
    call.Value(algo);
    call.Value(desc);
    call.Opaque(workspace);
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
}  // namespace

OVERRIDE(cudnnStatus_t, cudnnSetFusedOpsConstParamPackAttribute, cudnnFusedOpsConstParamPack_t pack,
         cudnnFusedOpsConstParamLabel_t label, const void *param) {
    Call call("cudnnSetFusedOpsConstParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    if (is_descriptor(label)) call.Opaque(param); else call.In(param, sizeof(int));
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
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

OVERRIDE(cudnnStatus_t, cudnnSetFusedOpsVariantParamPackAttribute, cudnnFusedOpsVariantParamPack_t pack,
         cudnnFusedOpsVariantParamLabel_t label, void *param) {
    Call call("cudnnSetFusedOpsVariantParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    if (static_cast<int>(label) < kFirstNumber) call.Opaque(param); else call.InOut(param, 8);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

OVERRIDE(cudnnStatus_t, cudnnGetFusedOpsVariantParamPackAttribute, const cudnnFusedOpsVariantParamPack_t pack,
         cudnnFusedOpsVariantParamLabel_t label, void *param) {
    Call call("cudnnGetFusedOpsVariantParamPackAttribute");
    call.Value(pack);
    call.Value(label);
    call.InOut(param, 8);  // an address or a number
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
    if (paddingFill != nullptr) memcpy(paddingFill, fill, actual == CUDNN_DATA_DOUBLE ? 8 : actual == CUDNN_DATA_HALF ? 2 : 4);
    return status;
}
