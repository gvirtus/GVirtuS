/** Objects of cuDNN for the sequences of calls; see sequences.py. */
#pragma once
#include "sequence.h"
#include <cudnn.h>
#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>
namespace api {
constexpr int kN = 2, kC = 4, kSide = 4;            // images: small, so that every result fits a buffer
constexpr int kSteps = 4, kBatch = 2, kVector = 4;  // recurrent networks
constexpr int kDepth = 8;                           // attention
// The states of dropout grow with the processors of the GPU.
constexpr size_t kStates = size_t{48} << 20, kStatesSize = size_t{16} << 20;

template <class T>
void make(Env&, cudnnHandle_t* h, const std::string&) {
    static const cudnnHandle_t shared = [] {
        cudnnHandle_t s;
        cudnnCreate(&s);
        return s;
    }();
    *h = shared;
}
template <class T>
void make(Env& e, cudnnTensorDescriptor_t* d, const std::string& key) {
    cudnnCreateTensorDescriptor(d);
    if (key == "probabilities" || key == "state" || key == "states") {
        const bool all = key == "probabilities";
        const int probabilities[] = {8, 2, 4}, state[] = {key == "states" ? 2 : 1, kBatch, kVector}, one[] = {8, 4, 1},
                  other[] = {kBatch * kVector, kVector, 1};
        cudnnSetTensorNdDescriptor(*d, CUDNN_DATA_FLOAT, 3, all ? probabilities : state, all ? one : other);
    } else if (key == "spread") {  // with room between the rows, the planes and the images
        const int sizes[] = {kN, kC, kSide, kSide}, strides[] = {120, 28, 6, 1};
        cudnnSetTensorNdDescriptor(*d, CUDNN_DATA_FLOAT, 4, sizes, strides);
    } else if (key == "channel") {
        cudnnSetTensor4dDescriptor(*d, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, kC, 1, 1);
    } else if (key == "groupScale" || key == "groupMean") {
        cudnnTensorDescriptor_t other;
        cudnnCreateTensorDescriptor(&other);
        const auto x = e.Object<cudnnTensorDescriptor_t>("xDesc", make<T>);
        cudnnDeriveNormTensorDescriptor(key == "groupScale" ? *d : other, key == "groupScale" ? other : *d, x,
                                        CUDNN_NORM_PER_CHANNEL, 1);
    } else if (key != "empty") {
        cudnnSetTensor4dDescriptor(*d, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, kN, kC, kSide, kSide);
    }
}
template <class T>
void make(Env&, cudnnFilterDescriptor_t* d, const std::string&) {
    cudnnCreateFilterDescriptor(d);
    cudnnSetFilter4dDescriptor(*d, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, kC, kC, 3, 3);
}
template <class T>
void make(Env&, cudnnConvolutionDescriptor_t* d, const std::string&) {
    cudnnCreateConvolutionDescriptor(d);
    cudnnSetConvolution2dDescriptor(*d, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
}
template <class T>
void make(Env&, cudnnPoolingDescriptor_t* d, const std::string&) {
    cudnnCreatePoolingDescriptor(d);
    cudnnSetPooling2dDescriptor(*d, CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, CUDNN_NOT_PROPAGATE_NAN, 3, 3, 1, 1, 1,
                                1);
}
template <class T>
void make(Env&, cudnnActivationDescriptor_t* d, const std::string& key) {
    cudnnCreateActivationDescriptor(d);
    cudnnSetActivationDescriptor(*d, key == "identity" ? CUDNN_ACTIVATION_IDENTITY : CUDNN_ACTIVATION_RELU,
                                 CUDNN_NOT_PROPAGATE_NAN, 0);
}
template <class T>
void make(Env&, cudnnLRNDescriptor_t* d, const std::string&) {
    cudnnCreateLRNDescriptor(d);
    cudnnSetLRNDescriptor(*d, 3, 1e-2, 0.75, 1);
}
template <class T>
void make(Env&, cudnnOpTensorDescriptor_t* d, const std::string&) {
    cudnnCreateOpTensorDescriptor(d);
    cudnnSetOpTensorDescriptor(*d, CUDNN_OP_TENSOR_MUL, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN);
}
template <class T>
void make(Env&, cudnnReduceTensorDescriptor_t* d, const std::string& key) {
    const bool indices = key == "maximum";
    cudnnCreateReduceTensorDescriptor(d);
    cudnnSetReduceTensorDescriptor(
        *d, indices ? CUDNN_REDUCE_TENSOR_MAX : CUDNN_REDUCE_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN,
        indices ? CUDNN_REDUCE_TENSOR_FLATTENED_INDICES : CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES);
}
template <class T>
void make(Env&, cudnnTensorTransformDescriptor_t* d, const std::string&) {
    const int32_t none[4] = {};
    const uint32_t fold[2] = {1, 1};
    cudnnCreateTensorTransformDescriptor(d);
    cudnnSetTensorTransformDescriptor(*d, 4, CUDNN_TENSOR_NHWC, none, none, fold, CUDNN_TRANSFORM_FOLD);
}
template <class T>
void make(Env&, cudnnSpatialTransformerDescriptor_t* d, const std::string&) {
    const int dims[] = {kN, kC, kSide, kSide};
    cudnnCreateSpatialTransformerDescriptor(d);
    cudnnSetSpatialTransformerNdDescriptor(*d, CUDNN_SAMPLER_BILINEAR, CUDNN_DATA_FLOAT, 4, dims);
}
template <class T>
void make(Env& e, cudnnDropoutDescriptor_t* d, const std::string&) {
    cudnnHandle_t h;
    make<T>(e, &h, "");
    cudnnCreateDropoutDescriptor(d);
    // The states are large: they stay in the work area, which is not compared.
    size_t size = 0;
    cudnnDropoutGetStatesSize(h, &size);
    cudnnSetDropoutDescriptor(*d, h, 0.5f, e.Hold(static_cast<char*>(e.Work()) + kStates), size, 7);
}
template <class T>
void make(Env&, cudnnCTCLossDescriptor_t* d, const std::string&) {
    cudnnCreateCTCLossDescriptor(d);
    cudnnSetCTCLossDescriptor_v8(*d, CUDNN_DATA_FLOAT, CUDNN_LOSS_NORMALIZATION_SOFTMAX, CUDNN_NOT_PROPAGATE_NAN, 2);
}
template <class T>
void make(Env& e, cudnnRNNDescriptor_t* d, const std::string& key) {
    const bool dropping = key == "dropping";
    cudnnDropoutDescriptor_t dropout = nullptr;
    if (dropping) make<T>(e, &dropout, "");
    cudnnCreateRNNDescriptor(d);
    cudnnSetRNNDescriptor_v8(*d, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL,
                             CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, kVector,
                             kVector, kVector, dropping ? 2 : 1, dropout,
                             key == "padded" ? CUDNN_RNN_PADDED_IO_ENABLED : CUDNN_RNN_PADDED_IO_DISABLED);
}
template <class T>
void make(Env&, cudnnRNNDataDescriptor_t* d, const std::string& key) {
    const bool packed = key == "packedData";
    const int lengths[kBatch] = {kSteps, packed || key == "paddedData" ? kSteps - 1 : kSteps};
    float fill = 0;
    cudnnCreateRNNDataDescriptor(d);
    cudnnSetRNNDataDescriptor(*d, CUDNN_DATA_FLOAT,
                              packed ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED
                                     : CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                              kSteps, kBatch, kVector,
                              lengths, &fill);
}
template <class T>
void make(Env&, cudnnAttnDescriptor_t* d, const std::string&) {
    cudnnCreateAttnDescriptor(d);
    cudnnSetAttnDescriptor(*d, 0, 2, 0.5, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, nullptr, nullptr,
                           kDepth, kDepth, kDepth, 4, 4, 4, kDepth, kSteps, kSteps, kBatch, 1);
}
template <class T>
void make(Env&, cudnnSeqDataDescriptor_t* d, const std::string&) {
    const int dims[] = {kSteps, kBatch, 1, kDepth}, lengths[] = {kSteps, kSteps};
    const cudnnSeqDataAxis_t axes[] = {CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BEAM_DIM,
                                       CUDNN_SEQDATA_VECT_DIM};
    cudnnCreateSeqDataDescriptor(d);
    cudnnSetSeqDataDescriptor(*d, CUDNN_DATA_FLOAT, 4, dims, axes, kBatch, lengths, nullptr);
}

// The fused operation that turns the running statistics of a batch normalization into a scale and a bias.
constexpr auto kFused = CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE;
template <class T>
void make(Env& e, cudnnFusedOpsConstParamPack_t* p, const std::string&) {
    cudnnCreateFusedOpsConstParamPack(p, kFused);
    auto statistics = e.Object<cudnnTensorDescriptor_t>("channel", make<T>);
    cudnnBatchNormMode_t mode = CUDNN_BATCHNORM_SPATIAL;
    cudnnFusedOpsPointerPlaceHolder_t given = CUDNN_PTR_ELEM_ALIGNED;
    cudnnSetFusedOpsConstParamPackAttribute(*p, CUDNN_PARAM_BN_MODE, &mode);
    for (auto l : {CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, CUDNN_PARAM_BN_EQSCALEBIAS_DESC})
        cudnnSetFusedOpsConstParamPackAttribute(*p, l, statistics);
    for (auto l : {CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PARAM_BN_BIAS_PLACEHOLDER,
                   CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER,
                   CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER})
        cudnnSetFusedOpsConstParamPackAttribute(*p, l, &given);
}
template <class T>
void make(Env& e, cudnnFusedOpsVariantParamPack_t* p, const std::string&) {
    cudnnCreateFusedOpsVariantParamPack(p, kFused);
    double epsilon = 1e-3;
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_BN_SCALE, e.Pinned(e.Device<float>("bnScale", Vector)));
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_BN_BIAS, e.Pinned(e.Device<float>("bnBias", Vector)));
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_BN_RUNNING_MEAN, e.Pinned(e.Device<float>("mean", Vector)));
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_BN_RUNNING_VAR,
                                              e.Pinned(e.Device<float>("variance", Vector)));
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_BN_EQSCALE, e.Pinned(e.Device<float>("eqScale", Junk)));
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_BN_EQBIAS, e.Pinned(e.Device<float>("eqBias", Junk)));
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_SCALAR_DOUBLE_BN_EPSILON, &epsilon);
    cudnnSetFusedOpsVariantParamPackAttribute(*p, CUDNN_PTR_WORKSPACE, e.Pinned(static_cast<char*>(e.Work())));
}
template <class T>
void make(Env&, cudnnFusedOpsPlan_t* p, const std::string&) {
    cudnnCreateFusedOpsPlan(p, kFused);
}

// The graph of one convolution.
using Graph = cudnnBackendDescriptor_t;
inline Graph create(cudnnBackendDescriptorType_t type) {
    Graph d = nullptr;
    cudnnBackendCreateDescriptor(type, &d);
    return d;
}
template <class V>
void set(Graph d, cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type, std::initializer_list<V> v) {
    cudnnBackendSetAttribute(d, name, type, v.size(), v.begin());
}
inline Graph tensor(int64_t id, std::initializer_list<int64_t> dims, std::initializer_list<int64_t> strides,
                    cudnnBackendAttributeName_t flag = CUDNN_ATTR_TENSOR_UNIQUE_ID) {
    Graph d = create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    set(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, {id});
    set(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, {int64_t{4}});
    set(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, {CUDNN_DATA_FLOAT});
    set(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, dims);
    set(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides);
    if (flag != CUDNN_ATTR_TENSOR_UNIQUE_ID) set(d, flag, CUDNN_TYPE_BOOLEAN, {true});
    cudnnBackendFinalize(d);
    return d;
}
/** `scaled` by a number, which the library reads in host memory when it executes the graph. */
inline Graph convolution(bool scaled = false) {
    // The engines that also scale want the channels last.
    constexpr int64_t kPlane = kSide * kSide, kSquare = 9;
    const std::initializer_list<int64_t> image = {kN, kC, kSide, kSide}, first = {kC * kPlane, kPlane, kSide, 1},
                                         last = {kC * kPlane, 1, kC * kSide, kC}, filter = {kC, kC, 3, 3},
                                         filter_first = {kC * kSquare, kSquare, 3, 1},
                                         filter_last = {kC * kSquare, 1, kC * 3, kC};
    const std::initializer_list<int64_t> ones = {1, 1}, &steps = scaled ? last : first;
    Graph c = create(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR),
          o = create(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR),
          g = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    set(c, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, {int64_t{2}});
    set(c, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, {CUDNN_DATA_FLOAT});
    set(c, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, {CUDNN_CROSS_CORRELATION});
    for (auto a : {CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                   CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES})
        set(c, a, CUDNN_TYPE_INT64, ones);
    cudnnBackendFinalize(c);
    set(o, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, {tensor('x', image, steps)});
    set(o, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        {tensor('w', filter, scaled ? filter_last : filter_first)});
    Graph y = scaled ? tensor('v', image, steps, CUDNN_ATTR_TENSOR_IS_VIRTUAL) : tensor('y', image, steps);
    set(o, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, {y});
    set(o, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {c});
    cudnnBackendFinalize(o);
    if (!scaled) {
        set(g, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, {o});
        return g;
    }
    Graph p = create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR), q = create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    set(p, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, {CUDNN_POINTWISE_MUL});
    set(p, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, {CUDNN_DATA_FLOAT});
    cudnnBackendFinalize(p);
    set(q, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, {p});
    set(q, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {y});
    set(q, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        {tensor('s', {1, 1, 1, 1}, {1, 1, 1, 1}, CUDNN_ATTR_TENSOR_IS_BY_VALUE)});
    set(q, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {tensor('y', image, steps)});
    cudnnBackendFinalize(q);
    set(g, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, {o, q});
    return g;
}
inline Graph product() {
    const std::initializer_list<int64_t> dims = {2, 8, 8}, steps = {64, 8, 1};
    Graph m = create(CUDNN_BACKEND_MATMUL_DESCRIPTOR), o = create(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR),
          g = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    set(m, CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, {CUDNN_DATA_FLOAT});
    cudnnBackendFinalize(m);
    set(o, CUDNN_ATTR_OPERATION_MATMUL_ADESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {tensor('x', dims, steps)});
    set(o, CUDNN_ATTR_OPERATION_MATMUL_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {tensor('w', dims, steps)});
    set(o, CUDNN_ATTR_OPERATION_MATMUL_CDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {tensor('y', dims, steps)});
    set(o, CUDNN_ATTR_OPERATION_MATMUL_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {m});
    cudnnBackendFinalize(o);
    set(g, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, {o});
    return g;
}
template <class T>
void make(Env& e, Graph* d, const std::string& key) {
    cudnnHandle_t handle;
    make<T>(e, &handle, "");
    if (key == "variantPack" || key == "scaledPack") {
        static float scale = 2.5;
        const auto x = static_cast<void*>(e.Hold(e.Device<float>("x", Vector))),
                   w = static_cast<void*>(e.Hold(e.Device<float>("w", General))),
                   y = static_cast<void*>(e.Hold(e.Device<float>("y", Junk)));
        *d = create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if (key == "scaledPack") {
            set(*d, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
                {int64_t{'x'}, int64_t{'w'}, int64_t{'s'}, int64_t{'y'}});
            set(*d, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, {x, w, static_cast<void*>(&scale), y});
        } else {
            set(*d, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, {int64_t{'x'}, int64_t{'w'}, int64_t{'y'}});
            set(*d, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, {x, w, y});
        }
        set(*d, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR,
            {static_cast<void*>(e.Hold(static_cast<char*>(e.Work())))});
        cudnnBackendFinalize(*d);
    } else if (key == "executionPlan" || key == "graphPlan" || key == "scaledPlan") {
        Graph g = key == "graphPlan" ? product() : convolution(key == "scaledPlan"),
              h = create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR),
              c = nullptr;
        std::vector<Graph> choices(16);
        for (Graph& choice : choices) choice = create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        set(g, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, {handle});
        cudnnBackendFinalize(g);
        set(h, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, {g});
        set(h, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, {CUDNN_HEUR_MODE_INSTANT});
        cudnnBackendFinalize(h);
        int64_t count = 0;
        cudnnBackendGetAttribute(h, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, choices.size(),
                                 &count, choices.data());
        for (int64_t i = 0; i < count && c == nullptr; i++) {
            Graph engine = create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
            cudnnBackendBehaviorNote_t notes[16];
            int64_t n = 0;
            cudnnBackendGetAttribute(choices[i], CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n,
                                     &engine);
            n = 0;
            cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE, 16, &n, notes);
            // Only some engines can add their kernels to a graph of CUDA.
            // The first releases of cuDNN 9 have no name for the note, and no such engine.
            const auto native = static_cast<cudnnBackendBehaviorNote_t>(3);
            const bool graphs = std::count(notes, notes + n, native) > 0;
            if (key != "graphPlan" || graphs) c = choices[i];
        }
        if (c == nullptr) c = choices[0];
        *d = create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
        set(*d, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, {c});
        set(*d, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, {handle});
        cudnnBackendFinalize(*d);
    } else {
        *d = create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    }
}
template <class T>
void make(Env&, cudaGraph_t* g, const std::string&) {
    cudaGraphCreate(g, 0);
}
/** Room for count numbers, and not a byte more: programs rely on what the library does not write. */
template <class T>
T* edge(size_t count) {
    const size_t page = sysconf(_SC_PAGESIZE);
    char* pages =
        static_cast<char*>(mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    mprotect(pages + page, page, PROT_NONE);
    return reinterpret_cast<T*>(pages + page) - count;
}
#ifdef CUDNN_GNN_OPS_H_
/** Four nodes, each with two neighbours, in compressed form. */
inline const cudnnGnnCscGraph_t* graph(Env& e) {
    static cudnnGnnCscGraph_t g;
    g = {e.Mine(e.Given<int>("offsets", {0, 2, 4, 6, 8}, true)),
         e.Mine(e.Given<int>("indices", {0, 1, 1, 2, 2, 3, 3, 0}, true)),
         nullptr,
         nullptr,
         4,
         4,
         8,
         CUDNN_DATA_INT32};
    return &g;
}
#endif
}  // namespace api
