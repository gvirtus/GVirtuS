/**
 * Three uses of cuDNN that keep addresses for later, with every tensor and work area in ordinary memory of the program:
 * packs of parameters for fused operations, operations added to a graph of CUDA, and functions called on a stream that
 * is being captured. The program changes the tensors between two launches of the same graph. The GPU must reach all the
 * memory of the host; argument "pinned" if it does not. "fused", "graph" and "captured" run only that part. The output
 * must be the one of the native execution.
 *
 *   g++ -std=c++17 cudnn_host_memory.cpp -o cudnn_host_memory -lcudnn -lcudart
 */
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
bool pinned = false;

/** Prints the errors, which must be the native ones too. */
bool check(int status, const char *what) {
    if (status != 0) printf("  %s: error %d\n", what, status);
    return status == 0;
}
#define CHECK(call) check(static_cast<int>(call), #call)

/** An array of the program, full of small integers so that the results are exact. */
struct Numbers {
    float *data = nullptr;
    size_t count;
    explicit Numbers(size_t n, int seed = 0) : count(n) {
        void *memory = nullptr;
        if (pinned)
            CHECK(cudaMallocHost(&memory, n * sizeof(float)));
        else
            memory = malloc(n * sizeof(float));
        data = static_cast<float *>(memory);
        fill(seed);
    }
    ~Numbers() {
        if (pinned)
            CHECK(cudaFreeHost(data));
        else
            free(data);
    }
    Numbers(const Numbers &) = delete;
    Numbers &operator=(const Numbers &) = delete;
    void fill(int seed) {
        for (size_t i = 0; i < count; i++) data[i] = seed == 0 ? 0.f : static_cast<float>((i * 7 + seed * 3) % 11) - 4;
    }
    void show(const char *name) const {
        double sum = 0;
        for (size_t i = 0; i < count; i++) sum += data[i] * static_cast<double>(1 + i % 13);
        printf("  %-10s %.6g  first %.6g last %.6g\n", name, sum, data[0], data[count - 1]);
    }
};

// ---------------------------------------------------------------------------
// Fused operations
// ---------------------------------------------------------------------------
constexpr int kBatch = 4, kChannels = 8, kSide = 32, kFilters = 32;

cudnnTensorDescriptor_t tensor(int n, int c, int h, int w) {
    cudnnTensorDescriptor_t d;
    CHECK(cudnnCreateTensorDescriptor(&d));
    CHECK(cudnnSetTensor4dDescriptor(d, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, n, c, h, w));
    return d;
}
struct Descriptors {
    cudnnTensorDescriptor_t x = tensor(kBatch, kChannels, kSide, kSide), y = tensor(kBatch, kFilters, kSide, kSide),
                            inputs = tensor(1, kChannels, 1, 1), outputs = tensor(1, kFilters, 1, 1);
    cudnnFilterDescriptor_t w;
    cudnnConvolutionDescriptor_t convolution;
    cudnnActivationDescriptor_t activation;
    Descriptors() {
        CHECK(cudnnCreateFilterDescriptor(&w));
        CHECK(cudnnSetFilter4dDescriptor(w, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, kFilters, kChannels, 3, 3));
        CHECK(cudnnCreateConvolutionDescriptor(&convolution));
        CHECK(cudnnSetConvolution2dDescriptor(convolution, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
                                              CUDNN_DATA_FLOAT));
        CHECK(cudnnCreateActivationDescriptor(&activation));
        CHECK(cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0));
    }
    ~Descriptors() {
        for (const auto d : {x, y, inputs, outputs}) cudnnDestroyTensorDescriptor(d);
        cudnnDestroyFilterDescriptor(w);
        cudnnDestroyConvolutionDescriptor(convolution);
        cudnnDestroyActivationDescriptor(activation);
    }
};

struct Fused {
    cudnnHandle_t handle;
    cudnnFusedOpsConstParamPack_t constants;
    cudnnFusedOpsVariantParamPack_t variants;
    cudnnFusedOpsPlan_t plan;
    size_t size = 0;
    Fused(cudnnHandle_t h, const char *name, cudnnFusedOps_t operation) : handle(h) {
        printf("fused: %s\n", name);
        CHECK(cudnnCreateFusedOpsConstParamPack(&constants, operation));
        CHECK(cudnnCreateFusedOpsVariantParamPack(&variants, operation));
        CHECK(cudnnCreateFusedOpsPlan(&plan, operation));
        const cudnnBatchNormMode_t mode = CUDNN_BATCHNORM_SPATIAL_PERSISTENT;
        CHECK(cudnnSetFusedOpsConstParamPackAttribute(constants, CUDNN_PARAM_BN_MODE, &mode));
    }
    ~Fused() {
        CHECK(cudnnDestroyFusedOpsVariantParamPack(variants));
        CHECK(cudnnDestroyFusedOpsPlan(plan));
    }
    void describe(cudnnFusedOpsConstParamLabel_t label, const void *descriptor) {
        CHECK(cudnnSetFusedOpsConstParamPackAttribute(constants, label, descriptor));
    }
    void array(cudnnFusedOpsConstParamLabel_t place, cudnnFusedOpsVariantParamLabel_t label, const Numbers &numbers) {
        const cudnnFusedOpsPointerPlaceHolder_t holder = CUDNN_PTR_16B_ALIGNED;
        CHECK(cudnnSetFusedOpsConstParamPackAttribute(constants, place, &holder));
        CHECK(cudnnSetFusedOpsVariantParamPackAttribute(variants, label, numbers.data));
        void *found = nullptr;
        CHECK(cudnnGetFusedOpsVariantParamPackAttribute(variants, label, &found));
        if (found != numbers.data) printf("  the pack has another address\n");
    }
    /** The pack of constants is not needed once the plan exists. */
    bool make() {
        const bool made = CHECK(cudnnMakeFusedOpsPlan(handle, plan, constants, &size));
        CHECK(cudnnDestroyFusedOpsConstParamPack(constants));
        CHECK(cudnnSetFusedOpsVariantParamPackAttribute(
            variants, CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES, &size));
        return made;
    }
    void run(Numbers &area) {
        CHECK(cudnnSetFusedOpsVariantParamPackAttribute(variants, CUDNN_PTR_WORKSPACE, size ? area.data : nullptr));
        CHECK(cudnnFusedOpsExecute(handle, plan, variants));
        CHECK(cudaDeviceSynchronize());
    }
};

void fused_operations(cudnnHandle_t handle) {
    Numbers x(kBatch * kSide * kSide * kChannels, 1), y(kBatch * kSide * kSide * kFilters),
        w(kFilters * 9 * kChannels, 2), scale(kChannels, 3), bias(kChannels, 4), sum(kFilters), squares(kFilters),
        area(16 << 20);
    for (const bool forward : {true, false}) {
        Fused f(handle, forward ? "convolution and statistics" : "gradient of the filters",
                forward ? CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS : CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD);
        {
            Descriptors d;  // the pack keeps a copy of each
            f.describe(CUDNN_PARAM_XDESC, d.x);
            f.describe(CUDNN_PARAM_BN_EQSCALEBIAS_DESC, d.inputs);
            f.describe(CUDNN_PARAM_ACTIVATION_DESC, d.activation);
            f.describe(CUDNN_PARAM_CONV_DESC, d.convolution);
            f.describe(forward ? CUDNN_PARAM_WDESC : CUDNN_PARAM_DWDESC, d.w);
            f.describe(forward ? CUDNN_PARAM_YDESC : CUDNN_PARAM_DYDESC, d.y);
            if (forward) f.describe(CUDNN_PARAM_YSTATS_DESC, d.outputs);
        }
        f.array(CUDNN_PARAM_XDATA_PLACEHOLDER, CUDNN_PTR_XDATA, x);
        f.array(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE, scale);
        f.array(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS, bias);
        if (forward) {
            f.array(CUDNN_PARAM_WDATA_PLACEHOLDER, CUDNN_PTR_WDATA, w);
            f.array(CUDNN_PARAM_YDATA_PLACEHOLDER, CUDNN_PTR_YDATA, y);
            f.array(CUDNN_PARAM_YSUM_PLACEHOLDER, CUDNN_PTR_YSUM, sum);
            f.array(CUDNN_PARAM_YSQSUM_PLACEHOLDER, CUDNN_PTR_YSQSUM, squares);
        } else {
            f.array(CUDNN_PARAM_DWDATA_PLACEHOLDER, CUDNN_PTR_DWDATA, w);
            f.array(CUDNN_PARAM_DYDATA_PLACEHOLDER, CUDNN_PTR_DYDATA, y);
        }
        if (!f.make()) continue;
        for (int k = 1; k < 3; k++) {
            x.fill(k), (forward ? w : y).fill(k + 1), (forward ? y : w).fill(0);
            f.run(area);
            x.show("x"), y.show("y"), w.show("w");
            if (forward) sum.show("sum"), squares.show("squares");
        }
    }
    Numbers scales(kFilters, 5), biases(kFilters, 6), mean(kFilters), deviation(kFilters), running_mean(kFilters, 1),
        running_variance(kFilters, 2), equivalent_scale(kFilters), equivalent_bias(kFilters);
    for (size_t i = 0; i < kFilters; i++) {
        squares.data[i] = 100 + sum.data[i] * sum.data[i];
        running_variance.data[i] = i + 1;
    }
    for (const bool training : {true, false}) {
        Fused f(handle, training ? "statistics for training" : "statistics for inference",
                training ? CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING : CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE);
        {
            Descriptors d;
            if (training) f.describe(CUDNN_PARAM_YSTATS_DESC, d.outputs);
            f.describe(CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, d.outputs);
            f.describe(CUDNN_PARAM_BN_EQSCALEBIAS_DESC, d.outputs);
        }
        if (training) {
            f.array(CUDNN_PARAM_YSUM_PLACEHOLDER, CUDNN_PTR_YSUM, sum);
            f.array(CUDNN_PARAM_YSQSUM_PLACEHOLDER, CUDNN_PTR_YSQSUM, squares);
            f.array(CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER, CUDNN_PTR_BN_SAVED_MEAN, mean);
            f.array(CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER, CUDNN_PTR_BN_SAVED_INVSTD, deviation);
        }
        f.array(CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PTR_BN_SCALE, scales);
        f.array(CUDNN_PARAM_BN_BIAS_PLACEHOLDER, CUDNN_PTR_BN_BIAS, biases);
        f.array(CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_MEAN, running_mean);
        f.array(CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_VAR, running_variance);
        f.array(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE, equivalent_scale);
        f.array(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS, equivalent_bias);
        int64_t accumulated = kBatch * kSide * kSide;
        double factor = 0.5, epsilon = 0.25;
        if (training) {
            CHECK(cudnnSetFusedOpsVariantParamPackAttribute(f.variants, CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT,
                                                            &accumulated));
            CHECK(cudnnSetFusedOpsVariantParamPackAttribute(f.variants, CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR,
                                                            &factor));
        }
        CHECK(cudnnSetFusedOpsVariantParamPackAttribute(f.variants, CUDNN_SCALAR_DOUBLE_BN_EPSILON, &epsilon));
        if (!f.make()) continue;
        f.run(area);
        mean.show("mean"), deviation.show("deviation"), running_mean.show("running"), running_variance.show("variance");
        equivalent_scale.show("scale"), equivalent_bias.show("bias");
    }
}

// ---------------------------------------------------------------------------
// Operations described as graphs
// ---------------------------------------------------------------------------
using Graph = cudnnBackendDescriptor_t;
constexpr int64_t kSize = 16;

Graph create(cudnnBackendDescriptorType_t type) {
    Graph d = nullptr;
    CHECK(cudnnBackendCreateDescriptor(type, &d));
    return d;
}
template <class V>
void set(Graph d, cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type, std::vector<V> v) {
    CHECK(cudnnBackendSetAttribute(d, name, type, v.size(), v.data()));
}
Graph matrix(int64_t id) {
    const Graph d = create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    set<int64_t>(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, {id});
    set<cudnnDataType_t>(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, {CUDNN_DATA_FLOAT});
    set<int64_t>(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, {4});
    set<int64_t>(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, {1, kSize, kSize});
    set<int64_t>(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, {kSize * kSize, kSize, 1});
    CHECK(cudnnBackendFinalize(d));
    return d;
}
/** The product of two matrices; null if no engine can add it to a graph of CUDA. */
Graph product(cudnnHandle_t handle, int64_t &area) {
    const Graph m = create(CUDNN_BACKEND_MATMUL_DESCRIPTOR), o = create(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR),
                g = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR), h = create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    set<cudnnDataType_t>(m, CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, {CUDNN_DATA_FLOAT});
    CHECK(cudnnBackendFinalize(m));
    set<Graph>(o, CUDNN_ATTR_OPERATION_MATMUL_ADESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {matrix('a')});
    set<Graph>(o, CUDNN_ATTR_OPERATION_MATMUL_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {matrix('b')});
    set<Graph>(o, CUDNN_ATTR_OPERATION_MATMUL_CDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {matrix('c')});
    set<Graph>(o, CUDNN_ATTR_OPERATION_MATMUL_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, {m});
    CHECK(cudnnBackendFinalize(o));
    set<Graph>(g, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, {o});
    set<cudnnHandle_t>(g, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, {handle});
    CHECK(cudnnBackendFinalize(g));
    set<Graph>(h, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, {g});
    set<cudnnBackendHeurMode_t>(h, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, {CUDNN_HEUR_MODE_INSTANT});
    CHECK(cudnnBackendFinalize(h));
    std::vector<Graph> choices(16);
    for (Graph &c : choices) c = create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    int64_t count = 0, n = 0;
    CHECK(cudnnBackendGetAttribute(h, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, choices.size(),
                                   &count, choices.data()));
    Graph chosen = nullptr;
    for (int64_t i = 0; i < count && chosen == nullptr; i++) {
        Graph engine = create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
        cudnnBackendBehaviorNote_t notes[16];
        CHECK(cudnnBackendGetAttribute(choices[i], CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n,
                                       &engine));
        n = 0;
        cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE, 16, &n, notes);
        const auto native = static_cast<cudnnBackendBehaviorNote_t>(3);  // without a name in the first releases
        if (std::count(notes, notes + n, native) > 0) chosen = choices[i];
    }
    if (chosen == nullptr) return nullptr;
    const Graph plan = create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    set<cudnnHandle_t>(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, {handle});
    set<Graph>(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, {chosen});
    CHECK(cudnnBackendFinalize(plan));
    CHECK(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &n, &area));
    return plan;
}
Graph list_of(void *a, void *b, void *c, void *area) {
    const Graph list = create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    set<int64_t>(list, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, {'a', 'b', 'c'});
    set<void *>(list, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, {a, b, c});
    set<void *>(list, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, {area});
    CHECK(cudnnBackendFinalize(list));
    return list;
}

void launch(cudaGraphExec_t ready, cudaStream_t stream) {
    CHECK(cudaGraphLaunch(ready, stream));
    CHECK(cudaStreamSynchronize(stream));
}

void added_to_graph(cudnnHandle_t handle, cudaStream_t stream) {
    printf("operations in a graph of CUDA\n");
    int64_t size = 0;
    const Graph plan = product(handle, size);
    if (plan == nullptr) {
        printf("  no engine for graphs\n");
        return;
    }
    Numbers a(kSize * kSize, 1), b(kSize * kSize, 2), c(kSize * kSize), other(kSize * kSize, 3), d(kSize * kSize),
        area(size / sizeof(float) + 4);
    void *memory = nullptr;  // the second list mixes the two kinds of memory
    CHECK(cudaMalloc(&memory, b.count * sizeof(float)));
    CHECK(cudaMemcpy(memory, b.data, b.count * sizeof(float), cudaMemcpyHostToDevice));
    const Graph first = list_of(a.data, b.data, c.data, area.data),
                second = list_of(other.data, memory, d.data, area.data);
#if CUDNN_VERSION >= 90500
    cudaGraph_t graph;
    cudaGraphExec_t ready;
    CHECK(cudaGraphCreate(&graph, 0));
    if (!CHECK(cudnnBackendPopulateCudaGraph(handle, plan, first, graph))) return;
    CHECK(cudnnBackendDestroyDescriptor(first));
    CHECK(cudaGraphInstantiate(&ready, graph, 0));
    for (int k = 1; k < 4; k++) {
        a.fill(k), c.fill(0);
        launch(ready, stream);
        a.show("a"), c.show("c");
    }
    c.fill(0);
    if (CHECK(cudnnBackendUpdateCudaGraph(handle, plan, second, graph))) {
        cudaGraphExecUpdateResultInfo result{};
        CHECK(cudaGraphExecUpdate(ready, graph, &result));
        for (int k = 4; k < 6; k++) {
            other.fill(k), d.fill(0);
            launch(ready, stream);
            other.show("other"), c.show("c"), d.show("d");
        }
    }
    CHECK(cudaGraphExecDestroy(ready));
    CHECK(cudaGraphDestroy(graph));
#endif
    printf("the same, captured\n");
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    CHECK(cudnnBackendExecute(handle, plan, second));
    cudaGraph_t captured;
    cudaGraphExec_t again;
    if (!CHECK(cudaStreamEndCapture(stream, &captured))) return;
    CHECK(cudaGraphInstantiate(&again, captured, 0));
    for (int k = 6; k < 8; k++) {
        other.fill(k), d.fill(0);
        launch(again, stream);
        other.show("other"), d.show("d");
    }
    CHECK(cudaGraphExecDestroy(again));
    CHECK(cudaGraphDestroy(captured));
    CHECK(cudaFree(memory));
}

// ---------------------------------------------------------------------------
// Functions on a stream that is captured
// ---------------------------------------------------------------------------
void captured(cudnnHandle_t handle, cudaStream_t stream, cudnnHandle_t outside, cudaStream_t other,
              cudaStreamCaptureMode mode) {
    printf("functions on a captured stream, mode %d\n", static_cast<int>(mode));
    Descriptors d;
    cudnnPoolingDescriptor_t pooling;
    const cudnnTensorDescriptor_t pooled = tensor(kBatch, kFilters, kSide / 2, kSide / 2);
    CHECK(cudnnCreatePoolingDescriptor(&pooling));
    CHECK(cudnnSetPooling2dDescriptor(pooling, CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
    Numbers x(kBatch * kSide * kSide * kChannels, 1), w(kFilters * 9 * kChannels, 2),
        y(kBatch * kSide * kSide * kFilters), z(y.count), p(y.count / 4), q(p.count), scale(kFilters, 3),
        bias(kFilters, 4), mean(kFilters), variance(kFilters), saved_mean(kFilters), saved_deviation(kFilters),
        equivalent_scale(kFilters), equivalent_bias(kFilters), area(16 << 20);
    size_t size = 0, size_of_states = 0, size_of_mask = 0;
    const cudnnConvolutionFwdAlgo_t algorithm = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    CHECK(cudnnGetConvolutionForwardWorkspaceSize(handle, d.x, d.w, d.convolution, d.y, algorithm, &size));
    cudnnDropoutDescriptor_t dropout;
    CHECK(cudnnDropoutGetStatesSize(handle, &size_of_states));
    CHECK(cudnnDropoutGetReserveSpaceSize(d.y, &size_of_mask));
    Numbers states(size_of_states / sizeof(float) + 1), mask(size_of_mask / sizeof(float) + 1), kept(y.count);
    CHECK(cudnnCreateDropoutDescriptor(&dropout));
    CHECK(cudnnSetDropoutDescriptor(dropout, handle, 0.5f, states.data, size_of_states, 7));
    const float one = 1, zero = 0;
    Fused f(handle, "statistics for inference", CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE);
    f.describe(CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, d.outputs);
    f.describe(CUDNN_PARAM_BN_EQSCALEBIAS_DESC, d.outputs);
    f.array(CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PTR_BN_SCALE, scale);
    f.array(CUDNN_PARAM_BN_BIAS_PLACEHOLDER, CUDNN_PTR_BN_BIAS, bias);
    f.array(CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_MEAN, mean);
    f.array(CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, CUDNN_PTR_BN_RUNNING_VAR, variance);
    f.array(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE, equivalent_scale);
    f.array(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS, equivalent_bias);
    double epsilon = 0.25;
    CHECK(cudnnSetFusedOpsVariantParamPackAttribute(f.variants, CUDNN_SCALAR_DOUBLE_BN_EPSILON, &epsilon));
    f.make();
    CHECK(cudnnSetFusedOpsVariantParamPackAttribute(f.variants, CUDNN_PTR_WORKSPACE, f.size ? area.data : nullptr));
    CHECK(cudnnActivationForward(handle, d.activation, &one, d.inputs, x.data, &zero, d.inputs, q.data));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaStreamBeginCapture(stream, mode));
    q.show("earlier");  // the program reads a result while the stream is captured
    CHECK(cudnnConvolutionForward(handle, &one, d.x, x.data, d.w, w.data, d.convolution, algorithm, area.data, size,
                                  &zero, d.y, y.data));
    CHECK(cudnnBatchNormalizationForwardTraining(handle, CUDNN_BATCHNORM_SPATIAL, &one, &zero, d.y, y.data, d.y, z.data,
                                                 d.outputs, scale.data, bias.data, 0.5, mean.data, variance.data, 0.25,
                                                 saved_mean.data, saved_deviation.data));
    CHECK(cudnnActivationForward(handle, d.activation, &one, d.y, z.data, &zero, d.y, z.data));
    CHECK(cudnnPoolingForward(handle, pooling, &one, d.y, z.data, &zero, pooled, p.data));
    CHECK(cudnnFusedOpsExecute(handle, f.plan, f.variants));
    CHECK(cudnnDropoutForward(handle, dropout, d.y, y.data, d.y, kept.data, mask.data, size_of_mask));
    if (mode == cudaStreamCaptureModeRelaxed) {  // another stream still works as usual
        CHECK(cudnnActivationForward(outside, d.activation, &one, d.inputs, x.data, &zero, d.inputs, q.data));
        CHECK(cudaStreamSynchronize(other));
        q.show("meanwhile");
    }
    cudaGraph_t graph;
    cudaGraphExec_t ready;
    if (!CHECK(cudaStreamEndCapture(stream, &graph))) return;
    y.show("y before");
    CHECK(cudaGraphInstantiate(&ready, graph, 0));
    CHECK(cudaGraphDestroy(graph));
    for (int k = 1; k < 4; k++) {
        x.fill(k), y.fill(0);
        launch(ready, stream);
        x.show("x"), y.show("y"), z.show("z"), p.show("pooled"), mean.show("mean"), variance.show("variance");
        equivalent_scale.show("scale"), equivalent_bias.show("bias"), kept.show("dropout");
    }
    CHECK(cudaGraphExecDestroy(ready));
    CHECK(cudnnDestroyDropoutDescriptor(dropout));
    CHECK(cudnnDestroyPoolingDescriptor(pooling));
    CHECK(cudnnDestroyTensorDescriptor(pooled));
}
}  // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string part;
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "pinned") == 0) pinned = true; else part = argv[i];
    const auto wanted = [&](const char *name) { return part.empty() || part == name; };
    cudnnHandle_t handle, outside;
    cudaStream_t stream, other;
    CHECK(cudnnCreate(&handle));
    CHECK(cudnnCreate(&outside));
    if (wanted("fused")) fused_operations(handle);
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaStreamCreate(&other));
    CHECK(cudnnSetStream(handle, stream));
    CHECK(cudnnSetStream(outside, other));
    if (wanted("graph")) added_to_graph(handle, stream);
    for (const auto mode : {cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeGlobal})
        if (wanted("captured")) captured(handle, stream, outside, other, mode);
    CHECK(cudnnDestroy(handle));
    CHECK(cudnnDestroy(outside));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaStreamDestroy(other));
    return 0;
}
