/**
 * Functions of cuBLAS, cuBLASLt, cuSPARSE, cuSOLVER and NPP on a stream that is being captured, with every array, list
 * of addresses, work area and result in ordinary memory of the program, which changes them between two launches of the
 * graph. The GPU must reach all the memory of the host; argument "pinned" if it does not. "blas", "product", "sparse",
 * "solver", "images" and "numbers" run only that part. The output must be the one of the native execution.
 *
 *   g++ -std=c++17 captured_host_memory.cpp -o captured_host_memory -lcublasLt -lcublas -lcusparse -lcusolver \
 *       -lnppig -lnppial -lnppist -lnppc -lcudart
 */
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <nppi.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

/** Memory of the program. */
template <class T>
struct Memory {
    T *data = nullptr;
    size_t count;
    explicit Memory(size_t n, int seed = 0) : count(n) {
        void *memory = nullptr;
        if (pinned)
            CHECK(cudaMallocHost(&memory, n * sizeof(T)));
        else
            CHECK(posix_memalign(&memory, 256, n * sizeof(T)));  // work areas have to be aligned
        data = static_cast<T *>(memory);
        fill(seed);
    }
    ~Memory() {
        if (pinned)
            CHECK(cudaFreeHost(data));
        else
            free(data);
    }
    Memory(const Memory &) = delete;
    Memory &operator=(const Memory &) = delete;
    T &operator[](size_t i) { return data[i]; }
    /** Small integers, so that most results are exact. */
    void fill(int seed) {
        for (size_t i = 0; i < count; i++) data[i] = seed == 0 ? T{} : static_cast<T>((i * 7 + seed * 3) % 11);
    }
    void show(const char *name) const {
        double sum = 0;
        for (size_t i = 0; i < count; i++) sum += static_cast<double>(data[i]) * static_cast<double>(1 + i % 13);
        printf("  %-10s %.5g  first %.4g last %.4g\n", name, sum, static_cast<double>(data[0]),
               static_cast<double>(data[count - 1]));
    }
};
using Numbers = Memory<float>;
// Addresses are not to be filled with numbers.
template <>
void Memory<float *>::fill(int) {}
template <>
void Memory<NppiResizeBatchCXR>::fill(int) {}

/** What `functions` does to the stream, recorded in a graph. */
class Graph {
 public:
    Graph(cudaStream_t stream, cudaStreamCaptureMode mode, const std::function<void()> &functions) : mStream(stream) {
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaStreamBeginCapture(stream, mode));
        functions();
        cudaGraph_t graph = nullptr;
        if (!CHECK(cudaStreamEndCapture(stream, &graph))) return;
        CHECK(cudaGraphInstantiate(&mGraph, graph, 0));
        CHECK(cudaGraphDestroy(graph));
    }
    ~Graph() {
        if (mGraph != nullptr) CHECK(cudaGraphExecDestroy(mGraph));
    }
    void launch() {
        if (mGraph == nullptr) return;
        CHECK(cudaGraphLaunch(mGraph, mStream));
        CHECK(cudaStreamSynchronize(mStream));
    }

 private:
    cudaStream_t mStream;
    cudaGraphExec_t mGraph = nullptr;
};

// ---------------------------------------------------------------------------
void blas(cudaStream_t stream, cudaStream_t other, cudaStreamCaptureMode mode) {
    printf("cuBLAS, mode %d\n", static_cast<int>(mode));
    cublasHandle_t handle, outside;
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetStream(handle, stream));
    CHECK(cublasCreate(&outside));
    CHECK(cublasSetStream(outside, other));
    constexpr int n = 48, kBatch = 5;
    Numbers a(n * n, 1), b(n * n, 2), c((n + 3) * n, 3), x(3 * n, 4), y(n), batch(kBatch * n * n, 5), out(kBatch * n * n),
        elsewhere(n * n);
    Memory<float *> left(kBatch), right(kBatch), result(kBatch);
    for (int i = 0; i < kBatch; i++) {
        left[i] = batch.data + i * n * n, right[i] = batch.data + (kBatch - 1 - i) * n * n;
        result[i] = out.data + i * n * n;
    }
    const float one = 1, two = 2, zero = 0;
    Graph graph(stream, mode, [&] {
        CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, a.data, n, b.data, n, &two, c.data, n + 3));
        CHECK(cublasSgemv(handle, CUBLAS_OP_N, n, n, &one, c.data, n + 3, x.data, 3, &zero, y.data, 1));
        CHECK(cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, left.data, n, right.data, n, &zero,
                                 result.data, n, kBatch));
        if (mode == cudaStreamCaptureModeRelaxed) {  // another stream works as usual
            CHECK(cublasSgemm(outside, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a.data, n, b.data, n, &zero,
                              elsewhere.data, n));
            CHECK(cudaStreamSynchronize(other));
            elsewhere.show("meanwhile");
        }
    });
    for (int k = 1; k < 4; k++) {
        a.fill(k), c.fill(k + 1), batch.fill(k + 2), y.fill(0);
        graph.launch();
        c.show("c"), y.show("y"), out.show("batch");
    }
    CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a.data, n, b.data, n, &zero, c.data, n + 3));
    CHECK(cudaStreamSynchronize(stream));
    c.show("afterwards");
    CHECK(cublasDestroy(handle));
    CHECK(cublasDestroy(outside));
}

/** Factors and results of cuBLAS and cuSPARSE that are for the kernel, and not for the function. */
void numbers(cudaStream_t stream, cudaStreamCaptureMode mode) {
    printf("numbers for the kernels, mode %d\n", static_cast<int>(mode));
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetStream(handle, stream));
    CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    constexpr int n = 1000;
    Numbers x(n, 1), y(n, 2), factor(4, 3), dot(1), norm(1);
    Memory<int> largest(1);
    const auto run = [&] {
        CHECK(cublasSaxpy(handle, n, &factor[1], x.data, 1, y.data, 1));
        CHECK(cublasSdot(handle, n, x.data, 1, y.data, 1, dot.data));
        CHECK(cublasSasum(handle, n, y.data, 1, norm.data));
        CHECK(cublasIsamax(handle, n, y.data, 1, largest.data));
    };
    run();
    CHECK(cudaStreamSynchronize(stream));
    y.show("y"), dot.show("dot"), norm.show("sum"), largest.show("largest");
    Graph graph(stream, mode, run);
    for (int k = 1; k < 4; k++) {
        factor.fill(k), x.fill(k + 1), dot.fill(0);
        graph.launch();
        y.show("y"), dot.show("dot"), norm.show("sum"), largest.show("largest");
    }
    CHECK(cublasDestroy(handle));
}

// ---------------------------------------------------------------------------
void product(cudaStream_t stream, cudaStreamCaptureMode mode) {
    printf("cuBLASLt, mode %d\n", static_cast<int>(mode));
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t description;
    cublasLtMatrixLayout_t a, b, c;
    constexpr int m = 40, n = 24, k = 32;
    CHECK(cublasLtCreate(&handle));
    CHECK(cublasLtMatmulDescCreate(&description, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_32F, m, k, m));
    CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, k, n, k));
    CHECK(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, m, n, m));
    Numbers left(m * k, 1), right(k * n, 2), result(m * n), bias(m, 3), area(8 << 20);
    const float one = 1, zero = 0;
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    const void *address = bias.data;
    CHECK(cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CHECK(cublasLtMatmulDescSetAttribute(description, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &address, sizeof(address)));
    cublasLtMatmulPreference_t preference;
    cublasLtMatmulHeuristicResult_t found;
    int count = 0;
    CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CHECK(cublasLtMatmulAlgoGetHeuristic(handle, description, a, b, c, c, preference, 1, &found, &count));
    CHECK(cublasLtMatmulPreferenceDestroy(preference));
    {
        Graph graph(stream, mode, [&] {
            CHECK(cublasLtMatmul(handle, description, &one, left.data, a, right.data, b, &zero, result.data, c,
                                 result.data, c, &found.algo, area.data, found.workspaceSize, stream));
        });
        CHECK(cublasLtMatmulDescDestroy(description));  // the graph does not need it
        for (int i = 1; i < 4; i++) {
            left.fill(i), bias.fill(i + 1);
            graph.launch();
            result.show("product");
        }
    }
    CHECK(cublasLtMatrixLayoutDestroy(a));
    CHECK(cublasLtMatrixLayoutDestroy(b));
    CHECK(cublasLtMatrixLayoutDestroy(c));
    CHECK(cublasLtDestroy(handle));
}

// ---------------------------------------------------------------------------
/** A step of the conjugate gradient is a graph: cuSPARSE and cuBLAS work on the same vectors of the program. */
void sparse(cudaStream_t stream, cudaStreamCaptureMode mode) {
    printf("cuSPARSE, mode %d\n", static_cast<int>(mode));
    cusparseHandle_t handle;
    cublasHandle_t vectors;
    CHECK(cusparseCreate(&handle));
    CHECK(cusparseSetStream(handle, stream));
    CHECK(cublasCreate(&vectors));
    CHECK(cublasSetStream(vectors, stream));
    constexpr int n = 200, nonzeros = 3 * n - 2;
    Memory<int> offsets(n + 1), columns(nonzeros);
    Numbers values(nonzeros), p(n, 1), q(n), x(n), lower(n), middle(n), upper(n), right(n, 2), solved(n), dense(n, 3),
        some(7), area(1 << 20), more(1 << 20), others(1 << 20);
    Memory<int> where(7);
    for (int i = 0, k = 0; i < n; i++) {
        for (int j = i - 1; j <= i + 1; j++)
            if (j >= 0 && j < n) columns[k] = j, values[k++] = i == j ? 4.f : -1.f;
        offsets[i + 1] = k;
        lower[i] = i == 0 ? 0.f : -1.f, middle[i] = 4, upper[i] = i == n - 1 ? 0.f : -1.f;
    }
    for (int i = 0; i < 7; i++) where[i] = i * 20;
    const float one = 1, zero = 0, half = 0.5f;
    cusparseSpMatDescr_t matrix, triangle;
    cusparseDnVecDescr_t input, output, source, target, all;
    cusparseSpVecDescr_t picked;
    CHECK(cusparseCreateCsr(&matrix, n, n, nonzeros, offsets.data, columns.data, values.data, CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK(cusparseCreateCsr(&triangle, n, n, nonzeros, offsets.data, columns.data, values.data, CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diagonal = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK(cusparseSpMatSetAttribute(triangle, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
    CHECK(cusparseSpMatSetAttribute(triangle, CUSPARSE_SPMAT_DIAG_TYPE, &diagonal, sizeof(diagonal)));
    CHECK(cusparseCreateDnVec(&input, n, p.data, CUDA_R_32F));
    CHECK(cusparseCreateDnVec(&output, n, q.data, CUDA_R_32F));
    CHECK(cusparseCreateDnVec(&source, n, q.data, CUDA_R_32F));
    CHECK(cusparseCreateDnVec(&target, n, solved.data, CUDA_R_32F));
    CHECK(cusparseCreateDnVec(&all, n, dense.data, CUDA_R_32F));
    CHECK(cusparseCreateSpVec(&picked, n, 7, where.data, some.data, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                              CUDA_R_32F));
    const auto normal = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const auto multiply = static_cast<cusparseSpMVAlg_t>(0);
    const auto solve = static_cast<cusparseSpSVAlg_t>(0);
    size_t size = 0;
    CHECK(cusparseSpMV_bufferSize(handle, normal, &one, matrix, input, &zero, output, CUDA_R_32F, multiply, &size));
    if (size > area.count * sizeof(float)) printf("  the work area is small\n");
    cusparseSpSVDescr_t state;
    CHECK(cusparseSpSV_createDescr(&state));
    CHECK(cusparseSpSV_bufferSize(handle, normal, &one, triangle, source, target, CUDA_R_32F, solve, state, &size));
    CHECK(cusparseSpSV_analysis(handle, normal, &one, triangle, source, target, CUDA_R_32F, solve, state, more.data));
    CHECK(cusparseSgtsv2_nopivot_bufferSizeExt(handle, n, 1, lower.data, middle.data, upper.data, right.data, n,
                                               &size));
    {
        Graph graph(stream, mode, [&] {
            CHECK(cusparseSpMV(handle, normal, &one, matrix, input, &zero, output, CUDA_R_32F, multiply, area.data));
            CHECK(cublasSaxpy(vectors, n, &half, q.data, 1, x.data, 1));
            CHECK(cusparseSpSV_solve(handle, normal, &one, triangle, source, target, CUDA_R_32F, solve, state));
            CHECK(cublasSaxpy(vectors, n, &one, solved.data, 1, p.data, 1));
            CHECK(cusparseSgtsv2_nopivot(handle, n, 1, lower.data, middle.data, upper.data, right.data, n,
                                         others.data));
            CHECK(cusparseGather(handle, all, picked));
        });
        // The graph uses the arrays, not what described them.
        for (const auto v : {input, output, source, target, all}) CHECK(cusparseDestroyDnVec(v));
        CHECK(cusparseDestroySpVec(picked));
        CHECK(cusparseDestroySpMat(matrix));
        for (int k = 1; k < 4; k++) {
            for (int i = 0; i < nonzeros; i++) values[i] = values[i] * 2;
            p.fill(k), right.fill(k + 1), dense.fill(k + 2);
            graph.launch();
            p.show("p"), q.show("q"), x.show("x"), right.show("solution"), some.show("gathered");
        }
    }
    CHECK(cusparseSpSV_destroyDescr(state));
    CHECK(cusparseDestroySpMat(triangle));
    CHECK(cublasDestroy(vectors));
    CHECK(cusparseDestroy(handle));
}

// ---------------------------------------------------------------------------
void solver(cudaStream_t stream, cudaStreamCaptureMode mode) {
    printf("cuSOLVER, mode %d\n", static_cast<int>(mode));
    cusolverDnHandle_t handle;
    CHECK(cusolverDnCreate(&handle));
    CHECK(cusolverDnSetStream(handle, stream));
    constexpr int n = 32;
    Memory<double> a(n * n), b(n, 1), area(1 << 20);
    Memory<int> pivots(n), info(1), other(1);
    int size = 0;
    CHECK(cusolverDnDgetrf_bufferSize(handle, n, n, a.data, n, &size));
    {
        Graph graph(stream, mode, [&] {
            CHECK(cusolverDnDgetrf(handle, n, n, a.data, n, area.data, pivots.data, info.data));
            CHECK(cusolverDnDgetrs(handle, CUBLAS_OP_N, n, 1, a.data, n, pivots.data, b.data, n, other.data));
        });
        for (int k = 1; k < 4; k++) {
            a.fill(k), b.fill(k + 1), info[0] = other[0] = -7;
            for (int i = 0; i < n; i++) a[i * n + (i * 5 + 1) % n] += 100;
            graph.launch();
            b.show("solution"), pivots.show("pivots");
            printf("  info %d %d\n", info[0], other[0]);
        }
    }
    CHECK(cusolverDnDestroy(handle));
}

// ---------------------------------------------------------------------------
void images(cudaStream_t stream, cudaStreamCaptureMode mode) {
    printf("NPP, mode %d\n", static_cast<int>(mode));
    NppStreamContext context{};
    cudaDeviceProp properties;
    CHECK(cudaGetDevice(&context.nCudaDeviceId));
    CHECK(cudaGetDeviceProperties(&properties, context.nCudaDeviceId));
    context.hStream = stream;
    context.nMultiProcessorCount = properties.multiProcessorCount;
    context.nMaxThreadsPerMultiProcessor = properties.maxThreadsPerMultiProcessor;
    context.nSharedMemPerBlock = properties.sharedMemPerBlock;
    context.nCudaDevAttrComputeCapabilityMajor = properties.major;
    context.nCudaDevAttrComputeCapabilityMinor = properties.minor;
    CHECK(cudaStreamGetFlags(stream, &context.nStreamFlags));
    constexpr int kSide = 64, kStep = 80, kImages = 3;
    const NppiSize whole{kSide, kSide}, small{kSide / 2, kSide / 2};
    const NppiRect from{0, 0, kSide, kSide}, to{0, 0, kSide / 2, kSide / 2};
    Memory<Npp8u> a(kStep * kSide, 1), b(kStep * kSide, 2), sum(kStep * kSide), area(1 << 20),
        sources(kImages * kStep * kSide, 3), resized(kImages * kStep * kSide / 2);
    Memory<Npp64f> mean(1);
    Memory<NppiResizeBatchCXR> batch(kImages);
    for (int i = 0; i < kImages; i++)
        batch[i] = {sources.data + i * kStep * kSide, kStep, resized.data + i * kStep * kSide / 2, kStep};
    {
        Graph graph(stream, mode, [&] {
            CHECK(nppiAdd_8u_C1RSfs_Ctx(a.data, kStep, b.data, kStep, sum.data, kStep, whole, 0, context));
            CHECK(nppiMean_8u_C1R_Ctx(sum.data, kStep, whole, area.data, mean.data, context));
            CHECK(nppiResizeBatch_8u_C1R_Ctx(whole, from, small, to, NPPI_INTER_NN, batch.data, kImages, context));
        });
        for (int k = 1; k < 4; k++) {
            a.fill(k), sources.fill(k + 1), mean.fill(0);
            graph.launch();
            sum.show("sum"), mean.show("mean"), resized.show("resized");
        }
    }
}
}  // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string part;
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "pinned") == 0) pinned = true; else part = argv[i];
    const auto wanted = [&](const char *name) { return part.empty() || part == name; };
    cudaStream_t stream, other;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaStreamCreate(&other));
    for (const auto mode : {cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeGlobal}) {
        if (wanted("blas")) blas(stream, other, mode);
        if (wanted("numbers")) numbers(stream, mode);
        if (wanted("product")) product(stream, mode);
        if (wanted("sparse")) sparse(stream, mode);
        if (wanted("solver")) solver(stream, mode);
        if (wanted("images")) images(stream, mode);
    }
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaStreamDestroy(other));
    return 0;
}
