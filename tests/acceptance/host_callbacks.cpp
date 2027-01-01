/**
 * Functions, files and memory of the program that the libraries use by themselves: loggers, the CPU routine of
 * cublasXt, the allocators of nvJPEG, and results of NPP in host memory. What changes at each run, as addresses and
 * times, is not printed: the output must be the one of the native execution.
 *
 *   g++ -std=c++17 host_callbacks.cpp -lnvjpeg -lnppist -lnppc -lcublasLt -lcublas -lcusparse -lcudart
 *
 * The argument "pageable" adds results of NPP in pageable memory, which natively need a GPU that can read it.
 * With -DWITH_CUDNN and -lcudnn it also listens to cuDNN, from version 9.
 */
#include <cublasLt.h>
#include <cublasXt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <npp.h>
#include <nvjpeg.h>
#ifdef WITH_CUDNN
#include <cudnn.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace {
/** Numbers and addresses become #. */
std::string stable(const std::string &text) {
    static const std::regex number("(0[xX])+[0-9a-fA-F]*|[0-9a-fA-F]{9,}|[0-9]+(\\.[0-9]+)*");
    std::string out = std::regex_replace(text, number, "#");
    while (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}
std::string temporary(const char *name) {
    const char *directory = getenv("TMPDIR");
    return std::string(directory != nullptr ? directory : "/tmp") + "/" + name + "-" +
           std::to_string(getpid()) + "-" + std::to_string(rand());
}
/** The content of a log, without the lines that describe the machine. */
void show(const std::string &name) {
    std::ifstream file(name);
    printf("  file %s\n", file ? "" : "missing");
    for (std::string line; std::getline(file, line);)
        if (line.find("COMPILED") == std::string::npos && line.find("Time") == std::string::npos &&
            line.find("Process") == std::string::npos)
            printf("  | %.100s\n", stable(line).c_str());
}

// ---------------------------------------------------------------------------
int lines = 0, blocks = 0;
void blas_line(const char *line) {
    if (strstr(line, "function") != nullptr) printf("  cuBLAS says %.60s\n", stable(line).c_str());
    lines++;
}
void blas_logger() {
    const std::string name = temporary("gvirtus-blas");
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasLogCallback callback = blas_line;
    printf("callback at first: %d", cublasGetLoggerCallback(&callback));
    printf(" %d, %d\n", callback == nullptr, cublasGetLoggerCallback(nullptr));
    float *data, one = 1;
    cudaMalloc(reinterpret_cast<void **>(&data), 64);
    printf("configure: %d\n", cublasLoggerConfigure(1, 0, 0, name.c_str()));
    cublasSaxpy(handle, 8, &one, data, 1, data, 1);
    show(name);
    printf("set: %d\n", cublasSetLoggerCallback(blas_line));
    printf("get: %d", cublasGetLoggerCallback(&callback));
    printf(" %d\n", callback == blas_line);
    cublasSaxpy(handle, 8, &one, data, 1, data, 1);
    printf("lines: %d\n", lines);  // heard before the call returned
    show(name);
    printf("without a file: %d\n", cublasLoggerConfigure(1, 0, 0, nullptr));
    cublasSscal(handle, 8, &one, data, 1);
    printf("lines: %d\n", lines);
    printf("bad file: %d\n", cublasLoggerConfigure(1, 0, 0, "/no/such/directory/log"));
    cublasSscal(handle, 8, &one, data, 1);
    printf("lines: %d\n", lines);
    printf("off: %d\n", cublasLoggerConfigure(0, 0, 0, nullptr));
    cublasSscal(handle, 8, &one, data, 1);
    printf("lines: %d\n", lines);
    printf("unset: %d\n", cublasSetLoggerCallback(nullptr));
    cudaFree(data);
    cublasDestroy(handle);
    remove(name.c_str());
}

const char *who = "";
void message(int level, const char *function, const char *text) {
    if (strstr(function, "File") != nullptr) return;  // the backend always receives an open file
    printf("  %s says %d %s: %.120s\n", who, level, function, stable(text).c_str());
}
/** cuBLASLt and cuSPARSE have the same interface. `work` is something to hear about. */
template <class SetCallback, class SetFile, class OpenFile, class SetLevel, class Work>
void logger(const char *library, SetCallback set_callback, SetFile set_file, OpenFile open_file, SetLevel set_level,
            Work work) {
    who = library;
    const std::string name = temporary("gvirtus-log"), other = temporary("gvirtus-log");
    printf("%s, bad file: %d\n", library, static_cast<int>(open_file("/no/such/directory/log")));
    FILE *file = fopen(name.c_str(), "w");
    printf("file: %d\n", static_cast<int>(set_file(file)));
    printf("level: %d\n", static_cast<int>(set_level(5)));
    work();
    show(name);
    printf("callback: %d\n", static_cast<int>(set_callback(message)));
    work();
    printf("open: %d\n", static_cast<int>(open_file(other.c_str())));
    fclose(file);
    work();
    printf("no callback: %d\n", static_cast<int>(set_callback(nullptr)));
    work();
    printf("level: %d\n", static_cast<int>(set_level(0)));
    work();
    std::ifstream text(other);
    int count = 0;
    for (std::string line; std::getline(text, line);) count++;
    printf("lines in the other file: %d\n", count);
    remove(name.c_str());
    remove(other.c_str());
}

// ---------------------------------------------------------------------------
int products = 0;
template <class T>
void multiply(const char *transa, const char *transb, const int *m, const int *n, const int *k, const T *alpha,
              const T *a, const int *lda, const T *b, const int *ldb, const T *beta, T *c, const int *ldc) {
    products++;
    const bool ta = *transa != 'N' && *transa != 'n', tb = *transb != 'N' && *transb != 'n';
    for (int j = 0; j < *n; j++) {
        std::vector<T> column(*m);
        for (int l = 0; l < *k; l++) {
            const T factor = tb ? b[j + static_cast<size_t>(l) * *ldb] : b[l + static_cast<size_t>(j) * *ldb];
            for (int i = 0; i < *m; i++)
                column[i] += factor * (ta ? a[l + static_cast<size_t>(i) * *lda] : a[i + static_cast<size_t>(l) * *lda]);
        }
        for (int i = 0; i < *m; i++) {
            T &result = c[i + static_cast<size_t>(j) * *ldc];
            result = *alpha * column[i] + *beta * result;
        }
    }
}
template <class T, class Gemm>
void cpu_routine(const char *name, cublasXtOpType_t type, Gemm gemm) {
    const int m = 700, n = 900, k = 600, ld = 1024;
    std::vector<T> a(ld * ld), b(ld * ld), first(ld * ld), second;
    for (int i = 0; i < ld * ld; i++) a[i] = i % 7, b[i] = i % 5, first[i] = i % 3;
    second = first;
    cublasXtHandle_t handle;
    int device = 0;
    cublasXtCreate(&handle);
    cublasXtDeviceSelect(handle, 1, &device);
    cublasXtSetBlockDim(handle, 256);
    const T alpha = 2, beta = 3;
    printf("%s without the CPU: %d\n", name, gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, a.data(), ld, b.data(),
                                              ld, &beta, first.data(), ld));
    printf("routine: %d\n", cublasXtSetCpuRoutine(handle, CUBLASXT_GEMM, type, reinterpret_cast<void *>(multiply<T>)));
    printf("ratio: %d\n", cublasXtSetCpuRatio(handle, CUBLASXT_GEMM, type, 0.5f));
    products = 0;
    printf("with the CPU: %d\n", gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, a.data(), ld, b.data(), ld, &beta,
                                      second.data(), ld));
    double total = 0;
    for (const T &x : second) total += x;
    printf("used: %d, same: %d, total %.0f\n", products > 0, memcmp(first.data(), second.data(), first.size() * sizeof(T)) == 0,
           total);
    for (int operation = CUBLASXT_SYRK; operation < CUBLASXT_ROUTINE_MAX; operation++)
        printf("%d%s", cublasXtSetCpuRoutine(handle, static_cast<cublasXtBlasOp_t>(operation), type,
                                             reinterpret_cast<void *>(multiply<T>)),
               operation + 1 < CUBLASXT_ROUTINE_MAX ? " " : "\n");
    printf("none: %d\n", cublasXtSetCpuRoutine(handle, CUBLASXT_GEMM, type, nullptr));
    cublasXtDestroy(handle);
}

// ---------------------------------------------------------------------------
std::map<void *, size_t> owned;
int took(const char *kind, int status, void *pointer, size_t size) {
    printf("  %s %zu\n", kind, size);
    owned[pointer] = size;
    blocks++;
    return status;
}
int gave(const char *kind, void *pointer) {
    printf("  %s of %zu\n", kind, owned.count(pointer) != 0 ? owned[pointer] : 0);
    owned.erase(pointer);
    blocks--;
    return 0;
}
int device_take(void **p, size_t size) {
    const int status = cudaMalloc(p, size);
    return took("device", status, *p, size);
}
int device_give(void *p) { return gave("device free", p) + cudaFree(p); }
int pinned_take(void **p, size_t size, unsigned flags) {
    const int status = cudaHostAlloc(p, size, flags);
    return took(flags == 0 ? "pinned" : "pinned with flags", status, *p, size);
}
int pinned_give(void *p) { return gave("pinned free", p) + cudaFreeHost(p); }
int context = 5;
int device_take_v2(void *data, void **p, size_t size, cudaStream_t) { return data == &context ? device_take(p, size) : 1; }
int device_give_v2(void *data, void *p, size_t, cudaStream_t) { return data == &context ? device_give(p) : 1; }
int pinned_take_v2(void *data, void **p, size_t size, cudaStream_t) { return data == &context ? pinned_take(p, size, 0) : 1; }
int pinned_give_v2(void *data, void *p, size_t, cudaStream_t) { return data == &context ? pinned_give(p) : 1; }
int refuse(void **, size_t) { return 1; }

/** An image is encoded, then decoded with each pair of allocators. */
void images() {
    const int side = 64;
    nvjpegHandle_t handle;
    nvjpegEncoderState_t encoder;
    nvjpegEncoderParams_t parameters;
    nvjpegCreateSimple(&handle);
    nvjpegEncoderStateCreate(handle, &encoder, nullptr);
    nvjpegEncoderParamsCreate(handle, &parameters, nullptr);
    nvjpegEncoderParamsSetSamplingFactors(parameters, NVJPEG_CSS_444, nullptr);
    nvjpegImage_t image{};
    cudaMalloc(reinterpret_cast<void **>(&image.channel[0]), side * side * 3);
    image.pitch[0] = side * 3;
    cudaMemset(image.channel[0], 100, side * side * 3);
    nvjpegEncodeImage(handle, encoder, parameters, &image, NVJPEG_INPUT_RGBI, side, side, nullptr);
    size_t length = 0;
    nvjpegEncodeRetrieveBitstream(handle, encoder, nullptr, &length, nullptr);
    std::vector<unsigned char> file(length);
    nvjpegEncodeRetrieveBitstream(handle, encoder, file.data(), &length, nullptr);

    nvjpegDevAllocator_t device{device_take, device_give}, bad{refuse, device_give};
    nvjpegPinnedAllocator_t pinned{pinned_take, pinned_give};
    nvjpegDevAllocatorV2_t device_v2{device_take_v2, device_give_v2, &context};
    nvjpegPinnedAllocatorV2_t pinned_v2{pinned_take_v2, pinned_give_v2, &context};
    for (int version = 0; version < 7; version++) {
        nvjpegHandle_t own = nullptr;
        nvjpegJpegState_t state;
        const int status = version == 0   ? nvjpegCreate(NVJPEG_BACKEND_DEFAULT, &device, &own)
                           : version == 1 ? nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, &device, &pinned, 0, &own)
                           : version == 2 ? nvjpegCreateExV2(NVJPEG_BACKEND_DEFAULT, &device_v2, &pinned_v2, 0, &own)
                           : version == 3 ? nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, &pinned, 0, &own)
                           : version == 4 ? nvjpegCreateExV2(NVJPEG_BACKEND_DEFAULT, &device_v2, nullptr, 0, &own)
                           : version == 5 ? nvjpegCreateExV2(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, 0, &own)
                                          : nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, &bad, nullptr, 0, &own);
        printf("nvJPEG, allocators %d: %d\n", version, status);
        if (status != 0) continue;
        printf("state: %d\n", nvjpegJpegStateCreate(own, &state));
        cudaMemset(image.channel[0], 0, side * side * 3);
        printf("decode: %d\n", nvjpegDecode(own, state, file.data(), length, NVJPEG_OUTPUT_RGBI, &image, nullptr));
        cudaDeviceSynchronize();
        std::vector<unsigned char> pixels(side * side * 3);
        cudaMemcpy(pixels.data(), image.channel[0], pixels.size(), cudaMemcpyDeviceToHost);
        long total = 0;
        for (const unsigned char x : pixels) total += x;
        printf("total %ld\n", total);
        nvjpegJpegStateDestroy(state);
        nvjpegDestroy(own);
        printf("left: %d\n", blocks);
    }
    for (int version = 0; version < 3; version++) {
        nvjpegBufferPinned_t buffer;
        nvjpegBufferDevice_t other;
        printf("buffers %d: %d %d\n", version,
               version == 0   ? nvjpegBufferPinnedCreate(handle, nullptr, &buffer)
               : version == 1 ? nvjpegBufferPinnedCreate(handle, &pinned, &buffer)
                              : nvjpegBufferPinnedCreateV2(handle, &pinned_v2, &buffer),
               version == 0   ? nvjpegBufferDeviceCreate(handle, nullptr, &other)
               : version == 1 ? nvjpegBufferDeviceCreate(handle, &device, &other)
                              : nvjpegBufferDeviceCreateV2(handle, &device_v2, &other));
        size_t size = 7;
        void *pointer = &size;
        int status = nvjpegBufferPinnedRetrieve(buffer, &size, &pointer);
        printf("empty: %d, %zu %d\n", status, size, pointer == nullptr);
#if CUDART_VERSION > 12000
        printf("sizes: %d %d\n", nvjpegBufferPinnedResize(buffer, 10000, nullptr), nvjpegBufferDeviceResize(other, 9000, nullptr));
        status = nvjpegBufferPinnedRetrieve(buffer, &size, &pointer);
        printf("retrieve: %d, %zu %d, of the program: %d\n", status, size, pointer != nullptr, owned.count(pointer) != 0);
        memset(pointer, 1, size);  // the program may use it
#endif
        nvjpegBufferPinnedDestroy(buffer);
        nvjpegBufferDeviceDestroy(other);
        printf("left: %d\n", blocks);
    }
    cudaFree(image.channel[0]);
    nvjpegEncoderParamsDestroy(parameters);
    nvjpegEncoderStateDestroy(encoder);
    nvjpegDestroy(handle);
}

// ---------------------------------------------------------------------------
/** Kernels write these results, in any memory that the device can reach. Only the expected elements change. */
bool with_pageable = false;
template <class T, class Function>
void result(const char *name, Function function) {
    for (const bool pinned : {false, true}) {
        if (!pinned && !with_pageable) continue;
        T local[8], *values = local;
        if (pinned) cudaHostAlloc(reinterpret_cast<void **>(&values), sizeof(local), cudaHostAllocDefault);
        for (int i = 0; i < 8; i++) values[i] = 77;
        const int status = function(values);
        cudaDeviceSynchronize();
        printf("%s, %s: %d ", name, pinned ? "pinned" : "pageable", status);
        for (int i = 0; i < 8; i++) printf(" %g", static_cast<double>(values[i]));
        printf("\n");
        if (pinned) cudaFreeHost(values);
    }
}
void statistics() {
    const int side = 128, pitch = side * 4;
    const NppiSize size{side, side};
    std::vector<Npp8u> pixels(pitch * side);
    for (size_t i = 0; i < pixels.size(); i++) pixels[i] = (i * 31 + i / 97) % 251;
    Npp8u *a, *b, *work;
    cudaMalloc(reinterpret_cast<void **>(&a), pixels.size());
    cudaMalloc(reinterpret_cast<void **>(&b), pixels.size());
    cudaMalloc(reinterpret_cast<void **>(&work), 64 << 20);
    cudaMemcpy(a, pixels.data(), pixels.size(), cudaMemcpyHostToDevice);
    for (Npp8u &x : pixels) x = x / 2 + 3;
    cudaMemcpy(b, pixels.data(), pixels.size(), cudaMemcpyHostToDevice);
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    NppStreamContext c{};
    c.nMultiProcessorCount = p.multiProcessorCount;
    c.nMaxThreadsPerMultiProcessor = p.maxThreadsPerMultiProcessor;
    c.nSharedMemPerBlock = p.sharedMemPerMultiprocessor;
    c.nCudaDevAttrComputeCapabilityMajor = p.major;
    c.nCudaDevAttrComputeCapabilityMinor = p.minor;
    result<Npp64f>("sum", [&](Npp64f *v) { return nppiSum_8u_C1R_Ctx(a, pitch, size, work, v, c); });
    result<Npp64f>("sums", [&](Npp64f *v) { return nppiSum_8u_C4R_Ctx(a, pitch, size, work, v, c); });
    result<Npp64f>("means", [&](Npp64f *v) { return nppiMean_8u_AC4R_Ctx(a, pitch, size, work, v, c); });
    result<Npp64f>("deviation", [&](Npp64f *v) { return nppiMean_StdDev_8u_C1R_Ctx(a, pitch, size, work, v, v + 4, c); });
    result<Npp8u>("extremes", [&](Npp8u *v) { return nppiMinMax_8u_C4R_Ctx(a, pitch, size, v, v + 4, work, c); });
    result<int>("positions", [&](int *v) {
        return nppiMaxIndx_8u_C3R_Ctx(a, pitch, size, work, reinterpret_cast<Npp8u *>(v + 7), v, v + 4, c);
    });
    result<Npp64f>("norms", [&](Npp64f *v) { return nppiNormDiff_L2_8u_C3R_Ctx(a, pitch, b, pitch, size, v, work, c); });
    result<Npp64f>("error", [&](Npp64f *v) { return nppiMaximumError_8u_C4R_Ctx(a, pitch, b, pitch, size, v, work, c); });
    result<Npp64f>("products", [&](Npp64f *v) { return nppiDotProd_8u64f_C3R_Ctx(a, pitch, b, pitch, size, v, work, c); });
    result<Npp32f>("quality", [&](Npp32f *v) { return nppiPSNR_8u_C3R_Ctx(a, pitch, b, pitch, size, v, work, c); });
    result<Npp32f>("similarity", [&](Npp32f *v) { return nppiSSIM_8u_C1R_Ctx(a, pitch, b, pitch, size, v, work, c); });
    result<int>("counts", [&](int *v) {
        Npp8u low[3] = {10, 20, 30}, high[3] = {100, 90, 80};
        return nppiCountInRange_8u_C3R_Ctx(a, pitch, size, v, low, high, work, c);
    });
    result<Npp64f>("bad step", [&](Npp64f *v) { return nppiSum_8u_C1R_Ctx(a, 1, size, work, v, c); });
    cudaFree(a);
    cudaFree(b);
    cudaFree(work);
}

#ifdef WITH_CUDNN
void heard(cudnnSeverity_t severity, void *data, const cudnnDebug_t *details, const char *text) {
    const std::string first = std::string(text).substr(0, strcspn(text, "\n"));
    printf("  cuDNN says %d %d %d: %s\n", severity, data == &context, details->cudnnStatus, stable(first).c_str());
}
void networks() {
    unsigned mask = 9;
    void *data = &mask;
    cudnnCallback_t function = heard;
    printf("cuDNN: %d", cudnnGetCallback(&mask, &data, &function));
    printf(" %u %d %d\n", mask, data == nullptr, function == nullptr);
    printf("set: %d\n", cudnnSetCallback(CUDNN_SEV_ERROR_EN | CUDNN_SEV_WARNING_EN | CUDNN_SEV_INFO_EN, &context, heard));
    printf("get: %d", cudnnGetCallback(&mask, &data, &function));
    printf(" %u %d %d\n", mask, data == &context, function == heard);
    cudnnTensorDescriptor_t tensor;
    const int good[4] = {1, 2, 3, 4}, bad[4] = {1, 2, 3, -4};
    printf("create: %d\n", cudnnCreateTensorDescriptor(&tensor));
    printf("good: %d\n", cudnnSetTensorNdDescriptor(tensor, CUDNN_DATA_FLOAT, 4, good, good));
    printf("bad: %d\n", cudnnSetTensorNdDescriptor(tensor, CUDNN_DATA_FLOAT, 4, bad, bad));
    printf("unset: %d\n", cudnnSetCallback(0, nullptr, nullptr));
    printf("get: %d", cudnnGetCallback(&mask, &data, &function));
    printf(" %u %d %d, %d\n", mask, data == nullptr, function == nullptr, cudnnGetCallback(nullptr, nullptr, nullptr));
    printf("destroy: %d\n", cudnnDestroyTensorDescriptor(tensor));
}
#endif
}  // namespace

int main(int argc, char **argv) {
    with_pageable = argc > 1 && strcmp(argv[1], "pageable") == 0;
    setvbuf(stdout, nullptr, _IOLBF, 65536);
    srand(static_cast<unsigned>(time(nullptr)));
    cudaSetDevice(0);
    blas_logger();
    cublasLtHandle_t products_handle;
    cublasLtCreate(&products_handle);
    logger("cuBLASLt", cublasLtLoggerSetCallback, cublasLtLoggerSetFile, cublasLtLoggerOpenFile, cublasLtLoggerSetLevel, [&] {
        cublasLtMatmulAlgo_t algorithm{};
        cublasLtMatmulAlgoInit(products_handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                               CUDA_R_32F, 9999, &algorithm);
    });
    cublasLtDestroy(products_handle);
    logger("cuSPARSE", cusparseLoggerSetCallback, cusparseLoggerSetFile, cusparseLoggerOpenFile, cusparseLoggerSetLevel, [] {
        cusparseMatDescr_t description;
        cusparseCreateMatDescr(&description);
        cusparseDestroyMatDescr(description);
    });
    cpu_routine<float>("float", CUBLASXT_FLOAT, cublasXtSgemm);
    cpu_routine<double>("double", CUBLASXT_DOUBLE, cublasXtDgemm);
    images();
    statistics();
#ifdef WITH_CUDNN
    networks();
#endif
    printf("end\n");
    return 0;
}
