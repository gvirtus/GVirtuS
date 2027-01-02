/**
 * One feature for each run, so that one that fails does not hide the others.
 *
 *     features list [one|several|ranks]     names: for one device, for several devices or processes, for MPI
 *     features NAME
 *
 * Prints: name,status,result. Status: ok; wrong, the result is not what it should be; error, a call failed, and the
 * result is the name of the error; skipped, there are not enough devices. The result does not depend on the machine,
 * hence it must be that of the native run.
 */
#include "common.h"

#include <cublas_v2.h>
#include <cuda.h>
#include <cufft.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <functional>
#include <thread>

struct Skip {};
struct Wrong { std::string why; };
struct Failed { std::string error; };
#define TRY(call)                                                        \
    do {                                                                 \
        const cudaError_t error_ = (call);                               \
        if (error_ != cudaSuccess) throw Failed{cudaGetErrorName(error_)}; \
    } while (0)
static void expect(bool right, const char *what) {
    if (!right) throw Wrong{what};
}

constexpr int kCount = 1 << 20;

__global__ void square(const int *in, int *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * in[i] + 1;
}
__global__ void add(int *data, int n, int value) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += value;
}
__global__ void count_odd(const int *in, int n, unsigned *total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (in[i] & 1)) atomicAdd(total, 1);
}
__global__ void sample(cudaTextureObject_t t, float *out, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x < w) out[y * w + x] = tex2D<float>(t, x + 0.75f, y + 0.25f);
}
__global__ void slow(int *data, int n, int rounds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = data[i];
    for (int r = 0; r < rounds; r++) x = x * 1664525u + 1013904223u;
    data[i] = static_cast<int>(x);
}
__global__ void say(int n) { printf("kernel says %d\n", n + static_cast<int>(threadIdx.x)); }

static std::vector<int> numbers(int seed = 1) {
    std::vector<int> v(kCount);
    for (int i = 0; i < kCount; i++) v[i] = static_cast<int>(mix(seed, i) & 0x7fff);
    return v;
}
static int *on_device(const std::vector<int> &v) {
    int *p;
    TRY(cudaMalloc(&p, v.size() * sizeof(int)));
    TRY(cudaMemcpy(p, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
    return p;
}
static std::vector<int> from_device(const int *p, int n = kCount) {
    std::vector<int> v(n);
    TRY(cudaMemcpy(v.data(), p, n * sizeof(int), cudaMemcpyDeviceToHost));
    return v;
}
static std::string hex(std::uint64_t x) {
    char text[17];
    snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(x));
    return text;
}
static std::string result(const std::vector<int> &v) { return hex(digest(v.data(), v.size())); }
static int blocks(int n) { return (n + 255) / 256; }
static int several() {
    int n;
    TRY(cudaGetDeviceCount(&n));
    if (n < 2) throw Skip();
    return n;
}

using Feature = std::function<std::string()>;
struct Entry {
    const char *name, *group;
    Feature run;
};

static std::string kernel() {
    const auto in = numbers();
    int *a = on_device(in), *b = on_device(in);
    square<<<blocks(kCount), 256>>>(a, b, kCount);
    const auto out = from_device(b);
    for (int i = 0; i < kCount; i++) expect(out[i] == in[i] * in[i] + 1, "square");
    return result(out);
}
static std::string streams() {
    std::vector<int> all;
    std::vector<cudaStream_t> s(8);
    std::vector<int *> p(8);
    std::vector<std::vector<int>> host;
    for (int i = 0; i < 8; i++) host.push_back(numbers(i));
    for (int i = 0; i < 8; i++) {
        TRY(cudaStreamCreate(&s[i]));
        TRY(cudaMalloc(&p[i], kCount * sizeof(int)));
        TRY(cudaMemcpyAsync(p[i], host[i].data(), kCount * sizeof(int), cudaMemcpyHostToDevice, s[i]));
        add<<<blocks(kCount), 256, 0, s[i]>>>(p[i], kCount, i);
        TRY(cudaMemcpyAsync(host[i].data(), p[i], kCount * sizeof(int), cudaMemcpyDeviceToHost, s[i]));
    }
    for (int i = 0; i < 8; i++) {
        TRY(cudaStreamSynchronize(s[i]));
        expect(host[i][5] == numbers(i)[5] + i, "stream");
        all.insert(all.end(), host[i].begin(), host[i].end());
    }
    return result(all);
}
static std::string events() {
    int *p = on_device(numbers());
    cudaStream_t a, b;
    cudaEvent_t start, done;
    TRY(cudaStreamCreate(&a));
    TRY(cudaStreamCreate(&b));
    TRY(cudaEventCreate(&start));
    TRY(cudaEventCreate(&done));
    TRY(cudaEventRecord(start, a));
    slow<<<blocks(kCount), 256, 0, a>>>(p, kCount, 20000);
    TRY(cudaEventRecord(done, a));
    TRY(cudaStreamWaitEvent(b, done, 0));
    add<<<blocks(kCount), 256, 0, b>>>(p, kCount, 1);
    TRY(cudaStreamSynchronize(b));
    float ms = 0;
    TRY(cudaEventElapsedTime(&ms, start, done));
    expect(ms > 0, "time of the kernel");
    return result(from_device(p));
}
static std::string copy_2d() {
    const auto in = numbers();
    int *p;
    size_t pitch;
    TRY(cudaMallocPitch(&p, &pitch, 1000 * sizeof(int), 1000));
    TRY(cudaMemcpy2D(p, pitch, in.data(), 1024 * sizeof(int), 1000 * sizeof(int), 1000, cudaMemcpyHostToDevice));
    std::vector<int> out(1000000);
    TRY(cudaMemcpy2D(out.data(), 1000 * sizeof(int), p, pitch, 1000 * sizeof(int), 1000, cudaMemcpyDeviceToHost));
    for (int y = 0; y < 1000; y++) expect(memcmp(&out[y * 1000], &in[y * 1024], 4000) == 0, "row");
    return result(out);
}
static std::string texture() {
    constexpr int w = 256, h = 128;
    std::vector<float> in(w * h), out(w * h);
    for (int i = 0; i < w * h; i++) in[i] = static_cast<float>(mix(3, i) & 0xff);
    cudaArray_t array;
    const auto format = cudaCreateChannelDesc<float>();
    TRY(cudaMallocArray(&array, &format, w, h));
    TRY(cudaMemcpy2DToArray(array, 0, 0, in.data(), w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice));
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    cudaTextureDesc how{};
    how.filterMode = cudaFilterModeLinear;
    how.addressMode[0] = how.addressMode[1] = cudaAddressModeClamp;
    how.readMode = cudaReadModeElementType;
    cudaTextureObject_t object;
    TRY(cudaCreateTextureObject(&object, &resource, &how, nullptr));
    float *p;
    TRY(cudaMalloc(&p, w * h * sizeof(float)));
    sample<<<dim3(1, h), 256>>>(object, p, w, h);
    TRY(cudaMemcpy(out.data(), p, w * h * sizeof(float), cudaMemcpyDeviceToHost));
    return hex(digest(out.data(), out.size()));
}
static std::string managed() {
    int *p;
    TRY(cudaMallocManaged(&p, kCount * sizeof(int)));
    const auto in = numbers();
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < kCount; i++) p[i] = in[i] + round;
        add<<<blocks(kCount), 256>>>(p, kCount, 7);
        TRY(cudaDeviceSynchronize());
        for (int i = 0; i < kCount; i++) expect(p[i] == in[i] + round + 7, "shared memory");
    }
    return result(std::vector<int>(p, p + kCount));
}
static std::string mapped() {
    int *host, *device;
    TRY(cudaHostAlloc(&host, kCount * sizeof(int), cudaHostAllocMapped));
    TRY(cudaHostGetDevicePointer(&device, host, 0));
    const auto in = numbers();
    memcpy(host, in.data(), kCount * sizeof(int));
    add<<<blocks(kCount), 256>>>(device, kCount, 3);
    TRY(cudaDeviceSynchronize());
    expect(host[9] == in[9] + 3, "mapped memory");
    return result(std::vector<int>(host, host + kCount));
}
static std::string callback() {
    static std::atomic<int> called{0};
    cudaStream_t s;
    TRY(cudaStreamCreate(&s));
    int *p = on_device(numbers());
    for (int i = 0; i < 10; i++) {
        add<<<blocks(kCount), 256, 0, s>>>(p, kCount, 1);
        TRY(cudaLaunchHostFunc(s, [](void *by) { called += *static_cast<int *>(by); }, new int(i)));
    }
    TRY(cudaStreamSynchronize(s));
    expect(called == 45, "calls");
    return result(from_device(p));
}
static std::string pool() {
    cudaStream_t s;
    TRY(cudaStreamCreate(&s));
    const auto in = numbers();
    std::vector<int> out(kCount);
    for (int i = 0; i < 50; i++) {
        int *p;
        TRY(cudaMallocAsync(&p, kCount * sizeof(int), s));
        TRY(cudaMemcpyAsync(p, in.data(), kCount * sizeof(int), cudaMemcpyHostToDevice, s));
        add<<<blocks(kCount), 256, 0, s>>>(p, kCount, i);
        TRY(cudaMemcpyAsync(out.data(), p, kCount * sizeof(int), cudaMemcpyDeviceToHost, s));
        TRY(cudaFreeAsync(p, s));
    }
    TRY(cudaStreamSynchronize(s));
    expect(out[3] == in[3] + 49, "last round");
    return result(out);
}
static std::string graph() {
    int *p = on_device(numbers());
    cudaStream_t s;
    cudaGraph_t g;
    cudaGraphExec_t ready;
    TRY(cudaStreamCreate(&s));
    TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 1; i <= 4; i++) add<<<blocks(kCount), 256, 0, s>>>(p, kCount, i);
    TRY(cudaStreamEndCapture(s, &g));
    TRY(cudaGraphInstantiate(&ready, g, 0));
    for (int i = 0; i < 100; i++) TRY(cudaGraphLaunch(ready, s));
    TRY(cudaStreamSynchronize(s));
    const auto out = from_device(p);
    expect(out[8] == numbers()[8] + 1000, "launches");
    return result(out);
}
static std::string atomics() {
    const auto in = numbers();
    int *p = on_device(in);
    unsigned *total, host = 0, right = 0;
    for (const int x : in) right += x & 1;
    TRY(cudaMalloc(&total, sizeof(*total)));
    TRY(cudaMemset(total, 0, sizeof(*total)));
    count_odd<<<blocks(kCount), 256>>>(p, kCount, total);
    TRY(cudaMemcpy(&host, total, sizeof(host), cudaMemcpyDeviceToHost));
    expect(host == right, "sum");
    return std::to_string(host);
}
static std::string print_in_kernel() {
    fflush(stdout);
    int ends[2];
    if (pipe(ends) != 0) throw Failed{"pipe"};
    const int before = dup(1);
    dup2(ends[1], 1);
    say<<<1, 1>>>(41);
    const cudaError_t e = cudaDeviceSynchronize();
    fflush(stdout);
    dup2(before, 1);
    close(ends[1]);
    TRY(e);
    char text[64] = "";
    const ssize_t n = read(ends[0], text, sizeof(text) - 1);
    expect(n > 0 && strcmp(text, "kernel says 41\n") == 0, "text");
    return "41";
}
static std::string reports_errors() {
    int *p = nullptr;
    expect(cudaMalloc(&p, size_t{1} << 46) == cudaErrorMemoryAllocation, "too much memory");
    int n;
    TRY(cudaGetDeviceCount(&n));
    expect(cudaSetDevice(n) == cudaErrorInvalidDevice, "a device too many");
    return "both";
}
static std::string blas() {
    constexpr int n = 512;
    std::vector<double> a(n * n), b(n * n), c(n * n);
    for (int i = 0; i < n * n; i++) a[i] = mix(1, i) & 0xff, b[i] = mix(2, i) & 0xff;  // the products are exact
    double *pa, *pb, *pc;
    for (double **p : {&pa, &pb, &pc}) TRY(cudaMalloc(p, n * n * sizeof(double)));
    TRY(cudaMemcpy(pa, a.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(pb, b.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));
    cublasHandle_t h;
    const double one = 1, zero = 0;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw Failed{"cublasCreate"};
    if (cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, pa, n, pb, n, &zero, pc, n) != CUBLAS_STATUS_SUCCESS)
        throw Failed{"cublasDgemm"};
    TRY(cudaMemcpy(c.data(), pc, n * n * sizeof(double), cudaMemcpyDeviceToHost));
    double right = 0;
    for (int k = 0; k < n; k++) right += a[k * n + 3] * b[7 * n + k];
    expect(c[7 * n + 3] == right, "product");
    return hex(digest(c.data(), c.size()));
}
static std::string fft() {
    constexpr int n = 4096;
    std::vector<cufftComplex> in(n), out(n);
    for (int i = 0; i < n; i++) in[i] = {static_cast<float>(mix(5, i) & 0xff), 0};
    cufftComplex *p;
    TRY(cudaMalloc(&p, n * sizeof(*p)));
    TRY(cudaMemcpy(p, in.data(), n * sizeof(*p), cudaMemcpyHostToDevice));
    cufftHandle plan;
    if (cufftPlan1d(&plan, n, CUFFT_C2C, 1) != CUFFT_SUCCESS) throw Failed{"cufftPlan1d"};
    if (cufftExecC2C(plan, p, p, CUFFT_FORWARD) != CUFFT_SUCCESS) throw Failed{"cufftExecC2C"};
    TRY(cudaMemcpy(out.data(), p, n * sizeof(*p), cudaMemcpyDeviceToHost));
    float sum = 0;
    for (const auto &x : in) sum += x.x;
    expect(out[0].x == sum, "sum of the signal");
    return hex(digest(reinterpret_cast<const float *>(out.data()), 2 * n));
}
static std::string threads() {
    std::vector<std::string> results(8), errors(8);
    std::vector<std::thread> all;
    for (int t = 0; t < 8; t++)
        all.emplace_back([&, t] {
            try {
                results[t] = kernel();
            } catch (const Failed &e) {
                errors[t] = e.error;
            } catch (const Wrong &w) {
                errors[t] = w.why;
            }
        });
    for (auto &t : all) t.join();
    for (const auto &e : errors) if (!e.empty()) throw Failed{e};
    for (const auto &r : results) expect(r == results[0], "threads");
    return results[0];
}

// Several devices of a program.
static std::string all_devices() {
    const int n = several();
    std::string first;
    for (int d = 0; d < n; d++) {
        TRY(cudaSetDevice(d));
        const std::string r = kernel();
        expect(first.empty() || r == first, "device");
        first = r;
    }
    return first;
}
static std::string different_devices() {
    const int n = several();
    std::vector<std::string> ids;
    for (int d = 0; d < n; d++) {
        cudaDeviceProp p;
        TRY(cudaGetDeviceProperties(&p, d));
        const std::string id(p.uuid.bytes, 16);
        for (const auto &other : ids) expect(other != id, "the same GPU twice");
        ids.push_back(id);
    }
    return "different";
}
static std::string thread_each() {
    const int n = several();
    std::vector<std::string> results(n), errors(n);
    std::vector<std::thread> all;
    for (int d = 0; d < n; d++)
        all.emplace_back([&, d] {
            try {
                TRY(cudaSetDevice(d));
                for (int i = 0; i < 5; i++) results[d] = kernel();
            } catch (const Failed &e) {
                errors[d] = e.error;
            } catch (const Wrong &w) {
                errors[d] = w.why;
            }
        });
    for (auto &t : all) t.join();
    for (const auto &e : errors) if (!e.empty()) throw Failed{e};
    for (const auto &r : results) expect(r == results[0], "device");
    return results[0];
}
static std::string copy_between() {
    const int other = several() - 1;  // the farthest: with GPUs of several machines, on another one
    const auto in = numbers();
    int *a = on_device(in), *b;
    TRY(cudaSetDevice(other));
    TRY(cudaMalloc(&b, kCount * sizeof(int)));
    TRY(cudaMemcpyPeer(b, other, a, 0, kCount * sizeof(int)));
    add<<<blocks(kCount), 256>>>(b, kCount, 1);
    TRY(cudaMemcpy(a, b, kCount * sizeof(int), cudaMemcpyDeviceToDevice));
    TRY(cudaDeviceSynchronize());
    const auto out = from_device(a);
    expect(out[1] == in[1] + 1, "copy");
    return result(out);
}
static std::string peer_kernel() {
    const int other = several() - 1;  // the farthest: with GPUs of several machines, on another one
    int can = 0;
    TRY(cudaDeviceCanAccessPeer(&can, other, 0));
    if (!can) throw Skip();
    const auto in = numbers();
    int *a = on_device(in), *b;
    TRY(cudaDeviceSynchronize());
    TRY(cudaSetDevice(other));
    TRY(cudaDeviceEnablePeerAccess(0, 0));
    TRY(cudaMalloc(&b, kCount * sizeof(int)));
    square<<<blocks(kCount), 256>>>(a, b, kCount);  // it reads the memory of device 0
    const auto out = from_device(b);
    expect(out[2] == in[2] * in[2] + 1, "memory of the other device");
    return result(out);
}
static std::string event_between() {
    const int other = several() - 1;  // the farthest: with GPUs of several machines, on another one
    int *a = on_device(numbers()), *b;
    cudaStream_t s0, s1;
    cudaEvent_t done;
    TRY(cudaStreamCreate(&s0));
    TRY(cudaEventCreate(&done));
    slow<<<blocks(kCount), 256, 0, s0>>>(a, kCount, 20000);
    TRY(cudaEventRecord(done, s0));
    TRY(cudaSetDevice(other));
    TRY(cudaMalloc(&b, kCount * sizeof(int)));
    TRY(cudaStreamCreate(&s1));
    TRY(cudaStreamWaitEvent(s1, done, 0));
    TRY(cudaMemcpyPeerAsync(b, other, a, 0, kCount * sizeof(int), s1));
    TRY(cudaStreamSynchronize(s1));
    return result(from_device(b));
}
/** As libraries do that keep one stream, of the first device, for the memory of all. The copy comes after what is in
 * it. */
static std::string other_stream() {
    const int last = several() - 1;
    const auto expected = numbers();
    TRY(cudaSetDevice(0));
    cudaStream_t stream;
    TRY(cudaStreamCreate(&stream));
    int *first = on_device(expected);
    TRY(cudaSetDevice(last));
    for (const size_t count : {size_t{1000}, (size_t{20} << 20) + 3}) {
        std::vector<char> in(count), out(count);
        randomize(in.data(), count, count);
        char *p;
        TRY(cudaMalloc(&p, count));
        TRY(cudaMemset(p, 0xff, count));
        TRY(cudaSetDevice(0));
        add<<<blocks(kCount), 256, 0, stream>>>(first, kCount, 1);
        TRY(cudaGetLastError());
        TRY(cudaMemcpyAsync(p, in.data(), count, cudaMemcpyHostToDevice, stream));
        TRY(cudaMemcpyAsync(out.data(), p, count, cudaMemcpyDeviceToHost, stream));
        TRY(cudaStreamSynchronize(stream));
        expect(memcmp(in.data(), out.data(), count) == 0, "a copy for the stream of another device");
        TRY(cudaMemcpy2DAsync(p, 64, in.data() + 32, 32, 16, 15, cudaMemcpyHostToDevice, stream));
        TRY(cudaMemcpy2DAsync(out.data(), 16, p, 64, 16, 15, cudaMemcpyDeviceToHost, stream));
        TRY(cudaStreamSynchronize(stream));
        for (int row = 0; row < 15; row++)
            expect(memcmp(&out[16 * row], &in[32 + 32 * row], 16) == 0, "a matrix for the stream of another device");
        TRY(cudaSetDevice(last));
        TRY(cudaFree(p));
    }
    TRY(cudaSetDevice(0));
    TRY(cudaStreamDestroy(stream));
    return result(from_device(first));
}
/** What programs ask the driver again and again, and the stack of contexts, as UCX uses it: it changes the device. */
static std::string contexts() {
    const int last = several() - 1;
    const auto expected = numbers();
    for (int round = 0; round < 2; round++)
        for (int d = 0; d <= last; d++) {
            int driver = -1, runtime = -2;
            expect(cuDeviceGetAttribute(&driver, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, d) == CUDA_SUCCESS, "an attribute");
            TRY(cudaDeviceGetAttribute(&runtime, cudaDevAttrPciBusId, d));
            expect(driver == runtime, "an attribute of a device");
        }
    TRY(cudaSetDevice(last));
    int *there = on_device(expected);
    CUcontext context = nullptr, popped = nullptr;
    for (int round = 0; round < 3; round++) {
        int ordinal = -1, device = -1;
        const auto address = reinterpret_cast<CUdeviceptr>(there + round);
        TRY(cudaSetDevice(0));
        expect(cuPointerGetAttribute(&ordinal, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, address) == CUDA_SUCCESS &&
                   ordinal == last,
               "the device of an address");
        expect(cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, address) == CUDA_SUCCESS, "its context");
        expect(cuCtxPushCurrent(context) == CUDA_SUCCESS, "a context on the stack");
        TRY(cudaGetDevice(&device));
        expect(device == last, "the device of the context on the stack");
        int *more = on_device(expected);  // without an address that tells the device
        add<<<blocks(kCount), 256>>>(more, kCount, round);
        TRY(cudaGetLastError());
        expect(from_device(more)[5] == expected[5] + round, "a kernel in the context on the stack");
        TRY(cudaFree(more));
        expect(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == context, "a context taken from the stack");
        TRY(cudaGetDevice(&device));
        expect(device == 0, "the device after that");
    }
    const auto out = from_device(there);
    TRY(cudaFree(there));
    return result(out);
}
/** Pinned memory that a device uses, then again with another one selected. */
static std::string pinned_elsewhere() {
    const int last = several() - 1;
    int *host, *device;
    TRY(cudaSetDevice(0));
    TRY(cudaHostAlloc(&host, kCount * sizeof(int), cudaHostAllocMapped));
    for (int i = 0; i < kCount; i++) host[i] = i;
    TRY(cudaHostGetDevicePointer(&device, host, 0));
    add<<<blocks(kCount), 256>>>(device, kCount, 3);
    TRY(cudaDeviceSynchronize());
    expect(host[10] == 13, "pinned memory");
    TRY(cudaSetDevice(last));
    TRY(cudaMemset(device + kCount / 2, 1, kCount / 4 * sizeof(int)));
    TRY(cudaDeviceSynchronize());
    expect(host[kCount / 2] == 0x01010101 && host[10] == 13, "pinned memory filled with another device selected");
    int *copy = on_device(std::vector<int>(host, host + kCount));
    const std::vector<int> out = from_device(copy);
    TRY(cudaFree(copy));
    TRY(cudaFreeHost(host));
    return result(out);
}
/** Copies large enough to take another way than small ones, and after each a kernel without a stream: on the device
 * selected. */
static std::string large_copies() {
    const int n = several();
    const size_t count = (size_t{40} << 20) + 5;
    std::vector<char> in(count), out(count);
    randomize(in.data(), count, 7);
    std::vector<char *> p(n);
    std::vector<int *> small(n);
    const auto expected = numbers();
    for (int d = 0; d < n; d++) {
        TRY(cudaSetDevice(d));
        TRY(cudaMalloc(&p[d], count));
        TRY(cudaMemset(p[d], 0xff, count));  // what an earlier run left could be right
        small[d] = on_device(expected);
    }
    TRY(cudaMemcpy(p[0], in.data(), count, cudaMemcpyHostToDevice));
    for (int d = 1; d < n; d++) {
        TRY(cudaMemcpyPeer(p[d], d, p[d - 1], d - 1, count));
        TRY(cudaSetDevice(d));
        add<<<blocks(kCount), 256>>>(small[d], kCount, d);
        TRY(cudaGetLastError());
        TRY(cudaMemcpy(out.data(), p[d - 1], count, cudaMemcpyDeviceToHost));  // of the other, which is not selected
        expect(memcmp(in.data(), out.data(), count) == 0, "a large copy");
        add<<<blocks(kCount), 256>>>(small[d], kCount, d);
        TRY(cudaGetLastError());
        expect(from_device(small[d])[3] == expected[3] + 2 * d, "a kernel after a large copy");
    }
    // A part of a matrix, from the last to the first.
    TRY(cudaSetDevice(0));
    TRY(cudaMemset(p[0], 0, count));
    TRY(cudaMemcpy2D(p[0] + 64, 4096, p[n - 1] + 128, 8192, 1000, 3000, cudaMemcpyDeviceToDevice));
    TRY(cudaMemcpy(out.data(), p[0], count, cudaMemcpyDeviceToHost));
    for (size_t row = 0; row < 3000; row++) {
        expect(memcmp(&out[64 + row * 4096], &in[128 + row * 8192], 1000) == 0, "a matrix");
        expect(out[64 + row * 4096 + 1000] == 0, "beside a matrix");
    }
    return hex(digest(out.data(), out.size()));
}
/** Two processes: one opens the memory of the other. They must be on the same GPU. */
static std::string between_processes() {
    int to[2], from[2];
    if (pipe(to) != 0 || pipe(from) != 0) throw Failed{"pipe"};
    const pid_t child = fork();  // before CUDA is used
    if (child == 0) {
        close(to[1]);
        cudaIpcMemHandle_t handle;
        char answer = 'e';
        if (read(to[0], &handle, sizeof(handle)) == sizeof(handle)) {
            void *p = nullptr;
            if (cudaIpcOpenMemHandle(&p, handle, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess) {
                add<<<blocks(kCount), 256>>>(static_cast<int *>(p), kCount, 5);
                if (cudaDeviceSynchronize() == cudaSuccess && cudaIpcCloseMemHandle(p) == cudaSuccess) answer = 'k';
            }
        }
        if (write(from[1], &answer, 1) != 1) _exit(1);
        _exit(0);
    }
    close(to[0]), close(from[1]);
    const auto in = numbers();
    int *p = on_device(in);
    cudaIpcMemHandle_t handle;
    TRY(cudaIpcGetMemHandle(&handle, p));
    char answer = 0;
    if (write(to[1], &handle, sizeof(handle)) != sizeof(handle) || read(from[0], &answer, 1) != 1)
        throw Failed{"the other process ended"};
    waitpid(child, nullptr, 0);
    if (answer != 'k') throw Failed{"cudaIpcOpenMemHandle"};
    const auto out = from_device(p);
    expect(out[4] == in[4] + 5, "memory of the other process");
    return result(out);
}

#ifdef WITH_MPI
/** A ring: each process sends to the next the array of that kind, changed on its GPU, and gets that of the previous. */
static std::string ring(int *send, int *receive, const char *kind) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int error = MPI_Sendrecv(send, kCount, MPI_INT, (rank + 1) % size, 0, receive, kCount, MPI_INT,
                             (rank + size - 1) % size, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (error != MPI_SUCCESS) throw Failed{std::string("MPI_Sendrecv, ") + kind};
    return "";
}
static std::string check_ring(const std::vector<int> &got) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int previous = (rank + size - 1) % size;
    const auto in = numbers(previous);
    int right = 1;
    for (int i = 0; i < kCount; i++) right = right && got[i] == in[i] + previous;
    MPI_Allreduce(MPI_IN_PLACE, &right, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    expect(right == 1, "the array of the previous process");
    std::uint64_t total = digest(got.data(), got.size());
    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    return hex(total);
}
static int *changed() {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int *p = on_device(numbers(rank));
    add<<<blocks(kCount), 256>>>(p, kCount, rank);
    TRY(cudaDeviceSynchronize());
    return p;
}
static std::string mpi_pageable() {
    auto out = from_device(changed());
    std::vector<int> in(kCount);
    ring(out.data(), in.data(), "pageable");
    return check_ring(in);
}
static std::string mpi_pinned() {
    int *p = changed(), *out, *in;
    TRY(cudaMallocHost(&out, kCount * sizeof(int)));
    TRY(cudaMallocHost(&in, kCount * sizeof(int)));
    TRY(cudaMemcpy(out, p, kCount * sizeof(int), cudaMemcpyDeviceToHost));
    ring(out, in, "pinned");
    return check_ring(std::vector<int>(in, in + kCount));
}
static std::string mpi_device() {
    int *p = changed(), *q;
    TRY(cudaMalloc(&q, kCount * sizeof(int)));
    ring(p, q, "device");
    return check_ring(from_device(q));
}
#endif

int main(int argc, char **argv) {
    const std::vector<Entry> entries = {
        {"kernel", "one", kernel},
        {"streams", "one", streams},
        {"events", "one", events},
        {"copy_2d", "one", copy_2d},
        {"texture", "one", texture},
        {"managed_memory", "one", managed},
        {"mapped_memory", "one", mapped},
        {"host_function", "one", callback},
        {"memory_pool", "one", pool},
        {"graph", "one", graph},
        {"atomics", "one", atomics},
        {"printf_in_kernel", "one", print_in_kernel},
        {"errors", "one", reports_errors},
        {"cublas", "one", blas},
        {"cufft", "one", fft},
        {"host_threads", "one", threads},
        {"all_devices", "several", all_devices},
        {"different_devices", "several", different_devices},
        {"thread_per_device", "several", thread_each},
        {"copy_between_devices", "several", copy_between},
        {"large_copies_between_devices", "several", large_copies},
        {"copy_with_stream_of_other_device", "several", other_stream},
        {"context_stack", "several", contexts},
        {"pinned_memory_elsewhere", "several", pinned_elsewhere},
        {"kernel_reads_peer", "several", peer_kernel},
        {"event_between_devices", "several", event_between},
        {"memory_between_processes", "several", between_processes},
#ifdef WITH_MPI
        {"mpi_pageable_memory", "ranks", mpi_pageable},
        {"mpi_pinned_memory", "ranks", mpi_pinned},
        {"mpi_device_memory", "ranks", mpi_device},
#endif
    };
    const std::string name = argc > 1 ? argv[1] : "list";
    if (name == "list") {
        for (const Entry &e : entries)
            if (argc < 3 || strcmp(argv[2], e.group) == 0) puts(e.name);
        return 0;
    }
    for (const Entry &e : entries) {
        if (name != e.name) continue;
        World world(argc, argv);
        if (world.size > 1) CHECK(cudaSetDevice(my_devices(world, 0)[0]));
        std::string status = "ok", value;
        try {
            value = e.run();
        } catch (const Skip &) {
            status = "skipped";
        } catch (const Wrong &w) {
            status = "wrong", value = w.why;
        } catch (const Failed &f) {
            status = "error", value = f.error;
        }
        if (world.rank == 0 || (status != "ok" && status != "skipped"))
            printf("%s,%s,%s\n", e.name, status.c_str(), value.c_str());
        fflush(stdout);
        if (status == "ok" || status == "skipped") return 0;
#ifdef WITH_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);  // the others may wait for this one
#endif
        return 1;
    }
    fprintf(stderr, "unknown feature %s\n", name.c_str());
    return 64;
}
