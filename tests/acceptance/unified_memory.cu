/**
 * Unified memory as programs use it: every line printed must be the native one.
 * The memory is managed (cudaMallocManaged, __managed__, cuMemAllocManaged), pinned
 * and mapped, or registered. Build with -cudart shared; libraries: cublas, cufft, cuda.
 */
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

static const char *part = "";
static void check(cudaError_t error, int line) {
    if (error != cudaSuccess) printf("%s, line %d: %s\n", part, line, cudaGetErrorName(error));
}
#define CHECK(call) check(call, __LINE__)

template <class T>
static std::uint64_t sum(const T *data, size_t n) {
    std::uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        std::uint64_t v = 0;
        memcpy(&v, &data[i], sizeof(T));
        h = (h ^ v) * 1099511628211ull;
    }
    return h;
}
template <class T>
static void show(const char *what, const T *data, size_t n) {
    printf("%-10s %-34s %016llx\n", part, what, (unsigned long long)sum(data, n));
}

// Kernels ------------------------------------------------------------------------
__global__ void add(int *data, int n, int value) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) data[i] += value;
}
static void launch_add(int *data, int n, int value, cudaStream_t stream = 0) {
    add<<<64, 256, 0, stream>>>(data, n, value);
    CHECK(cudaGetLastError());
}
__global__ void even(int *data, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (i % 2 == 0) data[i] = -i;
}
struct Node {
    int value;
    Node *next;
};
__global__ void walk(Node *node, int *total) {
    int t = 0;
    for (; node != nullptr; node = node->next) {
        node->value *= 2;
        t += node->value;
    }
    *total = t;
}
struct Matrix {
    int rows, columns;
    float **row;
};
__global__ void scale(Matrix *m, float factor) {
    const int r = blockIdx.x;
    if (r >= m->rows) return;
    for (int c = threadIdx.x; c < m->columns; c += blockDim.x) m->row[r][c] *= factor;
}
class Counter {
 public:
    __host__ __device__ virtual ~Counter() {}
    __host__ __device__ void Increase(int by) { mValue += by; }
    __host__ __device__ int Value() const { return mValue; }
    void *operator new(size_t size) {
        void *p = nullptr;
        cudaMallocManaged(&p, size);
        return p;
    }
    void operator delete(void *p) { cudaFree(p); }

 private:
    int mValue = 5;
};
__global__ void increase(Counter *c) { c->Counter::Increase(37); }
__global__ void slow(int *data, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned x = data[i];
        for (int k = 0; k < 20000; k++) x = x * 1664525u + 1013904223u;
        data[i] = (int)x;
    }
}
__global__ void histogram(const unsigned char *in, int n, unsigned *bins) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&bins[in[i] / 16], 1u);
}

__managed__ int shared_array[1000];
__managed__ int shared_number = 7;
__managed__ int *shared_pointer;
__global__ void use_shared() {
    shared_array[threadIdx.x] += threadIdx.x * shared_number;
    if (threadIdx.x == 0) shared_number++;
    if (shared_pointer != nullptr) shared_pointer[threadIdx.x] = threadIdx.x + 1;
}

// Memory -------------------------------------------------------------------------
struct Memory {
    const char *name;
    std::function<void *(size_t)> get;
    std::function<void(void *)> free;
};
static std::vector<Memory> kinds() {
    return {{"managed",
             [](size_t n) {
                 void *p = nullptr;
                 CHECK(cudaMallocManaged(&p, n));
                 return p;
             },
             [](void *p) { CHECK(cudaFree(p)); }},
            {"driver",
             [](size_t n) {
                 CUdeviceptr p = 0;
                 CHECK((cudaError_t)cuMemAllocManaged(&p, n, CU_MEM_ATTACH_GLOBAL));
                 return (void *)p;
             },
             [](void *p) { CHECK((cudaError_t)cuMemFree((CUdeviceptr)p)); }},
            {"pinned",
             [](size_t n) {
                 void *p = nullptr;
                 CHECK(cudaHostAlloc(&p, n, cudaHostAllocMapped));
                 return p;
             },
             [](void *p) { CHECK(cudaFreeHost(p)); }},
            {"registered",
             [](size_t n) {
                 void *p = nullptr;
                 if (posix_memalign(&p, 4096, n + 4096) != 0) return (void *)nullptr;
                 CHECK(cudaHostRegister(p, n, cudaHostRegisterMapped));
                 return p;
             },
             [](void *p) {
                 CHECK(cudaHostUnregister(p));
                 free(p);
             }}};
}
static int *on_device(void *p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess || a.devicePointer == nullptr) return (int *)p;
    return (int *)a.devicePointer;
}

// Parts --------------------------------------------------------------------------
static void alternate(const Memory &m) {
    const int n = 300001;
    int *data = (int *)m.get(n * sizeof(int)), *device = on_device(data);
    for (int i = 0; i < n; i++) data[i] = i;
    launch_add(device, n, 5);
    CHECK(cudaDeviceSynchronize());
    show("kernel after host", data, n);
    for (int i = 0; i < n; i += 3) data[i] = -1;
    launch_add(device, n, 2);
    launch_add(device + 1000, 1000, 9);
    CHECK(cudaDeviceSynchronize());
    show("part written by host", data, n);
    for (int k = 0; k < 20; k++) {
        data[k * 977]++;
        launch_add(device, n, k);
        CHECK(cudaDeviceSynchronize());
        if (data[k] == 12345678) printf("?\n");
    }
    show("twenty turns", data, n);
    even<<<64, 256>>>(device, n);
    CHECK(cudaDeviceSynchronize());
    show("part written by kernel", data, n);
    const int last = data[n - 1];
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s last element %d %d\n", part, last, data[n - 1]);
    m.free(data);
}

/** All the threads look at the content as soon as the kernel has finished. */
static void threads(const Memory &m) {
    const int n = 8 << 20, count = 8, turns = 12;
    int *data = (int *)m.get(n * sizeof(int)), *device = on_device(data);
    memset(data, 0, n * sizeof(int));
    std::atomic<long> wrong{0}, lost{0};
    for (int turn = 1; turn <= turns; turn++) {
        launch_add(device, n, 1);
        CHECK(cudaDeviceSynchronize());
        std::atomic<int> ready{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < count; t++)
            pool.emplace_back([&, t] {
                const int from = n / count * t, to = from + n / count;
                ready++;
                while (ready < count) {
                }
                long bad = 0;
                for (int i = to - 1; i >= from; i--) {
                    bad += data[i] != 2 * turn - 1;
                    data[i]++;
                }
                wrong += bad;
            });
        for (auto &t : pool) t.join();
    }
    for (int i = 0; i < n; i++) lost += data[i] != 2 * turns;
    printf("%-10s eight threads: %ld stale, %ld lost\n", part, wrong.load(), lost.load());
    m.free(data);
}

/** Every thread has its memory and its stream. */
static void independent(const Memory &m) {
    std::vector<std::thread> pool;
    std::vector<std::uint64_t> results(6);
    for (size_t t = 0; t < results.size(); t++)
        pool.emplace_back([&, t] {
            const int n = 50000 + 1000 * (int)t;
            cudaStream_t stream;
            CHECK(cudaStreamCreate(&stream));
            int *data = (int *)m.get(n * sizeof(int)), *device = on_device(data);
            for (int i = 0; i < n; i++) data[i] = i * (int)t;
            for (int k = 0; k < 25; k++) {
                launch_add(device, n, k, stream);
                CHECK(cudaStreamSynchronize(stream));
                data[k * 11] ^= k;
            }
            results[t] = sum(data, n);
            m.free(data);
            CHECK(cudaStreamDestroy(stream));
        });
    for (auto &t : pool) t.join();
    show("a stream for each thread", results.data(), results.size());
}

static void copies(const Memory &m) {
    const int n = 100000;
    int *a = (int *)m.get(n * sizeof(int)), *b = (int *)m.get(n * sizeof(int)), *device;
    std::vector<int> host(n);
    CHECK(cudaMalloc(&device, n * sizeof(int)));
    std::iota(a, a + n, 3);
    memset(b, 0, n * sizeof(int));
    CHECK(cudaMemcpy(device, a, n * sizeof(int), cudaMemcpyDefault));
    launch_add(device, n, 1);
    CHECK(cudaMemcpy(b, device, n * sizeof(int), cudaMemcpyDefault));
    show("copy to and from device", b, n);
    CHECK(cudaMemcpy(host.data(), b, n * sizeof(int), cudaMemcpyDefault));
    show("copy to host", host.data(), n);
    launch_add(on_device(a), n, 4);
    CHECK(cudaMemcpyAsync(b, a, n * sizeof(int), cudaMemcpyDefault, 0));
    CHECK(cudaDeviceSynchronize());
    show("asynchronous", b, n);
    CHECK(cudaMemset(on_device(a), 0x11, n));
    CHECK(cudaDeviceSynchronize());
    show("set", a, n);
    CHECK(cudaMemcpy2D(b + 7, 400, a + 3, 800, 200, 90, cudaMemcpyDefault));
    show("rows", b, n);
    memcpy(a, b, n * sizeof(int));
    launch_add(on_device(a), n, 1);
    CHECK(cudaDeviceSynchronize());
    memmove(a + 10, a, 4096 * 3);
    show("copied by the C library", a, n);
    CHECK(cudaFree(device));
    m.free(a);
    m.free(b);
}

static void pending(const Memory &m) {
    const int n = 1 << 16;
    int *data = (int *)m.get(n * sizeof(int)), *device = on_device(data);
    std::iota(data, data + n, 0);
    slow<<<64, 256>>>(device, n);
    CHECK(cudaDeviceSynchronize());
    cudaStream_t stream;
    cudaEvent_t event;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaEventCreate(&event));
    slow<<<64, 256, 0, stream>>>(device, n);
    CHECK(cudaEventRecord(event, stream));
    CHECK(cudaEventSynchronize(event));
    show("after an event", data, n);
    slow<<<64, 256, 0, stream>>>(device, n);
    while (cudaStreamQuery(stream) == cudaErrorNotReady) usleep(50);
    show("after a query", data, n);
    slow<<<64, 256, 0, stream>>>(device, n);
    CHECK(cudaLaunchHostFunc(
        stream, [](void *p) { ((int *)p)[17] = 4; }, data));
    launch_add(device, n, 1, stream);
    CHECK(cudaStreamSynchronize(stream));
    show("host function between kernels", data, n);
    CHECK(cudaEventDestroy(event));
    CHECK(cudaStreamDestroy(stream));
    m.free(data);
}

static void system_calls(const Memory &m) {
    const int n = 20000;
    int *data = (int *)m.get(n * sizeof(int)), *device = on_device(data), ends[2];
    std::iota(data, data + n, 0);
    const char *directory = getenv("TMPDIR");
    std::string path = std::string(directory == nullptr ? "/tmp" : directory) + "/gvirtus-um-XXXXXX";
    const int fd = mkstemp(&path[0]);
    if (fd < 0) return;
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s pwrite %ld\n", part, (long)pwrite(fd, data, n * sizeof(int), 0));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s pread %ld\n", part, (long)pread(fd, data, n * sizeof(int), 0));
    show("content", data, n);
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    iovec parts[2] = {{data + 100, 4000}, {data + 9000, 8000}};
    printf("%-10s pwritev %ld\n", part, (long)pwritev(fd, parts, 2, 0));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s preadv %ld\n", part, (long)preadv(fd, parts, 2, 0));
    show("content", data, n);
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    std::ofstream(path, std::ios::binary).write((const char *)data, n * sizeof(int));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s stream %d\n", part, (bool)std::ifstream(path, std::ios::binary).read((char *)data, n * sizeof(int)));
    show("content", data, n);
    close(fd);
    unlink(path.c_str());
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) return;
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s writev %ld\n", part, (long)writev(ends[1], parts, 2));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s readv %ld\n", part, (long)readv(ends[0], parts, 2));
    show("content", data, n);
    msghdr message{};
    message.msg_iov = parts;
    message.msg_iovlen = 2;
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s sendmsg %ld\n", part, (long)sendmsg(ends[0], &message, 0));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s recvmsg %ld\n", part, (long)recvmsg(ends[1], &message, 0));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s sendto %ld\n", part, (long)sendto(ends[0], data, 1000, 0, nullptr, 0));
    launch_add(device, n, 1);
    CHECK(cudaDeviceSynchronize());
    printf("%-10s recvfrom %ld\n", part, (long)recvfrom(ends[1], data, 1000, 0, nullptr, nullptr));
    show("content", data, n);
    close(ends[0]), close(ends[1]);
    m.free(data);
}

static void libraries(const Memory &m) {
    const int n = 512;
    float *a = (float *)m.get(n * n * sizeof(float)), *x = (float *)m.get(n * sizeof(float)),
          *y = (float *)m.get(n * sizeof(float));
    for (int i = 0; i < n * n; i++) a[i] = (float)(i % 7);
    for (int i = 0; i < n; i++) x[i] = (float)(i % 3), y[i] = 0;
    cublasHandle_t handle;
    cublasCreate(&handle);
    const float one = 1, zero = 0;
    auto f = [](float *p) { return (float *)on_device(p); };
    printf("%-10s cublas %d\n", part, cublasSgemv(handle, CUBLAS_OP_N, n, n, &one, f(a), n, f(x), 1, &zero, f(y), 1));
    CHECK(cudaDeviceSynchronize());
    show("product", y, n);
    float *result = (float *)m.get(sizeof(float));
    *result = 0;
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
    printf("%-10s cublas %d\n", part, cublasSdot(handle, n, f(y), 1, f(x), 1, f(result)));
    CHECK(cudaDeviceSynchronize());
    printf("%-10s scalar product %.1f\n", part, *result);
    cublasDestroy(handle);

    cufftHandle plan;
    cufftPlan1d(&plan, n, CUFFT_C2C, n / 2);
    for (int i = 0; i < n * n; i++) a[i] = (float)(i % 2);
    cufftComplex *c = (cufftComplex *)f(a);
    printf("%-10s cufft %d\n", part, cufftExecC2C(plan, c, c, CUFFT_FORWARD));
    CHECK(cudaDeviceSynchronize());
    show("transform", a, n * n);
    cufftDestroy(plan);
    m.free(a), m.free(x), m.free(y), m.free(result);
}

static void many(const Memory &m) {
    std::vector<int *> blocks(1500);
    std::uint64_t h = 0;
    for (size_t i = 0; i < blocks.size(); i++) {
        blocks[i] = (int *)m.get(16 + i % 300 * 4);
        for (int k = 0; k < 4; k++) blocks[i][k] = (int)i + k;
    }
    for (size_t i = 0; i < blocks.size(); i += 2) launch_add(on_device(blocks[i]), 4, 100);
    CHECK(cudaDeviceSynchronize());
    for (size_t i = 0; i < blocks.size(); i += 3) m.free(blocks[i]), blocks[i] = nullptr;
    for (int *b : blocks)
        if (b != nullptr) h = h * 31 + sum(b, 4);
    printf("%-10s many small blocks                  %016llx\n", part, (unsigned long long)h);
    for (int *b : blocks)
        if (b != nullptr) m.free(b);
}

static void objects() {
    part = "objects";
    Node *first = nullptr;
    int *total;
    CHECK(cudaMallocManaged(&total, sizeof(int)));
    for (int i = 0; i < 200; i++) {
        Node *n;
        CHECK(cudaMallocManaged(&n, sizeof(Node)));
        n->value = i;
        n->next = first;
        first = n;
    }
    walk<<<1, 1>>>(first, total);
    CHECK(cudaDeviceSynchronize());
    int here = 0;
    for (Node *n = first; n != nullptr; n = n->next) here += n->value;
    printf("list %d %d\n", *total, here);
    while (first != nullptr) {
        Node *next = first->next;
        CHECK(cudaFree(first));
        first = next;
    }
    Matrix *m;
    CHECK(cudaMallocManaged(&m, sizeof(Matrix)));
    m->rows = 40, m->columns = 900;
    CHECK(cudaMallocManaged(&m->row, m->rows * sizeof(float *)));
    for (int r = 0; r < m->rows; r++) {
        CHECK(cudaMallocManaged(&m->row[r], m->columns * sizeof(float)));
        for (int c = 0; c < m->columns; c++) m->row[r][c] = (float)(r * c);
    }
    scale<<<40, 128>>>(m, 0.5f);
    CHECK(cudaDeviceSynchronize());
    std::uint64_t h = 0;
    for (int r = 0; r < m->rows; r++) h = h * 31 + sum(m->row[r], m->columns);
    printf("rows %016llx\n", (unsigned long long)h);
    for (int r = 0; r < m->rows; r++) CHECK(cudaFree(m->row[r]));
    CHECK(cudaFree(m->row));
    CHECK(cudaFree(m));
    Counter *c = new Counter();
    increase<<<1, 1>>>(c);
    CHECK(cudaDeviceSynchronize());
    c->Increase(100);
    printf("object %d\n", c->Value());
    delete c;
    CHECK(cudaFree(total));
}

static void variables() {
    part = "variables";
    for (int i = 0; i < 1000; i++) shared_array[i] = i;
    CHECK(cudaMallocManaged(&shared_pointer, 1000 * sizeof(int)));
    for (int k = 0; k < 3; k++) {
        use_shared<<<1, 1000>>>();
        CHECK(cudaDeviceSynchronize());
        shared_number *= 2;
    }
    show("array", shared_array, 1000);
    show("through a pointer", shared_pointer, 1000);
    printf("number %d\n", shared_number);
    CHECK(cudaFree(shared_pointer));
    shared_pointer = nullptr;
}

static void advice() {
    part = "advice";
    const int n = 1 << 20;
    const size_t size = n * sizeof(int);
    int *data, access = 0;
    CHECK(cudaMallocManaged(&data, size));
    std::iota(data, data + n, 0);
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("managed memory %d\n", p.managedMemory);
#if CUDART_VERSION < 13000
    cudaMemAdvise(data, size, cudaMemAdviseSetReadMostly, 0);
    cudaMemPrefetchAsync(data, size, 0, 0);
#else
    const cudaMemLocation device = {cudaMemLocationTypeDevice, 0};
    cudaMemAdvise(data, size, cudaMemAdviseSetReadMostly, device);
    cudaMemPrefetchAsync(data, size, device, 0, 0);
#endif
    launch_add(data, n, 1);
    CHECK(cudaDeviceSynchronize());
    show("read mostly", data, n);
#if CUDART_VERSION < 13000
    cudaMemAdvise(data, size, cudaMemAdviseUnsetReadMostly, 0);
    cudaMemPrefetchAsync(data, size, cudaCpuDeviceId, 0);
#else
    const cudaMemLocation host = {cudaMemLocationTypeHost, 0};
    cudaMemAdvise(data, size, cudaMemAdviseUnsetReadMostly, device);
    cudaMemPrefetchAsync(data, size, host, 0, 0);
#endif
    CHECK(cudaMemRangeGetAttribute(&access, sizeof(access), cudaMemRangeAttributeReadMostly, data, size));
    printf("read mostly %d\n", access);
    CHECK(cudaDeviceSynchronize());
    show("back on the host", data, n);
    cudaPointerAttributes a{};
    CHECK(cudaPointerGetAttributes(&a, data + 5));
    printf("type %d, device %d, same address %d %d\n", a.type, a.device, a.devicePointer == data + 5,
           a.hostPointer == data + 5);
    unsigned managed = 0;
    CHECK((cudaError_t)cuPointerGetAttribute(&managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, (CUdeviceptr)data));
    printf("is managed %u\n", managed);
    CHECK(cudaFree(data));
    printf("free twice %d\n", cudaFree(data) == cudaSuccess);
    data = &access;
    printf("no size %s", cudaGetErrorName(cudaMallocManaged(&data, 0)));
    printf(", pointer %s\n", data == nullptr ? "null" : data == &access ? "untouched" : "set");
    CUdeviceptr driver = 1;
    printf("no size %d, driver\n", cuMemAllocManaged(&driver, 0, CU_MEM_ATTACH_GLOBAL));
    printf("no size, wrong flags %s\n", cudaGetErrorName(cudaMallocManaged(&data, 0, 77)));
    printf("no flags %s\n", cudaGetErrorName(cudaMallocManaged(&data, 16, 0)));
    cudaGetLastError();
}

static void graph() {
    part = "graph";
    const int n = 5000;
    int *data;
    CHECK(cudaMallocManaged(&data, n * sizeof(int)));
    std::iota(data, data + n, 0);
    cudaStream_t stream;
    cudaGraph_t g;
    cudaGraphExec_t exec;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    launch_add(data, n, 3, stream);
    launch_add(data, n / 2, 4, stream);
    CHECK(cudaStreamEndCapture(stream, &g));
#if CUDART_VERSION < 12000
    CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
#else
    CHECK(cudaGraphInstantiate(&exec, g, 0));
#endif
    for (int k = 0; k < 4; k++) {
        CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        data[k] = -data[k];
    }
    show("four launches", data, n);
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(g));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(data));
}

static void bytes() {
    part = "bytes";
    const int n = 1000003;
    unsigned char *in;
    unsigned *bins;
    CHECK(cudaMallocManaged(&in, n));
    CHECK(cudaMallocManaged(&bins, 16 * sizeof(unsigned)));
    unsigned x = 1;
    for (int i = 0; i < n; i++) in[i] = (unsigned char)((x = x * 1664525u + 1013904223u) >> 24);
    memset(bins, 0, 64);
    histogram<<<64, 256>>>(in, n, bins);
    CHECK(cudaDeviceSynchronize());
    show("histogram", bins, 16);
    CHECK(cudaFree(in));
    CHECK(cudaFree(bins));
}

static void devices() {
    part = "devices";
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    const int n = 1 << 18;
    int *data;
    CHECK(cudaMallocManaged(&data, n * sizeof(int)));
    std::iota(data, data + n, 0);
    for (int k = 0; k < 6; k++) {
        CHECK(cudaSetDevice(k % count));
        slow<<<64, 256>>>(data, n);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaSetDevice((k + 1) % count));  // another one is current when the host looks
        data[k]++;
    }
    show("in turn on every device", data, n);
    CHECK(cudaSetDevice(0));
    CHECK(cudaFree(data));
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string only = argc > 1 ? argv[1] : "";
    for (const Memory &m : kinds()) {
        part = m.name;
        if (!only.empty() && only != m.name) continue;
        alternate(m);
        threads(m);
        independent(m);
        copies(m);
        pending(m);
        system_calls(m);
        libraries(m);
        many(m);
    }
    if (only.empty() || only == "rest") {
        objects();
        variables();
        advice();
        graph();
        bytes();
        devices();
    }
    return 0;
}
