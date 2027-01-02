/** Objects and structures of the driver for the scripts in cuda.flows. */
#pragma once
// Declares the first version of each function too, under its own name.
#ifndef __CUDA_API_VERSION_INTERNAL
#define __CUDA_API_VERSION_INTERNAL
#endif
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "sequence.h"

extern "C" const unsigned char api_ptx[];
extern "C" const size_t api_ptx_size;

// Memory of the environment, with the type that the driver gives to addresses.
#define D e.Device<float>("device", api::Vector)
#define F e.Device<float>("other", api::Junk)
#define DD ((CUdeviceptr)D)
#define FF ((CUdeviceptr)F)
#define H e.Host<float>("host", api::Vector)
#define R e.Host<float>("result", api::Junk)
#define I e.Host<int>("integers", api::Junk)
#define N e.Host<unsigned>("naturals", api::Junk)
#define L e.Host<size_t>("sizes", api::Junk)
#define U e.Host<cuuint64_t>("identifiers", api::Junk)
#define W e.Host<unsigned long long>("words", api::Junk)
#define OBJ(type, name) e.Object<type>(name, api::make<float>)
#define NEW(type, name) e.Object<type>(name)
#define STREAM OBJ(CUstream, "stream")
#define EVENT OBJ(CUevent, "event")
#define ARRAY OBJ(CUarray, "array")
#define ARRAY2 OBJ(CUarray, "array2")
#define GRAPH OBJ(CUgraph, "graph")
#define NODE NEW(CUgraphNode, "node")
#define NODE2 NEW(CUgraphNode, "node2")
#define EXEC NEW(CUgraphExec, "exec")
#define POOL OBJ(CUmemoryPool, "pool")
#define MODULE OBJ(CUmodule, "module")
#define CONTEXT api::context()
#define FUNCTION api::function(e, "api_kernel")
#define P NEW(CUdeviceptr, "memory")
#define Q NEW(void *, "pointer")

namespace api {
constexpr size_t kWide = 16, kHigh = 8, kLine = kWide * sizeof(float);

/** A place: a device for some versions of a function, a location for others. */
struct Here {
    operator CUdevice() const { return 0; }
    operator CUmemLocation() const { return location(); }
    static CUmemLocation location() {
        CUmemLocation l;
        memset(&l, 0, sizeof(l));
        l.type = CU_MEM_LOCATION_TYPE_DEVICE;
        return l;
    }
};
template <class T>
T &filled() {
    alignas(T) static char content[sizeof(T)];
    return reinterpret_cast<T &>(content);
}
template <class T>
T *zero() {
    memset(&filled<T>(), 0, sizeof(T));
    return &filled<T>();
}
inline CUcontext context() {
    CUcontext c = nullptr;
    cuCtxGetCurrent(&c);
    return c;
}

inline CUDA_ARRAY_DESCRIPTOR *flat() {
    static CUDA_ARRAY_DESCRIPTOR d;
    d = {kWide, kHigh, CU_AD_FORMAT_FLOAT, 1};
    return &d;
}
inline CUDA_ARRAY3D_DESCRIPTOR *solid(size_t width, size_t height, size_t depth, unsigned flags) {
    static CUDA_ARRAY3D_DESCRIPTOR d;
    d = {width, height, depth, CU_AD_FORMAT_FLOAT, 1, flags};
    return &d;
}
template <class T>
void make(Env &, CUstream *stream, const std::string &) {
    cuStreamCreate(stream, 0);
}
template <class T>
void make(Env &, CUevent *event, const std::string &) {
    cuEventCreate(event, 0);
}
template <class T>
void make(Env &, CUgraph *graph, const std::string &) {
    cuGraphCreate(graph, 0);
}
template <class T>
void make(Env &, CUmodule *module, const std::string &) {
    cuModuleLoadData(module, api_ptx);
}
inline CUDA_MEMCPY2D *into_array(Env &e, CUarray array) {
    static CUDA_MEMCPY2D p;
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = CU_MEMORYTYPE_HOST, p.srcHost = H, p.srcPitch = kLine;
    p.dstMemoryType = CU_MEMORYTYPE_ARRAY, p.dstArray = array;
    p.WidthInBytes = kLine, p.Height = kHigh;
    return &p;
}
inline CUDA_MEMCPY2D *from_array(Env &e, CUarray array) {
    static CUDA_MEMCPY2D p;
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = CU_MEMORYTYPE_ARRAY, p.srcArray = array;
    p.dstMemoryType = CU_MEMORYTYPE_HOST, p.dstHost = R, p.dstPitch = 2 * kLine;
    p.WidthInBytes = kLine, p.Height = kHigh;
    return &p;
}
template <class T>
void make(Env &e, CUarray *array, const std::string &) {
    cuArray3DCreate_v2(array, solid(kWide, kHigh, 0, CUDA_ARRAY3D_SURFACE_LDST));
    cuMemcpy2D_v2(into_array(e, *array));
}
template <class T>
void make(Env &, CUmipmappedArray *array, const std::string &) {
    cuMipmappedArrayCreate(array, solid(kWide, kHigh, 0, 0), 3);
}
inline CUmemPoolProps *properties() {
    static CUmemPoolProps p;
    memset(&p, 0, sizeof(p));
    p.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location = Here::location();
    return &p;
}
template <class T>
void make(Env &, CUmemoryPool *pool, const std::string &) {
    cuMemPoolCreate(pool, properties());
}
inline CUfunction function(Env &e, const char *name) {
    CUfunction f = nullptr;
    cuModuleGetFunction(&f, MODULE, name);
    return f;
}
/** Without memory, sparse, or in two planes. */
inline CUarray special(unsigned flags) {
    CUarray array = nullptr;
    cuArray3DCreate_v2(&array, solid(1024, 1024, 0, flags));
    return array;
}
inline CUarray planes() {
    CUarray array = nullptr;
    CUDA_ARRAY3D_DESCRIPTOR d = {64, 64, 0, CU_AD_FORMAT_NV12, 3, 0};
    cuArray3DCreate_v2(&array, &d);
    return array;
}
inline CUmipmappedArray special_levels(unsigned flags) {
    CUmipmappedArray array = nullptr;
    cuMipmappedArrayCreate(&array, solid(1024, 1024, 0, flags), 3);
    return array;
}
inline CUDA_RESOURCE_DESC *resource(Env &e) {
    static CUDA_RESOURCE_DESC d;
    memset(&d, 0, sizeof(d));
    d.resType = CU_RESOURCE_TYPE_ARRAY;
    d.res.array.hArray = ARRAY;
    return &d;
}
inline CUDA_TEXTURE_DESC *texture() {
    static CUDA_TEXTURE_DESC d;
    memset(&d, 0, sizeof(d));
    d.addressMode[0] = d.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
    d.filterMode = CU_TR_FILTER_MODE_POINT;
    return &d;
}
inline CUDA_RESOURCE_VIEW_DESC *view() {
    static CUDA_RESOURCE_VIEW_DESC d;
    memset(&d, 0, sizeof(d));
    d.format = CU_RES_VIEW_FORMAT_FLOAT_1X32;
    d.width = kWide, d.height = kHigh;
    return &d;
}
/** Arguments of api_kernel. */
inline void **arguments(Env &e, float factor = 2) {
    static CUdeviceptr out, in;
    static int n;
    static float a;
    static void *list[] = {&out, &in, &n, &a};
    out = FF, in = DD, n = 100, a = factor;
    return list;
}
template <class T>
void **argument(T value) {
    static T kept;
    static void *list[] = {&kept};
    kept = value;
    return list;
}
template <class A, class B>
void **argument(A a, B b) {
    static A first;
    static B second;
    static void *list[] = {&first, &second};
    first = a, second = b;
    return list;
}
/** The same, packed by the program. */
inline void **packed(Env &e, float factor) {
    static struct {
        CUdeviceptr out, in;
        int n;
        float a;
    } content;
    static size_t size = sizeof(content);
    static void *list[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &content, CU_LAUNCH_PARAM_BUFFER_SIZE, &size,
                           CU_LAUNCH_PARAM_END};
    content = {FF, DD, 100, factor};
    return list;
}
inline CUlaunchConfig *configuration(Env &e) {
    static CUlaunchConfig c;
    memset(&c, 0, sizeof(c));
    c.gridDimX = 2, c.gridDimY = c.gridDimZ = 1, c.blockDimX = 64, c.blockDimY = c.blockDimZ = 1, c.hStream = STREAM;
    return &c;
}
inline CUDA_LAUNCH_PARAMS *launches(Env &e) {
    static CUDA_LAUNCH_PARAMS p;
    p = {FUNCTION, 2, 1, 1, 64, 1, 1, 0, STREAM, arguments(e, 6)};
    return &p;
}
/** 0: from the host to the device, 1: back, 2: on the device. The rows of the target are twice as far. */
inline CUDA_MEMCPY3D *copy3D(Env &e, int kind) {
    static CUDA_MEMCPY3D p;
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = kind == 0 ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    p.dstMemoryType = kind == 1 ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
    p.srcHost = H, p.srcDevice = DD, p.dstHost = R, p.dstDevice = FF;
    p.srcPitch = kLine, p.srcHeight = kHigh, p.dstPitch = 2 * kLine, p.dstHeight = kHigh;
    p.WidthInBytes = kLine, p.Height = kHigh, p.Depth = 1;
    return &p;
}
inline CUDA_MEMCPY2D *copy2D(Env &e, int kind) {
    static CUDA_MEMCPY2D p;
    const CUDA_MEMCPY3D &q = *copy3D(e, kind);
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = q.srcMemoryType, p.srcHost = H, p.srcDevice = DD, p.srcPitch = q.srcPitch;
    p.dstMemoryType = q.dstMemoryType, p.dstHost = R, p.dstDevice = FF, p.dstPitch = q.dstPitch;
    p.srcXInBytes = 4, p.dstY = 1, p.WidthInBytes = kLine - 4, p.Height = kHigh;
    return &p;
}
inline CUDA_MEMCPY3D_PEER *peer3D(Env &e, int kind) {
    static CUDA_MEMCPY3D_PEER p;
    const CUDA_MEMCPY3D &q = *copy3D(e, kind);
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = q.srcMemoryType, p.srcHost = H, p.srcDevice = DD, p.srcPitch = q.srcPitch, p.srcHeight = kHigh;
    p.dstMemoryType = q.dstMemoryType, p.dstHost = R, p.dstDevice = FF, p.dstPitch = q.dstPitch, p.dstHeight = kHigh;
    p.srcContext = p.dstContext = CONTEXT;
    p.WidthInBytes = kLine, p.Height = kHigh, p.Depth = 1;
    return &p;
}
inline CUDA_MEMSET_NODE_PARAMS *fill(Env &e, unsigned value) {
    static CUDA_MEMSET_NODE_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.dst = FF, p.elementSize = 4, p.value = value, p.width = 32, p.height = 1;
    return &p;
}
/** Any version of the structure: the later ones only have more fields at the end. */
template <class T>
T *kernel(Env &e, float factor) {
    static T p;
    memset(&p, 0, sizeof(p));
    p.func = FUNCTION, p.gridDimX = 2, p.gridDimY = p.gridDimZ = 1, p.blockDimX = 64, p.blockDimY = p.blockDimZ = 1;
    p.kernelParams = arguments(e, factor);
    return &p;
}
inline void CUDA_CB called(void *data) { static_cast<int *>(data)[0] += 7; }
inline void CUDA_CB finished(CUstream, CUresult status, void *data) { static_cast<int *>(data)[1] = 40 + status; }
inline CUDA_HOST_NODE_PARAMS *host(Env &e) {
    static CUDA_HOST_NODE_PARAMS p;
    p.fn = called, p.userData = I;
    return &p;
}
#if CUDA_VERSION >= 13050
/** What a listener of a recapture is told: compared when the capture ends. */
inline std::vector<long long> &told() {
    static std::vector<long long> all;
    return all;
}
inline CUresult CUDA_CB change(void* data, CUgraphNode node, const CUgraphNodeParams* before,
                               const CUgraphNodeParams* after, CUgraphRecaptureStatus status) {
    for (long long v : {(long long)(data != nullptr), (long long)(node != nullptr), (long long)before->type,
                        (long long)after->type, (long long)status})
        told().push_back(v);
    for (const auto *p : {before, after}) {
        if (p->type == CU_GRAPH_NODE_TYPE_KERNEL) {
            float factor = 0;
            memcpy(&factor, p->kernel.kernelParams[3], sizeof(factor));
            told().push_back(p->kernel.blockDimX), told().push_back((long long)(factor * 100));
        } else if (p->type == CU_GRAPH_NODE_TYPE_MEMSET) {
            told().push_back(p->memset.value), told().push_back(p->memset.width);
        }
    }
    return CUDA_SUCCESS;
}
inline void changed(Env &e) {
    for (auto v : told()) e.Value(v);
    told().clear();
}
#endif
/** Descriptions of external objects with a file descriptor that is not open. */
inline CUDA_EXTERNAL_MEMORY_HANDLE_DESC *no_memory(Env &) {
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC *d = zero<CUDA_EXTERNAL_MEMORY_HANDLE_DESC>();
    d->type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD, d->handle.fd = -1, d->size = 4096;
    return d;
}
inline CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *no_semaphore(Env &) {
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *d = zero<CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC>();
    d->type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD, d->handle.fd = -1;
    return d;
}

/** This program again, only to create a context with the first version of the function and to destroy it. */
inline int first_context() {
    char path[4096];
    const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length <= 0) return -1;
    const std::string command = "API_FIRST_CONTEXT=1 '" + std::string(path, length) + "' > /dev/null";
    const int result = system(command.c_str());
    return WIFEXITED(result) ? WEXITSTATUS(result) : -1;
}
__attribute__((constructor)) inline void create_first_context() {
    if (getenv("API_FIRST_CONTEXT") == nullptr) return;
    CUcontext c = nullptr;
    unsigned version = 0;
    int error = cuInit(0);
    if (error == 0) error = cuCtxCreate(&c, 0, 0);
    if (error == 0) error = cuCtxGetApiVersion(c, &version);
    if (error == 0) error = cuCtxDestroy_v2(c);
    _exit(error != 0 ? error & 0x7f : version == 3010 ? 0 : 126);
}
inline void CUDA_CB dumped(void *, int, CUdevice) {}
/** Another process, which does not use CUDA and ends by itself. */
inline int stranger() {
    static pid_t pid = [] {
        pid_t p = 0;
        static char name[] = "sleep", time[] = "120", *arguments[] = {name, time, nullptr};
        if (posix_spawnp(&p, name, nullptr, nullptr, arguments, environ) != 0) need(cudaErrorUnknown, "a process");
        return p;
    }();
    return pid;
}
inline CUDA_MEM_ALLOC_NODE_PARAMS *allocation() {
    static CUDA_MEM_ALLOC_NODE_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.poolProps = *properties(), p.bytesize = 4096;
    return &p;
}
/** Two writes and a wait that is already satisfied. */
inline CUstreamBatchMemOpParams *operations(Env &e, unsigned value) {
    static CUstreamBatchMemOpParams list[3];
    memset(list, 0, sizeof(list));
    list[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    list[0].writeValue.address = FF, list[0].writeValue.value = value;
    list[1].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    list[1].writeValue.address = FF + 64, list[1].writeValue.value = value + 1;
    list[2].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    list[2].waitValue.address = FF, list[2].waitValue.value = value, list[2].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    return list;
}
inline CUDA_BATCH_MEM_OP_NODE_PARAMS *batch(Env &e, unsigned value) {
    static CUDA_BATCH_MEM_OP_NODE_PARAMS p;
    p = {CONTEXT, 3, operations(e, value), 0};
    return &p;
}
/** Virtual memory. */
inline CUmemAllocationProp *memory() {
    static CUmemAllocationProp p;
    memset(&p, 0, sizeof(p));
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location = Here::location();
    return &p;
}
inline CUmemAccessDesc *access() {
    static CUmemAccessDesc d;
    d.location = Here::location(), d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return &d;
}

#if CUDA_VERSION >= 12030
inline CUgraphNodeParams *any(Env &e, unsigned value) {
    static CUgraphNodeParams p;
    memset(&p, 0, sizeof(p));
    p.type = CU_GRAPH_NODE_TYPE_MEMSET;
    p.memset.dst = FF, p.memset.elementSize = 4, p.memset.value = value, p.memset.width = 32, p.memset.height = 1;
    return &p;
}
#endif
#if CUDA_VERSION >= 12080
inline CUmemcpyAttributes *ordered() {
    static CUmemcpyAttributes a;
    memset(&a, 0, sizeof(a));
    a.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    return &a;
}
/** Two boxes: from the host to the device, and on the device. */
inline CUDA_MEMCPY3D_BATCH_OP *boxes(Env &e, int shift) {
    static CUDA_MEMCPY3D_BATCH_OP list[2];
    memset(list, 0, sizeof(list));
    for (int i = 0; i < 2; i++) {
        auto &b = list[i];
        b.src.type = b.dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
        b.src.op.ptr.ptr = i == 0 ? (CUdeviceptr)(H + shift) : (CUdeviceptr)(D + shift);
        b.dst.op.ptr.ptr = (CUdeviceptr)(F + 512 * i);
        b.src.op.ptr.rowLength = 64, b.src.op.ptr.layerHeight = 4;
        b.dst.op.ptr.rowLength = 128, b.dst.op.ptr.layerHeight = 4;
        b.extent = {64, 4, 1};
        b.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    }
    return list;
}
inline CUmemDecompressParams *compressed(Env &e, bool on_host = false) {
    static CUmemDecompressParams p;
    static unsigned char host[2048];
    memset(&p, 0, sizeof(p));
    p.srcNumBytes = 64, p.dstNumBytes = 256, p.src = D, p.dst = F, p.dstActBytes = (cuuint32_t *)(F + 1024);
    if (on_host) p.src = host, p.dst = host + 256, p.dstActBytes = (cuuint32_t *)(host + 1024);
#if CUDA_VERSION >= 13000
    p.algo = CU_MEM_DECOMPRESS_ALGORITHM_LZ4;
#else
    p.algo = CU_MEM_DECOMPRESS_ALGORITHM_DEFLATE;
#endif
    return &p;
}
#endif

#if CUDA_VERSION >= 13050
inline CUDA_FABRIC_COPY_BATCH_OP *overFabric(Env &e) {
    static CUDA_FABRIC_COPY_BATCH_OP list[2];
    memset(list, 0, sizeof(list));
    for (int i = 0; i < 2; i++) {
        list[i].src.type = list[i].dst.type = CU_FABRIC_COPY_OPERAND_TYPE_POINTER;
        list[i].src.op.ptr.ptr = (CUdeviceptr)(D + 512 * i);
        list[i].dst.op.ptr.ptr = (CUdeviceptr)(F + 512 * i);
        list[i].size = 256;
    }
    return list;
}
inline CUlogicalEndpointProp *endpoint(Env &) {
    static CUlogicalEndpointProp p;
    memset(&p, 0, sizeof(p));
    p.type = CU_LOGICAL_ENDPOINT_TYPE_UNICAST, p.unicast.device = 0, p.size = 1 << 21;
    p.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
    return &p;
}
#endif

// What a call wrote in a structure, without the addresses.
template <class T>
void show(Env &e, const T &value) {
    e.Value(value);
}
inline void show(Env &e, const CUDA_MEMSET_NODE_PARAMS &p) {
    e.Address((void *)p.dst), e.Value(p.elementSize), e.Value(p.value), e.Value(p.width), e.Value(p.height);
}
inline void show(Env &e, const CUDA_MEMCPY3D &p) {
    e.Value(p.WidthInBytes), e.Value(p.Height), e.Value(p.Depth), e.Value(p.srcPitch), e.Value(p.dstPitch);
    e.Address((void *)p.srcDevice), e.Address((void *)p.dstDevice);
}
template <class T>
void show_kernel(Env &e, const T &p) {
    e.Note(p.func == FUNCTION), e.Value(p.gridDimX), e.Value(p.blockDimX), e.Value(p.sharedMemBytes);
    e.Value(*static_cast<int *>(p.kernelParams[2])), e.Value(*static_cast<float *>(p.kernelParams[3]));
}
inline void show(Env &e, const CUDA_KERNEL_NODE_PARAMS_v1 &p) { show_kernel(e, p); }
inline void show(Env &e, const CUDA_KERNEL_NODE_PARAMS_v2 &p) { show_kernel(e, p); }
inline void show(Env &e, const CUDA_HOST_NODE_PARAMS &p) { e.Note(p.fn == called), e.Address(p.userData); }
inline void show(Env &e, const CUDA_MEM_ALLOC_NODE_PARAMS &p) {
    e.Value(p.bytesize), e.Value(p.poolProps.location.type), e.Note(p.dptr != 0);
}
inline void show(Env &e, const CUDA_BATCH_MEM_OP_NODE_PARAMS &p) {
    e.Value(p.count), e.Value(p.flags);
    for (unsigned i = 0; i < p.count; i++)
        e.Value(p.paramArray[i].operation), e.Address((void *)p.paramArray[i].writeValue.address),
            e.Value(p.paramArray[i].writeValue.value);
}
inline void show(Env &e, const CUDA_RESOURCE_DESC &d) { e.Value(d.resType), e.Note(d.res.array.hArray == ARRAY); }
inline void show(Env &e, const CUDA_TEXTURE_DESC &d) {
    e.Value(d.addressMode), e.Value(d.filterMode), e.Value(d.flags), e.Value(d.maxAnisotropy);
}
inline void show(Env &e, const CUDA_ARRAY_DESCRIPTOR &d) {
    e.Value(d.Width), e.Value(d.Height), e.Value(d.Format), e.Value(d.NumChannels);
}
inline void show(Env &e, const CUDA_ARRAY3D_DESCRIPTOR &d) {
    e.Value(d.Width), e.Value(d.Height), e.Value(d.Depth), e.Value(d.Format), e.Value(d.NumChannels), e.Value(d.Flags);
}
/** Without what GVirtuS hides on purpose: the memory of the client is not that of the server. */
inline void attributes(Env &e) {
    for (int a = 1; a < 160; a++) {
        if (a == 86 || a == 88 || a == 89 || a == 100 || a == 101) continue;
        int value = -5;
        const int status = cuDeviceGetAttribute(&value, static_cast<CUdevice_attribute>(a), 0);
        e.Note(static_cast<std::uint64_t>(value) * 1000 + status);
    }
}
/** The content of memory that is not of the environment. */
inline void content(Env &e, CUdeviceptr address, size_t size) {
    std::vector<char> copy(size);
    e.Note(cuMemcpyDtoH_v2(copy.data(), address, size));
    e.Note(hash(copy.data(), size));
}
}  // namespace api
#define OUT(type) api::zero<type>()
#define SHOW(type) api::show(e, api::filled<type>())
