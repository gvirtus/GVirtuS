/** Objects and structures of the runtime for the scripts in cudart.flows. */
#pragma once
#include <cuda_runtime_api.h>

#include "sequence.h"

extern "C" void *api_symbol(int);
extern "C" int *api_managed_values();
extern "C" const unsigned char api_ptx[];
extern "C" const size_t api_ptx_size;

#define D e.Device<float>("device", api::Vector)
#define F e.Device<float>("other", api::Junk)
#define H e.Host<float>("host", api::Vector)
#define R e.Host<float>("result", api::Junk)
#define I e.Host<int>("integers", api::Junk)
#define L e.Host<size_t>("sizes", api::Junk)
#define U e.Host<unsigned long long>("identifiers", api::Junk)
#define VARIABLE api_symbol(0)
#define CONSTANT api_symbol(1)
#define KERNEL api_symbol(3)
#define OBJ(type, name) e.Object<type>(name, api::make<float>)
#define NEW(type, name) e.Object<type>(name)
#define STREAM OBJ(cudaStream_t, "stream")
#define EVENT OBJ(cudaEvent_t, "event")
#define ARRAY OBJ(cudaArray_t, "array")
#define ARRAY2 OBJ(cudaArray_t, "array2")
#define GRAPH OBJ(cudaGraph_t, "graph")
#define NODE NEW(cudaGraphNode_t, "node")
#define NODE2 NEW(cudaGraphNode_t, "node2")
#define EXEC NEW(cudaGraphExec_t, "exec")
#define POOL OBJ(cudaMemPool_t, "pool")
#define P NEW(void *, "memory")

namespace api {
constexpr size_t kWide = 16, kHigh = 8, kLine = kWide * sizeof(float);

/** A place: the programs for CUDA 12 give a device where those for CUDA 13 give a location. */
struct Here {
    int device = 0;
    operator int() const { return device; }
    operator cudaMemLocation() const { return {cudaMemLocationTypeDevice, device}; }
};
/** Structure to be filled by a call; what show() tells of it is compared. */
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
inline cudaChannelFormatDesc channel() { return {32, 0, 0, 0, cudaChannelFormatKindFloat}; }

template <class T>
void make(Env &, cudaStream_t *s, const std::string &) {
    cudaStreamCreate(s);
}
template <class T>
void make(Env &, cudaEvent_t *event, const std::string &) {
    cudaEventCreate(event);
}
template <class T>
void make(Env &, cudaGraph_t *graph, const std::string &) {
    cudaGraphCreate(graph, 0);
}
template <class T>
void make(Env &e, cudaArray_t *array, const std::string &) {
    const cudaChannelFormatDesc c = channel();
    cudaMallocArray(array, &c, kWide, kHigh, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(*array, 0, 0, H, kLine, kLine, kHigh, cudaMemcpyHostToDevice);
}
template <class T>
void make(Env &, cudaMipmappedArray_t *array, const std::string &) {
    const cudaChannelFormatDesc c = channel();
    cudaMallocMipmappedArray(array, &c, {kWide, kHigh, 0}, 3, 0);
}
/** Without memory, sparse, or in two planes. */
inline cudaArray_t special(unsigned flags) {
    cudaArray_t array = nullptr;
    const cudaChannelFormatDesc c = channel();
    cudaMallocArray(&array, &c, 1024, 1024, flags);
    return array;
}
inline cudaArray_t planes() {
    cudaArray_t array = nullptr;
    const cudaChannelFormatDesc c = {8, 8, 8, 0, cudaChannelFormatKindNV12};
    cudaMallocArray(&array, &c, 64, 64, 0);
    return array;
}
inline cudaMipmappedArray_t special_levels(unsigned flags) {
    cudaMipmappedArray_t array = nullptr;
    const cudaChannelFormatDesc c = channel();
    cudaMallocMipmappedArray(&array, &c, {1024, 1024, 0}, 3, flags);
    return array;
}
inline cudaMemPoolProps *properties() {
    static cudaMemPoolProps p;
    memset(&p, 0, sizeof(p));
    p.allocType = cudaMemAllocationTypePinned;
    p.location = {cudaMemLocationTypeDevice, 0};
    return &p;
}
template <class T>
void make(Env &, cudaMemPool_t *pool, const std::string &) {
    cudaMemPoolCreate(pool, properties());
}
inline cudaResourceDesc *resource(Env &e) {
    static cudaResourceDesc d;
    memset(&d, 0, sizeof(d));
    d.resType = cudaResourceTypeArray;
    d.res.array.array = ARRAY;
    return &d;
}
inline cudaTextureDesc *texture() {
    static cudaTextureDesc d;
    memset(&d, 0, sizeof(d));
    d.addressMode[0] = d.addressMode[1] = cudaAddressModeClamp;
    d.filterMode = cudaFilterModePoint;
    d.readMode = cudaReadModeElementType;
    return &d;
}
inline cudaResourceViewDesc *view() {
    static cudaResourceViewDesc d;
    memset(&d, 0, sizeof(d));
    d.format = cudaResViewFormatFloat1;
    d.width = kWide, d.height = kHigh;
    return &d;
}
/** Arguments of api_kernel, api_read, api_texture and api_surface. */
inline void **arguments(Env &e, float factor = 2) {
    static float *out;
    static const float *in;
    static int n;
    static float a;
    static void *list[] = {&out, &in, &n, &a};
    out = F, in = D, n = 100, a = factor;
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
/** From the host into an array, and back. */
inline cudaMemcpy3DParms *copy3D(Env &e, int kind) {
    static cudaMemcpy3DParms p;
    memset(&p, 0, sizeof(p));
    p.extent = {kLine, kHigh, 1};
    p.kind = static_cast<cudaMemcpyKind>(kind);
    if (kind == cudaMemcpyHostToDevice) p.srcPtr = {H, kLine, kLine, kHigh}, p.dstPtr = {F, 2 * kLine, kLine, kHigh};
    if (kind == cudaMemcpyDeviceToHost) p.srcPtr = {D, kLine, kLine, kHigh}, p.dstPtr = {R, 2 * kLine, kLine, kHigh};
    if (kind == cudaMemcpyDeviceToDevice) p.srcPtr = {D, kLine, kLine, kHigh}, p.dstPtr = {F, 2 * kLine, kLine, kHigh};
    return &p;
}
inline cudaMemcpy3DParms *into_array(Env &e) {
    cudaMemcpy3DParms *p = copy3D(e, cudaMemcpyHostToDevice);
    p->dstPtr = {}, p->dstArray = ARRAY, p->extent.width = kWide;
    return p;
}
inline cudaMemcpy3DPeerParms *peer3D(Env &e) {
    static cudaMemcpy3DPeerParms p;
    memset(&p, 0, sizeof(p));
    p.extent = {kLine, kHigh, 1};
    p.srcPtr = {D, kLine, kLine, kHigh}, p.dstPtr = {F, 2 * kLine, kLine, kHigh};
    return &p;
}
inline cudaMemsetParams *fill(Env &e, unsigned value) {
    static cudaMemsetParams p;
    memset(&p, 0, sizeof(p));
    p.dst = F, p.elementSize = 4, p.value = value, p.width = 32, p.height = 1;
    return &p;
}
inline cudaKernelNodeParams *kernel(Env &e, float factor) {
    static cudaKernelNodeParams p;
    memset(&p, 0, sizeof(p));
    p.func = KERNEL, p.gridDim = {2, 1, 1}, p.blockDim = {64, 1, 1}, p.kernelParams = arguments(e, factor);
    return &p;
}
/** Function of the host: what it writes is compared too. */
inline void CUDART_CB called(void *data) { static_cast<int *>(data)[0] += 7; }
inline void CUDART_CB finished(cudaStream_t, cudaError_t status, void* data) {
    static_cast<int*>(data)[1] = 40 + status;
}
inline cudaHostNodeParams *host(Env &e) {
    static cudaHostNodeParams p;
    p.fn = called, p.userData = I;
    return &p;
}
#if CUDART_VERSION >= 13050
/** What a listener of a recapture is told: compared when the capture ends. */
inline std::vector<long long> &told() {
    static std::vector<long long> all;
    return all;
}
inline cudaError_t CUDART_CB change(void* data, cudaGraphNode_t node, const cudaGraphNodeParams* before,
                                    const cudaGraphNodeParams* after, cudaGraphRecaptureStatus status) {
    for (long long v : {(long long)(data != nullptr), (long long)(node != nullptr), (long long)before->type,
                        (long long)after->type, (long long)status})
        told().push_back(v);
    for (const auto *p : {before, after}) {
        if (p->type == cudaGraphNodeTypeKernel) {
            float factor = 0;
            memcpy(&factor, p->kernel.kernelParams[3], sizeof(factor));
            told().push_back(p->kernel.blockDim.x), told().push_back((long long)(factor * 100));
        } else if (p->type == cudaGraphNodeTypeMemset) {
            told().push_back(p->memset.value), told().push_back(p->memset.width);
        }
    }
    return cudaSuccess;
}
inline void changed(Env &e) {
    for (auto v : told()) e.Value(v);
    told().clear();
}
inline cudaGraphRecaptureCallbackData *changes(Env &e) {
    static cudaGraphRecaptureCallbackData d;
    d.callbackFunc = change, d.userData = I;
    return &d;
}
#endif
/** Descriptions of external objects with a file descriptor that is not open. */
inline cudaExternalMemoryHandleDesc *no_memory(Env &) {
    cudaExternalMemoryHandleDesc *d = zero<cudaExternalMemoryHandleDesc>();
    d->type = cudaExternalMemoryHandleTypeOpaqueFd, d->handle.fd = -1, d->size = 4096;
    return d;
}
/** Zeros, for a structure whose name depends on the version. */
struct Zeros {
    template <class T>
    operator T *() const {
        alignas(16) static char zeros[1024];
        static_assert(sizeof(T) <= sizeof(zeros), "too small");
        return reinterpret_cast<T *>(zeros);
    }
};
inline cudaExternalSemaphoreHandleDesc *no_semaphore(Env &) {
    cudaExternalSemaphoreHandleDesc *d = zero<cudaExternalSemaphoreHandleDesc>();
    d->type = cudaExternalSemaphoreHandleTypeOpaqueFd, d->handle.fd = -1;
    return d;
}
/** Not from a list of values: the holes of the structure would be random. */
inline cudaLaunchConfig_t *configuration(cudaStream_t stream) {
    static cudaLaunchConfig_t c;
    memset(&c, 0, sizeof(c));
    c.gridDim = {2, 1, 1}, c.blockDim = {64, 1, 1}, c.stream = stream;
    return &c;
}
inline cudaMemAllocNodeParams *allocation() {
    static cudaMemAllocNodeParams p;
    memset(&p, 0, sizeof(p));
    p.poolProps = *properties(), p.bytesize = 4096;
    return &p;
}
#if CUDART_VERSION >= 12030
inline cudaGraphNodeParams *any(Env &e, int value) {
    alignas(cudaGraphNodeParams) static char content[sizeof(cudaGraphNodeParams)];
    auto &p = reinterpret_cast<cudaGraphNodeParams &>(content);  // not constructible in some versions
    memset(&p, 0, sizeof(p));
    p.type = cudaGraphNodeTypeMemset;
    p.memset.dst = F, p.memset.elementSize = 4, p.memset.value = value, p.memset.width = 16, p.memset.height = 1;
    return &p;
}
#endif
#if CUDART_VERSION >= 12080
inline cudaMemcpyAttributes *ordered() {
    static cudaMemcpyAttributes a;
    memset(&a, 0, sizeof(a));
    a.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    return &a;
}
/** Two boxes: from the host to the device, and on the device. */
inline cudaMemcpy3DBatchOp *boxes(Env &e, int shift) {
    static cudaMemcpy3DBatchOp list[2];
    memset(list, 0, sizeof(list));
    for (int i = 0; i < 2; i++) {
        auto &b = list[i];
        b.src.type = b.dst.type = cudaMemcpyOperandTypePointer;
        b.src.op.ptr.ptr = (i == 0 ? H : D) + shift;
        b.dst.op.ptr.ptr = F + 512 * i;
        b.src.op.ptr.rowLength = 64, b.src.op.ptr.layerHeight = 4;
        b.dst.op.ptr.rowLength = 128, b.dst.op.ptr.layerHeight = 4;
        b.extent = {64, 4, 1};
        b.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    }
    return list;
}
#endif

// What a call wrote in a structure, without the addresses.
template <class T>
void show(Env &e, const T &value) {
    e.Value(value);
}
inline void show(Env &e, const cudaMemsetParams &p) {
    e.Address(p.dst), e.Value(p.elementSize), e.Value(p.value), e.Value(p.width), e.Value(p.height);
}
inline void show(Env &e, const cudaMemcpy3DParms &p) {
    e.Address(p.srcPtr.ptr), e.Address(p.dstPtr.ptr), e.Value(p.extent), e.Value(p.srcPtr.pitch),
        e.Value(p.dstPtr.pitch);
    e.Note(p.srcArray != nullptr), e.Note(p.dstArray != nullptr), e.Value(p.kind);
}
inline void show(Env &e, const cudaKernelNodeParams &p) {
    e.Note(p.func == KERNEL), e.Value(*static_cast<int*>(p.kernelParams[2])),
        e.Value(*static_cast<float*>(p.kernelParams[3])), e.Value(p.gridDim), e.Value(p.blockDim),
        e.Value(p.sharedMemBytes);
}
inline void show(Env &e, const cudaTextureDesc &d) {
    e.Value(d.addressMode), e.Value(d.filterMode), e.Value(d.readMode), e.Value(d.normalizedCoords), e.Value(d.sRGB);
}
inline void show(Env &e, const cudaHostNodeParams &p) { e.Note(p.fn == called), e.Address(p.userData); }
inline void show(Env &e, const cudaResourceDesc &d) { e.Value(d.resType), e.Note(d.res.array.array == ARRAY); }
inline void show(Env &e, const cudaPointerAttributes &a) {
    e.Value(a.type), e.Value(a.device), e.Address(a.hostPointer);
    // Of pinned memory, the address for the device is another one: see docs/architecture.md.
    a.type == cudaMemoryTypeHost ? e.Note(a.devicePointer != nullptr) : e.Address(a.devicePointer);
}
inline void show(Env& e, const cudaMemAllocNodeParams& p) {
    e.Value(p.bytesize), e.Value(p.poolProps.location), e.Note(p.dptr != nullptr);
}
#if CUDART_VERSION >= 12030
inline void show(Env &e, const cudaGraphNodeParams &p) {
    e.Value(p.type), e.Address(p.memset.dst), e.Value(p.memset.value), e.Value(p.memset.width);
}
#endif
/** Without what GVirtuS hides on purpose: the memory of the client is not that of the server. */
inline void show(Env &e, cudaDeviceProp p) {
    p.hostNativeAtomicSupported = p.pageableMemoryAccess = p.concurrentManagedAccess = 0;
    p.pageableMemoryAccessUsesHostPageTables = p.directManagedMemAccessFromHost = 0;
    e.Value(p);
}
inline void attributes(Env &e) {
    for (int a = 1; a < 160; a++) {
        if (a == 86 || a == 88 || a == 89 || a == 100 || a == 101) continue;
        int value = -5;
        const int status = cudaDeviceGetAttribute(&value, static_cast<cudaDeviceAttr>(a), 0);
        e.Note(static_cast<std::uint64_t>(value) * 1000 + status);
    }
}
/** The content of memory that is not of the environment. */
inline void content(Env &e, const void *address, size_t size) {
    std::vector<char> copy(size);
    e.Note(cudaMemcpy(copy.data(), address, size, cudaMemcpyDefault));
    e.Note(hash(copy.data(), size));
}
}  // namespace api
#define OUT(type) api::zero<type>()
#define SHOW(type) api::show(e, api::filled<type>())
