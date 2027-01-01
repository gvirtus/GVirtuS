/** Batched decoding with nvJPEG: the size of a batch is fixed by an earlier call. Allocators of the program. */
#include <dlfcn.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/HostFunctions.h>
#include <nvjpeg.h>

#include <map>
#include <memory>
#include <mutex>

#include "gvirtus_nvjpeg.h"

using gvirtus::frontend::Call;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{9, 8, 8};
std::mutex batches_mutex;
std::map<nvjpegJpegState_t, int> batches;

nvjpegStatus_t decode(nvjpegHandle_t handle, nvjpegJpegState_t state, const unsigned char *const *data,
                      const size_t *lengths, nvjpegImage_t *images, const nvjpegDecodeParams_t *params,
                      cudaStream_t stream) {
    if (data == nullptr || lengths == nullptr || images == nullptr) return NVJPEG_STATUS_INVALID_PARAMETER;
    size_t count = 0;
    {
        std::lock_guard<std::mutex> lock(batches_mutex);
        const auto it = batches.find(state);
        if (it == batches.end()) return NVJPEG_STATUS_NOT_INITIALIZED;
        count = static_cast<size_t>(it->second);
    }
    Call call("gvirtusDecodeBatch");
    call.Value(handle);
    call.Value(state);
    call.Value(stream);
    call.Value<int>(params != nullptr);
    call.In(params, params == nullptr ? 0 : count * sizeof(*params));
    call.InOut(images, count * sizeof(*images));
    call.Value<std::uint64_t>(count);
    for (size_t i = 0; i < count; i++) call.In(data[i], lengths[i]);
    call.Invoke();
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}
}  // namespace

OVERRIDE(nvjpegStatus_t, nvjpegDecodeBatchedInitialize, nvjpegHandle_t handle, nvjpegJpegState_t state, int batch,
         int threads, nvjpegOutputFormat_t format) {
    Call call("nvjpegDecodeBatchedInitialize");
    call.Value(handle);
    call.Value(state);
    call.Value(batch);
    call.Value(threads);
    call.Value(format);
    call.Invoke();
    const auto status = static_cast<nvjpegStatus_t>(call.Status(kErrors));
    if (status == NVJPEG_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(batches_mutex);
        batches[state] = batch;
    }
    return status;
}
OVERRIDE(nvjpegStatus_t, nvjpegDecodeBatched, nvjpegHandle_t handle, nvjpegJpegState_t state,
         const unsigned char *const *data, const size_t *lengths, nvjpegImage_t *images, cudaStream_t stream) {
    return decode(handle, state, data, lengths, images, nullptr, stream);
}
OVERRIDE(nvjpegStatus_t, nvjpegDecodeBatchedEx, nvjpegHandle_t handle, nvjpegJpegState_t state,
         const unsigned char *const *data, const size_t *lengths, nvjpegImage_t *images, nvjpegDecodeParams_t *params,
         cudaStream_t stream) {
    return decode(handle, state, data, lengths, images, params, stream);
}

// ---------------------------------------------------------------------------
// Allocators of the program, called for the library of the backend.
// ---------------------------------------------------------------------------
namespace {
using gvirtus::jpeg::Request;
namespace host_functions = gvirtus::frontend::host_functions;

/** Either version of an allocator, for the device or for pinned memory. */
struct Allocator {
    nvjpegDevAllocator_t device;
    nvjpegPinnedAllocator_t pinned;
    nvjpegDevAllocatorV2_t device_v2;
    nvjpegPinnedAllocatorV2_t pinned_v2;

    int Run(int operation, void **pointer, size_t size, cudaStream_t stream) const {
        switch (operation) {
            case gvirtus::jpeg::kAllocateDevice:
                return device_v2.dev_malloc != nullptr ? device_v2.dev_malloc(device_v2.dev_ctx, pointer, size, stream)
                                                       : device.dev_malloc(pointer, size);
            case gvirtus::jpeg::kFreeDevice:
                return device_v2.dev_free != nullptr ? device_v2.dev_free(device_v2.dev_ctx, *pointer, size, stream)
                                                     : device.dev_free(*pointer);
            case gvirtus::jpeg::kAllocatePinned:
                return pinned_v2.pinned_malloc != nullptr
                           ? pinned_v2.pinned_malloc(pinned_v2.pinned_ctx, pointer, size, stream)
                           : pinned.pinned_malloc(pointer, size, 0);  // the flags that the library uses
            default:
                return pinned_v2.pinned_free != nullptr
                           ? pinned_v2.pinned_free(pinned_v2.pinned_ctx, *pointer, size, stream)
                           : pinned.pinned_free(*pointer);
        }
    }
};

/** The functions of the program expect the device of the thread that called the library. */
class OnDevice {
 public:
    explicit OnDevice(int device) {
        static const auto get = reinterpret_cast<int (*)(int *)>(dlsym(RTLD_DEFAULT, "cudaGetDevice"));
        if (get == nullptr || mSet == nullptr || get(&mPrevious) != 0 || mPrevious == device) mPrevious = -1;
        if (mPrevious >= 0) mSet(device);
    }
    ~OnDevice() {
        if (mPrevious >= 0) mSet(mPrevious);
    }

 private:
    int (*const mSet)(int) = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "cudaSetDevice"));
    int mPrevious = -1;
};

int allocate(void *data, int operation, const char *message, size_t) {
    Request request;
    memcpy(&request, message, sizeof(request));
    const OnDevice device(request.device);
    void *pointer = reinterpret_cast<void *>(request.address);
    const int status = static_cast<const Allocator *>(data)->Run(operation, &pointer, request.size,
                                                                reinterpret_cast<cudaStream_t>(request.stream));
    if (status != 0) return status;
    if (operation == gvirtus::jpeg::kAllocateDevice || operation == gvirtus::jpeg::kAllocatePinned) {
        auto address = reinterpret_cast<std::uint64_t>(pointer);
        if (operation == gvirtus::jpeg::kAllocateDevice) address = Call::DeviceAddress(address);
        host_functions::Reply(&address, sizeof(address));
    }
    return 0;
}
void *publish(const Allocator &allocator) { return host_functions::Publish(allocate, new Allocator(allocator)); }

void *name(const nvjpegDevAllocator_t *a) {
    return a == nullptr ? nullptr : publish({*a, {}, {}, {}});
}
void *name(const nvjpegPinnedAllocator_t *a) {
    return a == nullptr ? nullptr : publish({{}, *a, {}, {}});
}
void *name(const nvjpegDevAllocatorV2_t *a) {
    return a == nullptr ? nullptr : publish({{}, {}, *a, {}});
}
void *name(const nvjpegPinnedAllocatorV2_t *a) {
    return a == nullptr ? nullptr : publish({{}, {}, {}, *a});
}

nvjpegStatus_t create(nvjpegBackend_t backend, bool first_version, void *device, void *pinned, unsigned flags,
                      nvjpegHandle_t *handle) {
    Call call("gvirtusJpegCreate");
    call.Value(backend);
    call.Value(flags);
    call.Value<int>(first_version);
    call.Opaque(device);
    call.Opaque(pinned);
    call.InOut(handle, sizeof(*handle));
    call.Invoke();
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}
template <class Buffer>
nvjpegStatus_t create_buffer(nvjpegHandle_t handle, void *device, void *pinned, Buffer *buffer) {
    Call call("gvirtusJpegBuffer");
    call.Value(handle);
    call.Opaque(device);
    call.Opaque(pinned);
    call.InOut(buffer, sizeof(*buffer));
    call.Invoke();
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}
template <class Buffer>
nvjpegStatus_t create_plain(const char *routine, nvjpegHandle_t handle, Buffer *buffer) {
    Call call(routine);
    call.Value(handle);
    call.Opaque(nullptr);
    call.InOut(buffer, sizeof(*buffer));
    call.Invoke();
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}

std::mutex contents_mutex;
std::map<nvjpegBufferPinned_t, std::unique_ptr<char[]>> contents;  // of the buffers that the library has allocated
}  // namespace

OVERRIDE(nvjpegStatus_t, nvjpegCreate, nvjpegBackend_t backend, nvjpegDevAllocator_t *device, nvjpegHandle_t *handle) {
    if (device != nullptr) return create(backend, true, name(device), nullptr, 0, handle);
    Call call("nvjpegCreate");
    call.Value(backend);
    call.Opaque(nullptr);
    call.InOut(handle, sizeof(*handle));
    call.Invoke();
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}
OVERRIDE(nvjpegStatus_t, nvjpegCreateEx, nvjpegBackend_t backend, nvjpegDevAllocator_t *device,
         nvjpegPinnedAllocator_t *pinned, unsigned flags, nvjpegHandle_t *handle) {
    if (device != nullptr || pinned != nullptr) return create(backend, true, name(device), name(pinned), flags, handle);
    Call call("nvjpegCreateEx");
    call.Value(backend);
    call.Opaque(nullptr);
    call.Opaque(nullptr);
    call.Value(flags);
    call.InOut(handle, sizeof(*handle));
    call.Invoke();
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}
OVERRIDE(nvjpegStatus_t, nvjpegCreateExV2, nvjpegBackend_t backend, nvjpegDevAllocatorV2_t *device,
         nvjpegPinnedAllocatorV2_t *pinned, unsigned flags, nvjpegHandle_t *handle) {
    return create(backend, false, name(device), name(pinned), flags, handle);
}
OVERRIDE(nvjpegStatus_t, nvjpegBufferPinnedCreate, nvjpegHandle_t handle, nvjpegPinnedAllocator_t *allocator,
         nvjpegBufferPinned_t *buffer) {
    return allocator == nullptr ? create_plain("nvjpegBufferPinnedCreate", handle, buffer)
                                : create_buffer(handle, nullptr, name(allocator), buffer);
}
OVERRIDE(nvjpegStatus_t, nvjpegBufferPinnedCreateV2, nvjpegHandle_t handle, nvjpegPinnedAllocatorV2_t *allocator,
         nvjpegBufferPinned_t *buffer) {
    return allocator == nullptr ? create_plain("nvjpegBufferPinnedCreateV2", handle, buffer)
                                : create_buffer(handle, nullptr, name(allocator), buffer);
}
OVERRIDE(nvjpegStatus_t, nvjpegBufferDeviceCreate, nvjpegHandle_t handle, nvjpegDevAllocator_t *allocator,
         nvjpegBufferDevice_t *buffer) {
    return allocator == nullptr ? create_plain("nvjpegBufferDeviceCreate", handle, buffer)
                                : create_buffer(handle, name(allocator), nullptr, buffer);
}
OVERRIDE(nvjpegStatus_t, nvjpegBufferDeviceCreateV2, nvjpegHandle_t handle, nvjpegDevAllocatorV2_t *allocator,
         nvjpegBufferDevice_t *buffer) {
    return allocator == nullptr ? create_plain("nvjpegBufferDeviceCreateV2", handle, buffer)
                                : create_buffer(handle, name(allocator), nullptr, buffer);
}

/** The program gets its own memory, or a copy that lasts until the next call or the end of the buffer. */
OVERRIDE(nvjpegStatus_t, nvjpegBufferPinnedRetrieve, nvjpegBufferPinned_t buffer, size_t *size, void **pointer) {
    if (size == nullptr || pointer == nullptr) return NVJPEG_STATUS_INVALID_PARAMETER;
    std::uint64_t remote = 0, own = 0;
    Call call("gvirtusJpegPinned");
    call.Value(buffer);
    call.InOut(size, sizeof(*size));
    call.InOut(&remote, sizeof(remote));
    call.InOut(&own, sizeof(own));
    call.Invoke();
    const auto status = static_cast<nvjpegStatus_t>(call.Status(kErrors));
    if (status != NVJPEG_STATUS_SUCCESS) return status;
    *pointer = reinterpret_cast<void *>(own);
    if (remote == 0 || *size == 0) return status;
    if (own == 0) {
        std::lock_guard<std::mutex> lock(contents_mutex);
        contents[buffer] = std::make_unique<char[]>(*size);
        *pointer = contents[buffer].get();
    }
    Call content("gvirtusHostPeek");
    content.Value(remote);
    content.Value<std::uint64_t>(*size);
    content.Out(*pointer, *size);
    content.Invoke();
    return static_cast<nvjpegStatus_t>(content.Status(kErrors));
}
OVERRIDE(nvjpegStatus_t, nvjpegBufferPinnedDestroy, nvjpegBufferPinned_t buffer) {
    Call call("nvjpegBufferPinnedDestroy");
    call.Value(buffer);
    call.Invoke();
    std::lock_guard<std::mutex> lock(contents_mutex);
    contents.erase(buffer);
    return static_cast<nvjpegStatus_t>(call.Status(kErrors));
}
