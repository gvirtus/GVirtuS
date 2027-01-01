/** Batched decoding with nvJPEG, and allocators of the client. */
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>
#include <nvjpeg.h>

#include <map>
#include <mutex>
#include <string>

#include "gvirtus_nvjpeg.h"

namespace client_functions = gvirtus::common::client_functions;
using gvirtus::jpeg::Request;

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
ROUTINE(gvirtusDecodeBatch) {
    Arguments a(input);
    const auto handle = a.Value<nvjpegHandle_t>();
    const auto state = a.Value<nvjpegJpegState_t>();
    const auto stream = a.Value<cudaStream_t>();
    const bool with_parameters = a.Value<int>() != 0;
    auto *parameters = a.Pointer<nvjpegDecodeParams_t *>();
    auto *images = a.Pointer<nvjpegImage_t *>();
    const auto count = a.Value<std::uint64_t>();
    std::vector<const unsigned char *> data(count);
    std::vector<size_t> lengths(count);
    for (std::uint64_t i = 0; i < count; i++)
        data[i] = reinterpret_cast<const unsigned char *>(a.Content(lengths[i]));
    const nvjpegStatus_t status =
        with_parameters ? nvjpegDecodeBatchedEx(handle, state, data.data(), lengths.data(), images, parameters, stream)
                        : nvjpegDecodeBatched(handle, state, data.data(), lengths.data(), images, stream);
    // The input is read by the device as well, and is about to disappear.
    if (status == NVJPEG_STATUS_SUCCESS) cudaStreamSynchronize(stream);
    return a.Finish(status);
}

// Allocators of the client. What they return for the device is used as it is. Pinned memory is of the client, and
// the library gets a block of this process instead: the client receives its content when it asks for the buffer.
std::mutex pinned_mutex;
std::map<void *, std::uint64_t> pinned;  // the block of the client for each of ours

int ask(void *function, int operation, Request request, std::uint64_t *address) {
    cudaGetDevice(&request.device);
    std::string reply;
    const auto answer = client_functions::Run(
        function, operation, std::string(reinterpret_cast<const char *>(&request), sizeof(request)), &reply);
    if (answer == client_functions::kNoAnswer) return -1;
    if (address != nullptr && answer == 0) {
        if (reply.size() != sizeof(*address)) return -1;
        memcpy(address, reply.data(), sizeof(*address));
    }
    return static_cast<int>(answer);
}
Request describe(std::uint64_t address, size_t size, cudaStream_t stream) {
    return {address, size, reinterpret_cast<std::uint64_t>(stream), 0, 0};
}

int allocate_device(void *function, void **pointer, size_t size, cudaStream_t stream) {
    std::uint64_t address = 0;
    const int status = ask(function, gvirtus::jpeg::kAllocateDevice, describe(0, size, stream), &address);
    if (status == 0) *pointer = reinterpret_cast<void *>(address);
    return status;
}
int free_device(void *function, void *pointer, size_t size, cudaStream_t stream) {
    const auto address = reinterpret_cast<std::uint64_t>(pointer);
    return ask(function, gvirtus::jpeg::kFreeDevice, describe(address, size, stream), nullptr);
}
int allocate_pinned(void *function, void **pointer, size_t size, cudaStream_t stream) {
    std::uint64_t address = 0;
    int status = ask(function, gvirtus::jpeg::kAllocatePinned, describe(0, size, stream), &address);
    if (status != 0) return status;
    status = cudaHostAlloc(pointer, size, cudaHostAllocDefault);
    if (status != cudaSuccess) {
        ask(function, gvirtus::jpeg::kFreePinned, describe(address, size, stream), nullptr);
        return status;
    }
    std::lock_guard<std::mutex> lock(pinned_mutex);
    pinned[*pointer] = address;
    return 0;
}
int free_pinned(void *function, void *pointer, size_t size, cudaStream_t stream) {
    std::uint64_t address = 0;
    {
        std::lock_guard<std::mutex> lock(pinned_mutex);
        const auto it = pinned.find(pointer);
        if (it != pinned.end()) {
            address = it->second;
            pinned.erase(it);
        }
    }
    cudaFreeHost(pointer);
    return ask(function, gvirtus::jpeg::kFreePinned, describe(address, size, stream), nullptr);
}

// The ones of the library, by default.
int plain_device(void *, void **pointer, size_t size, cudaStream_t) { return cudaMalloc(pointer, size); }
int plain_device_free(void *, void *pointer, size_t, cudaStream_t) { return cudaFree(pointer); }
int plain_pinned(void *, void **pointer, size_t size, cudaStream_t) {
    return cudaHostAlloc(pointer, size, cudaHostAllocDefault);
}
int plain_pinned_free(void *, void *pointer, size_t, cudaStream_t) { return cudaFreeHost(pointer); }

/**
 * The second version of the interface has a place for the function of the client, and replaces the first one. But it
 * refuses a missing allocator, for which the first one takes its own.
 */
struct Allocators {
    nvjpegDevAllocatorV2_t device{allocate_device, free_device, nullptr};
    nvjpegPinnedAllocatorV2_t pinned{allocate_pinned, free_pinned, nullptr};

    explicit Allocators(Arguments &a) {
        device.dev_ctx = a.Pointer<void *>();
        pinned.pinned_ctx = a.Pointer<void *>();
    }
    void Complete() {
        if (device.dev_ctx == nullptr) device = {plain_device, plain_device_free, this};
        if (pinned.pinned_ctx == nullptr) pinned = {plain_pinned, plain_pinned_free, this};
    }
    nvjpegDevAllocatorV2_t *Device() { return device.dev_ctx == nullptr ? nullptr : &device; }
    nvjpegPinnedAllocatorV2_t *Pinned() { return pinned.pinned_ctx == nullptr ? nullptr : &pinned; }
};

ROUTINE(gvirtusJpegCreate) {
    Arguments a(input);
    const auto backend = a.Value<nvjpegBackend_t>();
    const auto flags = a.Value<unsigned>();
    const bool first_version = a.Value<int>() != 0;
    Allocators allocators(a);
    if (first_version) allocators.Complete();
    auto *handle = a.Pointer<nvjpegHandle_t *>();
    return a.Finish(nvjpegCreateExV2(backend, allocators.Device(), allocators.Pinned(), flags, handle));
}
ROUTINE(gvirtusJpegBuffer) {
    Arguments a(input);
    const auto handle = a.Value<nvjpegHandle_t>();
    Allocators allocators(a);
    void **buffer = a.Pointer<void **>();
    if (allocators.Device() != nullptr)
        return a.Finish(nvjpegBufferDeviceCreateV2(handle, allocators.Device(),
                                                   reinterpret_cast<nvjpegBufferDevice_t *>(buffer)));
    return a.Finish(nvjpegBufferPinnedCreateV2(handle, allocators.Pinned(),
                                               reinterpret_cast<nvjpegBufferPinned_t *>(buffer)));
}
/** Gives the address here, and the one of the client if it has allocated the buffer. */
ROUTINE(gvirtusJpegPinned) {
    Arguments a(input);
    const auto buffer = a.Value<nvjpegBufferPinned_t>();
    size_t *size = a.Pointer<size_t *>();
    void **address = a.Pointer<void **>();
    auto *client = a.Pointer<std::uint64_t *>();
    const nvjpegStatus_t status = nvjpegBufferPinnedRetrieve(buffer, size, address);
    std::lock_guard<std::mutex> lock(pinned_mutex);
    const auto it = pinned.find(*address);
    *client = status == NVJPEG_STATUS_SUCCESS && it != pinned.end() ? it->second : 0;
    return a.Finish(status);
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["gvirtusDecodeBatch"] = gvirtusDecodeBatch;
    table["gvirtusJpegCreate"] = gvirtusJpegCreate;
    table["gvirtusJpegBuffer"] = gvirtusJpegBuffer;
    table["gvirtusJpegPinned"] = gvirtusJpegPinned;
}
