/** Batched decoding with nvJPEG: the size of a batch is fixed by an earlier call. */
#include <gvirtus/frontend/Call.h>
#include <nvjpeg.h>

#include <map>
#include <mutex>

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
