/** Batched decoding with nvJPEG. */
#include <gvirtus/backend/Arguments.h>
#include <nvjpeg.h>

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
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) { table["gvirtusDecodeBatch"] = gvirtusDecodeBatch; }
