/**
 * nppiYCCKToCMYK_JPEG_601_8u_P4R_Ctx, in CUDA 12.0 and 12.8, writes the fourth plane to
 * pDst[4], one element after the end of the array, and leaves pDst[3] untouched. In a
 * server that would be a write to an address that nobody gave. With a fifth element
 * equal to the fourth, the result is the documented one, whichever the library uses.
 */
#include <gvirtus/backend/Arguments.h>
#include <nppi_color_conversion.h>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

namespace {
std::shared_ptr<Result> convert(Buffer& input) {
    Arguments a(input);
    auto* sources = a.Pointer<const Npp8u**>();
    const auto source_step = a.Value<int>();
    auto* destinations = a.Pointer<Npp8u**>();
    const auto destination_step = a.Value<int>();
    const auto size = a.Value<NppiSize>();
    const auto context = a.Value<NppStreamContext>();
    if (sources == nullptr || destinations == nullptr) return a.Finish(NPP_NULL_POINTER_ERROR);
    Npp8u* planes[5] = {destinations[0], destinations[1], destinations[2], destinations[3], destinations[3]};
    return a.Finish(nppiYCCKToCMYK_JPEG_601_8u_P4R_Ctx(sources, source_step, planes, destination_step, size, context));
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table& table) { table["nppiYCCKToCMYK_JPEG_601_8u_P4R_Ctx"] = convert; }
