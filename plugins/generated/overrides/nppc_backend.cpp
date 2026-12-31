/** Results of NPP that are addresses of constants of the library. */
#include <gvirtus/backend/Arguments.h>
#include <npp.h>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
ROUTINE(gvirtusNppVersion) {
    Arguments a(input);
    *a.Pointer<NppLibraryVersion *>() = *nppGetLibVersion();
    return a.Finish(0);
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) { table["gvirtusNppVersion"] = gvirtusNppVersion; }
