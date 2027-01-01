/** Messages of cuDNN for the client. */
#include <cudnn.h>
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>

#include <string>

namespace client_functions = gvirtus::common::client_functions;
using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
void report(cudnnSeverity_t severity, void *function, const cudnnDebug_t *details, const char *message) {
    std::string text(reinterpret_cast<const char *>(details), sizeof(*details));
    text.append(message, strlen(message) + 1);
    client_functions::Run(function, severity, std::move(text));
}

ROUTINE(gvirtusListenDnn) {
    Arguments a(input);
    const auto mask = a.Value<unsigned>();
    void *function = a.Pointer<void *>();
    return a.Finish(cudnnSetCallback(mask, function, function == nullptr ? nullptr : report));
}
ROUTINE(gvirtusDnnMask) {
    Arguments a(input);
    void *data = nullptr;
    cudnnCallback_t function = nullptr;
    auto *mask = a.Pointer<unsigned *>();
    const bool with_data = a.Value<int>() != 0, with_function = a.Value<int>() != 0;
    return a.Finish(cudnnGetCallback(mask, with_data ? &data : nullptr, with_function ? &function : nullptr));
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["gvirtusListenDnn"] = gvirtusListenDnn;
    table["gvirtusDnnMask"] = gvirtusDnnMask;
}
