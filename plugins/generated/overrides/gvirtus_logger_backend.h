/** Loggers of cuBLASLt and cuSPARSE: callback and file are of the client, see gvirtus_logger.h. */
#pragma once
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>

#include <cstdio>
#include <string>

namespace gvirtus::logger {
namespace client_functions = gvirtus::common::client_functions;

inline void *listener = nullptr;  // of the plugin that includes this file

inline void to_client(int level, const char *function, const char *message) {
    std::string text(function == nullptr ? "" : function);
    text += '\0';
    text += message == nullptr ? "" : message;
    text += '\0';
    client_functions::Run(listener, level, std::move(text));
}

inline ssize_t write_to_client(void *function, const char *text, size_t size) {
    client_functions::Run(function, 0, std::string(text, size));
    return static_cast<ssize_t>(size);
}

template <class SetCallback, class SetFile>
std::shared_ptr<communicators::Result> listen(communicators::Buffer &input, SetCallback set_callback, SetFile set_file) {
    backend::Arguments a(input);
    const bool file = a.Value<int>() != 0;
    void *function = a.Pointer<void *>();
    if (!file) {
        // The library reports this very call, to the one that listened before.
        if (listener == nullptr) listener = function;
        const int status = set_callback(function == nullptr ? nullptr : to_client);
        if (status == 0) listener = function;
        return a.Finish(status);
    }
    static FILE *previous = nullptr;
    FILE *stream = nullptr;
    if (function != nullptr) {
        cookie_io_functions_t functions{};
        functions.write = write_to_client;
        stream = fopencookie(function, "w", functions);
        if (stream == nullptr) throw std::string("no stream for the log");
        setvbuf(stream, nullptr, _IOLBF, 65536);
    }
    const int status = set_file(stream);
    FILE *const old = status == 0 ? previous : stream;
    if (status == 0) previous = stream;
    if (old != nullptr) fclose(old);
    return a.Finish(status);
}
}  // namespace gvirtus::logger
