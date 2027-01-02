/**
 * Loggers of cuBLASLt and cuSPARSE, which have the same interface: a callback, and a file that the library opens
 * or receives open. Both belong to this process, to which the backend sends each message before the call that
 * caused it returns.
 */
#pragma once
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/HostFunctions.h>

#include <cstdio>
#include <mutex>

namespace gvirtus::logger {
using Callback = void (*)(int level, const char *function, const char *message);

/** The message is the name of the function and the text. */
inline void call_back(void *callback, int level, char *message, size_t) {
    reinterpret_cast<Callback>(callback)(level, message, message + strlen(message) + 1);
}
inline void write_text(void *file, int, char *text, size_t length) {
    fwrite(text, 1, length, static_cast<FILE *>(file));
    fflush(static_cast<FILE *>(file));
}

/** `routine` receives what the library has to call, or null for none. Returns the status of the library. */
inline int listen(const char *routine, bool file, void *function, const frontend::ErrorCodes &errors) {
    if (function != nullptr) frontend::Call::Listen();
    frontend::Call call(routine);
    call.Value<int>(file);
    call.Opaque(function);
    call.Invoke();
    return call.Status(errors);
}

inline int set_callback(const char *routine, Callback callback, const frontend::ErrorCodes &errors) {
    void *const data = reinterpret_cast<void *>(callback);
    return listen(routine, false, data == nullptr ? nullptr : frontend::host_functions::Publish(call_back, data), errors);
}

/** `owned`: opened here, and closed when another one takes its place. */
inline int set_file(const char *routine, FILE *file, bool owned, const frontend::ErrorCodes &errors) {
    static std::mutex mutex;
    static FILE *previous = nullptr;
    std::lock_guard<std::mutex> lock(mutex);
    void *const writer = file == nullptr ? nullptr : frontend::host_functions::Publish(write_text, file);
    const int status = listen(routine, true, writer, errors);
    FILE *const old = status == 0 ? previous : owned ? file : nullptr;
    if (status == 0) previous = owned ? file : nullptr;
    if (old != nullptr) fclose(old);
    return status;
}
}  // namespace gvirtus::logger
