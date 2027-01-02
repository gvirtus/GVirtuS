/** Functions of the program that cuBLAS calls: the logger, and the products that cublasXt leaves to the CPU. */
#include <gvirtus/frontend/Caches.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/HostFunctions.h>

#include <cstdio>
#include <map>
#include <mutex>
#include <vector>

#include "gvirtus_cublasXt.h"
#include "gvirtus_cublas_product.h"

using gvirtus::frontend::Call;
using gvirtus::product::Product;
namespace host_functions = gvirtus::frontend::host_functions;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{CUBLAS_STATUS_NOT_SUPPORTED, CUBLAS_STATUS_INTERNAL_ERROR,
                                                CUBLAS_STATUS_INTERNAL_ERROR};

// The library gives each line to a callback, to a file and to the standard streams. The last ones are followed
// anyway; the file and the callback are of this process.
std::mutex log_mutex;
FILE *log_file = nullptr;
cublasLogCallback log_callback = nullptr;

void log_line(void *, int, char *line, size_t) {
    cublasLogCallback callback;
    {
        std::lock_guard<std::mutex> lock(log_mutex);
        if (log_file != nullptr) {
            fputs(line, log_file);
            fflush(log_file);
        }
        callback = log_callback;
    }
    if (callback != nullptr) callback(line);
}

cublasStatus_t listen() {
    static void *const listener = host_functions::Publish(log_line, nullptr);
    bool needed;
    {
        std::lock_guard<std::mutex> lock(log_mutex);
        needed = log_file != nullptr || log_callback != nullptr;
    }
    if (needed) Call::Listen();
    Call call("gvirtusBlasLog");
    call.Opaque(needed ? listener : nullptr);
    call.Invoke();
    return static_cast<cublasStatus_t>(call.Status(kErrors));
}

int multiply(void *function, int, const char *message, size_t) {
    using Routine = void (*)(const char *, const char *, const int *, const int *, const int *, const void *,
                             const void *, const int *, const void *, const int *, const void *, void *, const int *);
    Product p;
    memcpy(&p, message, sizeof(p));
    const size_t size = gvirtus::product::element(p.type);
    const int lda = static_cast<int>(gvirtus::product::rows(p, false));
    const int ldb = static_cast<int>(gvirtus::product::rows(p, true));
    const char *a = message + sizeof(p), *b = a + lda * gvirtus::product::columns(p, false) * size;
    const char *c = b + ldb * gvirtus::product::columns(p, true) * size;
    std::vector<char> result(c, c + static_cast<size_t>(p.m) * p.n * size);
    reinterpret_cast<Routine>(function)(&p.transa, &p.transb, &p.m, &p.n, &p.k, p.alpha, a, &lda, b, &ldb, p.beta,
                                        result.data(), &p.m);
    host_functions::Reply(result.data(), result.size());
    return 0;
}
}  // namespace

// PyTorch sets the math mode of its handle before each product, and reads it, sets it and restores it around
// those in half precision: three or four requests that would each wait for an answer. The mode of a handle is
// kept here. Setting the mode it has does nothing; setting one it has already accepted cannot fail, and does not
// wait. cublasDestroy forgets the handle, through its generated wrapper.
OVERRIDE(cublasStatus_t, cublasGetMathMode, cublasHandle_t handle, cublasMath_t *mode) {
    int known;
    if (mode != nullptr && gvirtus::frontend::caches::MathMode(handle, &known)) {
        *mode = static_cast<cublasMath_t>(known);
        return CUBLAS_STATUS_SUCCESS;
    }
    Call call("cublasGetMathMode");
    call.Value(handle);
    call.InOut(mode, sizeof(*mode));
    call.Invoke();
    const auto result = static_cast<cublasStatus_t>(call.Status(kErrors));
    if (result == CUBLAS_STATUS_SUCCESS && mode != nullptr) gvirtus::frontend::caches::RememberMathMode(handle, *mode);
    return result;
}
OVERRIDE(cublasStatus_t, cublasSetMathMode, cublasHandle_t handle, cublasMath_t mode) {
    int known;
    if (gvirtus::frontend::caches::MathMode(handle, &known) && known == static_cast<int>(mode))
        return CUBLAS_STATUS_SUCCESS;
    Call call("cublasSetMathMode");
    call.Value(handle);
    call.Value(mode);
    if (gvirtus::frontend::caches::AcceptedMathMode(handle, mode))
        call.Post();
    else
        call.Invoke();
    const auto result = static_cast<cublasStatus_t>(call.Status(kErrors));
    if (result == CUBLAS_STATUS_SUCCESS) gvirtus::frontend::caches::RememberMathMode(handle, mode);
    return result;
}

OVERRIDE(cublasStatus_t, cublasLoggerConfigure, int on, int to_output, int to_errors, const char *name) {
    Call call("cublasLoggerConfigure");
    call.Value(on);
    call.Value(to_output);
    call.Value(to_errors);
    call.String(static_cast<const char *>(nullptr));
    call.Invoke();
    const auto status = static_cast<cublasStatus_t>(call.Status(kErrors));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    {
        std::lock_guard<std::mutex> lock(log_mutex);
        if (log_file != nullptr) fclose(log_file);
        // The library goes on without a file that cannot be opened.
        log_file = on != 0 && name != nullptr ? fopen(name, "a") : nullptr;
    }
    // Without a file the library decides, as it knows the other destinations: with none it stops.
    return on != 0 && name != nullptr ? listen() : status;
}
OVERRIDE(cublasStatus_t, cublasSetLoggerCallback, cublasLogCallback callback) {
    {
        std::lock_guard<std::mutex> lock(log_mutex);
        log_callback = callback;
    }
    return listen();
}
OVERRIDE(cublasStatus_t, cublasGetLoggerCallback, cublasLogCallback *callback) {
    if (callback == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(log_mutex);
    *callback = log_callback;
    return CUBLAS_STATUS_SUCCESS;
}

OVERRIDE(cublasStatus_t, cublasXtSetCpuRoutine, cublasXtHandle_t handle, cublasXtBlasOp_t operation,
         cublasXtOpType_t type, void *function) {
    static std::mutex mutex;
    static auto *published = new std::map<void *, void *>();
    void *name = nullptr;
    if (function != nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        void *&known = (*published)[function];
        if (known == nullptr) known = host_functions::Publish(multiply, function);
        name = known;
    }
    Call call("gvirtusCpuRoutine");
    call.Value(handle);
    call.Value<int>(operation);
    call.Value<int>(type);
    call.Opaque(name);
    call.Invoke();
    return static_cast<cublasStatus_t>(call.Status(kErrors));
}
