/** Functions of the client that cuBLAS calls, see the client side. */
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/ClientFunctions.h>

#include <array>
#include <mutex>
#include <string>
#include <utility>

#include "gvirtus_cublasXt.h"
#include "gvirtus_cublas_product.h"

namespace client_functions = gvirtus::common::client_functions;
using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;
using gvirtus::product::Product;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
void *listener = nullptr;
void log_to_client(const char *line) { client_functions::Run(listener, 0, std::string(line, strlen(line) + 1)); }

ROUTINE(gvirtusBlasLog) {
    Arguments a(input);
    void *function = a.Pointer<void *>();
    if (function != nullptr) listener = function;
    return a.Finish(cublasSetLoggerCallback(function == nullptr ? nullptr : log_to_client));
}

// The routines have the interface of Fortran, without a place for the function of the client: there is one for each.
constexpr int kTypes = 4, kSlots = 16;
std::mutex slots_mutex;
void *slots[kSlots] = {};

void pack(std::string &message, const void *matrix, size_t rows, size_t columns, size_t ld, size_t size) {
    for (size_t j = 0; j < columns; j++)
        message.append(static_cast<const char *>(matrix) + j * ld * size, rows * size);
}

template <int Type, int Slot>
void multiply(const char *transa, const char *transb, const int *m, const int *n, const int *k, const void *alpha,
              const void *a, const int *lda, const void *b, const int *ldb, const void *beta, void *c, const int *ldc) {
    const size_t size = gvirtus::product::element(Type);
    Product p{};
    p.type = Type;
    p.transa = *transa;
    p.transb = *transb;
    p.m = *m;
    p.n = *n;
    p.k = *k;
    memcpy(p.alpha, alpha, size);
    memcpy(p.beta, beta, size);
    std::string message(reinterpret_cast<const char *>(&p), sizeof(p)), reply;
    pack(message, a, gvirtus::product::rows(p, false), gvirtus::product::columns(p, false), *lda, size);
    pack(message, b, gvirtus::product::rows(p, true), gvirtus::product::columns(p, true), *ldb, size);
    pack(message, c, *m, *n, *ldc, size);
    client_functions::Run(slots[Slot], 0, std::move(message), &reply);
    const size_t column = *m * size;
    if (reply.size() != column * *n) {  // the routine has no way to fail
        fprintf(stderr, "GVirtuS: the client did not compute its part of a product\n");
        return;
    }
    for (int j = 0; j < *n; j++)
        memcpy(static_cast<char *>(c) + j * static_cast<size_t>(*ldc) * size, &reply[j * column], column);
}

template <int... I>
std::array<void *, sizeof...(I)> routines(std::integer_sequence<int, I...>) {
    return {reinterpret_cast<void *>(multiply<I / kSlots, I % kSlots>)...};
}

ROUTINE(gvirtusCpuRoutine) {
    static const auto table = routines(std::make_integer_sequence<int, kTypes * kSlots>());
    Arguments a(input);
    const auto handle = a.Value<cublasXtHandle_t>();
    const auto operation = static_cast<cublasXtBlasOp_t>(a.Value<int>());
    const auto type = static_cast<cublasXtOpType_t>(a.Value<int>());
    void *function = a.Pointer<void *>();
    if (function == nullptr || type < 0 || type >= kTypes)
        return a.Finish(cublasXtSetCpuRoutine(handle, operation, type, function));
    int slot = 0;
    {
        std::lock_guard<std::mutex> lock(slots_mutex);
        while (slot < kSlots && slots[slot] != nullptr && slots[slot] != function) slot++;
        if (slot == kSlots) return a.Finish(CUBLAS_STATUS_ALLOC_FAILED);
        slots[slot] = function;
    }
    cublasStatus_t status = cublasXtSetCpuRoutine(handle, operation, type, table[type * kSlots + slot]);
    if (status == CUBLAS_STATUS_SUCCESS && operation != CUBLASXT_GEMM) {  // none accepts another operation so far
        cublasXtSetCpuRoutine(handle, operation, type, nullptr);
        status = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    return a.Finish(status);
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["gvirtusBlasLog"] = gvirtusBlasLog;
    table["gvirtusCpuRoutine"] = gvirtusCpuRoutine;
}
