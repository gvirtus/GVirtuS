/**
 * Descriptors of cuBLASLt are plain data: they live in the client and travel with
 * each call. Preparing one only transforms its bytes, and frameworks prepare the
 * same ones before every product, so the results are remembered.
 */
#include <cublasLt.h>
#include <cublasLt_declared.h>
#include <gvirtus/frontend/Call.h>

#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

#include "gvirtus_logger.h"

using gvirtus::frontend::Call;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{CUBLAS_STATUS_NOT_SUPPORTED, CUBLAS_STATUS_INTERNAL_ERROR,
                                                CUBLAS_STATUS_INTERNAL_ERROR};
constexpr size_t kRemembered = 4096;
std::mutex memory_mutex;
std::unordered_map<std::string, std::string> memory;

template <typename T>
void append(std::string &key, const T &value) {
    key.append(reinterpret_cast<const char *>(&value), sizeof(value));
}

/** Runs `call` unless the descriptor resulting from the same input is known. */
template <typename Descriptor, typename Function>
cublasStatus_t remember(const std::string &key, Descriptor *descriptor, Function call) {
    {
        std::lock_guard<std::mutex> lock(memory_mutex);
        const auto it = memory.find(key);
        if (it != memory.end()) {
            memcpy(descriptor, it->second.data(), sizeof(*descriptor));
            return CUBLAS_STATUS_SUCCESS;
        }
    }
    const cublasStatus_t status = call();
    if (status == CUBLAS_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(memory_mutex);
        if (memory.size() >= kRemembered) memory.clear();
        memory[key].assign(reinterpret_cast<const char *>(descriptor), sizeof(*descriptor));
    }
    return status;
}

template <typename Descriptor, typename... Arguments>
cublasStatus_t initialize(const char *routine, Descriptor *descriptor, size_t size, Arguments... arguments) {
    if (descriptor == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    std::string key = routine;
    append(key, size);
    (append(key, arguments), ...);
    return remember(key, descriptor, [&] {
        Call call(routine);
        call.InOut(descriptor, sizeof(*descriptor));
        call.Value(size);
        (call.Value(arguments), ...);
        call.Invoke();
        return static_cast<cublasStatus_t>(call.Status(kErrors));
    });
}

template <typename Descriptor, typename Attribute>
cublasStatus_t set_attribute(const char *routine, Descriptor *descriptor, Attribute attribute, const void *value,
                             size_t size) {
    if (descriptor == nullptr || value == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    std::string key = routine;
    append(key, *descriptor);
    append(key, attribute);
    key.append(static_cast<const char *>(value), size);
    return remember(key, descriptor, [&] {
        Call call(routine);
        call.InOut(descriptor, sizeof(*descriptor));
        call.Value(attribute);
        call.In(value, size);
        call.Value(size);
        call.Invoke();
        return static_cast<cublasStatus_t>(call.Status(kErrors));
    });
}

template <typename Descriptor, typename Function>
cublasStatus_t create(Descriptor **descriptor, Function initializer) {
    if (descriptor == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *descriptor = static_cast<Descriptor *>(calloc(1, sizeof(Descriptor)));
    if (*descriptor == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
    const cublasStatus_t status = initializer(*descriptor);
    if (status != CUBLAS_STATUS_SUCCESS) {
        free(*descriptor);
        *descriptor = nullptr;
    }
    return status;
}

cublasStatus_t destroy(const void *descriptor) {
    free(const_cast<void *>(descriptor));
    return CUBLAS_STATUS_SUCCESS;
}
}  // namespace

// Matrix layout
OVERRIDE(cublasStatus_t, cublasLtMatrixLayoutInit_internal, cublasLtMatrixLayout_t d, size_t size, cudaDataType type,
         uint64_t rows, uint64_t cols, int64_t ld) {
    return initialize("cublasLtMatrixLayoutInit_internal", d, size, type, rows, cols, ld);
}
OVERRIDE(cublasStatus_t, cublasLtMatrixLayoutCreate, cublasLtMatrixLayout_t *d, cudaDataType type, uint64_t rows,
         uint64_t cols, int64_t ld) {
    return create(d, [&](cublasLtMatrixLayout_t p) {
        return cublasLtMatrixLayoutInit_internal(p, sizeof(*p), type, rows, cols, ld);
    });
}
OVERRIDE(cublasStatus_t, cublasLtMatrixLayoutDestroy, const cublasLtMatrixLayout_t d) { return destroy(d); }
OVERRIDE(cublasStatus_t, cublasLtMatrixLayoutSetAttribute, cublasLtMatrixLayout_t d,
         cublasLtMatrixLayoutAttribute_t attribute, const void *value, size_t size) {
    return set_attribute("cublasLtMatrixLayoutSetAttribute", d, attribute, value, size);
}

// Matrix product
OVERRIDE(cublasStatus_t, cublasLtMatmulDescInit_internal, cublasLtMatmulDesc_t d, size_t size,
         cublasComputeType_t compute, cudaDataType_t scale) {
    return initialize("cublasLtMatmulDescInit_internal", d, size, compute, scale);
}
OVERRIDE(cublasStatus_t, cublasLtMatmulDescCreate, cublasLtMatmulDesc_t *d, cublasComputeType_t compute,
         cudaDataType_t scale) {
    return create(d, [&](cublasLtMatmulDesc_t p) {
        return cublasLtMatmulDescInit_internal(p, sizeof(*p), compute, scale);
    });
}
OVERRIDE(cublasStatus_t, cublasLtMatmulDescDestroy, cublasLtMatmulDesc_t d) { return destroy(d); }
OVERRIDE(cublasStatus_t, cublasLtMatmulDescSetAttribute, cublasLtMatmulDesc_t d,
         cublasLtMatmulDescAttributes_t attribute, const void *value, size_t size) {
    return set_attribute("cublasLtMatmulDescSetAttribute", d, attribute, value, size);
}

// Search preferences
OVERRIDE(cublasStatus_t, cublasLtMatmulPreferenceInit_internal, cublasLtMatmulPreference_t d, size_t size) {
    return initialize("cublasLtMatmulPreferenceInit_internal", d, size);
}
OVERRIDE(cublasStatus_t, cublasLtMatmulPreferenceCreate, cublasLtMatmulPreference_t *d) {
    return create(d, [](cublasLtMatmulPreference_t p) { return cublasLtMatmulPreferenceInit_internal(p, sizeof(*p)); });
}
OVERRIDE(cublasStatus_t, cublasLtMatmulPreferenceDestroy, cublasLtMatmulPreference_t d) { return destroy(d); }
OVERRIDE(cublasStatus_t, cublasLtMatmulPreferenceSetAttribute, cublasLtMatmulPreference_t d,
         cublasLtMatmulPreferenceAttributes_t attribute, const void *value, size_t size) {
    return set_attribute("cublasLtMatmulPreferenceSetAttribute", d, attribute, value, size);
}

// Matrix transformation
OVERRIDE(cublasStatus_t, cublasLtMatrixTransformDescInit_internal, cublasLtMatrixTransformDesc_t d, size_t size,
         cudaDataType scale) {
    return initialize("cublasLtMatrixTransformDescInit_internal", d, size, scale);
}
OVERRIDE(cublasStatus_t, cublasLtMatrixTransformDescCreate, cublasLtMatrixTransformDesc_t *d, cudaDataType scale) {
    return create(d, [&](cublasLtMatrixTransformDesc_t p) {
        return cublasLtMatrixTransformDescInit_internal(p, sizeof(*p), scale);
    });
}
OVERRIDE(cublasStatus_t, cublasLtMatrixTransformDescDestroy, cublasLtMatrixTransformDesc_t d) { return destroy(d); }

#ifdef GVIRTUS_HAS_cublasLtGroupedMatrixLayoutCreate
OVERRIDE(cublasStatus_t, cublasLtGroupedMatrixLayoutCreate, cublasLtMatrixLayout_t *d, cudaDataType type, int count,
         const void *rows, const void *cols, const void *ld) {
    return create(d, [&](cublasLtMatrixLayout_t p) {
        return cublasLtGroupedMatrixLayoutInit_internal(p, sizeof(*p), type, count, rows, cols, ld);
    });
}
#endif
#ifdef GVIRTUS_HAS_cublasLtEmulationDescCreate
OVERRIDE(cublasStatus_t, cublasLtEmulationDescCreate, cublasLtEmulationDesc_t *d) {
    return create(d, [](cublasLtEmulationDesc_t p) { return cublasLtEmulationDescInit_internal(p, sizeof(*p)); });
}
OVERRIDE(cublasStatus_t, cublasLtEmulationDescDestroy, cublasLtEmulationDesc_t d) { return destroy(d); }
#endif

// The logger.
OVERRIDE(cublasStatus_t, cublasLtLoggerSetCallback, cublasLtLoggerCallback_t callback) {
    return static_cast<cublasStatus_t>(gvirtus::logger::set_callback("gvirtusMatmulLog", callback, kErrors));
}
OVERRIDE(cublasStatus_t, cublasLtLoggerSetFile, FILE *file) {
    return static_cast<cublasStatus_t>(gvirtus::logger::set_file("gvirtusMatmulLog", file, false, kErrors));
}
OVERRIDE(cublasStatus_t, cublasLtLoggerOpenFile, const char *name) {
    FILE *const file = name == nullptr ? nullptr : fopen(name, "w");
    if (file == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    return static_cast<cublasStatus_t>(gvirtus::logger::set_file("gvirtusMatmulLog", file, true, kErrors));
}
