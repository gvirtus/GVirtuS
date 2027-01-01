/**
 * Descriptors of cuBLASLt are plain data: they live in the client and travel with
 * each call. Preparing one only transforms its bytes, and frameworks prepare the
 * same ones before every product, so the results are remembered.
 */
#include <cublasLt_declared.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

#include "cublasLt_client.h"
#include "gvirtus_logger.h"

using namespace gvirtus::frontend;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr ErrorCodes kErrors{CUBLAS_STATUS_NOT_SUPPORTED, CUBLAS_STATUS_INTERNAL_ERROR,
                                                CUBLAS_STATUS_INTERNAL_ERROR};
constexpr size_t kRemembered = 4096;
std::mutex memory_mutex;
std::unordered_map<std::string, std::string> memory;

template <typename T>
void append(std::string &key, const T &value) {
    key.append(reinterpret_cast<const char *>(&value), sizeof(value));
}

/** Runs `call` unless what results from the same input is known. */
template <typename Result, typename Function>
cublasStatus_t remember(const std::string &key, Result *descriptor, Function call) {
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

/** An attribute of a descriptor, as the library gives it; `missing` if this version does not have it. */
template <typename Value, typename Descriptor>
Value attribute(const char *routine, const Descriptor *descriptor, int name, Value missing) {
    Value value = missing;
    std::string key = routine;
    append(key, *descriptor);
    append(key, name);
    remember(key, &value, [&] {
        size_t written = 0;
        Value found = missing;
        Call call(routine);
        call.In(descriptor, sizeof(*descriptor));
        call.Value<int>(name);
        call.Out(&found, sizeof(found));
        call.Value<size_t>(sizeof(found));
        call.InOut(&written, sizeof(written));
        call.Invoke();
        if (call.Status(kErrors) == CUBLAS_STATUS_SUCCESS) value = found;
        return CUBLAS_STATUS_SUCCESS;
    });
    return value;
}
template <typename Value>
Value layout_attribute(const cublasLtMatrixLayout_t layout, int name, Value missing) {
    return attribute("cublasLtMatrixLayoutGetAttribute", layout, name, missing);
}
template <typename Value>
Value product_attribute(const cublasLtMatmulDesc_t product, int name, Value missing) {
    return attribute("cublasLtMatmulDescGetAttribute", product, name, missing);
}
// Not in the first versions of the library.
constexpr int kBatchMode = 8, kAlphaStride = 39, kBetaStride = 40;

/** Zero if an element does not take a whole number of bytes, or is not known. */
size_t size_of(int type) { return type < 0 ? 0 : DataTypeSize(type); }
Extent unknown() { return Line(kUnknown, 1); }

// What a program rarely does costs the others nothing: no attribute is read until one of these has been set. The first
// is for factors that are more than one number for the host.
std::atomic<bool> other_factors{false}, host_arrays{false};

/** Attributes of a product that are addresses. What they point to has the type of the computation, except for two. */
constexpr int kAddresses[] = {CUBLASLT_MATMUL_DESC_BIAS_POINTER, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                              17, 18, 19, 20,  // factors of A, B, C and D
                              21,              // largest value of D
                              23, 24,          // factor, and largest value, of the auxiliary matrix
                              36};             // more factors of D
bool is_address(int name) {
    return std::find(std::begin(kAddresses), std::end(kAddresses), name) != std::end(kAddresses);
}
bool is_written(int name, unsigned epilogue) {
    constexpr unsigned kAuxiliary = 128, kDerivative = 8 | 64, kGradient = 16 | 256 | 512;
    if (name == CUBLASLT_MATMUL_DESC_BIAS_POINTER) return (epilogue & kGradient) != 0;
    if (name == CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER) return (epilogue & kAuxiliary) && !(epilogue & kDerivative);
    return name == 21 || name == 24;
}

size_t size_of_computation(const cublasLtMatmulDesc_t product) {
    switch (product_attribute<int>(product, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, -1)) {
        case 64: case 65: return 2;  // half
        case 68: case 69: case 72: case 73: case 74: case 75: case 77: case 78: return 4;  // float and integers
        case 70: case 71: case 79: return 8;  // double
        default: return 0;
    }
}

/** The type of the bias or of the auxiliary matrix: if not given, the one of D, with exceptions that are refused. */
size_t size_of_other(const cublasLtMatmulDesc_t product, int name, const cublasLtMatrixLayout_t a,
                     const cublasLtMatrixLayout_t d) {
    const int type = product_attribute<int>(product, name, -1);
    if (type >= 0) return size_of(type);
    const int result = layout_attribute<int>(d, CUBLASLT_MATRIX_LAYOUT_TYPE, -1);
    const bool same = result == layout_attribute<int>(a, CUBLASLT_MATRIX_LAYOUT_TYPE, -2);
    return same && size_of(result) > 1 ? size_of(result) : 0;
}

Extent pointed(const cublasLtMatmulDesc_t product, int name, unsigned epilogue, const cublasLtMatrixLayout_t a,
               const cublasLtMatrixLayout_t d) {
    const auto rows = layout_attribute<std::uint64_t>(d, CUBLASLT_MATRIX_LAYOUT_ROWS, 0);
    const auto columns = layout_attribute<std::uint64_t>(d, CUBLASLT_MATRIX_LAYOUT_COLS, 0);
    const auto batches = layout_attribute<int>(d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 1);
    const bool by_columns = layout_attribute<int>(d, CUBLASLT_MATRIX_LAYOUT_ORDER, 0) == CUBLASLT_ORDER_COL;
    const bool strided = layout_attribute<std::uint32_t>(d, kBatchMode, 0) == 0;
    if (name == CUBLASLT_MATMUL_DESC_BIAS_POINTER) {
        const size_t size = size_of_other(product, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, a, d);
        if (size == 0 || !strided) return unknown();
        constexpr unsigned kOfB = 512;  // one element for each column
        const auto stride = product_attribute<std::int64_t>(product, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, 0);
        return Repeated(Line(epilogue & kOfB ? columns : rows, size), stride, batches, size);
    }
    if (name == CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER) {
        constexpr unsigned kRelu = 2 | 8;
        auto ld = product_attribute<std::int64_t>(product, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, 0);
        auto stride = product_attribute<std::int64_t>(product, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE, 0);
        size_t size = 1;
        if (epilogue & kRelu)
            ld /= 8, stride /= 8;  // one bit for each element
        else
            size = size_of_other(product, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, a, d);
        if (size == 0 || !strided || !by_columns) return unknown();
        return Repeated(Line(ld * columns, size), stride, batches, size);
    }
    for (int mode = 31; mode <= 35; mode++)  // more than one factor for each matrix
        if (product_attribute<int>(product, mode, 0) != 0) return unknown();
    const size_t size = size_of_computation(product);
    return size == 0 || name == 36 ? unknown() : Line(1, size);
}

/** The arrays of the program that the description of a product points to: each has a copy on the device for a call. */
class Pointed {
 public:
    Pointed(cublasLtMatmulDesc_t &product, const cublasLtMatrixLayout_t a, const cublasLtMatrixLayout_t d) {
        if (!host_arrays || product == nullptr || a == nullptr || d == nullptr) return;
        for (const int name : kAddresses) {
            const auto pointer = product_attribute<const void *>(product, name, nullptr);
            AddressSpace::Range range;
            if (pointer == nullptr || AddressSpace::Find(pointer) ||
                AddressSpace::FindRemote(pointer, &range))  // pinned memory, already as the backend knows it
                continue;
            mFound = true;
            mCopy = *product;
            const auto epilogue = product_attribute<std::uint32_t>(product, CUBLASLT_MATMUL_DESC_EPILOGUE, 0);
            sparse::New &arrays = is_written(name, epilogue) ? mWritten : mRead;
            const void *device = arrays.Add(pointer, pointed(product, name, epilogue, a, d), 1);
            if (!AddressSpace::Find(device) ||
                set_attribute("cublasLtMatmulDescSetAttribute", &mCopy,
                              static_cast<cublasLtMatmulDescAttributes_t>(name), &device,
                              sizeof(device)) != CUBLAS_STATUS_SUCCESS)
                mRefused = true;
            product = &mCopy;
        }
        if (!mFound) return;
        const void *read = &mRead, *written = &mWritten;
        mRead.Bind(&read);
        mWritten.Bind(&written);
        if (!mRefused) mUse = std::make_unique<sparse::Use>(
                std::initializer_list<sparse::Use::Operand>{{read, false}, {written, true}});
    }
    ~Pointed() {
        if (!mFound) return;
        sparse::Destroy(&mRead);
        sparse::Destroy(&mWritten);
    }
    bool Refused() const { return mRefused; }
    bool Waits() const { return mFound; }
    void Attach(Call &call) const {
        if (mUse != nullptr) mUse->Attach(call);
    }
    void Fetch() {
        if (mUse == nullptr || !mUse->Waits()) return;
        mUse->Fetch();
        // The product may still need what it only reads.
        Call wait("cudaDeviceSynchronize");
        wait.Invoke();
    }

 private:
    std::remove_pointer_t<cublasLtMatmulDesc_t> mCopy;
    sparse::New mRead{0, 0, nullptr}, mWritten{0, 0, nullptr};
    std::unique_ptr<sparse::Use> mUse;
    bool mFound = false, mRefused = false;
};

/** A number for the host, or `n` numbers for the kernel. */
void factor(Call &call, const void *pointer, bool on_device, std::int64_t n, size_t size) {
    if (!on_device) return n > 1 && size > 0 ? call.In(pointer, n * size) : call.Scalar(pointer);
    if (!call.Placed(pointer)) call.Array(pointer, size == 0 ? unknown() : Line(n, size));
}
void matrix(Call &call, const void *pointer, const cublasLtMatrixLayout_t layout) {
    if (!call.Placed(pointer)) call.Array(pointer, lt::Matrix(layout));
    call.In(layout, sizeof(*layout));
}
void matrix(Call &call, void *pointer, const cublasLtMatrixLayout_t layout) {
    if (!call.Placed(pointer)) call.Array(pointer, lt::Matrix(layout));
    call.In(layout, sizeof(*layout));
}
}  // namespace

Extent gvirtus::frontend::lt::Matrix(const cublasLtMatrixLayout_t layout) {
    if (layout == nullptr) return unknown();
    const size_t size = size_of(layout_attribute<int>(layout, CUBLASLT_MATRIX_LAYOUT_TYPE, -1));
    const auto rows = layout_attribute<std::uint64_t>(layout, CUBLASLT_MATRIX_LAYOUT_ROWS, 0);
    const auto columns = layout_attribute<std::uint64_t>(layout, CUBLASLT_MATRIX_LAYOUT_COLS, 0);
    const auto ld = layout_attribute<std::int64_t>(layout, CUBLASLT_MATRIX_LAYOUT_LD, 0);
    // Complex numbers in two planes, and lists of addresses.
    if (size == 0 || layout_attribute<std::int64_t>(layout, CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET, 0) != 0 ||
        layout_attribute<std::uint32_t>(layout, kBatchMode, 0) != 0)
        return unknown();
    Extent matrix;
    switch (layout_attribute<int>(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, -1)) {
        case CUBLASLT_ORDER_COL: matrix = Grid(rows, columns, ld, size); break;
        case CUBLASLT_ORDER_ROW: matrix = Grid(columns, rows, ld, size); break;
        case CUBLASLT_ORDER_COL32: case CUBLASLT_ORDER_COL4_4R2_8C: case CUBLASLT_ORDER_COL32_2R_4R4:
            matrix = Line(sparse::Parts(columns, 32) * ld, size);  // groups of 32 columns
            break;
        default: return unknown();
    }
    return Repeated(matrix, layout_attribute<std::int64_t>(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, 0),
                    layout_attribute<int>(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 1), size);
}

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
    void *address = nullptr;
    if (value != nullptr && is_address(attribute) && size == sizeof(address)) {
        memcpy(&address, value, sizeof(address));
        if (address != nullptr && !AddressSpace::Find(address)) host_arrays = true;
        sparse::Translate(address);
        value = &address;
    } else if (value != nullptr && attribute == CUBLASLT_MATMUL_DESC_POINTER_MODE && size == sizeof(int)) {
        int mode;
        memcpy(&mode, value, sizeof(mode));
        if (mode != CUBLASLT_POINTER_MODE_HOST) other_factors = true;
    } else if (attribute == kAlphaStride || attribute == kBetaStride) {
        other_factors = true;
    }
    return set_attribute("cublasLtMatmulDescSetAttribute", d, attribute, value, size);
}
OVERRIDE(cublasStatus_t, cublasLtMatmulDescGetAttribute, cublasLtMatmulDesc_t d,
         cublasLtMatmulDescAttributes_t attribute, void *value, size_t size, size_t *written) {
    Call call("cublasLtMatmulDescGetAttribute");
    call.In(d, sizeof(*d));
    call.Value(attribute);
    call.Out(value, size);
    call.Value(size);
    call.InOut(written, sizeof(*written));
    call.Invoke();
    const auto status = static_cast<cublasStatus_t>(call.Status(kErrors));
    if (status == CUBLAS_STATUS_SUCCESS && is_address(attribute)) sparse::OriginalWork(value, size);
    return status;
}
OVERRIDE(cublasStatus_t, cublasLtMatmul, cublasLtHandle_t handle, cublasLtMatmulDesc_t product, const void *alpha,
         const void *A, cublasLtMatrixLayout_t a, const void *B, cublasLtMatrixLayout_t b, const void *beta,
         const void *C, cublasLtMatrixLayout_t c, void *D, cublasLtMatrixLayout_t d,
         const cublasLtMatmulAlgo_t *algo, void *workspace, size_t workspaceSizeInBytes, cudaStream_t stream) {
    int mode = CUBLASLT_POINTER_MODE_HOST;
    size_t scale = 0;
    std::int64_t alphas = 1, betas = 1;
    if (other_factors && product != nullptr && d != nullptr) {
        mode = product_attribute<int>(product, CUBLASLT_MATMUL_DESC_POINTER_MODE, mode);
        scale = size_of(product_attribute<int>(product, CUBLASLT_MATMUL_DESC_SCALE_TYPE, -1));
        const std::int64_t others = layout_attribute<int>(d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 1) - 1;
        const auto stride = [&](int name) { return product_attribute<std::int64_t>(product, name, 0); };
        if (mode > CUBLASLT_POINTER_MODE_DEVICE) {  // one for each row, and for each matrix
            alphas = betas = layout_attribute<std::uint64_t>(d, CUBLASLT_MATRIX_LAYOUT_ROWS, 0);
            if (others > 0) alphas += others * stride(CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE), betas = alphas;
        } else if (others > 0) {
            alphas += others * stride(kAlphaStride), betas += others * stride(kBetaStride);
        }
    }
    Pointed pointed(product, a, d);
    Call call("cublasLtMatmul");
    call.On(stream, streams::Itself);
    pointed.Attach(call);
    if (pointed.Refused()) call.Refuse("host memory in the description of a product");
    call.Value(handle);
    call.In(product, sizeof(*product));
    factor(call, alpha, mode != CUBLASLT_POINTER_MODE_HOST, alphas, scale);
    matrix(call, A, a);
    matrix(call, B, b);
    factor(call, beta, mode == CUBLASLT_POINTER_MODE_DEVICE || mode == CUBLASLT_POINTER_MODE_DEVICE_VECTOR,
           mode > CUBLASLT_POINTER_MODE_DEVICE_VECTOR ? 1 : betas, scale);
    matrix(call, C, c);
    matrix(call, D, d);
    call.In(algo, sizeof(*algo));
    if (!call.Placed(workspace)) call.WorkArea(workspaceSizeInBytes);
    call.Value(workspaceSizeInBytes);
    call.Value(stream);
    // Not every GPU has kernels for factors that differ between the rows: the program learns it at once.
    if (pointed.Waits() || mode > CUBLASLT_POINTER_MODE_DEVICE) call.Invoke(); else call.Post();
    const auto status = static_cast<cublasStatus_t>(call.Status(kErrors));
    if (status == CUBLAS_STATUS_SUCCESS) pointed.Fetch();
    return status;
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
OVERRIDE(cublasStatus_t, cublasLtMatrixTransform, cublasLtHandle_t handle, cublasLtMatrixTransformDesc_t transformation,
         const void *alpha, const void *A, cublasLtMatrixLayout_t a, const void *beta, const void *B,
         cublasLtMatrixLayout_t b, void *C, cublasLtMatrixLayout_t c, cudaStream_t stream) {
    bool on_device = false;
    size_t scale = 0;
    if (transformation != nullptr && other_factors) {
        const auto get = [&](int name) {
            return attribute<int>("cublasLtMatrixTransformDescGetAttribute", transformation, name, -1);
        };
        on_device = get(CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE) == CUBLASLT_POINTER_MODE_DEVICE;
        if (on_device) scale = size_of(get(CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE));
    }
    Call call("cublasLtMatrixTransform");
    call.On(stream, streams::Itself);
    call.Value(handle);
    call.In(transformation, sizeof(*transformation));
    factor(call, alpha, on_device, 1, scale);
    matrix(call, A, a);
    factor(call, beta, on_device, 1, scale);
    matrix(call, B, b);
    matrix(call, C, c);
    call.Value(stream);
    call.Post();
    return static_cast<cublasStatus_t>(call.Status(kErrors));
}
OVERRIDE(cublasStatus_t, cublasLtMatrixTransformDescSetAttribute, cublasLtMatrixTransformDesc_t d,
         cublasLtMatrixTransformDescAttributes_t attribute, const void *value, size_t size) {
    int mode = CUBLASLT_POINTER_MODE_HOST;
    if (value != nullptr && attribute == CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE && size == sizeof(mode))
        memcpy(&mode, value, sizeof(mode));
    if (mode != CUBLASLT_POINTER_MODE_HOST) other_factors = true;
    return set_attribute("cublasLtMatrixTransformDescSetAttribute", d, attribute, value, size);
}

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
OVERRIDE(cublasStatus_t, cublasLtEmulationDescSetAttribute, cublasLtEmulationDesc_t d,
         cublasLtEmulationDescAttributes_t attribute, const void *value, size_t size) {
    void *address = nullptr;
    if (value != nullptr && attribute == CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER &&
        size == sizeof(address)) {
        memcpy(&address, value, sizeof(address));
        if (address != nullptr && !AddressSpace::Find(address)) {  // it would be written after the products
            Frontend::Warn("cublasLtEmulationDescSetAttribute: host memory for the numbers of bits is not supported");
            return CUBLAS_STATUS_NOT_SUPPORTED;
        }
        sparse::Translate(address);
        value = &address;
    }
    return set_attribute("cublasLtEmulationDescSetAttribute", d, attribute, value, size);
}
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
