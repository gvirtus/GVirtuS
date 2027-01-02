/** Descriptions of products and matrices of cuBLASLt for the sequences of calls; see sequences.py. */
#pragma once
#include "sequence.h"
#include <cublasLt.h>
namespace api {
template <class T>
void make(Env&, cublasLtHandle_t* h, const std::string&) {
    static const cublasLtHandle_t shared = [] {
        cublasLtHandle_t s;
        cublasLtCreate(&s);
        return s;
    }();
    *h = shared;
}
template <class T>
void make(Env&, cublasLtMatrixLayout_t* d, const std::string& key) {
    const bool tiles = key == "tiles";  // of 32 columns, one after another
    int32_t order = key == "rows" ? CUBLASLT_ORDER_ROW : tiles ? CUBLASLT_ORDER_COL32 : CUBLASLT_ORDER_COL;
    // The library knows tiles, and factors for each row, only for integers.
    cublasLtMatrixLayoutCreate(d, tiles || key == "bytes" ? CUDA_R_8I : data_type<T>(), kRows, kRows,
                               tiles ? 32 * kRows : kRows);
    cublasLtMatrixLayoutSetAttribute(*d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    if (key != "two") return;
    int32_t count = 2;
    int64_t stride = kRows * kRows + 32;
    cublasLtMatrixLayoutSetAttribute(*d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count));
    cublasLtMatrixLayoutSetAttribute(*d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
}
template <class T>
void make(Env& e, cublasLtMatmulDesc_t* d, const std::string& key) {
    const bool rows = key == "forEachRow";
    cublasLtMatmulDescCreate(d, rows ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F, data_type<T>());
    const auto set = [&](cublasLtMatmulDescAttributes_t name, auto value) {
        cublasLtMatmulDescSetAttribute(*d, name, &value, sizeof(value));
    };
    // Some combinations exist only with a transposed matrix.
    if (rows) set(CUBLASLT_MATMUL_DESC_TRANSA, static_cast<int32_t>(CUBLAS_OP_T));
    if (key == "byColumns") set(CUBLASLT_MATMUL_DESC_TRANSB, static_cast<int32_t>(CUBLAS_OP_T));
    if (key == "onDevice" || rows) {
        set(CUBLASLT_MATMUL_DESC_POINTER_MODE,
            static_cast<int32_t>(rows ? CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST
                                      : CUBLASLT_POINTER_MODE_DEVICE));
        return;
    }
    const bool gradient = key == "gradient" || key == "reluGradient", gelu = key == "gelu" || key == "gradient";
    const uint32_t epilogue = key == "biased" || key == "twoBiased" ? CUBLASLT_EPILOGUE_RELU_AUX_BIAS
                              : key == "gelu"                       ? CUBLASLT_EPILOGUE_GELU_AUX_BIAS
                              : key == "gradient"                   ? CUBLASLT_EPILOGUE_DGELU_BGRAD
                              : key == "reluGradient"               ? CUBLASLT_EPILOGUE_DRELU_BGRAD
                              : key == "byColumns"                  ? CUBLASLT_EPILOGUE_BGRADB
                                                                    : CUBLASLT_EPILOGUE_DEFAULT;
    if (epilogue == CUBLASLT_EPILOGUE_DEFAULT) return;
    set(CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue);
    set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, static_cast<void*>(e.Hold(e.Device<T>("bias", Vector))));
    if (key == "twoBiased") set(CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, int64_t{16});
    if (key == "byColumns") return;
    // One bit for each element, or what the function receives.
    set(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
        static_cast<void*>(e.Hold(e.Device<T>("auxiliary", gradient ? General : Junk))));
    set(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, int64_t{gelu ? 16 : 128});
    if (key == "twoBiased") set(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE, int64_t{128 * 10});
}
template <class T>
void make(Env&, cublasLtMatrixTransformDesc_t* d, const std::string& key) {
    cublasLtMatrixTransformDescCreate(d, data_type<T>());
    const int32_t mode = CUBLASLT_POINTER_MODE_DEVICE;
    if (key == "onDevice")
        cublasLtMatrixTransformDescSetAttribute(*d, CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE, &mode, sizeof(mode));
}
MAKE(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceCreate)
#if CUBLAS_VERSION >= 130000
MAKE(cublasLtEmulationDesc_t, cublasLtEmulationDescCreate)
#endif
/** An algorithm of the library: the best one of those it proposed. */
inline cublasLtMatmulAlgo_t* proposed(Env& e) {
    return &e.Host<cublasLtMatmulHeuristicResult_t>("heuristicResultsArray", Junk)->algo;
}
}  // namespace api
