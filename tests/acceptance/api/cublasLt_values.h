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
    int32_t order = key == "rows" ? CUBLASLT_ORDER_ROW : CUBLASLT_ORDER_COL;
    cublasLtMatrixLayoutCreate(d, data_type<T>(), kRows, kRows, kRows);
    cublasLtMatrixLayoutSetAttribute(*d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
}
template <class T>
void make(Env&, cublasLtMatmulDesc_t* d, const std::string&) {
    cublasLtMatmulDescCreate(d, CUBLAS_COMPUTE_32F, data_type<T>());
}
template <class T>
void make(Env&, cublasLtMatrixTransformDesc_t* d, const std::string&) {
    cublasLtMatrixTransformDescCreate(d, data_type<T>());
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
