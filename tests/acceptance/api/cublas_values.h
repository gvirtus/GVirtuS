/** Objects of cuBLAS for the sequences of calls; see sequences.py. */
#pragma once
#include "sequence.h"
#define CUBLASAPI
#include <cublas_api.h>
#include <cublas.h>
#include <gvirtus_cublasXt.h>
namespace api {
template <class T>
void make(Env&, cublasHandle_t* h, const std::string&) {
    static const cublasHandle_t shared = [] {
        cublasHandle_t s;
        reinterpret_cast<cublasStatus_t (*)(cublasHandle_t*)>(dlsym(RTLD_DEFAULT, "cublasCreate_v2"))(&s);
        return s;
    }();
    *h = shared;
}
template <class T>
void make(Env&, cublasXtHandle_t* h, const std::string&) {
    static const cublasXtHandle_t shared = [] {
        cublasXtHandle_t s;
        int device = 0;
        cublasXtCreate(&s);
        cublasXtDeviceSelect(s, 1, &device);
        return s;
    }();
    *h = shared;
}
}  // namespace api
