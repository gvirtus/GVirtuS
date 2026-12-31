/**
 * Factors of cusolverRf extracted to host memory: the library allocates the arrays,
 * and the program releases them with free(). Their size is known after the call, so
 * it takes two requests.
 */
#include <cusolverRf.h>
#include <gvirtus/frontend/Call.h>

#include <cstdlib>
#include <vector>

using gvirtus::frontend::Call;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{8, 7, 7};

struct Matrix {
    int* non_zeros;
    int** rows;
    int** columns;
    double** values;
};

cusolverStatus_t extract(cusolverRfHandle_t handle, const std::vector<Matrix>& matrices) {
    for (const Matrix& m : matrices)
        if (m.non_zeros == nullptr || m.rows == nullptr || m.columns == nullptr || m.values == nullptr)
            return CUSOLVER_STATUS_INVALID_VALUE;
    const size_t rows = Call::FactorsOf(handle).rows;
    int counts[2] = {0, 0};
    {
        Call call("gvirtusRfExtract");
        call.Value(handle);
        call.Value<std::uint64_t>(rows);
        call.Value<std::uint64_t>(matrices.size());
        call.InOut(counts, sizeof(counts));
        call.Invoke();
        const int status = call.Status(kErrors);
        if (status != 0) return static_cast<cusolverStatus_t>(status);
    }
    Call call("gvirtusRfFetch");
    call.Value(handle);
    std::vector<void*> allocated;
    for (size_t i = 0; i < matrices.size(); i++) {
        const size_t sizes[3] = {(rows + 1) * sizeof(int), counts[i] * sizeof(int), counts[i] * sizeof(double)};
        for (const size_t size : sizes) {
            allocated.push_back(malloc(size + 1));
            call.Out(allocated.back(), size);
        }
    }
    call.Invoke();
    const int status = call.Status(kErrors);
    if (status != 0) {
        for (void* p : allocated) free(p);
        return static_cast<cusolverStatus_t>(status);
    }
    for (size_t i = 0; i < matrices.size(); i++) {
        *matrices[i].non_zeros = counts[i];
        *matrices[i].rows = static_cast<int*>(allocated[3 * i]);
        *matrices[i].columns = static_cast<int*>(allocated[3 * i + 1]);
        *matrices[i].values = static_cast<double*>(allocated[3 * i + 2]);
    }
    return CUSOLVER_STATUS_SUCCESS;
}
}  // namespace

OVERRIDE(cusolverStatus_t, cusolverRfExtractBundledFactorsHost, cusolverRfHandle_t handle, int* h_nnzM, int** h_Mp,
         int** h_Mi, double** h_Mx) {
    return extract(handle, {{h_nnzM, h_Mp, h_Mi, h_Mx}});
}

OVERRIDE(cusolverStatus_t, cusolverRfExtractSplitFactorsHost, cusolverRfHandle_t handle, int* h_nnzL,
         int** h_csrRowPtrL, int** h_csrColIndL, double** h_csrValL, int* h_nnzU, int** h_csrRowPtrU,
         int** h_csrColIndU, double** h_csrValU) {
    return extract(handle,
                   {{h_nnzL, h_csrRowPtrL, h_csrColIndL, h_csrValL}, {h_nnzU, h_csrRowPtrU, h_csrColIndU, h_csrValU}});
}
