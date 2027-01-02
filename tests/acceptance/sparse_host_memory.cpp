/**
 * Solves a linear system by the conjugate gradient method with the generic interface of cuSPARSE. Every array is in
 * ordinary memory of the program, which changes the vectors on the processor between the products and, in the second
 * part, also the values of the matrix. The GPU must reach all the memory of the host; argument "pinned" if it does not.
 * The output must be the one of the native execution.
 *
 *   g++ -std=c++17 sparse_host_memory.cpp -o sparse_host_memory -lcusparse -lcudart
 */
#include <cuda_runtime.h>
#include <cusparse.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
bool pinned = false;

void check(int status, const char *what) {
    if (status == 0) return;
    printf("%s: error %d\n", what, status);
    exit(1);
}
#define CHECK(call) check(static_cast<int>(call), #call)

template <class T>
T *allocate(size_t count) {
    void *memory = nullptr;
    if (pinned)
        CHECK(cudaMallocHost(&memory, count * sizeof(T)));
    else
        memory = malloc(count * sizeof(T));
    memset(memory, 0, count * sizeof(T));
    return static_cast<T *>(memory);
}
void release(void *memory) {
    if (pinned)
        CHECK(cudaFreeHost(memory));
    else
        free(memory);
}
double dot(const double *a, const double *b, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
void show(const char *name, const double *v, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += v[i] * (1 + i % 7);
    printf("%-22s %.12e %.12e %.12e\n", name, v[0], v[n / 2], sum);
}
}  // namespace

int main(int argc, char **argv) {
    pinned = argc > 1 && strcmp(argv[1], "pinned") == 0;
    constexpr int kSide = 40, n = kSide * kSide;
    int *rows = allocate<int>(n + 1), *columns = allocate<int>(5 * n);
    double *values = allocate<double>(5 * n), *x = allocate<double>(n), *r = allocate<double>(n);
    double *p = allocate<double>(n), *q = allocate<double>(n);
    int entries = 0;
    for (int i = 0; i < n; i++) {
        const int column = i % kSide;
        const auto add = [&](bool inside, int j, double value) {
            if (inside) columns[entries] = j, values[entries++] = value;
        };
        add(i >= kSide, i - kSide, -1);
        add(column > 0, i - 1, -1);
        add(true, i, 4.5);
        add(column < kSide - 1, i + 1, -1);
        add(i < n - kSide, i + kSide, -1);
        rows[i + 1] = entries;
    }

    cusparseHandle_t handle;
    CHECK(cusparseCreate(&handle));
    cusparseSpMatDescr_t matrix;
    CHECK(cusparseCreateCsr(&matrix, n, n, entries, rows, columns, values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    cusparseDnVecDescr_t direction, product;
    CHECK(cusparseCreateDnVec(&direction, n, p, CUDA_R_64F));
    CHECK(cusparseCreateDnVec(&product, n, q, CUDA_R_64F));
    const double one = 1, zero = 0;
    size_t size = 0;
    CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, direction, &zero, product,
                                  CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &size));
    char *work = allocate<char>(size + 1);

    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1)  // the same objects, with other values of the matrix
            for (int i = 0; i < entries; i++)
                if (values[i] > 0) values[i] = 5;
        for (int i = 0; i < n; i++) x[i] = 0, r[i] = p[i] = 1 + i % 3;
        double squared = dot(r, r, n);
        int steps = 0;
        for (; steps < 300 && squared > 1e-20; steps++) {
            CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, direction, &zero, product,
                               CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, work));
            CHECK(cudaDeviceSynchronize());
            const double alpha = squared / dot(p, q, n);
            for (int i = 0; i < n; i++) x[i] += alpha * p[i], r[i] -= alpha * q[i];
            const double next = dot(r, r, n);
            for (int i = 0; i < n; i++) p[i] = r[i] + next / squared * p[i];
            squared = next;
        }
        printf("pass %d: %s\n", pass, steps < 300 ? "converged" : "did not converge");
        // The solution is known up to rounding, whose order depends on the GPU: show fewer digits.
        for (int i = 0; i < n; i++) x[i] = std::round(x[i] * 1e8) / 1e8;
        show("solution", x, n);
    }

    // Lower triangular solution: analysis and solution share the work area, and the vectors move to other arrays.
    cusparseFillMode_t lower = CUSPARSE_FILL_MODE_LOWER;
    cusparseDiagType_t diagonal = CUSPARSE_DIAG_TYPE_NON_UNIT;
    CHECK(cusparseSpMatSetAttribute(matrix, CUSPARSE_SPMAT_FILL_MODE, &lower, sizeof(lower)));
    CHECK(cusparseSpMatSetAttribute(matrix, CUSPARSE_SPMAT_DIAG_TYPE, &diagonal, sizeof(diagonal)));
    CHECK(cusparseDnVecSetValues(direction, x));
    void *address = nullptr;
    CHECK(cusparseDnVecGetValues(direction, &address));
    printf("address of the program: %s\n", address == x ? "yes" : "no");
    cusparseSpSVDescr_t solver;
    CHECK(cusparseSpSV_createDescr(&solver));
    CHECK(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, direction, product,
                                  CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, solver, &size));
    char *area = allocate<char>(size + 1);
    CHECK(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, direction, product, CUDA_R_64F,
                                CUSPARSE_SPSV_ALG_DEFAULT, solver, area));
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < n; i++) x[i] = 1 + (i + k) % 5;
        CHECK(cusparseSpSV_solve(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, direction, product, CUDA_R_64F,
                                 CUSPARSE_SPSV_ALG_DEFAULT, solver));
        CHECK(cudaDeviceSynchronize());
        show("triangular", q, n);
    }
    CHECK(cusparseSpSV_destroyDescr(solver));
    CHECK(cusparseDestroyDnVec(direction));
    CHECK(cusparseDestroyDnVec(product));
    CHECK(cusparseDestroySpMat(matrix));
    CHECK(cusparseDestroy(handle));
    for (void *memory : {static_cast<void *>(rows), static_cast<void *>(columns), static_cast<void *>(values),
                         static_cast<void *>(x), static_cast<void *>(r), static_cast<void *>(p), static_cast<void *>(q),
                         static_cast<void *>(work), static_cast<void *>(area)})
        release(memory);
    return 0;
}
