/*
 * A CUDA program for machines that have neither a GPU nor a CUDA compiler, such as
 * a single-board computer or a Mac: the kernel is PTX, everything else is C.
 * It uses the driver and runtime interfaces, cuBLAS and cuFFT, and checks each
 * result against the processor.
 */
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cufft.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *kernel =
    ".version 6.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry triad(.param .u64 pa, .param .u64 pb, .param .f32 ps, .param .u32 pn) {\n"
    "  .reg .pred %p<2>; .reg .f32 %f<5>; .reg .b32 %r<8>; .reg .b64 %rd<8>;\n"
    "  ld.param.u64 %rd1, [pa]; ld.param.u64 %rd2, [pb]; ld.param.f32 %f1, [ps]; ld.param.u32 %r1, [pn];\n"
    "  mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x; mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "  setp.ge.u32 %p1, %r5, %r1; @%p1 bra done;\n"
    "  cvta.to.global.u64 %rd3, %rd1; cvta.to.global.u64 %rd4, %rd2; mul.wide.u32 %rd5, %r5, 4;\n"
    "  add.s64 %rd6, %rd3, %rd5; add.s64 %rd7, %rd4, %rd5;\n"
    "  ld.global.f32 %f2, [%rd6]; ld.global.f32 %f3, [%rd7]; fma.rn.f32 %f4, %f1, %f3, %f2; st.global.f32 [%rd6], %f4;\n"
    "done: ret;\n}\n";

static int failures = 0;
static void check(const char *what, int ok) {
    printf("%-34s %s\n", what, ok ? "ok" : "FAILED");
    failures += !ok;
}
#define TRY(call)                                                             \
    do {                                                                      \
        int e = (int)(call);                                                  \
        if (e != 0) { printf("%s: error %d\n", #call, e); return EXIT_FAILURE; } \
    } while (0)

int main(void) {
    enum { N = 1 << 20, M = 64, F = 1024 };
    int version = 0;
    char name[128];
    CUdevice device;
    TRY(cuInit(0));
    TRY(cuDeviceGet(&device, 0));
    TRY(cuDeviceGetName(name, sizeof(name), device));
    TRY(cuDriverGetVersion(&version));
    printf("%s, driver interface %d\n", name, version);

    /* A kernel compiled by the driver of the server. */
    float *a = malloc(N * sizeof(float)), *b = malloc(N * sizeof(float)), *r = malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) a[i] = (float)(i % 1000), b[i] = (float)(i % 77);
    float *da, *db, s = 2.5f;
    TRY(cudaMalloc((void **)&da, N * sizeof(float)));
    TRY(cudaMalloc((void **)&db, N * sizeof(float)));
    TRY(cudaMemcpy(da, a, N * sizeof(float), cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(db, b, N * sizeof(float), cudaMemcpyHostToDevice));
    CUmodule module;
    CUfunction function;
    TRY(cuModuleLoadData(&module, kernel));
    TRY(cuModuleGetFunction(&function, module, "triad"));
    unsigned n = N;
    void *arguments[] = {&da, &db, &s, &n};
    TRY(cuLaunchKernel(function, N / 256, 1, 1, 256, 1, 1, 0, NULL, arguments, NULL));
    TRY(cudaMemcpy(r, da, N * sizeof(float), cudaMemcpyDeviceToHost));
    int good = 1;
    for (int i = 0; i < N; i++) good &= r[i] == a[i] + s * b[i];
    check("kernel (driver interface, PTX)", good);

    /* cuBLAS: matrix product and a scalar result in host memory. */
    cublasHandle_t blas;
    float one = 1, zero = 0, dot = 0;
    double expected = 0;
    TRY(cublasCreate(&blas));
    TRY(cudaMemcpy(da, a, N * sizeof(float), cudaMemcpyHostToDevice));
    TRY(cublasSdot(blas, 1000, da, 1, db, 1, &dot));
    for (int i = 0; i < 1000; i++) expected += (double)a[i] * b[i];
    check("cuBLAS dot product", fabs(dot - expected) <= 1e-5 * fabs(expected));
    TRY(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, M, M, M, &one, da, M, db, M, &zero, da + M * M, M));
    TRY(cudaMemcpy(r, da + M * M, M * M * sizeof(float), cudaMemcpyDeviceToHost));
    good = 1;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++) {
            double sum = 0;
            for (int k = 0; k < M; k++) sum += (double)a[i + k * M] * b[k + j * M];
            good &= fabs(r[i + j * M] - sum) <= 1e-5 * fabs(sum);
        }
    check("cuBLAS matrix product", good);
    TRY(cublasDestroy(blas));

    /* cuFFT: a pure tone has one line in its spectrum. */
    cufftHandle plan;
    cufftComplex *tone = malloc(F * sizeof(*tone));
    for (int i = 0; i < F; i++) tone[i].x = (float)cos(2 * M_PI * 5 * i / F), tone[i].y = (float)sin(2 * M_PI * 5 * i / F);
    TRY(cudaMemcpy(da, tone, F * sizeof(*tone), cudaMemcpyHostToDevice));
    TRY(cufftPlan1d(&plan, F, CUFFT_C2C, 1));
    TRY(cufftExecC2C(plan, (cufftComplex *)da, (cufftComplex *)da, CUFFT_FORWARD));
    TRY(cudaMemcpy(tone, da, F * sizeof(*tone), cudaMemcpyDeviceToHost));
    good = 1;
    for (int i = 0; i < F; i++) good &= fabs(tone[i].x - (i == 5 ? F : 0)) < 0.01 && fabs(tone[i].y) < 0.01;
    check("cuFFT spectrum of a tone", good);
    TRY(cufftDestroy(plan));

    /* Pinned and managed memory, kept coherent by the client. */
    float *pinned, *managed;
    TRY(cudaMallocHost((void **)&pinned, 4096));
    TRY(cudaMallocManaged((void **)&managed, 4096, cudaMemAttachGlobal));
    for (int i = 0; i < 1024; i++) pinned[i] = (float)i, managed[i] = 1;
    n = 1024;
    CUdeviceptr pm = (CUdeviceptr)managed, pd = (CUdeviceptr)da;
    TRY(cudaMemcpyAsync(da, pinned, 4096, cudaMemcpyHostToDevice, NULL));
    void *more[] = {&pm, &pd, &s, &n};
    TRY(cuLaunchKernel(function, 4, 1, 1, 256, 1, 1, 0, NULL, more, NULL));
    TRY(cudaDeviceSynchronize());
    good = 1;
    for (int i = 0; i < 1024; i++) good &= managed[i] == 1 + s * (float)i;
    check("pinned and managed memory", good);
    TRY(cudaFreeHost(pinned));
    TRY(cudaFree(managed));
    TRY(cudaFree(da));
    TRY(cudaFree(db));
    printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
