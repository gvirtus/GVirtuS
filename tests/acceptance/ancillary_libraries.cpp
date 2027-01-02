/**
 * The libraries around CUDA that GVirtuS does not replace: they run in the client, and
 * reach the GPU through the runtime, the driver or a library that is replaced. Compilers
 * and linkers (NVRTC, the compiler of PTX, nvJitLink, nvFatbin), the interface of FFTW,
 * cuSOLVER for several GPUs, NVTX, cuFile and NVBLAS. Every line must be the native one.
 * A library that the toolkit lacks is skipped, natively too. See ci-cd.md to build it.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufftw.h>
#include <cusolverMg.h>
#include <nvPTXCompiler.h>
#include <nvrtc.h>
#if __has_include(<nvJitLink.h>)
#include <nvJitLink.h>
#define HAS_LINK
#endif
#if __has_include(<nvFatbin.h>) && CUDART_VERSION >= 12040
#include <nvFatbin.h>
#define HAS_FATBIN
#endif
#if __has_include(<cufile.h>)
#include <cufile.h>
#define HAS_FILE
#endif
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define HAS_NOTES
#endif

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {
const char *part = "";
template <class E>
bool ok(E error, int line) {
    if (static_cast<int>(error) != 0) printf("%-8s line %d: error %d\n", part, line, static_cast<int>(error));
    return static_cast<int>(error) == 0;
}
#define OK(call) ok(call, __LINE__)

const char *const kKernels = R"(
#ifdef TWO_FILES
extern "C" __device__ int twice(int x);
#else
__device__ int twice(int x) { return 2 * x; }
#endif
__constant__ int offset = 3;
template <class T> __global__ void fill(T *data, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) data[i] = twice(i) + offset;
}
)";
const char *const kFunction = "extern \"C\" __device__ int twice(int x) { return 2 * x; }";

std::string architecture(const char *prefix) {
    int major = 0, minor = 0;
    OK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0));
    OK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0));
    return prefix + std::to_string(major) + std::to_string(minor);
}

enum class Form { Binary, Assembly, Intermediate };
std::vector<char> compile(const char *source, Form form, std::vector<std::string> options, std::string *name) {
    nvrtcProgram program;
    if (!OK(nvrtcCreateProgram(&program, source, "kernels.cu", 0, nullptr, nullptr))) return {};
    if (name != nullptr) OK(nvrtcAddNameExpression(program, "fill<int>"));
    options.push_back(architecture("--gpu-architecture=compute_"));
    std::vector<const char *> list;
    for (const auto &o : options) list.push_back(o.c_str());
    const nvrtcResult result = nvrtcCompileProgram(program, static_cast<int>(list.size()), list.data());
    size_t size = 0;
    if (!OK(result)) {
        nvrtcGetProgramLogSize(program, &size);
        std::string log(size, '\0');
        nvrtcGetProgramLog(program, &log[0]);
        puts(log.c_str());
        return {};
    }
    const char *lowered = nullptr;
    if (name != nullptr && OK(nvrtcGetLoweredName(program, "fill<int>", &lowered))) *name = lowered;
    std::vector<char> code;
    if (form == Form::Binary) {
        OK(nvrtcGetCUBINSize(program, &size));
        code.resize(size);
        OK(nvrtcGetCUBIN(program, code.data()));
    } else if (form == Form::Assembly) {
        OK(nvrtcGetPTXSize(program, &size));
        code.resize(size);
        OK(nvrtcGetPTX(program, code.data()));
    } else {
        OK(nvrtcGetLTOIRSize(program, &size));
        code.resize(size);
        OK(nvrtcGetLTOIR(program, code.data()));
    }
    OK(nvrtcDestroyProgram(&program));
    return code;
}

void run(const char *what, const void *image, const std::string &name) {
    constexpr int n = 10000;
    CUmodule module;
    CUfunction function;
    CUdeviceptr data, offset;
    size_t size = 0;
    if (!OK(cuModuleLoadData(&module, image))) return;
    if (OK(cuModuleGetFunction(&function, module, name.c_str()))) {
        const int value = 11;
        OK(cuModuleGetGlobal(&offset, &size, module, "offset"));
        OK(cuMemcpyHtoD(offset, &value, sizeof(value)));
        OK(cuMemAlloc(&data, n * sizeof(int)));
        int count = n;
        void *arguments[] = {&data, &count};
        OK(cuLaunchKernel(function, 16, 1, 1, 64, 1, 1, 0, nullptr, arguments, nullptr));
        std::vector<int> result(n);
        OK(cuMemcpyDtoH(result.data(), data, n * sizeof(int)));
        long wrong = 0;
        for (int i = 0; i < n; i++) wrong += result[i] != 2 * i + value;
        printf("%-8s %-24s %zu bytes of constants, %ld wrong\n", part, what, size, wrong);
        OK(cuMemFree(data));
    }
    OK(cuModuleUnload(module));
}

void compilers() {
    part = "compile";
    int major = 0, minor = 0;
    OK(nvrtcVersion(&major, &minor));
    printf("%-8s NVRTC %d.%d\n", part, major, minor);
    std::string name;
    const auto binary = compile(kKernels, Form::Binary, {}, &name);
    printf("%-8s %s\n", part, name.c_str());
    run("binary", binary.data(), name);
    const auto assembly = compile(kKernels, Form::Assembly, {}, &name);
    run("PTX for the driver", assembly.data(), name);

    nvPTXCompilerHandle compiler;
    const std::string target = architecture("--gpu-name=sm_");
    const char *options[] = {target.c_str()};
    if (OK(nvPTXCompilerCreate(&compiler, strlen(assembly.data()), assembly.data())) &&
        OK(nvPTXCompilerCompile(compiler, 1, options))) {
        size_t size = 0;
        OK(nvPTXCompilerGetCompiledProgramSize(compiler, &size));
        std::vector<char> program(size);
        OK(nvPTXCompilerGetCompiledProgram(compiler, program.data()));
        run("compiler of PTX", program.data(), name);
    }
    nvPTXCompilerDestroy(&compiler);

    nvrtcProgram wrong;
    OK(nvrtcCreateProgram(&wrong, "int f( {", "wrong.cu", 0, nullptr, nullptr));
    printf("%-8s source with an error: %s\n", part, nvrtcGetErrorString(nvrtcCompileProgram(wrong, 0, nullptr)));
    OK(nvrtcDestroyProgram(&wrong));
}

void linkers() {
    part = "link";
    std::string name;
#ifdef HAS_LINK
    for (const bool intermediate : {false, true}) {
        const Form form = intermediate ? Form::Intermediate : Form::Assembly;
        std::vector<std::string> options{"-DTWO_FILES", "-rdc=true"};
        if (intermediate) options.push_back("-dlto");
        const auto first = compile(kKernels, form, options, &name);
        options.erase(options.begin());
        const auto second = compile(kFunction, form, options, nullptr);
        const nvJitLinkInputType type = intermediate ? NVJITLINK_INPUT_LTOIR : NVJITLINK_INPUT_PTX;
        nvJitLinkHandle handle;
        const std::string target = architecture("-arch=sm_");
        const char *list[] = {target.c_str(), "-lto"};
        if (!OK(nvJitLinkCreate(&handle, intermediate ? 2 : 1, list))) continue;
        OK(nvJitLinkAddData(handle, type, first.data(), first.size(), "kernels"));
        OK(nvJitLinkAddData(handle, type, second.data(), second.size(), "function"));
        if (OK(nvJitLinkComplete(handle))) {
            size_t size = 0;
            OK(nvJitLinkGetLinkedCubinSize(handle, &size));
            std::vector<char> program(size);
            OK(nvJitLinkGetLinkedCubin(handle, program.data()));
            run(intermediate ? "nvJitLink, intermediate" : "nvJitLink, PTX", program.data(), name);
        }
        OK(nvJitLinkDestroy(&handle));
    }
#endif
    // The linker of the driver.
    const auto first = compile(kKernels, Form::Assembly, {"-DTWO_FILES", "-rdc=true"}, &name);
    const auto second = compile(kFunction, Form::Assembly, {"-rdc=true"}, nullptr);
    CUlinkState state;
    void *program = nullptr;
    size_t size = 0;
    OK(cuLinkCreate(0, nullptr, nullptr, &state));
    OK(cuLinkAddData(state, CU_JIT_INPUT_PTX, const_cast<char *>(first.data()), first.size(), "kernels", 0, nullptr, nullptr));
    OK(cuLinkAddData(state, CU_JIT_INPUT_PTX, const_cast<char *>(second.data()), second.size(), "function", 0, nullptr,
                     nullptr));
    if (OK(cuLinkComplete(state, &program, &size))) run("driver", program, name);
    OK(cuLinkDestroy(state));
#ifdef HAS_FATBIN
    const auto binary = compile(kKernels, Form::Binary, {}, &name);
    nvFatbinHandle handle;
    if (OK(nvFatbinCreate(&handle, nullptr, 0))) {
        OK(nvFatbinAddCubin(handle, binary.data(), binary.size(), architecture("").c_str(), "kernels"));
        OK(nvFatbinSize(handle, &size));
        std::vector<char> container(size);
        OK(nvFatbinGet(handle, container.data()));
        OK(nvFatbinDestroy(&handle));
        run("nvFatbin", container.data(), name);
    }
#endif
}

void transforms() {
    part = "cuFFTW";
    constexpr int n = 4096;
    auto *in = static_cast<fftw_complex *>(fftw_malloc(n * sizeof(fftw_complex)));
    auto *out = static_cast<fftw_complex *>(fftw_malloc(n * sizeof(fftw_complex)));
    const fftw_plan forward = fftw_plan_dft_1d(n, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    const fftw_plan backward = fftw_plan_dft_2d(64, 64, out, out, FFTW_BACKWARD, FFTW_ESTIMATE);
    printf("%-8s plans %d %d\n", part, forward != nullptr, backward != nullptr);
    for (int i = 0; i < n; i++) in[i][0] = std::cos(2 * M_PI * 5 * i / n), in[i][1] = 0;
    fftw_execute(forward);
    printf("%-8s %.6f %.6f %.6f\n", part, out[5][0], out[n - 5][0], std::abs(out[6][0]) + 1);
    for (int i = 0; i < n; i++) out[i][0] = i % 17, out[i][1] = i % 5;
    fftw_execute(backward);
    printf("%-8s %.6f %.6f\n", part, out[0][0], out[1][1]);
    fftw_destroy_plan(forward);
    fftw_destroy_plan(backward);
    fftw_free(in);
    fftw_free(out);

    std::vector<float> real(2 * (128 / 2 + 1) * 10);
    const int length = 128;
    const fftwf_plan many =
        fftwf_plan_many_dft_r2c(1, &length, 10, real.data(), nullptr, 1, 130, reinterpret_cast<fftwf_complex *>(real.data()),
                                nullptr, 1, 65, FFTW_ESTIMATE);
    for (int b = 0; b < 10; b++)
        for (int i = 0; i < 128; i++) real[b * 130 + i] = static_cast<float>(b);
    fftwf_execute(many);
    printf("%-8s %.1f %.1f %.1f\n", part, real[130], real[9 * 130], real[131]);
    fftwf_destroy_plan(many);
}

// Arrays with holes, transposed, or transformed in place: nothing else may change.
void layouts() {
    part = "layouts";
    const auto fill = [](size_t n) {
        std::vector<double> v(n);
        for (size_t i = 0; i < n; i++) v[i] = static_cast<double>(i * 7 % 11) + 0.5;
        return v;
    };
    const auto show = [&](const char *what, fftw_plan plan, const std::vector<double> &v, int n) {
        printf("%-8s %s:", part, what);
        if (plan == nullptr) printf(" no plan");
        for (int i = 0; plan != nullptr && i < n; i++) printf(" %.3f", std::round(v[i] * 1000) / 1000 + 0.0);
        printf("\n");
        if (plan != nullptr) fftw_destroy_plan(plan);
    };
    const auto complex = [](std::vector<double> &v) { return reinterpret_cast<fftw_complex *>(v.data()); };
    {
        auto in = fill(64), out = std::vector<double>(64, -9);
        const int n = 4, embed = 5;
        const fftw_plan plan = fftw_plan_many_dft(1, &n, 3, complex(in), &embed, 2, 10, complex(out), &embed, 1, 6,
                                                  FFTW_FORWARD, FFTW_ESTIMATE);
        fftw_execute(plan);
        show("strides", plan, out, 40);
    }
    {
        auto in = fill(64), out = std::vector<double>(64, -9);
        const int n = 6;
        const fftw_plan plan = fftw_plan_many_dft_r2c(1, &n, 2, in.data(), nullptr, 1, 8, complex(out), nullptr, 2, 9,
                                                      FFTW_ESTIMATE);
        fftw_execute(plan);
        show("strides, default sizes", plan, out, 40);
    }
    {
        auto both = fill(64);
        const fftw_plan plan = fftw_plan_dft_r2c_2d(3, 6, both.data(), complex(both), FFTW_ESTIMATE);
        fftw_execute(plan);
        show("real, in place", plan, both, 28);
    }
    {
        auto in = fill(64), out = std::vector<double>(64, -9);
        const fftw_plan plan = fftw_plan_dft_c2r_2d(3, 6, complex(in), out.data(), FFTW_ESTIMATE);
        fftw_execute(plan);
        show("to real", plan, out, 22);
    }
    {
        auto in = fill(200), out = std::vector<double>(200, -9);
        const fftw_iodim dims[] = {{3, 8, 1}, {4, 1, 3}}, batch = {2, 40, 20};
        const fftw_plan plan =
            fftw_plan_guru_dft(2, dims, 1, &batch, complex(in), complex(out), FFTW_BACKWARD, FFTW_ESTIMATE);
        fftw_execute(plan);
        show("transposed", plan, out, 70);
    }
    {
        auto in = fill(300), out = std::vector<double>(300, -9);
        const fftw_iodim64 dims[] = {{3, 6, 4}, {6, 1, 1}}, batch = {2, 24, 13};
        const fftw_plan plan =
            fftw_plan_guru64_dft_r2c(2, dims, 1, &batch, in.data(), complex(out), FFTW_ESTIMATE);
        fftw_execute(plan);
        show("guru, real", plan, out, 56);
        show("guru, two batches",
             fftw_plan_guru64_dft_r2c(1, dims, 2, dims, in.data(), complex(out), FFTW_ESTIMATE), out, 8);
        in = fill(300);
        const fftw_plan other = fftw_plan_dft_1d(5, complex(out), complex(out), FFTW_FORWARD, FFTW_ESTIMATE);
        fftw_execute_dft(other, complex(in), complex(in));
        show("other arrays", other, in, 12);
        const int sizes[] = {2, 2, 2, 2};
        show("four dimensions", fftw_plan_dft(4, sizes, complex(in), complex(out), FFTW_FORWARD, 1), out, 8);
        show("no elements", fftw_plan_dft_1d(0, complex(in), complex(out), FFTW_FORWARD, 1), out, 8);
    }
}

void several_gpus() {
    part = "Mg";
    constexpr int n = 64, block = 16;
    cusolverMgHandle_t handle;
    cudaLibMgGrid_t grid;
    cudaLibMgMatrixDesc_t a, b;
    int devices[] = {0};
    if (!OK(cusolverMgCreate(&handle)) || !OK(cusolverMgDeviceSelect(handle, 1, devices))) return;
    OK(cusolverMgCreateDeviceGrid(&grid, 1, 1, devices, CUDALIBMG_GRID_MAPPING_COL_MAJOR));
    OK(cusolverMgCreateMatrixDesc(&a, n, n, n, block, CUDA_R_64F, grid));
    OK(cusolverMgCreateMatrixDesc(&b, n, 1, n, block, CUDA_R_64F, grid));
    std::vector<double> matrix(n * n), sides(n);
    for (int c = 0; c < n; c++)
        for (int r = 0; r < n; r++) matrix[c * n + r] = r == c ? n : 1.0 / (1 + std::abs(r - c));
    for (int r = 0; r < n; r++)
        for (int c = 0; c < n; c++) sides[r] += matrix[c * n + r] * c;
    double *on_device[1], *sides_on_device[1];
    OK(cudaMalloc(&on_device[0], n * n * sizeof(double)));
    OK(cudaMalloc(&sides_on_device[0], n * sizeof(double)));
    OK(cudaMemcpy(on_device[0], matrix.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));
    OK(cudaMemcpy(sides_on_device[0], sides.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    int64_t work = 0, work_solve = 0;
    OK(cusolverMgPotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, n, reinterpret_cast<void **>(on_device), 1, 1, a,
                                  CUDA_R_64F, &work));
    OK(cusolverMgPotrs_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, n, 1, reinterpret_cast<void **>(on_device), 1, 1, a,
                                  reinterpret_cast<void **>(sides_on_device), 1, 1, b, CUDA_R_64F, &work_solve));
    work = std::max(work, work_solve);
    void *buffer[1];
    OK(cudaMalloc(&buffer[0], work * sizeof(double)));
    int info = -1, info_solve = -1;
    OK(cusolverMgPotrf(handle, CUBLAS_FILL_MODE_LOWER, n, reinterpret_cast<void **>(on_device), 1, 1, a, CUDA_R_64F, buffer,
                       work, &info));
    OK(cusolverMgPotrs(handle, CUBLAS_FILL_MODE_LOWER, n, 1, reinterpret_cast<void **>(on_device), 1, 1, a,
                       reinterpret_cast<void **>(sides_on_device), 1, 1, b, CUDA_R_64F, buffer, work, &info_solve));
    OK(cudaMemcpy(sides.data(), sides_on_device[0], n * sizeof(double), cudaMemcpyDeviceToHost));
    double error = 0;
    for (int i = 0; i < n; i++) error = std::max(error, std::abs(sides[i] - i));
    printf("%-8s solution: %d %d, %s\n", part, info, info_solve, error < 1e-9 ? "right" : "WRONG");
    OK(cusolverMgDestroyMatrixDesc(a));
    OK(cusolverMgDestroyMatrixDesc(b));
    OK(cusolverMgDestroyGrid(grid));
    OK(cusolverMgDestroy(handle));
    OK(cudaFree(buffer[0]));
    OK(cudaFree(on_device[0]));
    OK(cudaFree(sides_on_device[0]));
}

void notes() {
#ifdef HAS_NOTES
    part = "NVTX";
    nvtxRangePushA("outer");
    nvtxMarkA("mark");
    const nvtxRangeId_t range = nvtxRangeStartA("range");
    nvtxRangeEnd(range);
    nvtxRangePop();
    printf("%-8s done\n", part);
#endif
}

void files() {
#ifdef HAS_FILE
    part = "cuFile";
    constexpr size_t size = 1 << 20;
    const char *directory = getenv("TMPDIR");
    std::string path = std::string(directory == nullptr ? "/tmp" : directory) + "/gvirtus-file-XXXXXX";
    const int fd = mkstemp(&path[0]);
    if (fd < 0) return;
    const CUfileError_t opened = cuFileDriverOpen();
    printf("%-8s driver %d\n", part, opened.err);
    int *device = nullptr;
    OK(cudaMalloc(&device, size));
    std::vector<int> content(size / sizeof(int)), back(size / sizeof(int));
    std::iota(content.begin(), content.end(), 1);
    OK(cudaMemcpy(device, content.data(), size, cudaMemcpyHostToDevice));
    CUfileDescr_t description{};
    description.handle.fd = fd;
    description.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    CUfileHandle_t handle;
    const CUfileError_t registered = cuFileHandleRegister(&handle, &description);
    printf("%-8s file %d\n", part, registered.err);
    if (registered.err == CU_FILE_SUCCESS) {
        printf("%-8s buffer %d\n", part, cuFileBufRegister(device, size, 0).err);
        printf("%-8s write %ld\n", part, static_cast<long>(cuFileWrite(handle, device, size, 0, 0)));
        OK(cudaMemset(device, 0, size));
        OK(cudaDeviceSynchronize());
        const ssize_t n = pread(fd, back.data(), size, 0);
        printf("%-8s on the file %ld, %s\n", part, static_cast<long>(n), back == content ? "right" : "WRONG");
        printf("%-8s read %ld\n", part, static_cast<long>(cuFileRead(handle, device, size / 2, size / 2, 0)));
        OK(cudaMemcpy(back.data(), device, size, cudaMemcpyDeviceToHost));
        long wrong = 0;
        for (size_t i = 0; i < back.size(); i++) wrong += back[i] != (i < back.size() / 2 ? content[i + back.size() / 2] : 0);
        printf("%-8s on the device %ld wrong\n", part, wrong);
        cuFileBufDeregister(device);
        cuFileHandleDeregister(handle);
    }
    cuFileDriverClose();
    OK(cudaFree(device));
    close(fd);
    unlink(path.c_str());
#endif
}

#ifdef WITH_NVBLAS
extern "C" void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *, const double *,
                       const int *, const double *, const int *, const double *, double *, const int *);
extern "C" void dsyrk_(const char *, const char *, const int *, const int *, const double *, const double *,
                       const int *, const double *, double *, const int *);
extern "C" void dtrsm_(const char *, const char *, const char *, const char *, const int *, const int *,
                       const double *, const double *, const int *, double *, const int *);
void matrices() {
    part = "NVBLAS";
    const int n = 2500;
    const double one = 1, zero = 0, two = 2;
    std::vector<double> a(n * n), b(n * n), c(n * n, -1);
    for (int i = 0; i < n * n; i++) a[i] = i % 7, b[i] = i % 5;
    dgemm_("N", "T", &n, &n, &n, &one, a.data(), &n, b.data(), &n, &zero, c.data(), &n);
    double sum = 0;
    for (const double x : c) sum += x;
    printf("%-8s %.1f %.1f %.1f\n", part, c[0], c[n * n - 1], sum);
    dsyrk_("L", "N", &n, &n, &one, a.data(), &n, &two, c.data(), &n);
    printf("%-8s %.1f %.1f\n", part, c[1], c[n * n - 1]);
    for (int i = 0; i < n; i++) a[i * n + i] = 4;
    for (int i = 0; i < n * n; i++) b[i] = a[i % n];
    dtrsm_("L", "L", "N", "N", &n, &n, &one, a.data(), &n, b.data(), &n);  // the first column of a, in each column
    printf("%-8s %.6f %.6f\n", part, b[0], std::abs(b[n * n - 1]) + 1);
}
#endif
}  // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string only = argc > 1 ? argv[1] : "";
    const auto wanted = [&](const char *name) { return only.empty() || only == name; };
#ifdef WITH_NVBLAS
    matrices();
    return 0;
#endif
    cudaSetDevice(0);
    int *context;
    OK(cudaMalloc(&context, 4));  // the context of the runtime, for the driver too
    if (wanted("compile")) compilers();
    if (wanted("link")) linkers();
    if (wanted("fftw")) transforms(), layouts();
    if (wanted("mg")) several_gpus();
    if (wanted("notes")) notes();
    if (wanted("files")) files();
    OK(cudaFree(context));
    return 0;
}
