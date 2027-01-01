/**
 * NVBLAS: the matrix operations of BLAS, for programs that do not know about GPUs, over cublasXt.
 *
 * As cuFFTW, the library of the toolkit contains a copy of the runtime and finds no GPU on a client. This one reads
 * the same configuration. Small operations, and those with wrong arguments, go to the BLAS for the CPU named there;
 * the sizes that are worth the GPU are about those of the library of the toolkit.
 */
#include <cuda_runtime_api.h>
#include <cublasXt.h>
#include <dlfcn.h>
#include <nvblas.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {
/** Real operations in one multiplication and one addition, divided by two. */
template <typename T>
struct Type;
template <>
struct Type<float> {
    static constexpr double weight = 1;
};
template <>
struct Type<double> {
    static constexpr double weight = 1;
};
template <>
struct Type<cuComplex> {
    static constexpr double weight = 4;
};
template <>
struct Type<cuDoubleComplex> {
    static constexpr double weight = 4;
};

/** Operations between matrices, one at a time: cublasXt already uses all the GPUs. */
class Library {
   public:
    static Library &Get() {
        static auto *library = new Library;  // programs may call BLAS while they end
        return *library;
    }

    void Log(const char *format, ...) __attribute__((format(printf, 2, 3))) {
        va_list arguments;
        va_start(arguments, format);
        std::lock_guard<std::mutex> lock(log_mutex_);
        fputs("[NVBLAS] ", log_);
        vfprintf(log_, format, arguments);
        fputc('\n', log_);
        fflush(log_);
        va_end(arguments);
    }

    /** The routine for the CPU, such as dgemm_; null if there is none. */
    void *Cpu(const std::string &name) const {
        return cpu_ == nullptr ? nullptr : dlsym(cpu_, (name + "_").c_str());
    }

    /** The handle, if this operation is worth the GPU. */
    cublasXtHandle_t Gpu(const std::string &routine, double operations) {
        constexpr double kProduct = 1e8, kOther = 4e8;
        if (handle_ == nullptr || disabled_.count(routine) != 0) return nullptr;
        const bool large = operations >= (routine.find("GEMM") == 1 ? kProduct : kOther);
        return large || cpu_ == nullptr ? handle_ : nullptr;
    }

    bool trace() const { return trace_; }
    std::mutex mutex;

   private:
    Library() {
        const char *name = getenv("NVBLAS_CONFIG_FILE");
        if (name != nullptr) {
            fprintf(stderr, "[NVBLAS] NVBLAS_CONFIG_FILE environment variable is set to '%s'\n", name);
        } else {
            name = "nvblas.conf";
            fprintf(stderr, "[NVBLAS] NVBLAS_CONFIG_FILE environment variable is NOT set : relying on default config "
                            "filename '%s'\n", name);
        }
        Configure(name);
        if (cpu_ == nullptr) Log("CPU Blas library need to be provided");
        if (devices_.empty()) {
            Log("No device selected");
            return;
        }
        std::string list;
        for (const int device : devices_) list += std::to_string(device) + ' ';
        Log("Using devices :%s", list.c_str());
        cublasStatus_t status = cublasXtCreate(&handle_);
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasXtDeviceSelect(handle_, static_cast<int>(devices_.size()), devices_.data());
        if (status != CUBLAS_STATUS_SUCCESS) {
            Log("cublasXtDeviceSelect FAILED");
            if (handle_ != nullptr) cublasXtDestroy(handle_);
            handle_ = nullptr;
            return;
        }
        if (tile_ > 0) cublasXtSetBlockDim(handle_, tile_);
        if (pin_) cublasXtSetPinningMemMode(handle_, CUBLASXT_PINNING_ENABLED);
        Share();
        Log("Config parsed");
    }

    void Configure(const char *name) {
        std::ifstream file(name);
        bool listed = false;
        int number = 0;
        for (std::string line, key, value; std::getline(file, line);) {
            number++;
            std::istringstream words(line.substr(0, line.find('#')));
            if (!(words >> key)) continue;
            const bool valued = static_cast<bool>(words >> value);
            if (key == "NVBLAS_TRACE_LOG_ENABLED") {
                trace_ = true;
            } else if (key == "NVBLAS_AUTOPIN_MEM_ENABLED") {
                pin_ = true;
            } else if (key.compare(0, 20, "NVBLAS_GPU_DISABLED_") == 0) {
                disabled_[key.substr(20)] = true;
            } else if (key == "NVBLAS_LOGFILE" && valued) {
                if (FILE *log = fopen(value.c_str(), "w")) log_ = log;
            } else if (key == "NVBLAS_CPU_BLAS_LIB" && valued) {
#ifdef RTLD_DEEPBIND
                // Its calls to itself must not come back here.
                cpu_ = dlopen(value.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_DEEPBIND);
#else
                cpu_ = dlopen(value.c_str(), RTLD_LAZY | RTLD_LOCAL);
#endif
                if (cpu_ == nullptr) Log("%s", dlerror());
            } else if (key == "NVBLAS_TILE_DIM" && valued) {
                tile_ = atoi(value.c_str());
            } else if (key.compare(0, 17, "NVBLAS_CPU_RATIO_") == 0 && valued) {
                ratios_[key.substr(17)] = static_cast<float>(atof(value.c_str()));
            } else if (key == "NVBLAS_GPU_LIST" && valued) {
                listed = true;
                do Select(value);
                while (words >> value);
            } else {
                Log("Problem parsing line %d", number);
            }
        }
        if (!listed) Select("0");
    }

    void Select(const std::string &value) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            Log("No Gpu available");
            return;
        }
        if (value == "ALL" || value == "ALL0") {  // ALL0: those like the first one
            cudaDeviceProp first{}, other{};
            if (value == "ALL0") cudaGetDeviceProperties(&first, 0);
            for (int i = 0; i < count; i++) {
                if (value == "ALL0" && (cudaGetDeviceProperties(&other, i) != cudaSuccess ||
                                        strcmp(first.name, other.name) != 0 || first.totalGlobalMem != other.totalGlobalMem))
                    continue;
                devices_.push_back(i);
            }
            return;
        }
        char *end = nullptr;
        const long device = strtol(value.c_str(), &end, 10);
        if (*end == '\0' && device >= 0 && device < count)
            devices_.push_back(static_cast<int>(device));
        else
            Log("There is no device %s", value.c_str());
    }

    /** The part of each operation that the configuration leaves to the CPU. */
    void Share() {
        const std::map<std::string, cublasXtBlasOp_t> operations = {
            {"GEMM", CUBLASXT_GEMM},   {"SYRK", CUBLASXT_SYRK},   {"HERK", CUBLASXT_HERK},
            {"SYMM", CUBLASXT_SYMM},   {"HEMM", CUBLASXT_HEMM},   {"TRSM", CUBLASXT_TRSM},
            {"SYR2K", CUBLASXT_SYR2K}, {"HER2K", CUBLASXT_HER2K}, {"TRMM", CUBLASXT_TRMM}};
        for (const auto &ratio : ratios_) {
            const auto operation = operations.find(ratio.first.empty() ? "" : ratio.first.substr(1));
            const size_t type = ratio.first.empty() ? std::string::npos : std::string("SDCZ").find(ratio.first[0]);
            if (operation == operations.end() || type == std::string::npos) continue;
            std::string name = ratio.first;
            for (char &c : name) c = static_cast<char>(tolower(c));
            void *routine = Cpu(name);
            const auto code = static_cast<cublasXtOpType_t>(type);
            if (routine == nullptr ||
                cublasXtSetCpuRoutine(handle_, operation->second, code, routine) != CUBLAS_STATUS_SUCCESS ||
                cublasXtSetCpuRatio(handle_, operation->second, code, ratio.second) != CUBLAS_STATUS_SUCCESS)
                Log("%s cannot be shared with the CPU", name.c_str());
        }
    }

    FILE *log_ = stderr;
    std::mutex log_mutex_;
    void *cpu_ = nullptr;
    cublasXtHandle_t handle_ = nullptr;
    std::vector<int> devices_;
    std::map<std::string, bool> disabled_;
    std::map<std::string, float> ratios_;
    int tile_ = 0;
    bool pin_ = false, trace_ = false;
};

bool parse(const char *text, cublasOperation_t &value) {
    const char c = static_cast<char>(toupper(*text));
    value = c == 'N' ? CUBLAS_OP_N : c == 'T' ? CUBLAS_OP_T : CUBLAS_OP_C;
    return c == 'N' || c == 'T' || c == 'C';
}
bool parse(const char *text, cublasFillMode_t &value) {
    const char c = static_cast<char>(toupper(*text));
    value = c == 'U' ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    return c == 'U' || c == 'L';
}
bool parse(const char *text, cublasSideMode_t &value) {
    const char c = static_cast<char>(toupper(*text));
    value = c == 'R' ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT;
    return c == 'R' || c == 'L';
}
bool parse(const char *text, cublasDiagType_t &value) {
    const char c = static_cast<char>(toupper(*text));
    value = c == 'U' ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
    return c == 'U' || c == 'N';
}
double positive(int n) { return n > 0 ? n : 0; }

/**
 * Runs an operation on the GPU, or on the CPU if it is small, wrong, or the GPU refuses it. BLAS has no errors to
 * return, and a program must not go on with a result that was not computed: if it fails later, the program ends.
 */
template <typename OnGpu, typename... Arguments>
void run(const char *name, const std::string &text, bool valid, double operations, OnGpu on_gpu,
         Arguments... arguments) {
    Library &library = Library::Get();
    std::string upper = name;
    for (char &c : upper) c = static_cast<char>(toupper(c));
    if (const auto handle = valid ? library.Gpu(upper, operations) : nullptr) {
        if (library.trace()) library.Log("%s[gpu]: %s", name, text.c_str());
        std::lock_guard<std::mutex> lock(library.mutex);
        const cublasStatus_t status = on_gpu(handle);
        if (status == CUBLAS_STATUS_SUCCESS) return;
        library.Log("cublasXt%c%s failed with error=%d", upper[0], name + 1, status);
        if (status != CUBLAS_STATUS_INVALID_VALUE && status != CUBLAS_STATUS_NOT_SUPPORTED &&
            status != CUBLAS_STATUS_NOT_INITIALIZED) {
            library.Log("%s stopped: a part of its result may have been written", name);
            abort();
        }
    }
    const auto routine = reinterpret_cast<void (*)(Arguments...)>(library.Cpu(name));
    if (library.trace()) library.Log("%s[cpu]: %s", name, text.c_str());
    if (routine == nullptr) {
        library.Log("%s cannot be computed: no BLAS library for the CPU", name);
        abort();
    }
    routine(arguments...);
}
std::string text(const char *format, ...) __attribute__((format(printf, 1, 2)));
std::string text(const char *format, ...) {
    char line[160];
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    return line;
}
}  // namespace

// Each routine has two names, with and without the underscore of Fortran.
#define BOTH(name, parameters, ...)               \
    extern "C" void name##_ parameters __VA_ARGS__ \
    extern "C" void name parameters __VA_ARGS__

#define GEMM(name, Name, T)                                                                                            \
    BOTH(name,                                                                                                         \
         (const char *ta, const char *tb, const int *m, const int *n, const int *k, const T *alpha, const T *a,        \
          const int *lda, const T *b, const int *ldb, const T *beta, T *c, const int *ldc),                            \
         {                                                                                                             \
             cublasOperation_t opa, opb;                                                                               \
             const bool valid = parse(ta, opa) & parse(tb, opb);                                                       \
             run(#name, text("ta=%c, tb=%c, m=%d, n=%d, k=%d", *ta, *tb, *m, *n, *k), valid,                           \
                 2 * Type<T>::weight * positive(*m) * positive(*n) * positive(*k),                                     \
                 [&](cublasXtHandle_t h) {                                                                             \
                     return cublasXt##Name(h, opa, opb, *m, *n, *k, alpha, a, *lda, b, *ldb, beta, c, *ldc);           \
                 },                                                                                                    \
                 ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                                \
         })
#define RANK_K(name, Name, T, Scalar)                                                                                  \
    BOTH(name,                                                                                                         \
         (const char *up, const char *ta, const int *n, const int *k, const Scalar *alpha, const T *a, const int *lda, \
          const Scalar *beta, T *c, const int *ldc),                                                                   \
         {                                                                                                             \
             cublasFillMode_t fill;                                                                                    \
             cublasOperation_t op;                                                                                     \
             const bool valid = parse(up, fill) & parse(ta, op);                                                       \
             run(#name, text("up=%c, ta=%c, n=%d, k=%d", *up, *ta, *n, *k), valid,                                     \
                 Type<T>::weight * positive(*n) * positive(*n) * positive(*k),                                         \
                 [&](cublasXtHandle_t h) {                                                                             \
                     return cublasXt##Name(h, fill, op, *n, *k, alpha, a, *lda, beta, c, *ldc);                        \
                 },                                                                                                    \
                 up, ta, n, k, alpha, a, lda, beta, c, ldc);                                                           \
         })
#define RANK_2K(name, Name, T, Scalar)                                                                                 \
    BOTH(name,                                                                                                         \
         (const char *up, const char *ta, const int *n, const int *k, const T *alpha, const T *a, const int *lda,      \
          const T *b, const int *ldb, const Scalar *beta, T *c, const int *ldc),                                       \
         {                                                                                                             \
             cublasFillMode_t fill;                                                                                    \
             cublasOperation_t op;                                                                                     \
             const bool valid = parse(up, fill) & parse(ta, op);                                                       \
             run(#name, text("up=%c, ta=%c, n=%d, k=%d", *up, *ta, *n, *k), valid,                                     \
                 2 * Type<T>::weight * positive(*n) * positive(*n) * positive(*k),                                     \
                 [&](cublasXtHandle_t h) {                                                                             \
                     return cublasXt##Name(h, fill, op, *n, *k, alpha, a, *lda, b, *ldb, beta, c, *ldc);               \
                 },                                                                                                    \
                 up, ta, n, k, alpha, a, lda, b, ldb, beta, c, ldc);                                                   \
         })
#define SYMMETRIC(name, Name, T)                                                                                       \
    BOTH(name,                                                                                                         \
         (const char *si, const char *up, const int *m, const int *n, const T *alpha, const T *a, const int *lda,      \
          const T *b, const int *ldb, const T *beta, T *c, const int *ldc),                                            \
         {                                                                                                             \
             cublasSideMode_t side;                                                                                    \
             cublasFillMode_t fill;                                                                                    \
             const bool valid = parse(si, side) & parse(up, fill);                                                     \
             run(#name, text("si=%c, up=%c, m=%d, n=%d", *si, *up, *m, *n), valid,                                     \
                 2 * Type<T>::weight * positive(*m) * positive(*n) * positive(side == CUBLAS_SIDE_LEFT ? *m : *n),     \
                 [&](cublasXtHandle_t h) {                                                                             \
                     return cublasXt##Name(h, side, fill, *m, *n, alpha, a, *lda, b, *ldb, beta, c, *ldc);             \
                 },                                                                                                    \
                 si, up, m, n, alpha, a, lda, b, ldb, beta, c, ldc);                                                   \
         })
// The product leaves its result in b, as the solution does.
#define TRIANGULAR(name, Name, T, ...)                                                                                 \
    BOTH(name,                                                                                                         \
         (const char *si, const char *up, const char *ta, const char *di, const int *m, const int *n, const T *alpha,  \
          const T *a, const int *lda, T *b, const int *ldb),                                                           \
         {                                                                                                             \
             cublasSideMode_t side;                                                                                    \
             cublasFillMode_t fill;                                                                                    \
             cublasOperation_t op;                                                                                     \
             cublasDiagType_t diagonal;                                                                                \
             const bool valid = parse(si, side) & parse(up, fill) & parse(ta, op) & parse(di, diagonal);               \
             run(#name, text("si=%c, up=%c, ta=%c, di=%c, m=%d, n=%d", *si, *up, *ta, *di, *m, *n), valid,             \
                 Type<T>::weight * positive(*m) * positive(*n) * positive(side == CUBLAS_SIDE_LEFT ? *m : *n),         \
                 [&](cublasXtHandle_t h) {                                                                             \
                     return cublasXt##Name(h, side, fill, op, diagonal, *m, *n, alpha, a, *lda, b, *ldb __VA_ARGS__);  \
                 },                                                                                                    \
                 si, up, ta, di, m, n, alpha, a, lda, b, ldb);                                                         \
         })
#define COMMA ,
#define ALL(p, P, T)                                \
    GEMM(p##gemm, P##gemm, T)                       \
    RANK_K(p##syrk, P##syrk, T, T)                  \
    RANK_2K(p##syr2k, P##syr2k, T, T)               \
    SYMMETRIC(p##symm, P##symm, T)                  \
    TRIANGULAR(p##trsm, P##trsm, T)                 \
    TRIANGULAR(p##trmm, P##trmm, T, COMMA b COMMA *ldb)
ALL(s, S, float)
ALL(d, D, double)
ALL(c, C, cuComplex)
ALL(z, Z, cuDoubleComplex)
RANK_K(cherk, Cherk, cuComplex, float)
RANK_K(zherk, Zherk, cuDoubleComplex, double)
RANK_2K(cher2k, Cher2k, cuComplex, float)
RANK_2K(zher2k, Zher2k, cuDoubleComplex, double)
SYMMETRIC(chemm, Chemm, cuComplex)
SYMMETRIC(zhemm, Zhemm, cuDoubleComplex)
