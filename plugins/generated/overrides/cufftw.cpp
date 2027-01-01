/**
 * cuFFTW: the interface of FFTW, on arrays in host memory, over cuFFT.
 *
 * The library of the toolkit cannot be used on a client: it contains a copy of the runtime, which looks for
 * functions private to the driver. This one only needs the clients of cuFFT and of the runtime. Only the elements of
 * the transform travel, whatever the strides, and what lies between them is left alone.
 */
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>

#include <cuda_runtime_api.h>
#include <cufftXt.h>
#include <cufftw.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Frontend;

namespace {
/** One side of a transform: where its elements are in the memory of the program, in elements. */
struct Side {
    std::vector<std::int64_t> count, stride;  // the batch first, then the dimensions
    std::size_t element = 0;

    std::int64_t elements() const {
        std::int64_t n = 1;
        for (const auto c : count) n *= c;
        return n;
    }
    bool packed() const {
        std::int64_t expected = 1;
        for (std::size_t i = count.size(); i-- > 0; expected *= count[i])
            if (count[i] != 1 && stride[i] != expected) return false;
        return true;
    }
    /** Calls `run(offset, packed offset, elements)` for each run of adjacent elements. */
    template <typename Run>
    void each(Run run) const {
        const std::size_t last = count.size() - 1;
        const bool adjacent = stride[last] == 1;
        std::vector<std::int64_t> index(count.size(), 0);
        std::int64_t packed_offset = 0;
        for (;;) {
            std::int64_t offset = 0;
            for (std::size_t i = 0; i < last; i++) offset += index[i] * stride[i];
            if (adjacent) {
                run(offset, packed_offset, count[last]);
            } else {
                for (std::int64_t k = 0; k < count[last]; k++) run(offset + k * stride[last], packed_offset + k, 1);
            }
            packed_offset += count[last];
            std::size_t i = last;
            while (i > 0 && ++index[i - 1] == count[i - 1]) index[--i] = 0;
            if (i == 0) return;
        }
    }
};

struct Plan {
    cufftHandle handle = 0;
    int device = 0, direction = CUFFT_FORWARD;
    Side in, out;
    void *in_device = nullptr, *out_device = nullptr;  // kept from one execution to the next
    std::mutex mutex;

    ~Plan() {
        if (in_device != nullptr) cudaFree(in_device);
        if (out_device != nullptr) cudaFree(out_device);
        if (handle != 0) cufftDestroy(handle);
    }
};

/** Makes the device of a plan the current one. */
class OnDevice {
   public:
    explicit OnDevice(int device) {
        cudaGetDevice(&previous_);
        if (previous_ != device) cudaSetDevice(device);
        changed_ = previous_ != device;
    }
    ~OnDevice() {
        if (changed_) cudaSetDevice(previous_);
    }

   private:
    int previous_ = 0;
    bool changed_ = false;
};

enum class Form { kComplex, kRealToComplex, kComplexToReal };
template <typename Real>
cufftType type_of(Form form) {
    const bool twice = sizeof(Real) == sizeof(double);
    if (form == Form::kComplex) return twice ? CUFFT_Z2Z : CUFFT_C2C;
    if (form == Form::kRealToComplex) return twice ? CUFFT_D2Z : CUFFT_R2C;
    return twice ? CUFFT_Z2D : CUFFT_C2R;
}

/** `n` is in elements of the real side; the strides are those of the program. */
template <typename Real>
void *make(Form form, const std::vector<std::int64_t> &n, std::int64_t batch, std::int64_t in_distance,
           std::int64_t out_distance, const std::vector<std::int64_t> &in_stride,
           const std::vector<std::int64_t> &out_stride, int direction) {
    if (batch < 1) return nullptr;
    for (const auto size : n)
        if (size < 1) return nullptr;
    auto *plan = new Plan;
    plan->direction = direction;
    for (Side *side : {&plan->in, &plan->out}) {
        const bool input = side == &plan->in;
        const bool real = form == (input ? Form::kRealToComplex : Form::kComplexToReal);
        side->element = (real ? 1 : 2) * sizeof(Real);
        side->count = {batch};
        side->stride = {input ? in_distance : out_distance};
        side->count.insert(side->count.end(), n.begin(), n.end());
        const auto &strides = input ? in_stride : out_stride;
        side->stride.insert(side->stride.end(), strides.begin(), strides.end());
        if (!real && form != Form::kComplex) side->count.back() = n.back() / 2 + 1;
    }
    // On the device both sides are packed: explicitly, or a transform in place would be padded.
    std::vector<long long> sizes(n.begin(), n.end()), in_embed(plan->in.count.begin() + 1, plan->in.count.end()),
        out_embed(plan->out.count.begin() + 1, plan->out.count.end());
    std::size_t work = 0;
    cudaGetDevice(&plan->device);
    if (cufftCreate(&plan->handle) != CUFFT_SUCCESS ||
        cufftMakePlanMany64(plan->handle, static_cast<int>(n.size()), sizes.data(), in_embed.data(), 1,
                            plan->in.elements() / batch, out_embed.data(), 1, plan->out.elements() / batch,
                            type_of<Real>(form), batch, &work) != CUFFT_SUCCESS) {
        delete plan;
        return nullptr;
    }
    return plan;
}

template <typename Real>
void *make_many(Form form, int rank, const int *n, int batch, const void *in, const int *in_embed, int in_stride,
                int in_distance, const void *out, const int *out_embed, int out_stride, int out_distance,
                int direction) {
    if (rank < 1 || rank > 3 || n == nullptr) return nullptr;
    const std::vector<std::int64_t> size(n, n + rank);
    const auto layout = [&](const int *embed, std::int64_t stride, bool real, std::int64_t &distance) {
        std::vector<std::int64_t> strides(rank);
        // The sizes of the array that contains the elements. A real array transformed in place is padded.
        const bool whole = real || form == Form::kComplex;
        const std::int64_t half = size.back() / 2 + 1;
        std::int64_t last = whole ? size.back() : half;
        if (real && in == out) last = 2 * half;
#if CUFFT_VERSION < 11100
        // Without these sizes, that of CUDA 12.0 ignores strides and distances, as cuFFT does.
        if (in_embed == nullptr || out_embed == nullptr) {
            embed = nullptr;
            stride = 1;
            distance = last;
            for (int i = 0; i < rank - 1; i++) distance *= size[i];
        }
#endif
        for (int i = rank; i-- > 0; stride *= embed != nullptr ? embed[i] : i == rank - 1 ? last : size[i])
            strides[i] = stride;
        return strides;
    };
    std::int64_t from = in_distance, to = out_distance;
    const auto in_strides = layout(in_embed, in_stride, form == Form::kRealToComplex, from);
    const auto out_strides = layout(out_embed, out_stride, form == Form::kComplexToReal, to);
    return make<Real>(form, size, batch, from, to, in_strides, out_strides, direction);
}
template <typename Real>
void *make_basic(Form form, int rank, const int *n, const void *in, const void *out, int direction) {
    return make_many<Real>(form, rank, n, 1, in, nullptr, 1, 0, out, nullptr, 1, 0, direction);
}
/** As in the library of the toolkit, one dimension of the batch: no more, no less. */
template <typename Real, typename Dimension>
void *make_guru(Form form, int rank, const Dimension *dims, int batch_rank, const Dimension *batch, int direction) {
    if (rank < 1 || rank > 3 || dims == nullptr || batch_rank != 1 || batch == nullptr) return nullptr;
    std::vector<std::int64_t> n, in, out;
    for (int i = 0; i < rank; i++) {
        n.push_back(dims[i].n);
        in.push_back(dims[i].is);
        out.push_back(dims[i].os);
    }
    return make<Real>(form, n, batch[0].n, batch[0].is, batch[0].os, in, out, direction);
}

bool send(const Side &side, const void *host, void *device) {
    const std::size_t size = side.elements() * side.element;
    if (side.packed()) return cudaMemcpy(device, host, size, cudaMemcpyDefault) == cudaSuccess;
    std::vector<char> packed(size);
    side.each([&](std::int64_t from, std::int64_t to, std::int64_t n) {
        memcpy(&packed[to * side.element], static_cast<const char *>(host) + from * side.element, n * side.element);
    });
    return cudaMemcpy(device, packed.data(), size, cudaMemcpyHostToDevice) == cudaSuccess;
}
bool receive(const Side &side, void *host, const void *device) {
    const std::size_t size = side.elements() * side.element;
    if (side.packed()) return cudaMemcpy(host, device, size, cudaMemcpyDefault) == cudaSuccess;
    std::vector<char> packed(size);
    if (cudaMemcpy(packed.data(), device, size, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    side.each([&](std::int64_t to, std::int64_t from, std::int64_t n) {
        memcpy(static_cast<char *>(host) + to * side.element, &packed[from * side.element], n * side.element);
    });
    return true;
}

/** FFTW has no way to report an error: the output is not touched, and a warning is printed. */
void execute(void *opaque, const void *in, void *out) {
    auto *plan = static_cast<Plan *>(opaque);
    if (plan == nullptr || in == nullptr || out == nullptr) return;
    if ((!plan->in.packed() && AddressSpace::IsDevice(in)) || (!plan->out.packed() && AddressSpace::IsDevice(out))) {
        Frontend::Warn("cuFFTW: strides in device memory are not supported");
        return;
    }
    std::lock_guard<std::mutex> lock(plan->mutex);
    OnDevice device(plan->device);
    const auto prepare = [](void *&buffer, const Side &side) {
        return buffer != nullptr || cudaMalloc(&buffer, side.elements() * side.element) == cudaSuccess;
    };
    if (!prepare(plan->in_device, plan->in) || !prepare(plan->out_device, plan->out) ||
        !send(plan->in, in, plan->in_device) ||
        cufftXtExec(plan->handle, plan->in_device, plan->out_device, plan->direction) != CUFFT_SUCCESS ||
        !receive(plan->out, out, plan->out_device))
        Frontend::Warn("cuFFTW: a transform failed, and its output was not written");
}

/** The arrays given to the plan are used by the executions that name none. */
struct Bound {
    void *plan, *in, *out;
};
void *bind(void *plan, const void *in, const void *out) {
    return plan == nullptr ? nullptr : new Bound{plan, const_cast<void *>(in), const_cast<void *>(out)};
}
void execute_bound(void *opaque) {
    if (const auto *bound = static_cast<Bound *>(opaque)) execute(bound->plan, bound->in, bound->out);
}
void execute_on(void *opaque, const void *in, void *out) {
    if (const auto *bound = static_cast<Bound *>(opaque)) execute(bound->plan, in, out);
}
void destroy(void *opaque) {
    auto *bound = static_cast<Bound *>(opaque);
    if (bound == nullptr) return;
    delete static_cast<Plan *>(bound->plan);
    delete bound;
}

#if CUFFT_VERSION < 11100
constexpr char kName[] = "CUFFT FFTW";
#else
constexpr char kName[] = "CUDA FFTW";
#endif
void print_plan() { printf("%s Shim Plan\nUnsupported.\n", kName); }
/** There is no wisdom to keep: the file says so. Older versions return nothing when they read it. */
void export_wisdom(FILE *file) {
    if (file != nullptr) fprintf(file, "%s: there is no wisdom\n", kName);
}
using Imported = decltype(fftw_import_wisdom_from_file(nullptr));
void *allocate(size_t size) {
    constexpr size_t kAlignment = 64;
    void *memory = nullptr;
    return posix_memalign(&memory, kAlignment, size == 0 ? kAlignment : size) == 0 ? memory : nullptr;
}
}  // namespace

// The two precisions have the same interface, with another prefix.
#define GVIRTUS_FFTW(P, Real)                                                                                          \
    extern "C" {                                                                                                       \
    P##_plan P##_plan_dft(int rank, const int *n, P##_complex *in, P##_complex *out, int sign, unsigned) {             \
        return bind(make_basic<Real>(Form::kComplex, rank, n, in, out, sign), in, out);                                \
    }                                                                                                                  \
    P##_plan P##_plan_dft_1d(int n, P##_complex *in, P##_complex *out, int sign, unsigned flags) {                     \
        return P##_plan_dft(1, &n, in, out, sign, flags);                                                              \
    }                                                                                                                  \
    P##_plan P##_plan_dft_2d(int n0, int n1, P##_complex *in, P##_complex *out, int sign, unsigned flags) {            \
        const int n[] = {n0, n1};                                                                                      \
        return P##_plan_dft(2, n, in, out, sign, flags);                                                               \
    }                                                                                                                  \
    P##_plan P##_plan_dft_3d(int n0, int n1, int n2, P##_complex *in, P##_complex *out, int sign, unsigned flags) {    \
        const int n[] = {n0, n1, n2};                                                                                  \
        return P##_plan_dft(3, n, in, out, sign, flags);                                                               \
    }                                                                                                                  \
    P##_plan P##_plan_dft_r2c(int rank, const int *n, Real *in, P##_complex *out, unsigned) {                          \
        return bind(make_basic<Real>(Form::kRealToComplex, rank, n, in, out, CUFFT_FORWARD), in, out);                 \
    }                                                                                                                  \
    P##_plan P##_plan_dft_r2c_1d(int n, Real *in, P##_complex *out, unsigned flags) {                                  \
        return P##_plan_dft_r2c(1, &n, in, out, flags);                                                                \
    }                                                                                                                  \
    P##_plan P##_plan_dft_r2c_2d(int n0, int n1, Real *in, P##_complex *out, unsigned flags) {                         \
        const int n[] = {n0, n1};                                                                                      \
        return P##_plan_dft_r2c(2, n, in, out, flags);                                                                 \
    }                                                                                                                  \
    P##_plan P##_plan_dft_r2c_3d(int n0, int n1, int n2, Real *in, P##_complex *out, unsigned flags) {                 \
        const int n[] = {n0, n1, n2};                                                                                  \
        return P##_plan_dft_r2c(3, n, in, out, flags);                                                                 \
    }                                                                                                                  \
    P##_plan P##_plan_dft_c2r(int rank, const int *n, P##_complex *in, Real *out, unsigned) {                          \
        return bind(make_basic<Real>(Form::kComplexToReal, rank, n, in, out, CUFFT_INVERSE), in, out);                 \
    }                                                                                                                  \
    P##_plan P##_plan_dft_c2r_1d(int n, P##_complex *in, Real *out, unsigned flags) {                                  \
        return P##_plan_dft_c2r(1, &n, in, out, flags);                                                                \
    }                                                                                                                  \
    P##_plan P##_plan_dft_c2r_2d(int n0, int n1, P##_complex *in, Real *out, unsigned flags) {                         \
        const int n[] = {n0, n1};                                                                                      \
        return P##_plan_dft_c2r(2, n, in, out, flags);                                                                 \
    }                                                                                                                  \
    P##_plan P##_plan_dft_c2r_3d(int n0, int n1, int n2, P##_complex *in, Real *out, unsigned flags) {                 \
        const int n[] = {n0, n1, n2};                                                                                  \
        return P##_plan_dft_c2r(3, n, in, out, flags);                                                                 \
    }                                                                                                                  \
    P##_plan P##_plan_many_dft(int rank, const int *n, int batch, P##_complex *in, const int *in_embed, int in_stride, \
                               int in_distance, P##_complex *out, const int *out_embed, int out_stride,                \
                               int out_distance, int sign, unsigned) {                                                 \
        return bind(make_many<Real>(Form::kComplex, rank, n, batch, in, in_embed, in_stride, in_distance, out,         \
                                    out_embed, out_stride, out_distance, sign),                                        \
                    in, out);                                                                                          \
    }                                                                                                                  \
    P##_plan P##_plan_many_dft_r2c(int rank, const int *n, int batch, Real *in, const int *in_embed, int in_stride,    \
                                   int in_distance, P##_complex *out, const int *out_embed, int out_stride,            \
                                   int out_distance, unsigned) {                                                       \
        return bind(make_many<Real>(Form::kRealToComplex, rank, n, batch, in, in_embed, in_stride, in_distance, out,   \
                                    out_embed, out_stride, out_distance, CUFFT_FORWARD),                               \
                    in, out);                                                                                          \
    }                                                                                                                  \
    P##_plan P##_plan_many_dft_c2r(int rank, const int *n, int batch, P##_complex *in, const int *in_embed,            \
                                   int in_stride, int in_distance, Real *out, const int *out_embed, int out_stride,    \
                                   int out_distance, unsigned) {                                                       \
        return bind(make_many<Real>(Form::kComplexToReal, rank, n, batch, in, in_embed, in_stride, in_distance, out,   \
                                    out_embed, out_stride, out_distance, CUFFT_INVERSE),                               \
                    in, out);                                                                                          \
    }                                                                                                                  \
    GVIRTUS_FFTW_GURU(P, Real, guru, P##_iodim)                                                                        \
    GVIRTUS_FFTW_GURU(P, Real, guru64, P##_iodim64)                                                                    \
    void P##_execute(const fftw_plan plan) { execute_bound(plan); }                                                    \
    void P##_execute_dft(const P##_plan plan, P##_complex *in, P##_complex *out) { execute_on(plan, in, out); }        \
    void P##_execute_dft_r2c(const P##_plan plan, Real *in, P##_complex *out) { execute_on(plan, in, out); }           \
    void P##_execute_dft_c2r(const P##_plan plan, P##_complex *in, Real *out) { execute_on(plan, in, out); }           \
    void *P##_malloc(size_t size) { return allocate(size); }                                                           \
    void P##_free(void *memory) { free(memory); }                                                                      \
    void P##_export_wisdom_to_file(FILE *file) { export_wisdom(file); }                                                \
    Imported P##_import_wisdom_from_file(FILE *) { return static_cast<Imported>(1); }                                  \
    void P##_print_plan(const P##_plan) { print_plan(); }                                                              \
    void P##_set_timelimit(double) {}                                                                                  \
    double P##_cost(const fftw_plan) { return 1; }                                                                     \
    void P##_flops(const fftw_plan, double *add, double *mul, double *fma) {                                           \
        for (double *result : {add, mul, fma})                                                                         \
            if (result != nullptr) *result = 1;                                                                        \
    }                                                                                                                  \
    void P##_destroy_plan(P##_plan plan) { destroy(plan); }                                                            \
    void P##_cleanup(void) {}                                                                                          \
    }
#define GVIRTUS_FFTW_GURU(P, Real, kind, Dimension)                                                                    \
    P##_plan P##_plan_##kind##_dft(int rank, const Dimension *dims, int batch_rank, const Dimension *batch,            \
                                   P##_complex *in, P##_complex *out, int sign, unsigned) {                            \
        return bind(make_guru<Real>(Form::kComplex, rank, dims, batch_rank, batch, sign), in, out);                    \
    }                                                                                                                  \
    P##_plan P##_plan_##kind##_dft_r2c(int rank, const Dimension *dims, int batch_rank, const Dimension *batch,        \
                                       Real *in, P##_complex *out, unsigned) {                                         \
        return bind(make_guru<Real>(Form::kRealToComplex, rank, dims, batch_rank, batch, CUFFT_FORWARD), in, out);     \
    }                                                                                                                  \
    P##_plan P##_plan_##kind##_dft_c2r(int rank, const Dimension *dims, int batch_rank, const Dimension *batch,        \
                                       P##_complex *in, Real *out, unsigned) {                                         \
        return bind(make_guru<Real>(Form::kComplexToReal, rank, dims, batch_rank, batch, CUFFT_INVERSE), in, out);     \
    }
GVIRTUS_FFTW(fftw, double)
GVIRTUS_FFTW(fftwf, float)
