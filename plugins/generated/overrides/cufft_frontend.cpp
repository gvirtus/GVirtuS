/**
 * Transforms on several devices. The descriptor of the data is a structure that
 * programs read, with the address of each part: the client has its own copy,
 * followed by the address of the original one.
 */
#include <cufftXt.h>
#include <cufft_declared.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Call.h>

#include <map>
#include <mutex>
#include <vector>

#include "gvirtus_cufft.h"

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{CUFFT_NOT_SUPPORTED, CUFFT_INTERNAL_ERROR, CUFFT_INTERNAL_ERROR};

struct Plan {
    int type;
    size_t batch;
    std::vector<size_t> n;
    size_t idist, odist;
};
std::mutex &plans_mutex() {
    static auto *mutex = new std::mutex();
    return *mutex;
}
std::map<int, Plan> &plans() {
    static auto *map = new std::map<int, Plan>();
    return *map;
}
std::map<int, int> &devices() {
    static auto *map = new std::map<int, int>();
    return *map;
}

/** Bytes that a copy between the host and a descriptor of this format involves, 0 if unknown. */
size_t host_size(int plan, int format) {
    std::lock_guard<std::mutex> lock(plans_mutex());
    const auto it = plans().find(plan);
    if (it == plans().end() || it->second.n.empty()) return 0;
    const Plan &p = it->second;
    const bool twice = p.type == CUFFT_D2Z || p.type == CUFFT_Z2D || p.type == CUFFT_Z2Z;
    const size_t real = twice ? 8 : 4, last = p.n.back();
    size_t others = p.batch;
    for (size_t i = 0; i + 1 < p.n.size(); i++) others *= p.n[i];
    const bool output = format == CUFFT_XT_FORMAT_OUTPUT || format == CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT;
    const bool input = format == CUFFT_XT_FORMAT_INPUT || format == CUFFT_XT_FORMAT_DISTRIBUTED_INPUT ||
                       format == CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED;
    const bool complex = p.type == CUFFT_C2C || p.type == CUFFT_Z2Z;
    const bool forward = p.type == CUFFT_R2C || p.type == CUFFT_D2Z;
    const bool reals = !complex && ((forward && input) || (!forward && output));
    const size_t distance = output ? p.odist : p.idist;
    const size_t element = reals ? real : 2 * real;
    if (distance > 0) return distance * p.batch * element;
    // In place, real rows have room for the complex result.
    return others * (complex || reals ? last : last / 2 + 1) * element;
}

struct Shadow {
    cudaLibXtDesc library;
    cudaXtDesc data;
    std::uint64_t remote;
    int server;
};
Shadow *shadow(void *descriptor) { return static_cast<Shadow *>(descriptor); }

void send(Call &call, Shadow *s) {
    call.Value(s->remote);
    call.InOut(&s->library.subFormat, sizeof(int));
    call.InOut(&s->data, sizeof(s->data));
}
cufftResult finish(Call &call) {
    call.Invoke();
    return static_cast<cufftResult>(call.Status(kErrors));
}
cufftResult execute(int kind, cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output, int direction) {
    if (input == nullptr || output == nullptr) return CUFFT_INVALID_VALUE;
    Call call("gvirtusXtExecute");
    call.Value(kind);
    call.Plan(plan);
    call.Value(direction);
    send(call, shadow(input));
    send(call, shadow(output));
    return finish(call);
}
template <typename T>
void remember(int plan, int type, long long batch, int rank, const T *n, long long idist, long long odist) {
    std::lock_guard<std::mutex> lock(plans_mutex());
    plans()[plan] = {type, static_cast<size_t>(batch), std::vector<size_t>(n, n + rank), static_cast<size_t>(idist),
                     static_cast<size_t>(odist)};
}
}  // namespace

void gvirtus_fft_devices(int plan, int count) {
    std::lock_guard<std::mutex> lock(plans_mutex());
    if (count > 1)
        devices()[plan] = count;
    else
        devices().erase(plan);
}
size_t gvirtus_fft_devices(int plan) {
    std::lock_guard<std::mutex> lock(plans_mutex());
    const auto it = devices().find(plan);
    return it == devices().end() ? 1 : it->second;
}

void gvirtus_fft_plan(int plan, int type, long long batch, int rank, const int *n, long long idist, long long odist) {
    remember(plan, type, batch, rank, n, idist, odist);
}
void gvirtus_fft_plan(int plan, int type, long long batch, int rank, const long long *n, long long idist, long long odist) {
    remember(plan, type, batch, rank, n, idist, odist);
}
void gvirtus_fft_extents(int plan, int type, long long batch, long long nx, long long ny, long long nz) {
    const long long n[] = {nx, ny, nz};
    remember(plan, type, batch, nz > 0 ? 3 : ny > 0 ? 2 : 1, n, 0, 0);
}

OVERRIDE(cufftResult, cufftXtMalloc, cufftHandle plan, cudaLibXtDesc **descriptor, cufftXtSubFormat format) {
    if (descriptor == nullptr) return CUFFT_INVALID_VALUE;
    auto *s = new Shadow{};
    Call call("gvirtusXtAllocate");
    call.Plan(plan);
    call.Value<int>(format);
    call.InOut(&s->remote, sizeof(s->remote));
    call.InOut(&s->library, sizeof(s->library));
    call.InOut(&s->data, sizeof(s->data));
    const cufftResult result = finish(call);
    if (result != CUFFT_SUCCESS) {
        delete s;
        return result;
    }
    s->library.descriptor = &s->data;
    s->server = gvirtus::frontend::servers::Current();
    for (int i = 0; i < s->data.nGPUs; i++)
        AddressSpace::Add(s->data.data[i], s->data.size[i], AddressSpace::Kind::Device);
    *descriptor = &s->library;
    return result;
}

OVERRIDE(cufftResult, cufftXtFree, cudaLibXtDesc *descriptor) {
    if (descriptor == nullptr) return CUFFT_SUCCESS;
    Shadow *s = shadow(descriptor);
    const gvirtus::frontend::servers::Scope scope(s->server);
    Call call("gvirtusXtFree");
    call.Value(s->remote);
    const cufftResult result = finish(call);
    for (int i = 0; i < s->data.nGPUs; i++) AddressSpace::Remove(s->data.data[i]);
    delete s;
    return result;
}

OVERRIDE(cufftResult, cufftXtMemcpy, cufftHandle plan, void *target, void *source, cufftXtCopyType type) {
    if (target == nullptr || source == nullptr) return CUFFT_INVALID_VALUE;
    Call call("gvirtusXtCopy");
    call.Plan(plan);
    call.Value<int>(type);
    if (type == CUFFT_COPY_DEVICE_TO_DEVICE) {
        send(call, shadow(target));
        send(call, shadow(source));
        return finish(call);
    }
    if (type != CUFFT_COPY_HOST_TO_DEVICE && type != CUFFT_COPY_DEVICE_TO_HOST) return CUFFT_INVALID_VALUE;
    const bool upload = type == CUFFT_COPY_HOST_TO_DEVICE;
    Shadow *s = shadow(upload ? target : source);
    const size_t size = host_size(plan, s->library.subFormat);
    if (size == 0) return CUFFT_INVALID_PLAN;
    send(call, s);
    // Of a plan for one device nothing is copied, successfully: the target keeps its content.
    if (upload)
        call.In(source, size);
    else if (s->data.nGPUs < 2)
        call.InOut(target, size);
    else
        call.Out(target, size);
    return finish(call);
}

OVERRIDE(cufftResult, cufftXtExecDescriptorC2C, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out, int direction) {
    return execute(0, plan, in, out, direction);
}
OVERRIDE(cufftResult, cufftXtExecDescriptorR2C, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out) {
    return execute(1, plan, in, out, 0);
}
OVERRIDE(cufftResult, cufftXtExecDescriptorC2R, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out) {
    return execute(2, plan, in, out, 0);
}
OVERRIDE(cufftResult, cufftXtExecDescriptorZ2Z, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out, int direction) {
    return execute(3, plan, in, out, direction);
}
OVERRIDE(cufftResult, cufftXtExecDescriptorD2Z, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out) {
    return execute(4, plan, in, out, 0);
}
OVERRIDE(cufftResult, cufftXtExecDescriptorZ2D, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out) {
    return execute(5, plan, in, out, 0);
}
OVERRIDE(cufftResult, cufftXtExecDescriptor, cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out, int direction) {
    return execute(6, plan, in, out, direction);
}

#ifdef GVIRTUS_HAS_cufftXtSetJITCallback
OVERRIDE(cufftResult, cufftXtSetJITCallback, cufftHandle plan, const char *name, const void *code, size_t size,
         cufftXtCallbackType type, void **information) {
    Call call("gvirtusJitCallback");
    call.Plan(plan);
    call.Value(type);
    call.String(name);
    call.Value(code != nullptr);
    call.Value(information != nullptr);
    if (code != nullptr) call.In(code, size);
    if (information != nullptr) call.In(information, gvirtus_fft_devices(plan) * sizeof(*information));
    call.Invoke();
    return static_cast<cufftResult>(call.Status(kErrors));
}
#endif
