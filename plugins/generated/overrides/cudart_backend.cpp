/** Server side of the hand-written part of the CUDA runtime. */
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudart_declared.h>
#include <dlfcn.h>
#include <gvirtus/backend/Arguments.h>

#include <deque>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "gvirtus_images_backend.h"

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;
using Reply = std::shared_ptr<Result>;

extern "C" {
void **__cudaRegisterFatBinary(void *);
void __cudaRegisterFatBinaryEnd(void **);
void __cudaUnregisterFatBinary(void **);
void __cudaRegisterFunction(void **, const char *, char *, const char *, int, void *, void *, void *, void *, int *);
void __cudaRegisterVar(void **, char *, char *, const char *, int, size_t, int, int);
void __cudaRegisterManagedVar(void **, void **, char *, const char *, int, size_t, int, int);
char __cudaInitModule(void **);
decltype(cudaMemcpy3D) cudaMemcpy3D_ptds;
decltype(cudaMemcpy3DAsync) cudaMemcpy3DAsync_ptsz;
decltype(cudaLaunchKernel) cudaLaunchKernel_ptsz;
decltype(cudaLaunchKernelExC) cudaLaunchKernelExC_ptsz;
}

#define ROUTINE(name) Reply name(Buffer &input)

namespace {
struct Layout {
    std::vector<std::uint32_t> offsets, sizes;
};
std::shared_mutex layouts_mutex;
std::unordered_map<const void *, Layout> layouts;

/** Asks the driver for the parameters of a kernel. */
cudaError_t find_layout(const void *function, const Layout *&layout) {
    {
        std::shared_lock<std::shared_mutex> lock(layouts_mutex);
        auto it = layouts.find(function);
        if (it != layouts.end()) {
            layout = &it->second;  // stable: entries are never moved
            return cudaSuccess;
        }
    }
    // Not in every driver, therefore looked up at run time.
    using ParamInfo = CUresult (*)(CUfunction, size_t, size_t *, size_t *);
    static const auto param_info = reinterpret_cast<ParamInfo>(dlsym(RTLD_DEFAULT, "cuFuncGetParamInfo"));
    static const auto kernel_param_info = reinterpret_cast<ParamInfo>(dlsym(RTLD_DEFAULT, "cuKernelGetParamInfo"));
    if (param_info == nullptr) throw std::string("this driver cannot describe kernel parameters: version 550 or later is needed");
    cudaFunction_t handle = nullptr;
    ParamInfo query = param_info;
    cudaError_t error = cudaGetFuncBySymbol(&handle, function);
    if (error != cudaSuccess) {
        size_t offset, size;  // perhaps already a kernel handle, from cudaLibraryGetKernel()
        handle = reinterpret_cast<cudaFunction_t>(const_cast<void *>(function));
        query = kernel_param_info;
        const CUresult r = query == nullptr ? CUDA_ERROR_INVALID_HANDLE
                                            : query(reinterpret_cast<CUfunction>(handle), 0, &offset, &size);
        if (r != CUDA_SUCCESS && r != CUDA_ERROR_INVALID_VALUE) return error;
        cudaGetLastError();
    }
    Layout found;
    for (size_t i = 0;; i++) {
        size_t offset = 0, size = 0;
        if (query(reinterpret_cast<CUfunction>(handle), i, &offset, &size) != CUDA_SUCCESS) break;
        found.offsets.push_back(static_cast<std::uint32_t>(offset));
        found.sizes.push_back(static_cast<std::uint32_t>(size));
    }
    std::unique_lock<std::shared_mutex> lock(layouts_mutex);
    layout = &layouts.emplace(function, std::move(found)).first->second;
    return cudaSuccess;
}

struct FatBinaryWrapper {
    int magic;
    int version;
    const void *data;
    void *prelinked;
};
/** The runtime keeps pointers to all of this until the module is removed. */
struct Module {
    FatBinaryWrapper wrapper;
    std::vector<std::string> images;
    std::vector<const void *> prelinked;
    std::vector<std::string> names;
    std::vector<void *> managed;
    void **handle;
};

std::string copy(Arguments &a) {
    size_t size = 0;
    const char *data = a.Content(size);
    return std::string(data, size);
}

ROUTINE(gvirtusLoadFatBinary) {
    Arguments a(input);
    auto *remote = a.Pointer<std::uint64_t *>();
    auto **addresses = a.Pointer<void **>();
    auto *module = new Module();
    module->wrapper.magic = 0x466243B1;
    module->wrapper.version = a.Value<int>();
    module->images.push_back(copy(a));
    const auto prelinked = a.Value<std::uint64_t>();
    for (std::uint64_t i = 0; i < prelinked; i++) module->images.push_back(copy(a));
    for (size_t i = 1; i < module->images.size(); i++) module->prelinked.push_back(module->images[i].data());
    module->prelinked.push_back(nullptr);
    module->wrapper.data = module->images[0].data();
    module->wrapper.prelinked = module->wrapper.version == 2 ? module->prelinked.data() : nullptr;
    cudaGetLastError();
    module->handle = __cudaRegisterFatBinary(&module->wrapper);

    const auto functions = a.Value<std::uint64_t>();
    for (std::uint64_t i = 0; i < functions; i++) {
        // The address of the stub in the client serves as the key of the kernel.
        const auto *host = a.Pointer<const char *>();
        const char *name = strdup(a.Pointer<const char *>());
        const int limit = a.Value<int>();
        __cudaRegisterFunction(module->handle, host, const_cast<char *>(name), name, limit, nullptr, nullptr, nullptr,
                               nullptr, nullptr);
    }
    const auto variables = a.Value<std::uint64_t>();
    module->managed.resize(variables);
    bool any_managed = false;
    for (std::uint64_t i = 0; i < variables; i++) {
        auto *host = reinterpret_cast<char *>(a.Value<std::uint64_t>());
        char *name = strdup(a.Pointer<const char *>());
        const auto size = a.Value<std::uint64_t>();
        const int ext = a.Value<int>(), constant = a.Value<int>(), global = a.Value<int>();
        if (a.Value<int>()) {
            any_managed = true;
            __cudaRegisterManagedVar(module->handle, &module->managed[i], name, name, ext, size, constant, global);
        } else {
            __cudaRegisterVar(module->handle, host, name, name, ext, size, constant, global);
        }
    }
    __cudaRegisterFatBinaryEnd(module->handle);
    if (any_managed) {
        __cudaInitModule(module->handle);
        for (std::uint64_t i = 0; i < variables; i++) addresses[i] = module->managed[i];
    }
    *remote = reinterpret_cast<std::uint64_t>(module);
    return a.Finish(cudaGetLastError());
}

ROUTINE(gvirtusUnloadFatBinary) {
    Arguments a(input);
    auto *module = reinterpret_cast<Module *>(a.Value<std::uint64_t>());
    __cudaUnregisterFatBinary(module->handle);
    std::unique_lock<std::shared_mutex> lock(layouts_mutex);
    layouts.clear();  // stub addresses can be reused by another library
    return a.Finish(cudaSuccess);
}

ROUTINE(gvirtusKernelParameters) {
    Arguments a(input);
    const void *function = a.Pointer<const void *>();
    auto *count = a.Pointer<std::uint32_t *>();
    auto *table = a.Pointer<std::uint32_t *>();
    const Layout *layout = nullptr;
    const cudaError_t error = find_layout(function, layout);
    if (error != cudaSuccess) return a.Finish(error);
    if (layout->sizes.size() > *count) return a.Finish(cudaErrorInvalidValue);
    *count = static_cast<std::uint32_t>(layout->sizes.size());
    for (size_t i = 0; i < layout->sizes.size(); i++) {
        table[2 * i] = layout->offsets[i];
        table[2 * i + 1] = layout->sizes[i];
    }
    return a.Finish(cudaSuccess);
}

}  // namespace

/** Rebuilds the argument array from the packed parameters. */
void **unpack(Arguments &a, const void *function, cudaError_t &error) {
    static thread_local std::vector<void *> pointers;
    const auto total = a.Value<std::uint64_t>();
    char *content = a.Bytes(total);
    const Layout *layout = nullptr;
    error = find_layout(function, layout);
    pointers.clear();
    if (error == cudaSuccess)
        for (size_t i = 0; i < layout->sizes.size(); i++) {
            if (layout->offsets[i] + layout->sizes[i] > total) throw std::string("kernel parameters too short");
            pointers.push_back(content + layout->offsets[i]);
        }
    pointers.push_back(nullptr);
    return pointers.data();
}
size_t copy_arguments(const void *function, void *const *arguments, std::vector<char> &packed) {
    const Layout *layout = nullptr;
    if (arguments == nullptr || find_layout(function, layout) != cudaSuccess) return 0;
    size_t total = 0;
    for (size_t i = 0; i < layout->sizes.size(); i++)
        total = std::max<size_t>(total, layout->offsets[i] + layout->sizes[i]);
    packed.assign(total, 0);
    for (size_t i = 0; i < layout->sizes.size(); i++)
        memcpy(packed.data() + layout->offsets[i], arguments[i], layout->sizes[i]);
    return total;
}
void register_graphs(TableHandler::Table &table);

namespace {
ROUTINE(gvirtusLaunchKernel) {
    Arguments a(input);
    const int per_thread = a.Value<int>();
    const void *function = a.Pointer<const void *>();
    const auto grid = a.Value<dim3>();
    const auto block = a.Value<dim3>();
    const auto shared = a.Value<std::uint64_t>();
    const auto stream = a.Value<cudaStream_t>();
    cudaError_t error;
    void **args = unpack(a, function, error);
    if (error == cudaSuccess)
        error = (per_thread ? cudaLaunchKernel_ptsz : cudaLaunchKernel)(function, grid, block, args, shared, stream);
    return a.Finish(error);
}

#ifdef GVIRTUS_HAS_cudaLaunchCooperativeKernelMultiDevice
ROUTINE(gvirtusRuntimeLaunchTogether) {
    Arguments a(input);
    const auto count = a.Value<unsigned>();
    const auto flags = a.Value<unsigned>();
    std::vector<cudaLaunchParams> list;
    std::deque<std::vector<void *>> addresses;  // which stay where they are
    for (unsigned i = 0; i < count; i++) {
        list.push_back(a.Value<cudaLaunchParams>());
        cudaError_t error;
        void **args = unpack(a, list.back().func, error);
        if (error != cudaSuccess) return a.Finish(error);
        size_t n = 0;
        while (args[n] != nullptr) n++;
        addresses.emplace_back(args, args + n + 1);  // the next one uses the same space
        list.back().args = addresses.back().data();
    }
    return a.Finish(cudaLaunchCooperativeKernelMultiDevice(list.data(), count, flags));
}
#endif

template <cudaError_t (*F)(int *, const void *, const cudaLaunchConfig_t *)>
ROUTINE(clusters) {
    Arguments a(input);
    auto *value = a.Pointer<int *>();
    const void *function = a.Pointer<const void *>();
    auto config = a.Value<cudaLaunchConfig_t>();
    config.attrs = a.Pointer<cudaLaunchAttribute *>();
    return a.Finish(F(value, function, &config));
}
ROUTINE(cudaOccupancyMaxActiveClusters_) { return clusters<cudaOccupancyMaxActiveClusters>(input); }
ROUTINE(cudaOccupancyMaxPotentialClusterSize_) { return clusters<cudaOccupancyMaxPotentialClusterSize>(input); }

Reply launch_ex(Buffer &input, decltype(cudaLaunchKernelExC) *routine) {
    Arguments a(input);
    auto config = a.Value<cudaLaunchConfig_t>();
    config.attrs = a.Pointer<cudaLaunchAttribute *>();
    const void *function = a.Pointer<const void *>();
    cudaError_t error;
    void **args = unpack(a, function, error);
    if (error == cudaSuccess) error = routine(&config, function, args);
    return a.Finish(error);
}
ROUTINE(cudaLaunchKernelExC_) { return launch_ex(input, cudaLaunchKernelExC); }
ROUTINE(cudaLaunchKernelExC_ptsz_) { return launch_ex(input, cudaLaunchKernelExC_ptsz); }

/**
 * Waits until the device no longer uses host-visible memory. The current context
 * may be one that the client created with the driver: it must stay the current one.
 */
void quiesce() {
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr) cuCtxSynchronize();
    static const int devices = [] {
        int count = 0;
        return cuDeviceGetCount(&count) == CUDA_SUCCESS ? count : 0;
    }();
    for (int i = 0; i < devices; i++) {
        // Do not create contexts on devices the client never used.
        unsigned flags;
        int active = 0;
        CUcontext primary = nullptr;
        if (cuDevicePrimaryCtxGetState(i, &flags, &active) != CUDA_SUCCESS || !active) continue;
        if (cuDevicePrimaryCtxRetain(&primary, i) != CUDA_SUCCESS) continue;
        if (primary != current && cuCtxPushCurrent(primary) == CUDA_SUCCESS) {
            cuCtxSynchronize();
            cuCtxPopCurrent(&primary);
        }
        cuDevicePrimaryCtxRelease(i);
    }
}

ROUTINE(gvirtusHostWrite) {
    auto *target = reinterpret_cast<char *>(input.Get<std::uint64_t>());
    const auto size = input.Get<std::uint64_t>();
    if (input.GetBufferSize() - 16 != size) throw std::string("malformed host memory update");
    memcpy(target, input.GetBuffer() + 16, size);
    return std::make_shared<Result>(0, std::make_shared<Buffer>());
}

ROUTINE(gvirtusHostPatch) {
    auto *target = reinterpret_cast<char *>(input.Get<std::uint64_t>());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> parts(input.Get<std::uint64_t>());
    for (auto &part : parts) {
        part.first = input.Get<std::uint64_t>();
        part.second = input.Get<std::uint64_t>();
    }
    for (const auto &part : parts) memcpy(target + part.first, input.ConsumeAligned(part.second), part.second);
    return std::make_shared<Result>(0, std::make_shared<Buffer>());
}

Reply host_read(Buffer &input, bool wait) {
    const auto *source = reinterpret_cast<const char *>(input.Get<std::uint64_t>());
    const auto size = input.Get<std::uint64_t>();
    if (wait) quiesce();
    auto output = std::make_shared<Buffer>();
    output->Reserve(size);
    memcpy(output->AppendAligned(size), source, size);
    return std::make_shared<Result>(0, output);
}

ROUTINE(gvirtusHostRead) { return host_read(input, true); }
ROUTINE(gvirtusHostReadNow) { return host_read(input, false); }

size_t element_size(cudaArray_const_t array) {
    cudaChannelFormatDesc d;
    if (cudaGetChannelDesc(&d, array) != cudaSuccess) return 1;
    return (d.x + d.y + d.z + d.w + 7) / 8;
}

/** Waits for the device of an address: what a copy that involves another server has to do first. */
ROUTINE(gvirtusSynchronizeOwner) {
    Arguments a(input);
    const auto address = reinterpret_cast<CUdeviceptr>(a.Pointer<void *>());
    CUcontext context = nullptr;
    CUresult error = cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, address);
    if (error == CUDA_SUCCESS) error = cuCtxPushCurrent(context);
    if (error == CUDA_SUCCESS) {
        error = cuCtxSynchronize();
        CUcontext ignored;
        cuCtxPopCurrent(&ignored);
    }
    return a.Finish(static_cast<int>(error));
}

ROUTINE(gvirtusMemcpy3D) {
    Arguments a(input);
    const std::string routine = a.Pointer<const char *>();
    a.Value<int>();
    const auto stream = a.Value<cudaStream_t>();
    auto p = a.Value<cudaMemcpy3DParms>();
    const bool host_source = a.Value<int>() != 0, host_target = a.Value<int>() != 0;
    // The extent is in elements as soon as an array takes part in the copy.
    const size_t element = p.srcArray != nullptr ? element_size(p.srcArray)
                           : p.dstArray != nullptr ? element_size(p.dstArray)
                                                   : 1;
    if (host_source) {
        p.srcPtr.ptr = a.Pointer<void *>();
        p.srcPos.y = p.srcPos.z = 0;
    }
    std::vector<char> rows;
    char *target = nullptr;
    if (host_target) {
        *a.Pointer<std::uint64_t *>() = p.extent.width * element;
        target = a.Pointer<char *>();
        p.dstPtr.ptr = target;
        p.dstPtr.ysize = p.extent.height;
        p.dstPos = {0, 0, 0};
    }
    cudaError_t error;
    if (routine == "cudaMemcpy3D")
        error = cudaMemcpy3D(&p);
    else if (routine == "cudaMemcpy3D_ptds")
        error = cudaMemcpy3D_ptds(&p);
    else if (routine == "cudaMemcpy3DAsync")
        error = cudaMemcpy3DAsync(&p, stream);
    else
        error = cudaMemcpy3DAsync_ptsz(&p, stream);
    return a.Finish(error);
}

#if CUDART_VERSION >= 12080
ROUTINE(gvirtusRuntimeLibraryLoad) {
    Arguments a(input);
    auto *library = a.Pointer<cudaLibrary_t *>();
    size_t size = 0;
    const char *content = a.Content(size);
    gvirtus::images::Options<cudaJitOption> o(a);
    const auto count = a.Value<unsigned>();
    auto *options = a.Pointer<cudaLibraryOption *>();
    auto **values = a.Pointer<void **>();
    auto *image = new std::string(content, size);  // it may be loaded later, in other contexts
    const cudaError_t error =
        cudaLibraryLoadData(library, image->data(), o.options, o.actual.data(), o.count, options, values, count);
    o.Return();
    return a.Finish(error);
}
#endif

ROUTINE(gvirtusMemRangeAttributes) {
    Arguments a(input);
    const auto count = a.Value<std::uint64_t>();
    size_t given = 0, listed = 0;
    auto *sizes = reinterpret_cast<const size_t *>(count ? a.Content(given) : a.Pointer<const char *>());
    auto *attributes =
        reinterpret_cast<const cudaMemRangeAttribute*>(count ? a.Content(listed) : a.Pointer<const char*>());
    if (given / sizeof(*sizes) != count || listed / sizeof(*attributes) != count)
        throw std::string("malformed request");
    const void *pointer = a.Pointer<const void *>();
    const auto size = a.Value<std::uint64_t>();
    size_t total = 0;
    for (size_t i = 0; i < count; i++) {
        if (sizes[i] > Buffer::kLimit) throw std::string("malformed request");
        total += sizes[i];
    }
    char *target = total ? a.Space(total) : nullptr;
    std::vector<void *> data;
    for (size_t i = 0; i < count; i++) data.push_back(target), target += sizes[i];
    return a.Finish(cudaMemRangeGetAttributes(data.data(), const_cast<size_t *>(sizes),
                                              const_cast<cudaMemRangeAttribute *>(attributes), count, pointer, size));
}
}  // namespace

void register_copies();

void gvirtus_register_overrides(TableHandler::Table &table) {
    register_copies();
    table["gvirtusLoadFatBinary"] = gvirtusLoadFatBinary;
    table["gvirtusUnloadFatBinary"] = gvirtusUnloadFatBinary;
    table["gvirtusKernelParameters"] = gvirtusKernelParameters;
    table["gvirtusLaunchKernel"] = gvirtusLaunchKernel;
    register_graphs(table);
#ifdef GVIRTUS_HAS_cudaLaunchCooperativeKernelMultiDevice
    table["gvirtusRuntimeLaunchTogether"] = gvirtusRuntimeLaunchTogether;
#endif
#if CUDART_VERSION >= 12080
    table["gvirtusRuntimeLibraryLoad"] = gvirtusRuntimeLibraryLoad;
#endif
    table["gvirtusMemRangeAttributes"] = gvirtusMemRangeAttributes;
    table["gvirtusHostWrite"] = gvirtusHostWrite;
    table["gvirtusHostPatch"] = gvirtusHostPatch;
    table["gvirtusHostRead"] = gvirtusHostRead;
    table["gvirtusHostReadNow"] = gvirtusHostReadNow;
    table["gvirtusMemcpy3D"] = gvirtusMemcpy3D;
    table["gvirtusSynchronizeOwner"] = gvirtusSynchronizeOwner;
    table["cudaOccupancyMaxActiveClusters"] = cudaOccupancyMaxActiveClusters_;
    table["cudaOccupancyMaxPotentialClusterSize"] = cudaOccupancyMaxPotentialClusterSize_;
    table["cudaLaunchKernelExC"] = cudaLaunchKernelExC_;
    table["cudaLaunchKernelExC_ptsz"] = cudaLaunchKernelExC_ptsz_;
}
