/**
 * Hand-written part of the CUDA runtime client: everything whose meaning is tied
 * to the address space of the application, namely code registration, kernel
 * launch, host memory and callbacks. The rest is generated.
 */
#include "cudart_client.h"
#include "gvirtus_images.h"

#include <dlfcn.h>

#include <gvirtus/frontend/HostMemory.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ThreadOwned;
using gvirtus::frontend::ManagedMemory;
namespace host_memory = gvirtus::frontend::host_memory;
namespace images = gvirtus::images;

using namespace gvirtus::cudart;

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{801, 999, 999};
}
namespace gvirtus::cudart {
cudaError_t status(Call &call) { return static_cast<cudaError_t>(call.RuntimeStatus(kErrors)); }
cudaError_t report(int error) {
    if (error != cudaSuccess && error != cudaErrorNotReady) Call::LastRuntimeError() = error;
    return static_cast<cudaError_t>(error);
}
}  // namespace gvirtus::cudart

namespace {
// ---------------------------------------------------------------------------
// Code registration. A program announces all its kernels and variables before
// main(), most of which it never uses: PyTorch alone carries thousands of
// modules. They are recorded here and sent on first use.
// ---------------------------------------------------------------------------
struct FatBinaryWrapper {
    int magic;
    int version;
    const void *data;
    void *prelinked;
};
struct FatBinaryHeader {
    unsigned int magic;
    unsigned short version;
    unsigned short headerSize;
    unsigned long long payloadSize;
};
constexpr unsigned int kFatBinaryMagic = 0xBA55ED50;

struct Module;
struct Function {
    Module *module = nullptr;
    std::string name;
    int threadLimit = -1;
};
struct Variable {
    Module *module = nullptr;
    void *host = nullptr;
    std::string name;
    size_t size = 0;
    int external = 0, constant = 0, global = 0;
    bool managed = false;
};
struct Module {
    void *handle = nullptr;  // what the application holds: &handle
    const FatBinaryWrapper *wrapper = nullptr;
    std::vector<std::pair<const void *, Function>> functions;
    std::vector<Variable> variables;
    std::mutex mutex;
    struct Copy {  // on a server
        std::atomic<bool> loaded{false};
        std::uint64_t remote = 0;
        cudaError_t error = cudaSuccess;
    } copies[servers::kLimit];
};
struct Registry {
    std::shared_mutex mutex;
    std::unordered_map<const void *, Module *> symbols;
    std::unordered_map<const void *, std::shared_ptr<const Layout>> layouts;
};
Registry &registry() {
    static auto *instance = new Registry();  // outlives static destructors
    return *instance;
}

size_t fat_binary_size(const void *data) {
    const auto *header = static_cast<const FatBinaryHeader *>(data);
    if (header == nullptr || header->magic != kFatBinaryMagic) return 0;
    return header->headerSize + header->payloadSize;
}

bool load(Module *module) {
    servers::Discover();  // or the current one could be another than that of the request below
    Module::Copy &copy = module->copies[servers::Current()];
    if (copy.loaded.load(std::memory_order_acquire)) return copy.error == cudaSuccess;
    std::lock_guard<std::mutex> lock(module->mutex);
    if (copy.loaded) return copy.error == cudaSuccess;
    const bool managed =
        std::any_of(module->variables.begin(), module->variables.end(), [](const auto &v) { return v.managed; });
    if (managed && std::any_of(std::begin(module->copies), std::end(module->copies),
                               [](const auto &c) { return c.loaded.load(); })) {
        // Each server would have a variable of its own.
        Frontend::Warn("the code that declares " + module->variables.front().name +
                       ", or other __managed__ variables, can be used on the GPUs of one server only");
        return false;
    }

    std::vector<const void *> images;
    if (module->wrapper->version == 2 && module->wrapper->prelinked != nullptr)
        for (auto **item = static_cast<const void **>(module->wrapper->prelinked); *item != nullptr; item++)
            images.push_back(*item);

    Call call("gvirtusLoadFatBinary");
    std::vector<void *> addresses(module->variables.size() + 1);
    std::uint64_t remote = 0;
    call.InOut(&remote, sizeof(remote));
    call.Out(addresses.data(), addresses.size() * sizeof(void *));
    call.Value<int>(module->wrapper->version);
    call.In(module->wrapper->data, fat_binary_size(module->wrapper->data));
    call.Value<std::uint64_t>(images.size());
    for (const void *image : images) call.In(image, fat_binary_size(image));
    call.Value<std::uint64_t>(module->functions.size());
    for (const auto &f : module->functions) {
        call.Opaque(f.first);
        call.String(f.second.name.c_str());
        call.Value<int>(f.second.threadLimit);
    }
    call.Value<std::uint64_t>(module->variables.size());
    for (const Variable &v : module->variables) {
        call.Value(reinterpret_cast<std::uint64_t>(v.host));
        call.String(v.name.c_str());
        call.Value<std::uint64_t>(v.size);
        call.Value<int>(v.external);
        call.Value<int>(v.constant);
        call.Value<int>(v.global);
        call.Value<int>(v.managed);
    }
    call.Invoke();
    copy.error = status(call);
    copy.remote = remote;
    if (copy.error == cudaSuccess)
        for (size_t i = 0; i < module->variables.size(); i++) {
            const Variable &v = module->variables[i];
            if (!v.managed || addresses[i] == nullptr) continue;
            if (!ManagedMemory::Map(addresses[i], v.size, true))
                Frontend::Warn(v.name + ": the address of this managed variable is in use by the client");
            AddressSpace::Add(addresses[i], v.size, AddressSpace::Kind::Managed);
            *static_cast<void **>(v.host) = addresses[i];
        }
    copy.loaded.store(true, std::memory_order_release);
    return copy.error == cudaSuccess;
}

Module *module_of(const void *symbol) {
    Registry &r = registry();
    std::shared_lock<std::shared_mutex> lock(r.mutex);
    auto it = r.symbols.find(symbol);
    return it == r.symbols.end() ? nullptr : it->second;
}

/** Called by every wrapper that refers to a kernel or a variable. */
void need_symbol(const void *symbol) {
    if (Module *module = module_of(symbol)) load(module);
}

struct Setup {
    Setup() { Call::SymbolHook() = need_symbol; }
} setup;
}  // namespace

OVERRIDE(void **, __cudaRegisterFatBinary, void *fatCubin) {
    auto *module = new Module();
    module->wrapper = static_cast<const FatBinaryWrapper *>(fatCubin);
    return &module->handle;
}

namespace {
Module *from_handle(void **handle) {
    static_assert(offsetof(Module, handle) == 0, "the handle is the address of its module");
    return reinterpret_cast<Module *>(handle);
}
void add_variable(void **handle, void *host, const char *name, int ext, size_t size, int constant, int global,
                  bool managed) {
    Module *module = from_handle(handle);
    Variable v;
    v.module = module;
    v.host = host;
    v.name = name;
    v.size = size;
    v.external = ext;
    v.constant = constant;
    v.global = global;
    v.managed = managed;
    module->variables.push_back(v);
    if (managed) host_memory::EnableCoherence();
    std::unique_lock<std::shared_mutex> lock(registry().mutex);
    registry().symbols[host] = module;
}
}  // namespace

OVERRIDE(void, __cudaRegisterFatBinaryEnd, void **) {}

OVERRIDE(void, __cudaUnregisterFatBinary, void **handle) {
    Module *module = from_handle(handle);
    if (module == nullptr) return;
    {
        std::unique_lock<std::shared_mutex> lock(registry().mutex);
        for (const auto &f : module->functions) {
            registry().symbols.erase(f.first);
            registry().layouts.erase(f.first);
        }
        for (const auto &v : module->variables) registry().symbols.erase(v.host);
    }
    for (int server = 0; server < servers::kLimit; server++) {
        const Module::Copy &copy = module->copies[server];
        if (!copy.loaded || copy.error != cudaSuccess) continue;
        const servers::Scope scope(server);
        Call call("gvirtusUnloadFatBinary");
        call.Value(copy.remote);
        call.Post();
    }
    // The module itself is leaked: another thread may still hold a reference.
}

OVERRIDE(void, __cudaRegisterFunction, void **handle, const char *hostFun, char *, const char *deviceName,
         int threadLimit, void *, void *, void *, void *, int *) {
    Module *module = from_handle(handle);
    Function f;
    f.module = module;
    f.name = deviceName;
    f.threadLimit = threadLimit;
    module->functions.emplace_back(hostFun, f);
    std::unique_lock<std::shared_mutex> lock(registry().mutex);
    registry().symbols[hostFun] = module;
}

OVERRIDE(void, __cudaRegisterVar, void **handle, char *hostVar, char *, const char *deviceName, int ext, size_t size,
         int constant, int global) {
    add_variable(handle, hostVar, deviceName, ext, size, constant, global, false);
}

OVERRIDE(void, __cudaRegisterHostVar, void **handle, const char *deviceName, char *hostVar, size_t size) {
    // Only used by systems where the device reads host memory directly.
    (void)handle, (void)deviceName, (void)hostVar, (void)size;
}

OVERRIDE(void, __cudaRegisterUnifiedTable, void **, void *) {}

OVERRIDE(void, __cudaRegisterManagedVar, void **handle, void **hostVarPtr, char *, const char *deviceName, int ext,
         size_t size, int constant, int global) {
    add_variable(handle, hostVarPtr, deviceName, ext, size, constant, global, true);
}

OVERRIDE(char, __cudaInitModule, void **handle) {
    // The compiler calls it before the first host access to a managed variable.
    return load(from_handle(handle)) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Kernel launch
// ---------------------------------------------------------------------------
namespace {
struct Configuration {
    dim3 grid, block;
    size_t sharedMemory;
    cudaStream_t stream;
};
struct Configurations;
std::vector<Configuration> &configurations() { return ThreadOwned<Configurations, std::vector<Configuration>>(); }
}  // namespace

namespace gvirtus::cudart {
// Asked once to the driver.
std::shared_ptr<const Layout> layout_of(const void *function) {
    struct Last {
        const void *function = nullptr;
        std::shared_ptr<const Layout> layout;
    };
    Last &mine = ThreadOwned<Last, Last>();
    const void *&lastFunction = mine.function;
    std::shared_ptr<const Layout> &last = mine.layout;
    if (servers::Several()) need_symbol(function);  // known does not mean loaded on this server
    if (function == lastFunction && last != nullptr) return last;
    Registry &r = registry();
    {
        std::shared_lock<std::shared_mutex> lock(r.mutex);
        auto it = r.layouts.find(function);
        if (it != r.layouts.end()) {
            lastFunction = function;
            return last = it->second;
        }
    }
    need_symbol(function);
    constexpr std::uint32_t kCapacity = 1100;  // parameters take at most 32764 bytes
    std::vector<std::uint32_t> table(2 * kCapacity);
    std::uint32_t count = kCapacity;
    Call call("gvirtusKernelParameters");
    call.Opaque(function);
    call.InOut(&count, sizeof(count));
    call.Out(table.data(), table.size() * sizeof(table[0]));
    call.Invoke();
    if (status(call) != cudaSuccess) return nullptr;
    auto layout = std::make_shared<Layout>();
    for (std::uint32_t i = 0; i < count; i++) {
        layout->offsets.push_back(table[2 * i]);
        layout->sizes.push_back(table[2 * i + 1]);
        layout->total = std::max<size_t>(layout->total, table[2 * i] + table[2 * i + 1]);
    }
    std::unique_lock<std::shared_mutex> lock(r.mutex);
    r.layouts[function] = layout;
    lastFunction = function;
    return last = layout;
}

void pack(Call &call, const Layout &layout, void **args) {
    call.Value<std::uint64_t>(layout.total);
    char *destination = call.Bytes(layout.total);
    for (size_t i = 0; i < layout.sizes.size(); i++)
        memcpy(destination + layout.offsets[i], args[i], layout.sizes[i]);
    if (!host_memory::Reachable(destination, layout.offsets, layout.sizes))
        return call.Refuse("a kernel with memory of a GPU of another server");
    host_memory::TranslateParameters(destination, layout.offsets, layout.sizes);
}
}  // namespace gvirtus::cudart

namespace {
cudaError_t launch(bool per_thread, const void *function, dim3 grid, dim3 block, void **args, size_t shared,
                   cudaStream_t stream) {
    const servers::Scope scope(servers::Of(stream));
    const auto layout = layout_of(function);
    if (layout == nullptr) return Call::LastRuntimeError() != 0 ? static_cast<cudaError_t>(Call::LastRuntimeError())
                                                               : report(cudaErrorInvalidDeviceFunction);
    Call call("gvirtusLaunchKernel");
    call.Value<int>(per_thread);
    call.Opaque(function);
    call.Value(grid);
    call.Value(block);
    call.Value<std::uint64_t>(shared);
    call.Value(stream);
    pack(call, *layout, args);
    call.Post();
    return status(call);
}

cudaError_t launch_ex(const char *routine, const cudaLaunchConfig_t *config, const void *function, void **args) {
    if (config == nullptr) return report(cudaErrorInvalidConfiguration);
    const servers::Scope scope(servers::Of(config->stream));
    const auto layout = layout_of(function);
    if (layout == nullptr) return report(cudaErrorInvalidDeviceFunction);
    Call call(routine);
    call.Value(*config);
    call.In(config->attrs, config->numAttrs * sizeof(cudaLaunchAttribute));
    call.Opaque(function);
    pack(call, *layout, args);
    call.Post();
    return status(call);
}
}  // namespace

namespace {
cudaError_t clusters(const char *routine, int *value, const void *function, const cudaLaunchConfig_t *config) {
    if (value == nullptr || config == nullptr) return report(cudaErrorInvalidValue);
    if (layout_of(function) == nullptr) return report(cudaErrorInvalidDeviceFunction);  // loads its module as well
    Call call(routine);
    call.InOut(value, sizeof(*value));
    call.Opaque(function);
    call.Value(*config);
    call.In(config->attrs, config->numAttrs * sizeof(cudaLaunchAttribute));
    call.Invoke();
    return status(call);
}
}  // namespace
OVERRIDE(cudaError_t, cudaOccupancyMaxActiveClusters, int *value, const void *function, const cudaLaunchConfig_t *config) {
    return clusters("cudaOccupancyMaxActiveClusters", value, function, config);
}
OVERRIDE(cudaError_t, cudaOccupancyMaxPotentialClusterSize, int *value, const void *function,
         const cudaLaunchConfig_t *config) {
    return clusters("cudaOccupancyMaxPotentialClusterSize", value, function, config);
}

OVERRIDE(unsigned, __cudaPushCallConfiguration, dim3 grid, dim3 block, size_t shared, void *stream) {
    configurations().push_back({grid, block, shared, static_cast<cudaStream_t>(stream)});
    return 0;
}

OVERRIDE(cudaError_t, __cudaPopCallConfiguration, dim3 *grid, dim3 *block, size_t *shared, void *stream) {
    if (configurations().empty()) return report(cudaErrorMissingConfiguration);
    const Configuration c = configurations().back();
    configurations().pop_back();
    *grid = c.grid;
    *block = c.block;
    *shared = c.sharedMemory;
    *static_cast<cudaStream_t *>(stream) = c.stream;
    return cudaSuccess;
}

// The compiler keeps this handle in a static variable and only gives it back to
// __cudaLaunchKernel(), so the address of the stub can stand for it.
OVERRIDE(cudaError_t, __cudaGetKernel, void **kernel, const void *hostFun) {
    *kernel = const_cast<void *>(hostFun);
    return cudaSuccess;
}
OVERRIDE(cudaError_t, __cudaLaunchKernel, void *kernel, dim3 grid, dim3 block, void **args, size_t shared,
         cudaStream_t stream) {
    return launch(false, kernel, grid, block, args, shared, stream);
}
OVERRIDE(cudaError_t, __cudaLaunchKernel_ptsz, void *kernel, dim3 grid, dim3 block, void **args, size_t shared,
         cudaStream_t stream) {
    return launch(true, kernel, grid, block, args, shared, stream);
}
OVERRIDE(cudaError_t, cudaLaunchKernel, const void *function, dim3 grid, dim3 block, void **args, size_t shared,
         cudaStream_t stream) {
    return launch(false, function, grid, block, args, shared, stream);
}
OVERRIDE(cudaError_t, cudaLaunchKernel_ptsz, const void *function, dim3 grid, dim3 block, void **args, size_t shared,
         cudaStream_t stream) {
    return launch(true, function, grid, block, args, shared, stream);
}
OVERRIDE(cudaError_t, cudaLaunchKernelExC, const cudaLaunchConfig_t *config, const void *function, void **args) {
    return launch_ex("cudaLaunchKernelExC", config, function, args);
}
OVERRIDE(cudaError_t, cudaLaunchKernelExC_ptsz, const cudaLaunchConfig_t *config, const void *function, void **args) {
    return launch_ex("cudaLaunchKernelExC_ptsz", config, function, args);
}
OVERRIDE(cudaError_t, cudaLaunchCooperativeKernel, const void *function, dim3 grid, dim3 block, void **args,
         size_t shared, cudaStream_t stream) {
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{grid, block, shared, stream, &cooperative, 1};
    return launch_ex("cudaLaunchKernelExC", &config, function, args);
}
#ifdef GVIRTUS_HAS_cudaLaunchCooperativeKernelMultiDevice
OVERRIDE(cudaError_t, cudaLaunchCooperativeKernelMultiDevice, cudaLaunchParams *list, unsigned count, unsigned flags) {
    if (list == nullptr || count == 0) return report(cudaErrorInvalidValue);
    const servers::Scope scope(servers::Of(list[0].stream));  // one on another server will be refused
    Call call("gvirtusRuntimeLaunchTogether");
    call.Value(count);
    call.Value(flags);
    for (unsigned i = 0; i < count; i++) {
        const auto layout = layout_of(list[i].func);
        if (layout == nullptr) return report(cudaErrorInvalidDeviceFunction);
        if (list[i].args == nullptr && !layout->sizes.empty()) return report(cudaErrorInvalidValue);
        call.Near(list[i].stream);
        call.Value(list[i]);
        pack(call, *layout, list[i].args);
    }
    call.Invoke();
    return status(call);
}
#endif
OVERRIDE(cudaError_t, cudaLaunchCooperativeKernel_ptsz, const void *function, dim3 grid, dim3 block, void **args,
         size_t shared, cudaStream_t stream) {
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{grid, block, shared, stream, &cooperative, 1};
    return launch_ex("cudaLaunchKernelExC_ptsz", &config, function, args);
}

// ---------------------------------------------------------------------------
// Errors and current device
// ---------------------------------------------------------------------------
OVERRIDE(cudaError_t, cudaGetLastError, void) {
    const int error = Call::LastRuntimeError();
    Call::LastRuntimeError() = 0;
    return static_cast<cudaError_t>(error);
}
OVERRIDE(cudaError_t, cudaPeekAtLastError, void) { return static_cast<cudaError_t>(Call::LastRuntimeError()); }

OVERRIDE(cudaError_t, cudaGetDevice, int *device) {
    if (device == nullptr) return report(cudaErrorInvalidValue);
    int &current = Frontend::CurrentDevice();
    if (current >= 0) {
        *device = current;
        return cudaSuccess;
    }
    Call call("cudaGetDevice");
    call.DeviceResult(device);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) current = *device;
    return error;
}
OVERRIDE(cudaError_t, cudaSetDevice, int device) {
    int &current = Frontend::CurrentDevice();
    static thread_local bool confirmed = false;  // the first call also initialises the context
    if (confirmed && current == device) return cudaSuccess;
    Call call("cudaSetDevice");
    call.Device(device);
    call.Invoke();
    const cudaError_t error = status(call);
    if (error == cudaSuccess) {
        current = device;
        servers::Follow();
        confirmed = true;
        Frontend::CurrentContext() = Frontend::UnknownContext();
    }
    return error;
}

// ---------------------------------------------------------------------------
// Device memory: never at an address that the client uses too (see AllocateDevice)
// ---------------------------------------------------------------------------
OVERRIDE(cudaError_t, cudaMalloc, void **pointer, size_t size) {
    const auto allocate = [size](void **p) {
        Call call("cudaMalloc");
        call.InOut(p, sizeof(*p));
        call.Value(size);
        call.Invoke();
        return call.RuntimeStatus(kErrors);
    };
    const auto release = [](void *p) {
        Call call("cudaFree");
        call.Opaque(p);
        call.Invoke();
    };
    return static_cast<cudaError_t>(gvirtus::frontend::AllocateDevice(pointer, size, allocate, release));
}

// ---------------------------------------------------------------------------
// Host and managed memory
// ---------------------------------------------------------------------------
OVERRIDE(cudaError_t, cudaMallocHost, void **pointer, size_t size) {
    return report(host_memory::Allocate(pointer, size, 0));
}
OVERRIDE(cudaError_t, cudaHostAlloc, void **pointer, size_t size, unsigned flags) {
    return report(host_memory::Allocate(pointer, size, flags));
}
OVERRIDE(cudaError_t, cudaFreeHost, void *pointer) { return report(host_memory::Free(pointer)); }
OVERRIDE(cudaError_t, cudaHostRegister, void *pointer, size_t size, unsigned flags) {
    return report(host_memory::Register(pointer, size, flags));
}
OVERRIDE(cudaError_t, cudaHostUnregister, void *pointer) { return report(host_memory::Unregister(pointer)); }
OVERRIDE(cudaError_t, cudaHostGetFlags, unsigned *flags, void *pointer) {
    return report(host_memory::Flags(flags, pointer));
}
OVERRIDE(cudaError_t, cudaHostGetDevicePointer, void **device, void *host, unsigned) {
    return report(host_memory::DevicePointer(device, host));
}
OVERRIDE(cudaError_t, cudaMallocManaged, void **pointer, size_t size, unsigned flags) {
    if (pointer != nullptr && size == 0) {  // for the driver it is an error instead
        *pointer = nullptr;
        return report(cudaSuccess);
    }
    return report(host_memory::AllocateManaged(pointer, size, flags));
}

/** Whether the kernel of the server lets its GPU use any memory: the library then describes pageable memory otherwise.
 */
static bool pageable_access() {
    static const bool answer = [] {  // with more servers, the one of the device in use at the first question
        int value = 0;
        Call call("cudaDeviceGetAttribute");
        call.InOut(&value, sizeof(value));
        call.Value(cudaDevAttrPageableMemoryAccess);
        call.Value<int>(0);
        return call.Invoke() && value != 0;
    }();
    return answer;
}
OVERRIDE(cudaError_t, cudaPointerGetAttributes, cudaPointerAttributes *attributes, const void *pointer) {
    if (attributes == nullptr) return report(cudaErrorInvalidValue);
    memset(attributes, 0, sizeof(*attributes));
    AddressSpace::Range range;
    if (!AddressSpace::Find(pointer, &range)) {
        attributes->type = static_cast<cudaMemoryType>(0);
        attributes->hostPointer = const_cast<void *>(pointer);
        attributes->device = pageable_access() ? -1 : -2;
        attributes->devicePointer = pageable_access() ? attributes->hostPointer : nullptr;
        return cudaSuccess;
    }
    attributes->device = range.device;
    switch (range.kind) {
        case AddressSpace::Kind::Device:
            attributes->type = cudaMemoryTypeDevice;
            attributes->devicePointer = const_cast<void *>(pointer);
            break;
        case AddressSpace::Kind::Managed:
            attributes->type = cudaMemoryTypeManaged;
            attributes->devicePointer = attributes->hostPointer = const_cast<void *>(pointer);
            break;
        case AddressSpace::Kind::PinnedHost:
            attributes->type = cudaMemoryTypeHost;
            attributes->hostPointer = const_cast<void *>(pointer);
            // Not the same address, as it would be on one machine, but one that a kernel can use.
            return static_cast<cudaError_t>(
                host_memory::DevicePointer(&attributes->devicePointer, const_cast<void *>(pointer)));
            break;
    }
    return cudaSuccess;
}

// ---------------------------------------------------------------------------
// Callbacks run in the client once the work submitted before them is complete,
// and nothing submitted later can start before they return.
// ---------------------------------------------------------------------------
namespace gvirtus::cudart {
cudaError_t wait_stream(bool per_thread, cudaStream_t stream) {
    Call call(per_thread ? "cudaStreamSynchronize_ptsz" : "cudaStreamSynchronize");
    call.Value(stream);
    call.Invoke();
    return status(call);
}
}  // namespace gvirtus::cudart

namespace {
cudaError_t host_function(bool per_thread, cudaStream_t stream, cudaHostFn_t function, void *data) {
    if (function == nullptr) return report(cudaErrorInvalidValue);
    cudaError_t captured;
    if (capture_host_function(per_thread, stream, function, data, captured)) return captured;
    const cudaError_t error = wait_stream(per_thread, stream);
    if (error == cudaSuccess) function(data);
    return error;
}
cudaError_t callback(bool per_thread, cudaStream_t stream, cudaStreamCallback_t function, void *data) {
    if (function == nullptr) return report(cudaErrorInvalidValue);
    const cudaError_t error = wait_stream(per_thread, stream);
    function(stream, error, data);
    return cudaSuccess;
}
}  // namespace
OVERRIDE(cudaError_t, cudaLaunchHostFunc, cudaStream_t stream, cudaHostFn_t function, void *data) {
    return host_function(false, stream, function, data);
}
OVERRIDE(cudaError_t, cudaLaunchHostFunc_ptsz, cudaStream_t stream, cudaHostFn_t function, void *data) {
    return host_function(true, stream, function, data);
}
OVERRIDE(cudaError_t, cudaLaunchHostFunc_v2, cudaStream_t stream, cudaHostFn_t function, void *data, unsigned) {
    return host_function(false, stream, function, data);
}
OVERRIDE(cudaError_t, cudaLaunchHostFunc_v2_ptsz, cudaStream_t stream, cudaHostFn_t function, void *data, unsigned) {
    return host_function(true, stream, function, data);
}
OVERRIDE(cudaError_t, cudaStreamAddCallback, cudaStream_t stream, cudaStreamCallback_t function, void *data, unsigned) {
    return callback(false, stream, function, data);
}
OVERRIDE(cudaError_t, cudaStreamAddCallback_ptsz, cudaStream_t stream, cudaStreamCallback_t function, void *data,
         unsigned) {
    return callback(true, stream, function, data);
}

// ---------------------------------------------------------------------------
// Three-dimensional copies
// ---------------------------------------------------------------------------
namespace {
cudaError_t copy_3d(const char *routine, const cudaMemcpy3DParms *parameters, bool has_stream, cudaStream_t stream) {
    if (parameters == nullptr) return report(cudaErrorInvalidValue);
    cudaMemcpy3DParms p = *parameters;
    if (p.extent.width == 0 || p.extent.height == 0 || p.extent.depth == 0) return cudaSuccess;
    const auto is_host = [](const cudaArray_t array, const cudaPitchedPtr &pointer, bool device_kind) {
        AddressSpace::Range range;
        if (array != nullptr || pointer.ptr == nullptr || device_kind) return false;
        return !AddressSpace::Find(pointer.ptr, &range) || range.kind == AddressSpace::Kind::PinnedHost;
    };
    if (p.srcArray == nullptr && p.dstArray == nullptr && servers::Between(p.dstPtr.ptr, p.srcPtr.ptr)) {
        if (has_stream)
            if (const cudaError_t error = wait_stream(strstr(routine, "_pt") != nullptr, stream); error != cudaSuccess)
                return error;
        const size_t to = p.dstPtr.pitch * p.dstPtr.ysize, from = p.srcPtr.pitch * p.srcPtr.ysize;
        return report(servers::Copy(
            static_cast<char *>(p.dstPtr.ptr) + p.dstPos.z * to + p.dstPos.y * p.dstPtr.pitch + p.dstPos.x,
            static_cast<const char *>(p.srcPtr.ptr) + p.srcPos.z * from + p.srcPos.y * p.srcPtr.pitch + p.srcPos.x,
            {p.extent.width, p.extent.height, p.dstPtr.pitch, p.srcPtr.pitch}, p.extent.depth, to, from, !has_stream));
    }
    const bool host_source =
        is_host(p.srcArray, p.srcPtr, p.kind == cudaMemcpyDeviceToHost || p.kind == cudaMemcpyDeviceToDevice);
    const bool host_target =
        is_host(p.dstArray, p.dstPtr, p.kind == cudaMemcpyHostToDevice || p.kind == cudaMemcpyDeviceToDevice);

    Call call("gvirtusMemcpy3D");
    call.String(routine);
    call.Value<int>(has_stream);
    call.Value(stream);
    if (!host_source) call.Near(p.srcArray != nullptr ? static_cast<const void *>(p.srcArray) : p.srcPtr.ptr);
    if (!host_target) call.Near(p.dstArray != nullptr ? static_cast<const void *>(p.dstArray) : p.dstPtr.ptr);
    call.Value(p);
    call.Value<int>(host_source);
    call.Value<int>(host_target);
    if (host_source) {
        const size_t slice = p.srcPtr.pitch * p.srcPtr.ysize;
        const char *start = static_cast<const char *>(p.srcPtr.ptr) + p.srcPos.z * slice + p.srcPos.y * p.srcPtr.pitch;
        // Up to the last row, which is not padded beyond the pitch.
        call.In(start, (p.extent.depth - 1) * slice + p.extent.height * p.srcPtr.pitch);
    }
    std::uint64_t width = 0;
    std::vector<char> rows;
    if (host_target) {
        call.InOut(&width, sizeof(width));
        rows.resize(p.dstPtr.pitch * p.extent.height * p.extent.depth);
        call.Out(rows.data(), rows.size());
    }
    call.Invoke();
    const cudaError_t error = status(call);
    if (host_target && error == cudaSuccess) {
        // The width is known in bytes only to the backend when an array is involved.
        const size_t slice = p.dstPtr.pitch * p.dstPtr.ysize;
        const size_t offset = p.dstPos.x * (p.srcArray != nullptr ? width / p.extent.width : 1);
        for (size_t z = 0; z < p.extent.depth; z++)
            for (size_t y = 0; y < p.extent.height; y++)
                memcpy(static_cast<char *>(p.dstPtr.ptr) + (p.dstPos.z + z) * slice +
                           (p.dstPos.y + y) * p.dstPtr.pitch + offset,
                       rows.data() + (z * p.extent.height + y) * p.dstPtr.pitch, width);
    }
    return error;
}
}  // namespace
OVERRIDE(cudaError_t, cudaMemcpy3D, const cudaMemcpy3DParms *p) { return copy_3d("cudaMemcpy3D", p, false, nullptr); }
OVERRIDE(cudaError_t, cudaMemcpy3D_ptds, const cudaMemcpy3DParms *p) {
    return copy_3d("cudaMemcpy3D_ptds", p, false, nullptr);
}
OVERRIDE(cudaError_t, cudaMemcpy3DAsync, const cudaMemcpy3DParms *p, cudaStream_t s) {
    return copy_3d("cudaMemcpy3DAsync", p, true, s);
}
OVERRIDE(cudaError_t, cudaMemcpy3DAsync_ptsz, const cudaMemcpy3DParms *p, cudaStream_t s) {
    return copy_3d("cudaMemcpy3DAsync_ptsz", p, true, s);
}

// Never remote: tools use them to look into the driver of this machine.
OVERRIDE(cudaError_t, cudaGetExportTable, const void **table, const cudaUUID_t *) {
    static std::once_flag once;
    std::call_once(once, [] {
        gvirtus::frontend::Frontend::Warn(
            "this program looks for functions private to the CUDA runtime, which cannot be forwarded. If it links cuBLAS or "
            "other CUDA libraries statically, its results may be wrong: link them dynamically");
    });
    if (table != nullptr) *table = nullptr;
    return report(cudaErrorInvalidValue);  // as for an unknown table
}


// Only POSIX file descriptors: the other types belong to other systems.
OVERRIDE(cudaError_t, cudaMemPoolExportToShareableHandle, void *shared, cudaMemPool_t pool,
         cudaMemAllocationHandleType type, unsigned flags) {
    if (type != cudaMemHandleTypePosixFileDescriptor) return report(cudaErrorNotSupported);
    return report(host_memory::ExportShared(static_cast<int *>(shared), reinterpret_cast<std::uint64_t>(pool), true, flags));
}
OVERRIDE(cudaError_t, cudaMemPoolImportFromShareableHandle, cudaMemPool_t *pool, void *shared,
         cudaMemAllocationHandleType type, unsigned flags) {
    if (type != cudaMemHandleTypePosixFileDescriptor) return report(cudaErrorNotSupported);
    return report(host_memory::ImportShared(reinterpret_cast<std::uint64_t *>(pool),
                                            static_cast<int>(reinterpret_cast<std::intptr_t>(shared)), true, flags));
}

// Functions of the driver, for programs that do not link it: those of the client.
#undef cudaGetDriverEntryPoint
#undef cudaGetDriverEntryPointByVersion
namespace {
cudaError_t entry_point(const char *symbol, void **function, unsigned version, unsigned long long flags,
         cudaDriverEntryPointQueryResult *found) {
    using GetProcAddress = int (*)(const char *, void **, int, unsigned long long, void *);
    static const auto lookup = reinterpret_cast<GetProcAddress>([]() -> void * {
        void *driver = dlopen("libcuda.so.1", RTLD_NOW);
        return driver == nullptr ? nullptr : dlsym(driver, "cuGetProcAddress_v2");
    }());
    if (lookup == nullptr) return report(cudaErrorInitializationError);
    return report(lookup(symbol, function, static_cast<int>(version), flags, found));
}
constexpr unsigned long long kPerThread = 2;
}  // namespace
OVERRIDE(cudaError_t, cudaGetDriverEntryPoint, const char *symbol, void **function, unsigned long long flags,
         cudaDriverEntryPointQueryResult *found) {
    return entry_point(symbol, function, CUDART_VERSION, flags, found);
}
OVERRIDE(cudaError_t, cudaGetDriverEntryPoint_ptsz, const char *symbol, void **function, unsigned long long flags,
         cudaDriverEntryPointQueryResult *found) {
    return entry_point(symbol, function, CUDART_VERSION, flags == 0 ? kPerThread : flags, found);
}
OVERRIDE(cudaError_t, cudaGetDriverEntryPointByVersion, const char *symbol, void **function, unsigned version,
         unsigned long long flags,
         cudaDriverEntryPointQueryResult *found) {
    return entry_point(symbol, function, version, flags, found);
}
OVERRIDE(cudaError_t, cudaGetDriverEntryPointByVersion_ptsz, const char *symbol, void **function, unsigned version,
         unsigned long long flags,
         cudaDriverEntryPointQueryResult *found) {
    return entry_point(symbol, function, version, flags == 0 ? kPerThread : flags, found);
}

// ---------------------------------------------------------------------------
// Libraries of code loaded by the program
// ---------------------------------------------------------------------------
#if CUDART_VERSION >= 12080
namespace {
cudaError_t load_library(cudaLibrary_t *library, images::Image image, images::Options<cudaJitOption> options,
                         cudaLibraryOption *libraryOptions, void **values, unsigned count) {
    if (library == nullptr || image.data == nullptr) return report(cudaErrorInvalidValue);
    for (unsigned i = 0; i < count; i++)
        if (libraryOptions[i] == cudaLibraryHostUniversalFunctionAndDataTable) return report(cudaErrorNotSupported);
    Call call("gvirtusRuntimeLibraryLoad");
    call.InOut(library, sizeof(*library));
    call.In(image.data, image.size);
    options.Send(call);
    call.Value<unsigned>(count);
    call.In(libraryOptions, count * sizeof(*libraryOptions));
    call.In(values, count * sizeof(*values));
    call.Invoke();
    return status(call);
}
}  // namespace
OVERRIDE(cudaError_t, cudaLibraryLoadData, cudaLibrary_t *library, const void *code, cudaJitOption *options,
         void **values, unsigned count, cudaLibraryOption *libraryOptions, void **libraryValues,
         unsigned libraryCount) {
    return load_library(library, images::describe(code), {count, options, values}, libraryOptions, libraryValues,
                        libraryCount);
}
OVERRIDE(cudaError_t, cudaLibraryLoadFromFile, cudaLibrary_t *library, const char *path, cudaJitOption *options,
         void **values, unsigned count, cudaLibraryOption *libraryOptions, void **libraryValues,
         unsigned libraryCount) {
    std::string content;
    if (path == nullptr || !images::read_file(path, content)) return report(cudaErrorFileNotFound);
    return load_library(library, {content.c_str(), content.size() + 1}, {count, options, values}, libraryOptions,
                        libraryValues, libraryCount);
}
#endif
#ifdef GVIRTUS_HAS_cudaLogsDumpToFile
/** The file is one of this machine. */
OVERRIDE(cudaError_t, cudaLogsDumpToFile, cudaLogIterator *iterator, const char *path, unsigned flags) {
    if (path == nullptr) return report(cudaErrorInvalidValue);
    std::vector<char> content(25600);  // the most that the function returns
    size_t size = content.size();
    const cudaError_t error = cudaLogsDumpToMemory(iterator, content.data(), &size, flags);
    if (error != cudaSuccess) return error;
    std::ofstream file(path, std::ios::binary);
    file.write(content.data(), strnlen(content.data(), std::min(size, content.size())));
    return file ? cudaSuccess : report(cudaErrorInvalidValue);
}
#endif

OVERRIDE(cudaError_t, cudaMemRangeGetAttributes, void **data, size_t *sizes, cudaMemRangeAttribute *attributes,
         size_t count, const void *pointer, size_t size) {
    if (data == nullptr || sizes == nullptr || attributes == nullptr) return report(cudaErrorInvalidValue);
    size_t total = 0;
    for (size_t i = 0; i < count; i++) total += sizes[i];
    std::vector<char> all(total);
    Call call("gvirtusMemRangeAttributes");
    call.Value<std::uint64_t>(count);
    call.In(sizes, count * sizeof(*sizes));
    call.In(attributes, count * sizeof(*attributes));
    call.Opaque(pointer);
    call.Value<std::uint64_t>(size);
    call.Out(all.data(), total);
    call.Invoke();
    const cudaError_t error = status(call);
    const char *source = all.data();
    for (size_t i = 0; error == cudaSuccess && i < count; source += sizes[i++]) {
        memcpy(data[i], source, sizes[i]);
        servers::GlobalAttribute(data[i], sizes[i], static_cast<int>(attributes[i]));
    }
    return error;
}
