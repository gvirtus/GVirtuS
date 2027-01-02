#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/HostFunctions.h>
#include <gvirtus/frontend/HostMemory.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

using gvirtus::communicators::Buffer;
using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;
namespace host_memory = gvirtus::frontend::host_memory;
namespace servers = gvirtus::frontend::servers;

namespace {
enum { kSuccess = 0, kInvalidValue = 1, kOutOfMemory = 2, kAlreadyRegistered = 712, kNotRegistered = 713 };
constexpr gvirtus::frontend::ErrorCodes kErrors{801, 999, 999};
constexpr size_t kPage = 65536;  // enough for every page size in use
constexpr unsigned kRegistered = 1u << 31;
constexpr unsigned kMapped = 2;  // cudaHostAllocMapped

// Coherence of memory shared with the device. These run while another request is
// being prepared or decoded, so they only use buffers of their own.
bool exchange(const char *routine, const void *remote, const Buffer &input,
              const std::vector<Frontend::External> &externals, void *destination, size_t size,
              ManagedMemory::Store store = nullptr) {
    const gvirtus::frontend::NotCancelled whole;
    AddressSpace::Range range;  // regions of several servers are updated by the same operation
    const servers::Scope scope(servers::Several() && AddressSpace::Find(remote, &range) ? range.server : -1);
    Frontend *frontend = Frontend::GetFrontend();
    size_t payload = 0;
    const int previous = frontend->GetExitCode();  // of a call still being completed
    if (!frontend->Send(routine, input, externals, false) || !frontend->ReceiveHeader(routine, payload)) return false;
    if (payload != size) {
        frontend->Fail(routine, "unexpected reply");
        return false;
    }
    try {
        if (size > 0 && store == nullptr) frontend->Stream()->ReadExact(static_cast<char *>(destination), size);
        if (size > 0 && store != nullptr) {
            constexpr size_t kPiece = size_t{1} << 20;
            std::vector<char> piece(std::min(size, kPiece));
            for (size_t done = 0; done < size; done += piece.size()) {
                piece.resize(std::min(size - done, kPiece));
                frontend->Stream()->ReadExact(piece.data(), piece.size());
                store(static_cast<char *>(destination) + done, piece.data(), piece.size());
            }
        }
    } catch (const std::string &e) {
        frontend->Fail(routine, e);
        return false;
    }
    const bool ok = frontend->GetExitCode() == 0;
    frontend->SetExitCode(previous);
    return ok;
}

bool push(void *remote, const void *host, size_t size) {
    Buffer input;
    input.Add<std::uint64_t>(reinterpret_cast<std::uint64_t>(remote));
    input.Add<std::uint64_t>(size);
    return exchange("gvirtusHostWrite", remote, input, {{input.GetBufferSize(), host, size}}, nullptr, 0);
}

bool patch(void *remote, const void *host, const std::vector<std::pair<size_t, size_t>> &parts) {
    Buffer input;
    input.Add<std::uint64_t>(reinterpret_cast<std::uint64_t>(remote));
    input.Add<std::uint64_t>(parts.size());
    for (const auto &part : parts) {
        input.Add<std::uint64_t>(part.first);
        input.Add<std::uint64_t>(part.second);
    }
    for (const auto &part : parts)
        memcpy(input.AppendAligned(part.second), static_cast<const char *>(host) + part.first, part.second);
    return exchange("gvirtusHostPatch", remote, input, {}, nullptr, 0);
}

bool pull(void *host, const void *remote, size_t size, bool wait, ManagedMemory::Store store) {
    Buffer input;
    input.Add<std::uint64_t>(reinterpret_cast<std::uint64_t>(remote));
    input.Add<std::uint64_t>(size);
    // Inside a host function the device is waiting for this process.
    // To wait for the device invalidates the capture of a stream: nor could the program be waiting for a result then.
    wait = wait && !Frontend::Unordered() && gvirtus::frontend::graph_memory::NoCapture();
    return exchange(wait ? "gvirtusHostRead" : "gvirtusHostReadNow", remote, input, {}, host, size, store);
}

unsigned long activity() {
    // See pull(): without waiting there is nothing to wait for outside the lock.
    if (!gvirtus::frontend::host_functions::InUse() || Frontend::Unordered() ||
        !gvirtus::frontend::graph_memory::NoCapture())
        return 0;
    return Frontend::Activity();
}
bool wait_for_device() {
    Buffer input;  // no bytes, once the device is idle
    input.Add<std::uint64_t>(0);
    input.Add<std::uint64_t>(0);
    bool good = true;
    servers::ForEach([&] { good = exchange("gvirtusHostRead", nullptr, input, {}, nullptr, 0) && good; });
    return good;
}

int release(const void *pointer) {
    AddressSpace::Range range;
    if (!AddressSpace::Remove(pointer, &range)) return kInvalidValue;
    if (range.remote == 0) return kSuccess;
    ManagedMemory::Unmap(const_cast<void *>(pointer));
    const bool same = range.remote == range.base;
    if (!same) AddressSpace::Remove(reinterpret_cast<void *>(range.remote));
    const servers::Scope scope(range.server);
    Call call(same ? "gvirtusHostUnlink" : "cudaFreeHost");
    call.Remote(range.remote);
    call.Invoke();
    return call.Status(kErrors);
}
}  // namespace

void host_memory::EnableCoherence() {
    static std::once_flag once;
    std::call_once(once, [] { ManagedMemory::SetCallbacks({push, pull, patch, activity, wait_for_device}); });
}

int host_memory::Allocate(void **pointer, size_t size, unsigned flags) {
    if (pointer == nullptr) return kInvalidValue;
    *pointer = nullptr;
    if (size == 0) return kSuccess;
    // Whole pages, so that their protection can change without side effects.
    if (size > ~size_t{0} - kPage || posix_memalign(pointer, kPage, (size + kPage - 1) / kPage * kPage) != 0)
        return kOutOfMemory;
    // As the driver says: pinned memory always is mapped too.
    AddressSpace::Add(*pointer, size, AddressSpace::Kind::PinnedHost, flags | kMapped);
    return kSuccess;
}

int host_memory::Free(void *pointer) {
    if (pointer == nullptr) return kSuccess;
    const int error = release(pointer);
    if (error == kSuccess) free(pointer);
    return error;
}

int host_memory::Register(void *pointer, size_t size, unsigned flags) {
    if (pointer == nullptr || size == 0) return kInvalidValue;
    static auto *mutex = new std::mutex();
    std::lock_guard<std::mutex> lock(*mutex);  // of two threads with the same block, one is told
    if (AddressSpace::Find(pointer)) return kAlreadyRegistered;
    AddressSpace::Add(pointer, size, AddressSpace::Kind::PinnedHost, flags | kMapped | kRegistered);
    return kSuccess;
}

int host_memory::Unregister(void *pointer) {
    AddressSpace::Range range;
    if (!AddressSpace::Find(pointer, &range) || !(range.flags & kRegistered)) return kNotRegistered;
    return release(reinterpret_cast<void *>(range.base));
}

int host_memory::Flags(unsigned *flags, void *pointer) {
    AddressSpace::Range range;
    if (flags == nullptr || !AddressSpace::Find(pointer, &range) || range.kind != AddressSpace::Kind::PinnedHost)
        return kInvalidValue;
    *flags = range.flags & ~kRegistered;
    return kSuccess;
}

int host_memory::DevicePointer(void **device, void *host) {
    AddressSpace::Range range;
    if (device == nullptr || !AddressSpace::Find(host, &range) || range.kind != AddressSpace::Kind::PinnedHost)
        return kInvalidValue;
    static auto *creation = new std::recursive_mutex();
    std::unique_lock<std::recursive_mutex> lock(*creation, std::defer_lock);
    if (range.remote == 0) {
        lock.lock();
        AddressSpace::Find(host, &range);  // another thread may have been faster
    }
    if (range.remote == 0) {
        EnableCoherence();
        // At the same address if the server can: then a kernel can use the addresses that the program knows.
        void *remote = reinterpret_cast<void *>(range.base);
        // The program allocated it before, perhaps not during the capture of a stream as now: cudaHostAlloc would
        // invalidate the capture.
        Call call("gvirtusHostLink");
        call.InOut(&remote, sizeof(remote));
        call.Value<std::uint64_t>(range.size);
        call.Invoke();
        const int error = call.Status(kErrors);
        if (error != kSuccess) return error;
        range.remote = reinterpret_cast<std::uintptr_t>(remote);
        range.server = servers::Current();
        if (range.remote != range.base) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true))
                Frontend::Warn("the server uses the address of a block of pinned memory for something else: a number "
                               "given to a kernel that is equal to an address of the block will be changed");
            AddressSpace::Add(remote, range.size, AddressSpace::Kind::Device, AddressSpace::kMirror);
        }
        ManagedMemory::Attach(reinterpret_cast<void *>(range.base), remote, range.size, !(range.flags & kRegistered));
        // The last: a thread that finds it launches its kernel, which must find the content there.
        AddressSpace::SetRemote(reinterpret_cast<void *>(range.base), remote);
    }
    if (servers::Several() && range.server != servers::Current()) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            Frontend::Warn("a block of pinned memory can be used by the kernels of one server: refused for the others");
        return kErrors.unsupported;
    }
    *device = reinterpret_cast<void *>(range.remote + (reinterpret_cast<std::uintptr_t>(host) - range.base));
    return kSuccess;
}

int host_memory::AllocateManaged(void **pointer, size_t size, unsigned flags) {
    if (pointer == nullptr || size == 0) return kInvalidValue;
    EnableCoherence();
    // Both sides must use the same address. If this process already uses the one
    // chosen by the backend, keep that block and ask for another.
    std::vector<void *> unusable;
    int error;
    for (;;) {
        *pointer = nullptr;
        Call call("cudaMallocManaged");
        call.InOut(pointer, sizeof(*pointer));
        call.Value(size);
        call.Value(flags);
        call.Invoke();
        error = call.Status(kErrors);
        if (error != kSuccess || ManagedMemory::Map(*pointer, size)) break;
        unusable.push_back(*pointer);
        if (unusable.size() == 32) {
            Frontend::Warn("managed memory: no address is free on both sides");
            error = kOutOfMemory;
            break;
        }
    }
    for (void *address : unusable) {
        Call call("cudaFree");
        call.Opaque(address);
        call.Invoke();
    }
    if (error == kSuccess) AddressSpace::Add(*pointer, size, AddressSpace::Kind::Managed);
    return error;
}

namespace {
bool pinned(const char *word) {
    void *value;
    memcpy(&value, word, sizeof(value));
    AddressSpace::Range range;
    return value != nullptr && AddressSpace::Find(value, &range) && range.kind == AddressSpace::Kind::PinnedHost;
}
/**
 * Words of a structure, or of parameters packed by the program, that look like addresses of pinned memory. They never
 * change; if they are addresses, the kernel finds the block there when it has the same address on the server.
 */
void unknown(const char *parameters, size_t begin, size_t end) {
    for (size_t i = begin; i + sizeof(void *) <= end; i += sizeof(void *)) {
        if (!pinned(parameters + i)) continue;
        void *value, *device = nullptr;
        memcpy(&value, parameters + i, sizeof(value));
        if (host_memory::DevicePointer(&device, value) == kSuccess && device == value) continue;
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            Frontend::Warn("a kernel parameter that is not a pointer holds a value in the range of pinned memory: "
                           "it is passed as it is, and if it is an address the kernel cannot use it");
    }
}
}  // namespace

bool host_memory::Reachable(const char *parameters, const std::vector<std::uint32_t> &offsets,
                            const std::vector<std::uint32_t> &sizes) {
    if (!servers::Several()) return true;
    const int current = servers::Current();
    for (size_t i = 0; i < offsets.size() && i < sizes.size(); i++)
        for (size_t at = 0; at + sizeof(void *) <= sizes[i]; at += sizeof(void *)) {
            void *value;
            memcpy(&value, parameters + offsets[i] + at, sizeof(value));
            AddressSpace::Range range;
            if (value == nullptr || !AddressSpace::Find(value, &range) || range.server == current ||
                (range.kind == AddressSpace::Kind::PinnedHost && range.remote == 0))
                continue;
            // In a structure it may be there for the others, and the kernel never look at it: if it does, it fails,
            // since the addresses of two servers are different.
            const bool plain = sizes[i] == sizeof(void *);
            static std::atomic<bool> warned{false};
            if (!plain && !warned.exchange(true))
                Frontend::Warn("a structure given to a kernel holds an address of a GPU of another server");
            if (plain) return false;
        }
    return true;
}

void host_memory::TranslateParameters(char *parameters, const std::vector<std::uint32_t> &offsets,
                                      const std::vector<std::uint32_t> &sizes) {
    if (!AddressSpace::HasPinned()) return;
    for (size_t i = 0; i < offsets.size() && i < sizes.size(); i++) {
        char *word = parameters + offsets[i];
        if (sizes[i] != sizeof(void *)) {
            unknown(parameters, offsets[i], offsets[i] + sizes[i]);
            continue;
        }
        if (!pinned(word)) continue;
        void *value, *device = nullptr;
        memcpy(&value, word, sizeof(value));
        if (DevicePointer(&device, value) == kSuccess) memcpy(word, &device, sizeof(device));
    }
}

void host_memory::TranslateParameters(char *parameters, size_t size) {
    if (AddressSpace::HasPinned()) unknown(parameters, 0, size);
}

int host_memory::ExportShared(int *descriptor, std::uint64_t object, bool pool, unsigned long long flags) {
    if (descriptor == nullptr) return kInvalidValue;
    char name[33] = {};
    Call call("gvirtusExportHandle");
    call.Value<int>(pool);
    call.Near(reinterpret_cast<const void *>(object));
    call.Value(object);
    call.Value(flags);
    call.InOut(name, sizeof(name));
    call.Invoke();
    const int error = call.Status(kErrors);
    if (error != kSuccess) return error;
    // A real file, so that the program can pass it to another process.
#ifdef __linux__
    const int file = memfd_create("gvirtus-shared", MFD_CLOEXEC);
#else
    FILE *temporary = tmpfile();
    const int file = temporary == nullptr ? -1 : dup(fileno(temporary));
    if (temporary != nullptr) fclose(temporary);
#endif
    if (file < 0 || pwrite(file, name, sizeof(name), 0) != static_cast<ssize_t>(sizeof(name))) return 304;  // OS error
    *descriptor = file;
    return kSuccess;
}

int host_memory::ImportShared(std::uint64_t *object, int descriptor, bool pool, unsigned long long flags) {
    char name[33] = {};
    if (object == nullptr) return kInvalidValue;
    if (pread(descriptor, name, sizeof(name), 0) != static_cast<ssize_t>(sizeof(name)) || strlen(name) != 32)
        return 400;  // not a handle exported through GVirtuS
    Call call("gvirtusImportHandle");
    call.Value<int>(pool);
    call.InOut(object, sizeof(*object));
    call.In(name, sizeof(name));
    call.Value(flags);
    call.Invoke();
    const int error = call.Status(kErrors);
    if (error == kSuccess && servers::Several()) servers::Own(reinterpret_cast<const void *>(*object));
    return error;
}
