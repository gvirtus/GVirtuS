#include <gvirtus/frontend/Call.h>

#include "Lanes.h"
#include <gvirtus/frontend/HostMemory.h>

#include <unistd.h>

#include <map>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <set>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;
using gvirtus::frontend::Frontend;
namespace servers = gvirtus::frontend::servers;

namespace {
const char *intern(const char *data, size_t length) {
    static auto *mutex = new std::mutex();
    static auto *strings = new std::set<std::string>();
    std::lock_guard<std::mutex> lock(*mutex);
    return strings->emplace(data, length).first->c_str();
}

constexpr size_t kText = ~size_t{0};  // pitch of a pending string

constexpr size_t kLargestNumber = 16;  // no CUDA type is larger
/** Bytes of a number of unknown type that can be read without crossing the page. */
size_t readable(const void *pointer) {
    const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    return std::min(kLargestNumber, page - reinterpret_cast<std::uintptr_t>(pointer) % page);
}

size_t padding(size_t position) { return (16 - position % 16) % 16; }

std::atomic<bool> listening{false};

bool synchronous() {
    static const bool value = [] {
        const char *text = getenv("GVIRTUS_SYNCHRONOUS");
        return text != nullptr && *text != '\0' && *text != '0';
    }();
    return value || listening;
}
}  // namespace

void Call::Listen() { listening = true; }

namespace {
/** Set by the first exchange of a handle meant for another process. */
std::atomic<bool> shares_with_processes{false};
}  // namespace

void Call::Refuse(const char *reason) {
    mRefused = true;
    Frontend::Warn(std::string(mFunction) + ": " + reason + " cannot be forwarded, the call was not executed");
}

void Call::Missing(const char *routine) {
    Frontend::Warn(std::string(routine) + ": not in the CUDA headers used to build this client, and not supported");
}

// ---------------------------------------------------------------------------
// The server of a request
// ---------------------------------------------------------------------------
void Call::Only(servers::Set set) {
    if (set == servers::kAll) return;
    const servers::Set left = mServers & set;
    if (left == 0) {
        if (!mRefused) Refuse("a handle or memory of a GPU of another server");
        return;
    }
    mServers = left;
    if (servers::Many(left)) return;
    // Also for the requests that this one may need before it is complete.
    const int previous = servers::Enter(servers::Only(left));
    if (!mRouted) mOuter = previous;
    mRouted = true;
}

void Call::BelongsAddress(const void *address) {
    AddressSpace::Range range;
    // Pinned memory as the device sees it: usually it has the address of the host, and only one server has it there.
    if (AddressSpace::Find(address, &range) && range.kind == AddressSpace::Kind::PinnedHost &&
        range.remote == range.base)
        return Only(servers::Set{1} << range.server);
    if (const int server = servers::OfAddress(address); server >= 0) Only(servers::Set{1} << server);
}
void Call::Belongs(const void *value) {
    const int server = servers::OfAddress(value);
    Only(server >= 0 ? servers::Set{1} << server : servers::Owners(value));
}
void Call::OnDevice(int device, int &number) {
    int server;
    if (servers::Locate(device, server, number))
        Only(servers::Set{1} << server);
    else if (device >= 0)  // not a device here, though it may be one for the server; the negative ones have a meaning
        number = std::numeric_limits<int>::max();
}
void Call::DeviceList(const int *devices, size_t count) {
    if (!servers::Several() || devices == nullptr) return In(devices, count * sizeof(*devices));
    std::vector<int> numbers(devices, devices + count);
    for (int &number : numbers) OnDevice(number, number);
    In(numbers.data(), count * sizeof(*devices));
}
void Call::LookInside(const void *structure, size_t size) {
    if (structure == nullptr || AddressSpace::IsDevice(structure)) return;
    for (size_t at = 0; at + sizeof(void *) <= size; at += sizeof(void *)) {
        void *value;
        memcpy(&value, static_cast<const char *>(structure) + at, sizeof(value));
        constexpr std::uintptr_t kSmallest = 1 << 16;  // less is a number
        if (reinterpret_cast<std::uintptr_t>(value) >= kSmallest) Belongs(value);
    }
}

bool Call::Choose() {
    if (!servers::Several()) return true;
    if (mRefused) return false;
    const int current = servers::Current();
    if (servers::Many(mServers) && (mServers >> current & 1) == 0) {
        Refuse("a handle that more than one server could have given");
        return false;
    }
    if (servers::Many(mServers)) Only(servers::Set{1} << current);
    for (const void *symbol : mSymbols)
        if (SymbolHook() != nullptr && symbol != nullptr) SymbolHook()(symbol);
    mSymbols.clear();
    mFrontend = Frontend::GetFrontend();
    return true;
}

void Call::Adopt() {
    for (int *device : mDevices)
        if (*device >= 0) *device = servers::Global(servers::Current(), *device);
    for (int *plan : mPlans) *plan |= servers::Current() << kPlanBits;
    for (const auto &[list, size] : mCreated)
        for (size_t i = 0; list != nullptr && i < size / sizeof(void *); i++)
            servers::Own(static_cast<const void *const *>(list)[i]);
}

bool Call::Direct(const void *pointer) {
    if (pointer == nullptr) {
        Tag(common::PointerTag::Null);
        return true;
    }
    AddressSpace::Range range;
    if (!AddressSpace::Find(pointer, &range)) return false;
    if (range.kind != AddressSpace::Kind::PinnedHost) {
        Opaque(pointer);
        return true;
    }
    if (range.remote == 0) return false;
    // For another server it is memory of the host like any other.
    if (servers::Several() && (!(mServers >> range.server & 1) ||
                               (servers::Many(mServers) && servers::Current() != range.server)))
        return false;
    Translations()++;
    Remote(range.remote + (reinterpret_cast<std::uintptr_t>(pointer) - range.base));
    return true;
}

bool Call::Placed(const void *pointer) {
    if (pointer != nullptr && !AddressSpace::Find(pointer)) {
        mUnplaced = pointer;
        return false;
    }
    Opaque(pointer);
    return true;
}

bool Call::OnHost(const void *pointer) {
    AddressSpace::Range range;
    return pointer != nullptr && (!AddressSpace::Find(pointer, &range) || range.kind == AddressSpace::Kind::PinnedHost);
}

bool Call::PlacedList(const void *const *arrays, std::int64_t count) {
    const bool pageable = arrays != nullptr && !AddressSpace::Find(arrays);
    if (pageable || (OnHost(arrays) && count > 0 && std::any_of(arrays, arrays + count, OnHost))) return false;
    Opaque(arrays);
    return true;
}

void Call::Include(const graph_memory::Links &links) {
    if (mRefused || links.empty()) return;
    if (mStreamOf == nullptr) return Refuse(kCapturing);
    if (mCapture == kNotAsked) {
        mStream = mStreamOf(mHandle);
        mCapture = graph_memory::Capturing(false, mStream, mCaptureId) ? kCaptured : kNotCaptured;
    }
    if (mCapture == kCaptured) return graph_memory::Keep(mCaptureId, links);
    for (const auto &link : links) link->Push();
    mShared.insert(mShared.end(), links.begin(), links.end());
}

void Call::Share(const void *source, std::int64_t start, size_t size, bool written, bool unsure) {
    if (mRefused) return;
    if (mStreamOf == nullptr) return Refuse(kCapturing);
    graph_memory::Links links;
    int error = 0;
    void *address = source == nullptr ? graph_memory::MakeWork(mUnplaced, size, links, error)
                                      : graph_memory::Make(source, size, written, links, error, true);
    if (error != 0) return Refuse(kCapturing);
    for (const auto &link : links) link->unsure = unsure;
    Include(links);
    Remote(reinterpret_cast<std::uintptr_t>(address) - static_cast<std::uintptr_t>(start));
}

void Call::ShareList(const void *list, std::vector<char> content) {
    if (mRefused) return;
    if (content.empty()) return Tag(common::PointerTag::Null);
    graph_memory::Links links;
    int error = 0;
    const void *address = graph_memory::MakeList(list, std::move(content), links, error);
    if (error != 0) return Refuse(kCapturing);
    for (const auto &link : links) link->Push();  // it does not change
    Include(links);
    Remote(reinterpret_cast<std::uintptr_t>(address));
}

void Call::Number(void *pointer, size_t size) {
    if (size == 0) return Unbounded(pointer, "a number of unknown type in host memory");
    if (!mNumbersOnDevice || pointer == nullptr) return InOut(pointer, size);
    if (!Placed(pointer)) Array(pointer, Line(size, 1));
}
void Call::Number(const void *pointer, size_t size) {
    if (!mNumbersOnDevice || pointer == nullptr) return size == 0 ? Scalar(pointer) : In(pointer, size);
    if (!Placed(pointer)) Array(pointer, Line(size == 0 ? readable(pointer) : size, 1));
}

void Call::Stage(const void *source, void *destination, Extent e, bool unsure) {
    if (!e.known) return Refuse("host memory of unknown size");
    if (e.rows > 1 && e.pitch == e.width) e.width *= e.rows, e.rows = 1;
    if (e.blocks > 1 && e.rows == 1 && e.stride == e.width) e.width *= e.blocks, e.blocks = 1;
    const size_t size = e.Span();
    if (!graph_memory::NoCapture())
        return Share(static_cast<const char *>(source) + e.start, e.start, size, destination != nullptr, unsure);
    Tag(common::PointerTag::Staged);
    Value<std::uint64_t>(size);
    Value<std::uint32_t>(common::kStagedSent | (destination != nullptr ? common::kStagedReturned : 0));
    Value<std::int64_t>(e.start);
    AppendContent(static_cast<const char *>(source) + e.start, size);
    if (destination == nullptr) return;
    ExpectResult(static_cast<char *>(destination) + e.start, size, e.width, size == 0 ? 0 : e.rows, e.pitch);
    mPending.back().stride = e.stride, mPending.back().blocks = e.blocks, mPending.back().unsure = unsure;
}

void Call::WorkArea(std::int64_t size) {
    if (size < 0) return Refuse("a work area of unknown size in host memory");
    if (!graph_memory::NoCapture()) return Share(nullptr, 0, size, false, false);
    Tag(common::PointerTag::Staged);
    Value<std::uint64_t>(size);
    Value<std::uint32_t>(0);
    Value<std::int64_t>(0);
}

bool Call::Peek(void *target, const void *address, size_t size) {
    AddressSpace::Range range;
    const bool known = AddressSpace::Find(address, &range);
    if (known && !graph_memory::NoCapture()) {
        if (range.kind == AddressSpace::Kind::Device) return false;
    } else if (known) {
        const servers::Scope scope(servers::Several() ? range.server : -1);
        Call wait("cudaDeviceSynchronize");
        if (!wait.Invoke() || wait.Status({801, 999, 999}) != 0) return false;
    }
    if (!known || range.kind != AddressSpace::Kind::Device) {
        memcpy(target, address, size);
        return true;
    }
    constexpr int kDeviceToHost = 2;
    Call copy("cudaMemcpy");
    copy.Out(target, size);
    copy.Opaque(address);
    copy.Value<size_t>(size);
    copy.Value<int>(kDeviceToHost);
    return copy.Invoke() && copy.Status({801, 999, 999}) == 0;
}

namespace {
const void *stream_of(const char *routine, const void *handle) {
    const void *stream = nullptr;
    Call call(routine);
    call.Value(handle);
    call.InOut(&stream, sizeof(stream));
    call.Invoke();
    return stream;
}
struct Modes {
    std::atomic<bool> used{false};
    std::mutex mutex;
    std::set<const void *> device;
};
Modes &modes() {
    static auto *value = new Modes();
    return *value;
}
}  // namespace
const void *gvirtus::frontend::streams::Itself(const void *stream) { return stream; }
const void *gvirtus::frontend::streams::Blas(const void *handle) { return stream_of("cublasGetStream_v2", handle); }
const void *gvirtus::frontend::streams::Sparse(const void *handle) { return stream_of("cusparseGetStream", handle); }
const void *gvirtus::frontend::streams::SolverDense(const void *handle) {
    return stream_of("cusolverDnGetStream", handle);
}
const void *gvirtus::frontend::streams::SolverSparse(const void *handle) {
    return stream_of("cusolverSpGetStream", handle);
}
const void *gvirtus::frontend::streams::Npp(const void *) {
    Call call("nppGetStream");
    call.Invoke();
    return call.Return<const void *>();
}
void gvirtus::frontend::PointerMode(const void *handle, bool device) {
    if (!device && !modes().used) return;
    std::lock_guard<std::mutex> lock(modes().mutex);
    if (device)
        modes().device.insert(handle), modes().used = true;
    else
        modes().device.erase(handle);
}
bool gvirtus::frontend::NumbersOnDevice(const void *handle) {
    if (!modes().used) return false;
    std::lock_guard<std::mutex> lock(modes().mutex);
    return modes().device.count(handle) != 0;
}

std::int64_t gvirtus::frontend::Entries(const int *offsets, std::int64_t rows) {
    if (offsets == nullptr || rows <= 0) return 0;
    if (!graph_memory::NoCapture()) return kUnknown;  // they could be others when the graph runs
    std::vector<int> content(rows + 1);
    if (!Call::Peek(content.data(), offsets, content.size() * sizeof(int))) return kUnknown;
    // The offsets of a result come from the call that counts its elements: if there was none, do not trust them.
    if (content[0] < 0 || content[0] > 1 || !std::is_sorted(content.begin(), content.end())) return kUnknown;
    return content.back() - content.front();
}

std::int64_t gvirtus::frontend::Total(const int *counts, std::int64_t n) {
    if (counts == nullptr || n <= 0) return 0;
    std::vector<int> content(n);
    if (!Call::Peek(content.data(), counts, content.size() * sizeof(int))) return kUnknown;
    for (const int c : content)
        if (c < 0) return kUnknown;
    return Sum(content.data(), n);
}

std::uint64_t Call::PinnedAddress(std::uint64_t address) {
    void *host = reinterpret_cast<void *>(address), *device = nullptr;
    AddressSpace::Range range;
    if (!AddressSpace::Find(host, &range)) return address;
    if (range.kind == AddressSpace::Kind::PinnedHost || range.flags == AddressSpace::kMirror) Translations()++;
    if (range.kind != AddressSpace::Kind::PinnedHost || range.remote == range.base) return address;
    return host_memory::DevicePointer(&device, host) == 0 ? reinterpret_cast<std::uint64_t>(device) : address;
}

std::unique_ptr<Call> Call::Bulk(const void *target, const void *source, size_t size, bool driver, bool per_thread,
                                 bool async, const void *stream) {
    constexpr size_t kLeast = 256 * 1024;
    static_assert(kLeast >= kDirectTransfer, "the content must be the end of the request");
    if (size < kDirectTransfer) return nullptr;
    // Results for memory that the device can access, but never saw.
    AddressSpace::Range block, alias;
    const int owner = std::max(servers::OfAddress(source), servers::OfAddress(target));
    const servers::Scope scope(owner >= 0 ? owner : servers::Of(stream));
    const bool shared = !shares_with_processes && graph_memory::NoCapture() && AddressSpace::IsDevice(source) &&
                        AddressSpace::Find(target, &block) && block.kind == AddressSpace::Kind::PinnedHost &&
                        block.remote != 0 && (!servers::Several() || block.server == servers::Current()) &&
                        !AddressSpace::FindRemote(source, &alias);
    if (shared) {
        const ManagedMemory::Receiving receiving(target, size);
        if (!receiving) return nullptr;
        // Not by lanes: who has them may be waiting for the lock that this holds.
        return Transfer(target, source, size, false, driver, per_thread, async, stream, false);
    }
    if (size < kLeast) return nullptr;
    auto on_host = [&](const void *address) {
        AddressSpace::Range range;
        return !AddressSpace::Find(address, &range) ||
               (range.kind == AddressSpace::Kind::PinnedHost &&
                (range.remote == 0 || (servers::Several() && range.server != servers::Current())));
    };
    const bool upload = on_host(source);
    if (upload == on_host(target)) return nullptr;
    const void *host = upload ? source : target;
    if (ManagedMemory::Overlaps(host, size)) return nullptr;

    return Transfer(target, source, size, upload, driver, per_thread, async, stream, graph_memory::NoCapture());
}

std::unique_ptr<Call> Call::Transfer(const void *target, const void *source, size_t size, bool upload, bool driver,
                                     bool per_thread, bool async, const void *stream, bool lanes) {
    const void *host = upload ? source : target;
    auto call = std::make_unique<Call>(upload ? "gvirtusMemcpyUpload" : "gvirtusMemcpyDownload");
    if (servers::Several()) call->Belongs(upload ? target : source), call->Belongs(stream);
    common::BulkCopy copy{};
    copy.device = DeviceAddress(reinterpret_cast<std::uint64_t>(upload ? target : source));
    copy.size = size;
    copy.stream = reinterpret_cast<std::uint64_t>(stream);
    copy.driver = driver, copy.per_thread = per_thread, copy.async = async;
    lanes::Turn turn;
    const bool by_lanes = lanes && lanes::Turn::Take(turn, size);
    if (by_lanes) copy.transfer = turn.transfer(), copy.part = turn.part();
    memcpy(call->Bytes(sizeof(copy)), &copy, sizeof(copy));
    if (call->mInput->GetBufferSize() != common::BulkCopy::kOffset + sizeof(copy))
        throw std::string("unexpected layout");
    if (by_lanes) {
        call->ByLanes(turn, static_cast<char *>(const_cast<void *>(host)), size, upload);
        call->Leave();
        return call;
    }
    if (upload)
        call->In(host, size);
    else
        call->ExpectResult(const_cast<void *>(host), size, size, 1);
    call->Post();
    call->Leave();
    return call;
}

void Call::ByLanes(lanes::Turn &turn, char *host, size_t size, bool upload) {
    if (!Choose()) return;
    const bool one_way = upload && !shares_with_processes && !synchronous();
    const unsigned long released = ManagedMemory::ReleaseToDevice();
    memcpy(mInput->Data(), &mResultSize, sizeof(mResultSize));
    bool good = mFrontend->Send(mRoutine, *mInput, mExternals, one_way);
    ManagedMemory::Recall(released);
    if (!good) return;
    size_t moved = 0;
    try {
        const auto start = std::chrono::steady_clock::now();
        moved = turn.Move(host, size, upload);
        Frontend::Count(moved, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), upload);
    } catch (const std::string &e) {
        mFrontend->Fail(mRoutine, e);
        mFrontend->Stream()->Close();  // the server must not wait for the parts that are missing
        if (one_way) mFrontend->Lost();
        return;
    }
    if (one_way) return;
    size_t payload = 0;
    good = mFrontend->ReceiveHeader(mRoutine, payload) && mFrontend->ReceivePayload(mRoutine, payload);
    if (!good) return;
    if (moved != size && mFrontend->GetExitCode() == 0)
        return mFrontend->Fail(mRoutine, "a part of the copy is missing");
    mDone = true;
    ManagedMemory::ReceiveFromDevice();
}

void Call::Scalar(const void *pointer, size_t) {
    if (Direct(pointer)) return;
    char value[kLargestNumber] = {};
    memcpy(value, pointer, readable(pointer));
    In(value, sizeof(value));
}

void Call::Result(void *pointer, size_t size) {
    if (Direct(pointer)) return;
    if (!graph_memory::NoCapture()) {
        mUnplaced = pointer;
        return Share(pointer, 0, size, true, false);
    }
    // Each thread has a block for its results, replaced by a larger one if necessary.
    struct Results {
        std::uint64_t address = 0;
        size_t size = 0, used = 0;
    };
    struct Blocks {
        Results of[servers::kLimit];
        ~Blocks() {
            for (int server = 0; server < servers::kLimit; server++) {
                if (of[server].address == 0) continue;
                const servers::Scope scope(server);
                Call call("cudaFreeHost");
                call.Remote(of[server].address);
                call.Invoke();
            }
        }
    };
    Results &block = ThreadOwned<Blocks, Blocks>().of[servers::Current()];
    constexpr size_t kAlignment = 64;
    if (mResults.empty()) block.used = 0;
    if (block.used + size > block.size) {
        const size_t capacity = std::max(block.size * 2, (size / 4096 + 1) * 4096);
        void *address = nullptr;
        Call call("gvirtusHostLink");
        call.InOut(&address, sizeof(address));
        call.Value<std::uint64_t>(capacity);
        call.Invoke();
        if (call.Status({1, 1, 1}) != 0) return Refuse("a result in host memory");
        // The previous one may still hold results of this call: it stays as long as the session.
        block.address = reinterpret_cast<std::uint64_t>(address), block.size = capacity, block.used = 0;
    }
    Remote(block.address + block.used);
    mResults.push_back({pointer, block.address + block.used, size});
    block.used += (size + kAlignment - 1) / kAlignment * kAlignment;
}

void Call::FetchResults() {
    const servers::Scope scope(servers::Several() ? servers::Current() : -1);  // of this call
    Call call("gvirtusHostResults");
    call.Value<std::uint64_t>(mResults.size());
    for (const Staged &result : mResults) {
        call.Value(result.address);
        call.Value<std::uint64_t>(result.size);
        call.Out(result.destination, result.size);
    }
    call.Invoke();
}

void Call::AppendContent(const void *pointer, size_t size) {
    if (size >= kDirectTransfer && !ManagedMemory::Overlaps(pointer, size)) {
        mInput->AppendAligned(0, mShift);
        mExternals.push_back({mInput->GetBufferSize(), pointer, size});
        mShift += size;
        return;
    }
    memcpy(mInput->AppendAligned(size, mShift), pointer, size);
}

void Call::OutString(const char **pointer) {
    if (pointer == nullptr) return Tag(common::PointerTag::Null);
    Tag(common::PointerTag::OutString);
    mPending.push_back({pointer, 0, 0, 0, kText, false});
    mResultSize += kStringReserve + 32;
}

void Call::Strings(const char *const *strings, size_t count) {
    if (strings == nullptr) return Tag(common::PointerTag::Null);
    Tag(common::PointerTag::Strings);
    Value<std::uint64_t>(count);
    for (size_t i = 0; i < count; i++) {
        const size_t size = strlen(strings[i]) + 1;
        Value<std::uint64_t>(size);
        memcpy(mInput->AppendAligned(size, mShift), strings[i], size);
    }
}

void Call::Post() {
    if (mRefused) return;
    // Another process that shares memory or events with this one learns by other
    // means that a call returned: the call must have been executed by then.
    const bool visible = shares_with_processes && strstr(mRoutine, "aunch") == nullptr;
    // During a capture the program learns at once which functions could not be a part of the graph.
    const bool captured = mStreamOf != nullptr && !graph_memory::NoCapture();
    // What a synchronous copy or cudaMemset() writes into pinned memory can be read at once, also where no page fault
    // asks for it: see ManagedMemory::Attach().
    const bool awaited = mTranslations != Translations() && ManagedMemory::Compares() &&
                         strstr(mRoutine, "Async") == nullptr &&
                         (strstr(mRoutine, "cpy") != nullptr || strstr(mRoutine, "emset") != nullptr);
    if (!mPending.empty() || captured || visible || awaited || synchronous()) {
        Invoke();
        return;
    }
    if (!Choose()) return;
    const unsigned long released = ManagedMemory::ReleaseToDevice();
    memcpy(mInput->Data(), &mResultSize, sizeof(mResultSize));
    mFrontend->Send(mRoutine, *mInput, mExternals, true);
    ManagedMemory::Recall(released);
}

unsigned &Call::Translations() {
    static thread_local unsigned count = 0;
    return count;
}

size_t &Call::Depth() {
    static thread_local size_t depth = 0;
    return depth;
}

gvirtus::communicators::Buffer *Call::Acquire(Frontend *frontend) {
    const size_t depth = Depth()++;
    if (depth == 0) {
        frontend->Prepare();
        return frontend->GetInputBuffer();
    }
    struct Nested;
    auto &nested = ThreadOwned<Nested, std::vector<std::unique_ptr<communicators::Buffer>>>();
    while (nested.size() < depth) nested.push_back(std::make_unique<communicators::Buffer>());
    nested[depth - 1]->Reset();
    return nested[depth - 1].get();
}

bool Call::Invoke() {
    if (!shares_with_processes && (strstr(mRoutine, "Ipc") != nullptr || strstr(mRoutine, "portHandle") != nullptr))
        shares_with_processes = true;
    if (!Exchange()) return false;
    if (!mShared.empty() && mFrontend->GetExitCode() == 0) {
        Call wait("cudaStreamSynchronize");
        wait.Value(mStream);
        if (!wait.Invoke() || wait.Status({801, 999, 999}) != 0) return false;
        for (const auto &link : mShared) link->Pull();
    }
    // Calls after which the program may look at what the device wrote.
    static const char *const waits[] = {"Synchronize", "Query", "cpy", "emset", "Wait"};
    for (const char *name : waits)
        if (strstr(mRoutine, name) != nullptr) {
            ManagedMemory::ReceiveFromDevice();
            break;
        }
    return true;
}

bool Call::Exchange() {
    if (mRefused || !Choose()) return false;
    const struct Recall {
        unsigned long released;
        ~Recall() { ManagedMemory::Recall(released); }
    } recall{ManagedMemory::ReleaseToDevice(strstr(mRoutine, "Synchronize") || strstr(mRoutine, "Query"))};
    memcpy(mInput->Data(), &mResultSize, sizeof(mResultSize));
    size_t payload = 0;
    if (!mFrontend->Send(mRoutine, *mInput, mExternals, false) || !mFrontend->ReceiveHeader(mRoutine, payload))
        return false;
    const int code = mFrontend->GetExitCode();
    if (code == common::kUnknownRoutine || code == common::kHandlerFailure) {
        mFrontend->ReceivePayload(mRoutine, payload);
        return false;
    }

    // The positive codes of NPP are warnings: the results are there.
    const bool failed = code != 0 && !(code > 0 && strncmp(mRoutine, "npp", 3) == 0);
    if (!failed && mPending.size() == 1 && !mPending[0].unsure && mPending[0].count == nullptr && payload >= kDirectTransfer &&
        mPending[0].rows == 1 && mPending[0].blocks == 1 &&
        mPending[0].size + padding(mPending[0].size) >= payload && mPending[0].size <= payload &&
        !ManagedMemory::Overlaps(mPending[0].destination, mPending[0].size)) {
        // Bulk result: straight from the transport to the caller.
        try {
            mFrontend->Stream()->ReadExact(static_cast<char *>(mPending[0].destination), mPending[0].size);
        } catch (const std::string &e) {
            mFrontend->Fail(mRoutine, e);
            return false;
        }
        mDone = true;
        if (servers::Several()) Adopt();
        return mFrontend->ReceivePayload(mRoutine, payload - mPending[0].size);
    }

    if (!mFrontend->ReceivePayload(mRoutine, payload)) return false;
    mDone = true;
    communicators::Buffer *output = mFrontend->GetOutputBuffer();
    try {
        for (Pending &pending : mPending) {
            if (pending.pitch == kText) continue;
            const char *source = output->ConsumeAligned(pending.size);
            if (failed && pending.only_written) continue;
            pending.source = source;
            if (pending.count != nullptr) continue;
            if (pending.text) {
                memcpy(pending.destination, source, std::min(strnlen(source, pending.size) + 1, pending.size));
                continue;
            }
            if (pending.unsure && memcmp(pending.destination, source, pending.size) == 0) continue;
            for (size_t block = 0; block < pending.blocks; block++)
                for (size_t row = 0; row < pending.rows; row++) {
                    const size_t offset = block * pending.stride + row * pending.pitch;
                    memcpy(static_cast<char *>(pending.destination) + offset, source + offset, pending.width);
                }
        }
        for (const Pending &pending : mPending) {  // the counts have arrived
            if (pending.count == nullptr || pending.source == nullptr) continue;
            const std::int64_t count = pending.wide ? *static_cast<const std::int64_t *>(pending.count)
                                                    : *static_cast<const std::int32_t *>(pending.count);
            const size_t valid = count < 0 ? 0 : std::min(static_cast<size_t>(count), pending.rows);
            memcpy(pending.destination, pending.source, valid * pending.width);
        }
        if (servers::Several() && !failed) Adopt();
        for (const auto &kept : mKept) memcpy(kept.first, &kept.second, sizeof(kept.second));
        for (const Pending &pending : mPending)
            if (pending.pitch == kText) *static_cast<const char **>(pending.destination) = ReturnString();
    } catch (const std::string &e) {
        mFrontend->Fail(mRoutine, e);
        mDone = false;
        return false;
    }
    return true;
}

const char *Call::ReturnString() {
    if (!mDone) return "GVirtuS: no answer from the backend";
    const auto size = Return<std::uint64_t>();
    if (size == 0) return nullptr;
    return intern(mFrontend->GetOutputBuffer()->ConsumeAligned(size), size - 1);
}

void (*&Call::SymbolHook())(const void *) {
    static void (*hook)(const void *) = nullptr;
    return hook;
}

void gvirtus::frontend::AdoptDeviceMemory(const void *address) {
    if (address == nullptr || AddressSpace::Find(address)) return;
    std::uint64_t base = 0, size = 0;
    Call call("cuMemGetAddressRange_v2");
    call.InOut(&base, sizeof(base));
    call.InOut(&size, sizeof(size));
    call.Value(reinterpret_cast<std::uint64_t>(address));
    if (!call.Invoke() || call.Status({801, 999, 999}) != 0 || base == 0) {
        base = reinterpret_cast<std::uint64_t>(address);
        size = 1;
    }
    AddressSpace::Add(reinterpret_cast<const void *>(base), size, AddressSpace::Kind::Device);
}

int gvirtus::frontend::AllocateDevice(void **pointer, size_t size, const std::function<int(void **)> &allocate,
                                      const std::function<void(void *)> &release) {
    if (pointer == nullptr) return allocate(pointer);
    constexpr size_t kAttempts = 8;
    constexpr size_t kPool = size_t{4} << 20;  // small blocks are near each other: all those of a pool may be unusable
    constexpr int kNoMemory = 2;               // for the runtime and for the driver
    std::vector<void *> unusable;
    const auto enough = [&] {
        return unusable.size() >= kAttempts && unusable.size() * std::max<size_t>(size, 256) >= kPool;
    };
    int error;
    for (;;) {
        error = allocate(pointer);
        if (error != 0 || *pointer == nullptr || AddressSpace::AddDevice(*pointer, size)) break;
        unusable.push_back(*pointer);
        if (enough()) {
            // With an address that is also of the client, the program would read and write the wrong memory.
            Frontend::Warn("the server has device memory only at addresses that this process uses for its own memory");
            *pointer = nullptr;
            error = kNoMemory;
            break;
        }
    }
    for (void *address : unusable) release(address);
    return error;
}

void gvirtus::frontend::AdoptManagedMemory(void *address, size_t size) {
    if (address == nullptr || size == 0 || AddressSpace::Find(address)) return;
    host_memory::EnableCoherence();
    if (ManagedMemory::Map(address, size, true)) {
        AddressSpace::Add(address, size, AddressSpace::Kind::Managed);
        return;
    }
    Frontend::Warn("the address of a managed variable is in use by the client: only the device can access it");
    AddressSpace::Add(address, size, AddressSpace::Kind::Device);
}

gvirtus::frontend::ReleasedMemory::ReleasedMemory(const void *address) {
    if (address == nullptr || !AddressSpace::Find(address, &mRange) ||
        mRange.base != reinterpret_cast<std::uintptr_t>(address) || mRange.kind == AddressSpace::Kind::PinnedHost)
        return;
    const bool managed = mRange.kind == AddressSpace::Kind::Managed;
    if (managed) ManagedMemory::ReleaseToDevice();  // the server has the content, should it come back
    mKnown = AddressSpace::Remove(address, &mRange);
    if (mKnown && managed) ManagedMemory::Unmap(const_cast<void *>(address));
}
void gvirtus::frontend::ReleasedMemory::Restore() {
    if (!mKnown) return;
    mKnown = false;
    if (mRange.kind == AddressSpace::Kind::Managed &&
        !ManagedMemory::Map(reinterpret_cast<void *>(mRange.base), mRange.size, true))
        mRange.kind = AddressSpace::Kind::Device;
    AddressSpace::Restore(mRange);
}

int &Call::LastRuntimeError() {
    static thread_local int error = 0;
    return error;
}

int Call::DriverStatus(const ErrorCodes &codes) {
    int status = Status(codes);
    const int deferred = mFrontend->TakeDeferredError();
    if (status == 0 && deferred != 0) {
        const bool foreign = deferred < 0 || deferred >= common::kForeignError;
        if (foreign) Frontend::Warn("an earlier asynchronous library call failed, see the log of the backend");
        status = foreign ? codes.internal : deferred;
    }
    return status;
}

int Call::RuntimeStatus(const ErrorCodes &codes) {
    constexpr int kNotReady = 600;
    const int status = DriverStatus(codes);
    if (status != 0 && status != kNotReady) LastRuntimeError() = status;
    return status;
}

size_t gvirtus::frontend::DataTypeSize(int type) {
    switch (type) {
        case 0: return 4;    // R_32F
        case 1: return 8;    // R_64F
        case 2: return 2;    // R_16F
        case 3: return 1;    // R_8I
        case 4: return 8;    // C_32F
        case 5: return 16;   // C_64F
        case 6: return 4;    // C_16F
        case 7: return 2;    // C_8I
        case 8: return 1;    // R_8U
        case 9: return 2;    // C_8U
        case 10: return 4;   // R_32I
        case 11: return 8;   // C_32I
        case 12: return 4;   // R_32U
        case 13: return 8;   // C_32U
        case 14: return 2;   // R_16BF
        case 15: return 4;   // C_16BF
        default: return 16;
    }
}

size_t gvirtus::frontend::NppTypeSize(int type) {
    static const size_t sizes[] = {1, 1, 2, 2, 4, 4, 8, 8, 2, 4, 8};  // as NppDataType: integers, then real numbers
    return type >= 0 && type < 11 ? sizes[type] : 0;
}

size_t gvirtus::frontend::CudnnTypeSize(int type) {
    switch (type) {
        case 0:              // HANDLE
        case 3:              // INT64
        case 5:              // DOUBLE
        case 6:              // VOID_PTR
        case 15: return 8;   // BACKEND_DESCRIPTOR
        case 2:              // BOOLEAN
        case 24: return 1;   // CHAR
        case 26: return 16;  // FRACTION
        default: return 4;   // FLOAT, INT32 and the enumerations
    }
}

std::atomic<size_t> &Call::HostWorkspace() {
    static std::atomic<size_t> size{0};
    return size;
}

Call::Factors &Call::FactorsOf(const void *info) {
    static std::mutex mutex;
    static auto *factors = new std::map<const void *, Factors>();  // references stay valid
    std::lock_guard<std::mutex> lock(mutex);
    return (*factors)[info];
}

/** Features that need the host and the device to share memory physically. */
void gvirtus::frontend::HideSharedMemory(int *value, int attribute) {
    switch (attribute) {  // the numbers are the same in the runtime and in the driver
        case 86:   // host native atomics
        case 88:   // access to pageable memory
        case 89:   // concurrent access to managed memory
        case 100:  // use of the page tables of the host
        case 101:  // direct access to managed memory from the host
            if (value != nullptr) *value = 0;
            break;
        default: break;
    }
}
