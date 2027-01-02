#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/Frontend.h>
#include <gvirtus/frontend/Servers.h>
#include <gvirtus/frontend/Threads.h>

#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>

using gvirtus::communicators::Communicator;

namespace gvirtus::frontend::servers {
std::atomic<bool> several{false};

namespace {
static_assert(kLimit == common::kServersLimit && kLimit <= 8 * sizeof(Set), "a set of servers is a word");

/** Never destroyed, as the rest of the state of the client. */
struct State {
    std::shared_mutex mutex;
    std::vector<Place> places{Place{}};
    std::vector<std::pair<int, int>> devices;
    int first = 0;  // the server of device 0
    std::unordered_map<const void *, Set> owners;
    std::atomic<Set> used{0};
    std::atomic<int> version{0};
};
State &state() {
    static auto *instance = new State();
    return *instance;
}

thread_local int routed = -1;  // -1: the one of the selected device
thread_local int selected = -1;
thread_local int selected_version = 0;  // after a fork() the devices can be others
}  // namespace

void Configure(std::vector<Place> others, std::vector<std::pair<int, int>> devices) {
    State &s = state();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    s.places.assign(1, Place{});
    s.places.insert(s.places.end(), others.begin(), others.end());
    s.devices = std::move(devices);
    s.first = s.devices.empty() ? 0 : s.devices.front().first;
    s.owners.clear();
    s.used = 0;
    s.version++;
    several.store(!others.empty(), std::memory_order_release);
}
const Place &PlaceOf(int server) { return state().places.at(server); }
int Number() { return static_cast<int>(state().places.size()); }
bool Discover() {
    Frontend::GetFrontend();
    return Several();
}

int Current() {
    if (!Several()) return 0;
    if (routed >= 0) return routed;
    State &s = state();
    return selected >= 0 && selected_version == s.version ? selected : s.first;
}
void Select(int server) {
    selected = server;
    selected_version = state().version;
}
/** The servers of the contexts under the current one. */
std::vector<int> &below() {
    struct Below;
    return ThreadOwned<Below, std::vector<int>>();
}
void Pushed() {
    if (!Several()) return;
    const int target = Current(), request = routed;
    routed = -1;
    below().push_back(Current());  // the one of the selected device
    routed = request;
    Select(target);
}
void Popped() {
    if (!Several() || below().empty()) return;
    Select(below().back());
    below().pop_back();
}
int Enter(int server) {
    const int previous = routed;
    if (server >= 0) routed = server;
    return previous;
}
void Leave(int previous) { routed = previous; }
Scope::Scope(int server) : mPrevious(Enter(server)) {}
Scope::~Scope() { Leave(mPrevious); }

size_t Devices() { return state().devices.size(); }
bool Locate(int device, int &server, int &number) {
    const State &s = state();
    if (device < 0 || static_cast<size_t>(device) >= s.devices.size()) return false;
    server = s.devices[device].first, number = s.devices[device].second;
    return true;
}
int Global(int server, int number) {
    const State &s = state();
    for (size_t i = 0; i < s.devices.size(); i++)
        if (s.devices[i].first == server && s.devices[i].second == number) return static_cast<int>(i);
    return -1;
}

void GlobalAttribute(void *value, size_t size, int attribute) {
    // Preferred location, devices with access, last prefetch, and the numbers of two of these places.
    if (!Several() || value == nullptr ||
        (attribute != 2 && attribute != 3 && attribute != 4 && attribute != 6 && attribute != 8))
        return;
    for (size_t i = 0; i < size / sizeof(int); i++) GlobalHere(static_cast<int *>(value) + i);
}
bool DifferentServers(int device, int other) {
    int a, b, number;
    return Several() && Locate(device, a, number) && Locate(other, b, number) && a != b;
}
bool ApartFromStream(const void *stream, const void *event) {
    if (!Several()) return false;
    const int server = Of(stream) >= 0 ? Of(stream) : Current();
    return (Owners(event) >> server & 1) == 0;
}

namespace {
std::vector<int> with_devices() {
    std::vector<int> list;
    for (const auto &device : state().devices)
        if (std::find(list.begin(), list.end(), device.first) == list.end()) list.push_back(device.first);
    return list;
}
}  // namespace
int Everywhere(const std::function<int()> &call) {
    if (!Discover()) return call();
    for (const int server : with_devices()) {
        const Scope scope(server);
        if (const int error = call(); error != 0) return error;
    }
    return 0;
}
int Search(const std::function<int()> &call, int ambiguous) {
    if (!Discover()) return call();
    int found = -1, last = -1, error = 0;
    for (const int server : with_devices()) {
        const Scope scope(server);
        last = server;
        if (const int result = call(); result != 0) {
            error = result;
        } else if (found >= 0) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true))
                Frontend::Warn("two machines have a GPU with the same address on the bus: use the number, or the UUID");
            return ambiguous;
        } else {
            found = server;
        }
    }
    if (found < 0 || found == last) return found < 0 ? error : 0;
    const Scope scope(found);  // the others have overwritten the answer
    return call();
}

void Own(const void *handle) {
    if (handle == nullptr) return;
    State &s = state();
    const Set self = Set{1} << Current();
    std::unique_lock<std::shared_mutex> lock(s.mutex);
    // Two servers can give the same value: then the other arguments, or the selected device, have to tell.
    s.owners[handle] |= self;
}
Set Owners(const void *handle) {
    if (handle == nullptr) return kAll;
    State &s = state();
    std::shared_lock<std::shared_mutex> lock(s.mutex);
    const auto i = s.owners.find(handle);
    return i == s.owners.end() ? kAll : i->second;
}
int Only(Set set) {
    int server = 0;
    while (server + 1 < kLimit && (set >> server & 1) == 0) server++;
    return server;
}
int OfAddress(const void *address) {
    AddressSpace::Range range;
    if (!Several() || address == nullptr || !AddressSpace::Find(address, &range) ||
        range.kind == AddressSpace::Kind::PinnedHost)
        return -1;
    return range.server;
}
int Of(const void *value) {
    if (!Several() || value == nullptr) return -1;
    if (const int server = OfAddress(value); server >= 0) return server;
    const Set owners = Owners(value);
    if (owners == kAll) return -1;
    return Many(owners) && (owners >> Current() & 1) != 0 ? Current() : Only(owners);
}
bool Apart(const void *a, const void *b) {
    if (!Several()) return false;
    const auto set = [](const void *value) {
        const int server = OfAddress(value);
        return server >= 0 ? Set{1} << server : Owners(value);
    };
    return (set(a) & set(b)) == 0;
}

bool ApartFromCopy(const void *stream, const void *target, const void *source) {
    // During a capture the program would lose its graph, if somebody waited: there the copy is refused.
    return Several() && graph_memory::NoCapture() && (Apart(stream, target) || Apart(stream, source));
}

void Used(int server) { state().used |= Set{1} << server; }
void ForEach(const std::function<void()> &each) {
    if (!Several()) return each();
    const Set used = state().used;
    for (int server = 0; server < Number(); server++)
        if ((used >> server & 1) != 0) {
            const Scope scope(server);
            each();
        }
}

// ---------------------------------------------------------------------------
// Copies from a server to another
// ---------------------------------------------------------------------------
bool Between(const void *target, const void *source) {
    if (!Several()) return false;
    const int to = OfAddress(target), from = OfAddress(source);
    return to >= 0 && from >= 0 && to != from;
}

namespace {
constexpr ErrorCodes kErrors{801, 999, 999};
constexpr int kHostToDevice = 1, kDeviceToHost = 2;
constexpr size_t kPiece = size_t{1} << 20;
constexpr size_t kPieces = 16;       // of which several are in the cache
constexpr size_t kParallel = kPiece;  // below this a thread costs more than it saves

/** What has been received and not yet sent. */
class Pipe {
 public:
    explicit Pipe(size_t size) : mSize(size), mData(std::min(size, kPiece * kPieces)) {}
    /** Called by the thread that receives. */
    void Fill(Communicator &from) {
        for (size_t at = 0; at < mSize;) {
            const size_t count = std::min({kPiece, mSize - at, mData.size() - at % mData.size()});
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mChanged.wait(lock, [&] { return mStopped || at + count - mSent <= mData.size(); });
                if (mStopped) throw std::string("the other half of a copy between two servers failed");
            }
            from.ReadExact(mData.data() + at % mData.size(), count);
            at += count;
            std::lock_guard<std::mutex> lock(mMutex);
            mReceived = at;
            mChanged.notify_all();
        }
    }
    void Empty(Communicator &to) {
        for (size_t at = 0; at < mSize;) {
            size_t count;
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mChanged.wait(lock, [&] { return mStopped || mReceived > at; });
                if (mStopped) throw std::string("the other half of a copy between two servers failed");
                count = std::min({kPiece, mReceived - at, mData.size() - at % mData.size()});
            }
            to.Write(mData.data() + at % mData.size(), count);
            at += count;
            std::lock_guard<std::mutex> lock(mMutex);
            mSent = at;
            mChanged.notify_all();
        }
    }
    void Stop() {
        std::lock_guard<std::mutex> lock(mMutex);
        mStopped = true;
        mChanged.notify_all();
    }

 private:
    const size_t mSize;
    std::vector<char> mData;
    std::mutex mMutex;
    std::condition_variable mChanged;
    size_t mReceived = 0, mSent = 0;
    bool mStopped = false;
};

/** One request to each server, whose content flows from one to the other. */
int stream(void *target, const void *source, size_t size) {
    common::BulkCopy copy{};
    copy.size = size;
    copy.per_thread = 1;  // the order was settled before: wait for nothing else
    Frontend *from, *to;
    {
        const Scope scope(OfAddress(source));
        from = Frontend::GetFrontend();
    }
    {
        const Scope scope(OfAddress(target));
        to = Frontend::GetFrontend();
    }
    const auto encode = [&](communicators::Buffer &buffer, const void *device) {
        copy.device = reinterpret_cast<std::uint64_t>(device);
        buffer.Add<std::uint64_t>(0);
        memcpy(buffer.AppendAligned(sizeof(copy)), &copy, sizeof(copy));
        if (buffer.GetBufferSize() != common::BulkCopy::kOffset + sizeof(copy)) throw std::string("unexpected layout");
    };
    constexpr const char *kDown = "gvirtusMemcpyDownload", *kUp = "gvirtusMemcpyUpload";
    communicators::Buffer down, up;
    encode(down, source);
    encode(up, target);
    size_t payload = 0;
    if (!from->Send(kDown, down, {}, false) || !from->ReceiveHeader(kDown, payload)) return kErrors.unavailable;
    if (from->GetExitCode() != 0) {
        const int code = from->GetExitCode();
        from->ReceivePayload(kDown, payload);
        return code > 0 ? code : kErrors.internal;
    }
    if (payload != size) {
        from->Fail(kDown, "unexpected reply");
        return kErrors.internal;
    }

    Pipe pipe(size);
    std::string error;
    const NotCancelled whole;
    std::thread receiver = HelperThread([&] {
        const ManagedMemory::Transport transport;
        try {
            pipe.Fill(*from->Stream());
        } catch (const std::string &e) {
            error = e;
            pipe.Stop();
        }
    });
    const Frontend::Content content{size, [&](Communicator &stream) { pipe.Empty(stream); }};
    const bool sent = to->Send(kUp, up, {}, true, &content);
    if (!sent) pipe.Stop();
    receiver.join();
    if (!error.empty()) from->Fail(kDown, error);
    return sent && error.empty() ? 0 : kErrors.unavailable;
}

int wait_for_owner(const void *address) {
    Call call("gvirtusSynchronizeOwner");
    call.Opaque(address);
    call.Invoke();
    return call.Status(kErrors);
}

/** Through a buffer that holds everything, one half after the other. */
int by_turns(char *target, const char *source, const Rows &rows) {
    const size_t at_once = std::max<size_t>(1, (size_t{16} << 20) / std::max<size_t>(1, rows.width));
    std::vector<char> buffer(rows.width * std::min(at_once, rows.count));
    for (size_t row = 0; row < rows.count; row += at_once) {
        const size_t count = std::min(at_once, rows.count - row);
        for (const bool up : {false, true}) {
            Call call(rows.count == 1 ? "cudaMemcpy_ptds" : "cudaMemcpy2D_ptds");
            const size_t size = rows.width * count;
            if (up)
                call.Opaque(target + row * rows.target_pitch);
            else
                call.Out(buffer.data(), size);
            if (rows.count != 1) call.Value<size_t>(up ? rows.target_pitch : rows.width);
            if (up)
                call.In(buffer.data(), size);
            else
                call.Opaque(source + row * rows.source_pitch);
            if (rows.count != 1) call.Value<size_t>(up ? rows.width : rows.source_pitch);
            call.Value<size_t>(rows.width);
            if (rows.count != 1) call.Value<size_t>(count);
            call.Value<int>(up ? kHostToDevice : kDeviceToHost);
            up ? call.Post() : static_cast<void>(call.Invoke());
            if (const int error = call.Status(kErrors); error != 0) return error;
        }
    }
    return 0;
}
}  // namespace

int Copy(void *target, const void *source, const Rows &given, bool everything) {
    if (given.width == 0 || given.count == 0) return 0;
    if (!graph_memory::NoCapture()) {
        Frontend::Warn("a copy between GPUs of different servers cannot be a part of a graph: not executed");
        return kErrors.unsupported;
    }
    // Managed memory and pinned memory that the host has changed.
    ManagedMemory::ReleaseToDevice();
    if (everything)
        for (const void *address : {source, static_cast<const void *>(target)})
            if (const int error = wait_for_owner(address); error != 0) return error;
    Rows rows = given;
    if (rows.count > 1 && rows.width == rows.target_pitch && rows.width == rows.source_pitch)
        rows = {rows.width * rows.count, 1, 0, 0};
    if (rows.count == 1 && rows.width >= kParallel) return stream(target, source, rows.width);
    return by_turns(static_cast<char *>(target), static_cast<const char *>(source), rows);
}

int Copy(void *target, const void *source, const Rows &rows, size_t slices, size_t target_slice, size_t source_slice,
         bool everything) {
    for (size_t i = 0; i < slices; i++) {
        const int error = Copy(static_cast<char *>(target) + i * target_slice,
                               static_cast<const char *>(source) + i * source_slice, rows, everything && i == 0);
        if (error != 0) return error;
    }
    return 0;
}
}  // namespace gvirtus::frontend::servers
