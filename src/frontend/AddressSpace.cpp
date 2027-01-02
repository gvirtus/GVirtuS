#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>
#include <gvirtus/frontend/Servers.h>
#include <gvirtus/frontend/Threads.h>

#include <fcntl.h>
#include <signal.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <shared_mutex>
#include <thread>
#include <utility>
#include <vector>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;
namespace servers = gvirtus::frontend::servers;

namespace {
// Leaked on purpose: used from exit handlers.
std::shared_mutex &ranges_mutex() {
    static auto *mutex = new std::shared_mutex();
    return *mutex;
}
std::atomic<int> pinned_count{0};
bool reserve_device(std::uintptr_t base, size_t size, bool warn);
// Addresses of device memory reserved in this process: see reserve_device().
std::mutex &reserved_mutex() {
    static auto *mutex = new std::mutex();
    return *mutex;
}
std::map<std::uintptr_t, std::uintptr_t> &reserved() {  // first page -> page after, disjoint
    static auto *map = new std::map<std::uintptr_t, std::uintptr_t>();
    return *map;
}

std::map<std::uintptr_t, AddressSpace::Range> &ranges() {
    static auto *map = new std::map<std::uintptr_t, AddressSpace::Range>();
    return *map;
}

enum class State {
    Clean,   // both copies are equal, readable here
    Dirty,   // written here
    Device,  // the backend copy is the current one, inaccessible here
};
struct Block {
    void *host;
    void *remote;
    size_t size;
};
using Clock = std::chrono::steady_clock;
struct Region {  // whole pages: protection cannot be finer
    size_t mapped;
    State state;
    bool owned;  // mapped by Map(): managed memory, the rest is pinned
    std::vector<Block> blocks;
    std::vector<std::vector<char>> twins{};  // blocks as received, to find what the host changed
    bool fresh = false;                      // the backend never had a content
    Clock::time_point since{};               // pinned: when the host got access
    Clock::duration lease{};                 // pinned: for how long
};
std::recursive_mutex &regions_mutex() {
    static auto *mutex = new std::recursive_mutex();
    return *mutex;
}
std::map<std::uintptr_t, Region> &regions() {
    static auto *map = new std::map<std::uintptr_t, Region>();
    return *map;
}
/** The regions that the host can access: programs may have thousands of the others. */
std::set<std::uintptr_t> &accessible() {
    static auto *set = new std::set<std::uintptr_t>();
    return *set;
}
/**
 * Memory for single objects in pages that hold nothing else, so that to look for an address never depends on the state
 * of the heap of the program.
 */
template <class T>
struct OwnPages {
    using value_type = T;
    union Cell {
        Cell *next;
        alignas(T) char object[sizeof(T)];
    };
    inline static Cell *unused = nullptr;

    OwnPages() = default;
    template <class U>
    OwnPages(const OwnPages<U> &) {}
    T *allocate(size_t) {
        if (unused == nullptr) {
            constexpr size_t kSize = size_t{1} << 16;
            void *pages = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (pages == MAP_FAILED) throw std::bad_alloc();
            for (size_t i = 0; i < kSize / sizeof(Cell); i++)
                deallocate(reinterpret_cast<T *>(static_cast<Cell *>(pages) + i), 1);
        }
        Cell *cell = unused;
        unused = cell->next;
        return reinterpret_cast<T *>(cell);
    }
    void deallocate(T *object, size_t) {
        Cell *cell = reinterpret_cast<Cell *>(object);
        cell->next = unused;
        unused = cell;
    }
    template <class U>
    bool operator==(const OwnPages<U> &) const {
        return true;
    }
    template <class U>
    bool operator!=(const OwnPages<U> &) const {
        return false;
    }
};
/**
 * The addresses that the regions cover, with a lock of their own that is never held while waiting. Any thread of the
 * process may ask whether its buffer is shared, those of the network libraries included, which must not wait for a
 * transfer that waits for them.
 */
struct Extents {
    std::mutex mutex;
    std::map<std::uintptr_t, std::uintptr_t, std::less<>, OwnPages<std::pair<const std::uintptr_t, std::uintptr_t>>>
        map;  // first and last, which do not overlap
    std::atomic<size_t> count{0};

    void Add(std::uintptr_t first, std::uintptr_t last) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = map.lower_bound(last); it != map.begin();) {
            --it;
            if (it->second <= first) break;
            first = std::min(first, it->first);
            last = std::max(last, it->second);
            it = map.erase(it);
        }
        map[first] = last;
        count = map.size();
    }
    void Remove(std::uintptr_t first, std::uintptr_t last) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = map.lower_bound(last); it != map.begin();) {
            --it;
            const auto [start, end] = *it;
            if (end <= first) break;
            map.erase(it);
            if (start < first) map[start] = first;
            if (end > last) map[last] = end;
            it = map.lower_bound(start);
        }
        count = map.size();
    }
    bool Overlap(std::uintptr_t first, std::uintptr_t last) {
        if (count == 0) return false;
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = map.lower_bound(last);
        return it != map.begin() && std::prev(it)->second > first;
    }
};
Extents &extents() {
    static auto *instance = new Extents();
    return *instance;
}
void enter(std::uintptr_t address, Region &region, State state) {
    region.state = state;
    if (state == State::Device)
        accessible().erase(address);
    else
        accessible().insert(address);
}
std::atomic<int> region_count{0};
std::atomic<unsigned long> shared_fetches{0};  // of pages with more than one managed block
std::atomic<int> helper_threads{0};
std::atomic<pid_t> helpers_of{0};  // a forked process does not have them
std::atomic<int> pinned_in_use{0};  // pinned regions that the host can access
ManagedMemory::Callbacks callbacks{};
/** What the program wants for page faults that are not ours. Replaced as a whole, since a fault may come meanwhile. */
struct Actions {
    std::atomic<const struct sigaction *> current{nullptr};
    std::atomic<unsigned> next{0};
    struct sigaction values[64];  // no allocation: sigaction() may be called by a signal handler

    void Set(const struct sigaction &action) {
        struct sigaction &place = values[next++ % 64];
        place = action;
        current = &place;
    }
} previous_segv, previous_bus;
Actions &actions(int number) { return number == SIGBUS ? previous_bus : previous_segv; }
std::atomic<bool> handling{false};
thread_local bool for_the_system = false;  // this thread changes the real action: see ManagedMemory::Handler()

void set_action(int number, const struct sigaction &action, struct sigaction *old) {
    for_the_system = true;
    sigaction(number, &action, old);
    for_the_system = false;
}

void chain(int number, siginfo_t *info, void *context) {
    const struct sigaction previous = *actions(number).current;
    if (previous.sa_flags & SA_RESETHAND) {
        struct sigaction none {};
        none.sa_handler = SIG_DFL;
        actions(number).Set(none);
    }
    if (previous.sa_flags & SA_SIGINFO) {
        previous.sa_sigaction(number, info, context);
    } else if (previous.sa_handler != SIG_DFL && previous.sa_handler != SIG_IGN) {
        previous.sa_handler(number);
    } else {
        struct sigaction none {};
        none.sa_handler = SIG_DFL;
        set_action(number, none, nullptr);  // the faulting instruction runs again and dies
    }
}

bool pull(const Region &region, bool wait, ManagedMemory::Store store) {
    if (callbacks.pull == nullptr) return false;
    for (const Block &b : region.blocks)
        if (!callbacks.pull(b.host, b.remote, b.size, wait && region.owned, store)) return false;
    return true;
}

/** True if no other thread of the program can look at memory while this one is here. */
bool alone() {
#ifdef __linux__
    struct stat tasks {};
    if (stat("/proc/self/task", &tasks) != 0 || tasks.st_nlink < 3) return false;
    return static_cast<long>(tasks.st_nlink) - 2 - (helpers_of == getpid() ? helper_threads.load() : 0) <= 1;
#else
    return false;
#endif
}

/**
 * Access to the content of protected pages. On Linux the file that represents the
 * memory of the process ignores the protection, except for memory shared with other
 * processes; that, and any memory on macOS, can be mapped a second time.
 * Used with the lock of the regions.
 */
class Behind {
 public:
    Behind(std::uintptr_t first, const Region &region) : mSize(region.mapped) {
#ifdef __linux__
        bool usable = file() >= 0;
        for (const Block &b : region.blocks) {
            char byte;
            const auto at = static_cast<off_t>(reinterpret_cast<std::uintptr_t>(b.host));
            usable = usable && syscall(SYS_pread64, file(), &byte, 1, at) == 1 &&
                     syscall(SYS_pwrite64, file(), &byte, 1, at) == 1;
        }
        shift() = 0;
        if (usable) {
            mStore = [](void *host, const void *data, size_t size) {
                auto at = reinterpret_cast<std::uintptr_t>(host);
                const char *from = static_cast<const char *>(data);
                while (size > 0) {
                    const long n = syscall(SYS_pwrite64, file(), from, size, static_cast<off_t>(at));
                    if (n <= 0) throw std::string("cannot write into protected memory");
                    at += n, from += n, size -= n;
                }
            };
            return;
        }
        if (!one_mapping(first, first + mSize)) return;
        void *alias = mremap(reinterpret_cast<void *>(first), 0, mSize, MREMAP_MAYMOVE);
        if (alias == MAP_FAILED) return;
        mAlias = alias;
        if (mprotect(alias, mSize, PROT_READ | PROT_WRITE) != 0) return;
#elif defined(__APPLE__)
        mach_vm_address_t alias = 0;
        vm_prot_t now, most;
        if (mach_vm_remap(mach_task_self(), &alias, mSize, 0, VM_FLAGS_ANYWHERE, mach_task_self(), first, FALSE, &now,
                          &most, VM_INHERIT_NONE) != KERN_SUCCESS)
            return;
        mAlias = reinterpret_cast<void *>(alias);
        if (mach_vm_protect(mach_task_self(), alias, mSize, FALSE, VM_PROT_READ | VM_PROT_WRITE) != KERN_SUCCESS)
            return;
#else
        return;
#endif
#if defined(__linux__) || defined(__APPLE__)
        shift() = reinterpret_cast<std::uintptr_t>(mAlias) - first;
        mStore = [](void *host, const void *data, size_t size) {
            memcpy(reinterpret_cast<void *>(reinterpret_cast<std::uintptr_t>(host) + shift()), data, size);
        };
#endif
    }
    ~Behind() {
        if (mAlias != nullptr) munmap(mAlias, mSize);
    }
    Behind(const Behind &) = delete;
    Behind &operator=(const Behind &) = delete;

    ManagedMemory::Store store() const { return mStore; }

 private:
    static std::uintptr_t &shift() {
        static std::uintptr_t distance = 0;
        return distance;
    }
#ifdef __linux__
    static int file() {
        static int descriptor = -1;
        static pid_t owner = 0;
        if (owner != getpid()) {  // in a forked process it still is the memory of the parent
            owner = getpid();
            descriptor = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
        }
        return descriptor;
    }
    static bool one_mapping(std::uintptr_t first, std::uintptr_t last) {
        FILE *maps = fopen("/proc/self/maps", "re");
        if (maps == nullptr) return false;
        char line[512];
        bool found = false;
        while (!found && fgets(line, sizeof(line), maps) != nullptr) {
            unsigned long from, to;
            found = sscanf(line, "%lx-%lx", &from, &to) == 2 && from <= first && last <= to;
        }
        fclose(maps);
        return found;
    }
#endif
    size_t mSize;
    void *mAlias = nullptr;
    ManagedMemory::Store mStore = nullptr;
};

/** Brings here the content of a region that belongs to the device. The caller then sets protection and state. */
bool fetch(std::uintptr_t address, const Region &region, bool wait = true) {
    try {
        if (!alone()) {
            const Behind behind(address, region);
            if (behind.store() != nullptr) return pull(region, wait, behind.store());
        }
        mprotect(reinterpret_cast<void *>(address), region.mapped, PROT_READ | PROT_WRITE);
        if (pull(region, wait, nullptr)) return true;
    } catch (const std::string &e) {
        Frontend::Warn(e);
    }
    mprotect(reinterpret_cast<void *>(address), region.mapped, PROT_NONE);  // nobody must see the old content
    return false;
}

/** Above this size a copy to compare costs more than it saves; but blocks that share a page need it. */
bool compares(const Region &region) {
    constexpr size_t kLargest = size_t{64} << 20;
    return !region.owned || region.blocks.size() > 1 || (!region.fresh && region.mapped <= kLargest);
}

/** The parts of a block that differ, as (offset, size). */
std::vector<std::pair<size_t, size_t>> changes(const char *now, const char *before, size_t size) {
    constexpr size_t kChunk = 4096, kUnit = 4;
    std::vector<std::pair<size_t, size_t>> parts;
    for (size_t chunk = 0; chunk < size; chunk += kChunk) {
        const size_t end = std::min(size, chunk + kChunk);
        if (memcmp(now + chunk, before + chunk, end - chunk) == 0) continue;
        for (size_t i = chunk; i < end; i += kUnit) {
            const size_t n = std::min(kUnit, end - i);
            if (memcmp(now + i, before + i, n) == 0) continue;
            if (!parts.empty() && parts.back().first + parts.back().second == i)
                parts.back().second += n;
            else
                parts.emplace_back(i, n);
        }
    }
    return parts;
}

void push(Region &region) {
    if (callbacks.push == nullptr) return;
    for (size_t i = 0; i < region.blocks.size(); i++) {
        const Block &b = region.blocks[i];
        if (region.twins.empty() || region.twins[i].size() != b.size) {  // nothing to compare with
            callbacks.push(b.remote, b.host, b.size);
            continue;
        }
        const auto parts = changes(static_cast<const char *>(b.host), region.twins[i].data(), b.size);
        if (parts.size() == 1 && parts[0].second == b.size)
            callbacks.push(b.remote, b.host, b.size);
        else if (!parts.empty())
            callbacks.patch(b.remote, b.host, parts);
    }
    region.twins.clear();
}

/** True until the device gets the content of pinned memory for the first time. */
bool unseen(const Region &region) {
    return !region.owned && region.state == State::Dirty && region.twins.size() == 1 && region.twins[0].empty();
}

/** Blocks that cannot be protected. The twin is the last content known to both sides. */
struct Compared {
    Block block;
    std::vector<char> twin;
};
std::map<std::uintptr_t, Compared> &compared() {
    static auto *map = new std::map<std::uintptr_t, Compared>();
    return *map;
}
std::atomic<int> compared_count{0};
/** Registered blocks with their ends compared and the pages between protected: where the parts begin. */
std::map<std::uintptr_t, std::vector<void *>> &divided() {
    static auto *map = new std::map<std::uintptr_t, std::vector<void *>>();
    return *map;
}

/** The twin is what gets sent: another thread may be writing into the block, and its bytes belong to the next time. */
void send_changes(Compared &c) {
    const char *host = static_cast<const char *>(c.block.host);
    if (c.twin.empty()) {
        c.twin.assign(host, host + c.block.size);
        callbacks.push(c.block.remote, c.twin.data(), c.block.size);
        return;
    }
    const auto parts = changes(host, c.twin.data(), c.block.size);
    if (parts.empty()) return;
    for (const auto &part : parts) memcpy(c.twin.data() + part.first, host + part.first, part.second);
    callbacks.patch(c.block.remote, c.twin.data(), parts);
}
void merge_changes(Compared &c) {
    if (c.twin.empty()) return;  // the device never saw it
    std::vector<char> current(c.block.size);
    if (!callbacks.pull(current.data(), c.block.remote, c.block.size, false, nullptr)) return;
    for (const auto &part : changes(current.data(), c.twin.data(), c.block.size))
        memcpy(static_cast<char *>(c.block.host) + part.first, current.data() + part.first, part.second);
    c.twin.swap(current);
}

void release(std::uintptr_t address, Region &region) {
    void *base = reinterpret_cast<void *>(address);
    if (region.state == State::Dirty) {
        mprotect(base, region.mapped, PROT_READ);  // other threads must not write what is being sent
        push(region);
    }
    region.fresh = false;
    enter(address, region, State::Device);
    mprotect(base, region.mapped, PROT_NONE);
}

/**
 * Programs may wait for a kernel by reading pinned memory in a loop, without any
 * CUDA call that would refresh it. The lease grows at each renewal, so that the
 * cost stays proportional to the time spent waiting.
 */
void renew_leases() {
    ManagedMemory::DeclareHelperThread();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (pinned_in_use == 0) continue;
        std::lock_guard<std::recursive_mutex> lock(regions_mutex());
        const auto now = Clock::now();
        for (auto it = accessible().begin(); it != accessible().end();) {
            const std::uintptr_t address = *it++;  // release() removes it
            Region &region = regions()[address];
            // What the device never saw it cannot have changed.
            if (region.owned || unseen(region) || now - region.since < region.lease) continue;
            release(address, region);
            pinned_in_use--;
        }
    }
}

void lend(Region &region, Clock::duration cost) {
    const Clock::duration shortest = std::max<Clock::duration>(std::chrono::milliseconds(1), 20 * cost);
    region.lease = std::max(shortest, region.lease * 2);
    if (region.mapped <= 65536 && region.lease > std::chrono::milliseconds(20))
        region.lease = std::max<Clock::duration>(shortest, std::chrono::milliseconds(20));
    region.since = Clock::now();
    pinned_in_use++;
}

/**
 * Not async-signal-safe in general, and it does not need to be: the fault is
 * synchronous and raised by application code touching its own data, so no lock of
 * the runtime is held by this thread.
 */
void on_fault(int number, siginfo_t *info, void *context) {
    const auto address = reinterpret_cast<std::uintptr_t>(info->si_addr);
    const int error = errno;
    const gvirtus::frontend::NotCancelled whole;
    constexpr int kAttempts = 100;  // another thread may never stop giving work to the device
    unsigned long idle_since = 0;
    for (int attempt = 0;; attempt++) {
        std::unique_lock<std::recursive_mutex> lock(regions_mutex());
        auto it = regions().upper_bound(address);
        if (it != regions().begin()) {
            --it;
            Region &region = it->second;
            void *base = reinterpret_cast<void *>(it->first);
            if (address < it->first + region.mapped) {
                if (region.state == State::Device) {
                    // The device may be waiting for a function of the program, which may need this lock: so
                    // wait without it, and again if somebody gave the device something to do meanwhile.
                    const unsigned long activity =
                        region.owned && callbacks.activity != nullptr && attempt < kAttempts ? callbacks.activity() : 0;
                    if (activity != 0 && activity != idle_since) {
                        lock.unlock();
                        idle_since = activity;
                        if (callbacks.wait()) continue;
                        break;
                    }
                    const auto start = Clock::now();
                    // Counted before it begins: who launches a kernel meanwhile must know that this content is old.
                    if (region.owned && region.blocks.size() > 1) shared_fetches++;
                    if (fetch(it->first, region, activity == 0)) {
                        if (!region.owned) lend(region, Clock::now() - start);
                        enter(it->first, region, State::Clean);
                        mprotect(base, region.mapped, PROT_READ);
                        errno = error;
                        return;
                    }
                } else {
                    // A write to a clean region, or a race already resolved.
                    if (region.state == State::Clean && compares(region))
                        for (const Block &b : region.blocks)
                            region.twins.emplace_back(static_cast<const char *>(b.host),
                                                      static_cast<const char *>(b.host) + b.size);
                    region.state = State::Dirty;
                    mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
                    errno = error;
                    return;
                }
            }
        }
        break;
    }
    chain(number, info, context);
}

// A forked process must not inherit a lock that another thread held.
void before_fork() {
    regions_mutex().lock();
    ranges_mutex().lock();
    extents().mutex.lock();
    reserved_mutex().lock();
}
void after_fork_in_parent() {
    reserved_mutex().unlock();
    extents().mutex.unlock();
    ranges_mutex().unlock();
    regions_mutex().unlock();
}
void after_fork_in_child() {
    new (&reserved_mutex()) std::mutex();
    new (&extents().mutex) std::mutex();
    new (&ranges_mutex()) std::shared_mutex();
    new (&regions_mutex()) std::recursive_mutex();
}

thread_local int inside_transport = 0;
/** The block of ManagedMemory::Receiving, with the lock of the regions. */
struct {
    std::uintptr_t first = 0, last = 0;
    bool Has(std::uintptr_t address) const { return address - first < last - first; }
} kept;
}  // namespace

ManagedMemory::Transport::Transport() { inside_transport++; }
ManagedMemory::Transport::~Transport() { inside_transport--; }

ManagedMemory::Receiving::Receiving(const void *target, size_t size) {
    AddressSpace::Range range;
    if (!AddressSpace::Find(target, &range) || range.kind != AddressSpace::Kind::PinnedHost) return;
    const auto address = reinterpret_cast<std::uintptr_t>(target);
    if (size > range.base + range.size - address) return;
    regions_mutex().lock();
    // The pages of the block, or those between its ends: see Attach().
    const auto region = regions().lower_bound(range.base);
    mGood = kept.last == 0 && region != regions().end() && region->first < range.base + range.size &&
            unseen(region->second) &&
            // The device may be waiting for a function of the program, which may need this lock.
            (callbacks.activity == nullptr || callbacks.activity() == 0);
    for (auto c = compared().lower_bound(range.base); c != compared().end() && c->first < range.base + range.size; ++c)
        mGood = mGood && c->second.twin.empty();
    if (!mGood) {
        regions_mutex().unlock();
        return;
    }
    kept.first = range.base, kept.last = range.base + range.size;
    inside_transport++;
}
ManagedMemory::Receiving::~Receiving() {
    if (!mGood) return;
    inside_transport--;
    kept.first = kept.last = 0;
    regions_mutex().unlock();
}

namespace {
/** Two servers can give the same address, if the driver had no room elsewhere: it would not say of which of them it is.
 */
bool of_another_server(std::uintptr_t address, size_t size) {
    if (!servers::Several()) return false;
    const int server = servers::Current();
    std::shared_lock<std::shared_mutex> lock(ranges_mutex());
    auto it = ranges().lower_bound(address + size);
    while (it != ranges().begin()) {
        --it;
        const AddressSpace::Range &r = it->second;
        if (r.server != server && r.base < address + size && address < r.base + r.size &&
            r.kind == AddressSpace::Kind::Device)
            return true;
        if (r.base + r.size <= address) break;
    }
    return false;
}
}  // namespace

void AddressSpace::Add(const void *base, size_t size, Kind kind, unsigned flags) {
    const auto address = reinterpret_cast<std::uintptr_t>(base);
    if (address == 0) return;
    const int device = Frontend::CurrentDevice() < 0 ? 0 : Frontend::CurrentDevice();
    if (kind == Kind::Device) reserve_device(address, size == 0 ? 1 : size, true);
    std::unique_lock<std::shared_mutex> lock(ranges_mutex());
    if (kind == Kind::PinnedHost) pinned_count++;
    ranges()[address] = {address, size == 0 ? 1 : size, kind, device, flags, 0, servers::Current(), 0};
}

bool AddressSpace::AddDevice(const void *base, size_t size) {
    const auto address = reinterpret_cast<std::uintptr_t>(base);
    if (address == 0) return true;
    if (of_another_server(address, size == 0 ? 1 : size)) return false;
    if (!reserve_device(address, size == 0 ? 1 : size, false)) return false;
    const int device = Frontend::CurrentDevice() < 0 ? 0 : Frontend::CurrentDevice();
    static std::atomic<std::uint64_t> last{0};
    std::unique_lock<std::shared_mutex> lock(ranges_mutex());
    ranges()[address] = {address, size == 0 ? 1 : size, Kind::Device, device, 0, 0, servers::Current(), ++last};
    return true;
}

bool AddressSpace::FindRemote(const void *remote, Range *range) {
    if (!HasPinned()) return false;
    const auto address = reinterpret_cast<std::uintptr_t>(remote);
    std::shared_lock<std::shared_mutex> lock(ranges_mutex());
    for (const auto &entry : ranges()) {
        const Range &r = entry.second;
        if (r.kind != Kind::PinnedHost || r.remote == 0 || address - r.remote >= r.size) continue;
        *range = r;
        return true;
    }
    return false;
}
void AddressSpace::SetRemote(const void *base, const void *remote) {
    std::unique_lock<std::shared_mutex> lock(ranges_mutex());
    auto it = ranges().find(reinterpret_cast<std::uintptr_t>(base));
    if (it != ranges().end())
        it->second.remote = reinterpret_cast<std::uintptr_t>(remote), it->second.server = servers::Current();
}

bool AddressSpace::Remove(const void *base, Range *range) {
    std::unique_lock<std::shared_mutex> lock(ranges_mutex());
    auto it = ranges().find(reinterpret_cast<std::uintptr_t>(base));
    if (it == ranges().end()) return false;
    if (range != nullptr) *range = it->second;
    if (it->second.kind == Kind::PinnedHost) pinned_count--;
    ranges().erase(it);
    return true;
}

void AddressSpace::Restore(const Range &range) {
    std::unique_lock<std::shared_mutex> lock(ranges_mutex());
    if (range.kind == Kind::PinnedHost) pinned_count++;
    ranges()[range.base] = range;
}

bool AddressSpace::Find(const void *pointer, Range *range) {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    std::shared_lock<std::shared_mutex> lock(ranges_mutex());
    auto it = ranges().upper_bound(address);
    if (it == ranges().begin()) return false;
    --it;
    if (address - it->second.base >= it->second.size) return false;
    if (range != nullptr) *range = it->second;
    return true;
}

bool AddressSpace::HasPinned() { return pinned_count > 0; }

bool AddressSpace::IsDevice(const void *address) {
    Range range;
    return Find(address, &range) && range.kind != Kind::PinnedHost;
}

bool ManagedMemory::Handler(int number, const struct sigaction *action, struct sigaction *old) {
    if (!handling || for_the_system || (number != SIGSEGV && number != SIGBUS)) return false;
    const struct sigaction before = *actions(number).current;
    if (action != nullptr) actions(number).Set(*action);
    if (old != nullptr) *old = before;
    return true;
}

void ManagedMemory::SetCallbacks(const Callbacks &value) {
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    if (callbacks.pull == nullptr) {
        struct sigaction action {};
        action.sa_sigaction = on_fault;
        // SA_NODEFER: resolving the fault runs ordinary code.
        action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
        sigemptyset(&action.sa_mask);
        for (int number : {SIGSEGV, SIGBUS}) {  // macOS reports protection faults with the second
            struct sigaction before {};
            sigaction(number, nullptr, &before);
            actions(number).Set(before);
            set_action(number, action, nullptr);
        }
        handling = true;
        pthread_atfork(before_fork, after_fork_in_parent, after_fork_in_child);
    }
    callbacks = value;
}

namespace {
std::uintptr_t page_size() {
    static const auto size = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    return size;
}
std::uintptr_t page_of(const void *address) {
    return reinterpret_cast<std::uintptr_t>(address) / page_size() * page_size();
}
std::uintptr_t page_after(const void *address, size_t size) {
    return (reinterpret_cast<std::uintptr_t>(address) + size + page_size() - 1) / page_size() * page_size();
}
/*
 * Addresses of device memory of the server, reserved in this process without memory behind them. Natively the
 * driver gives host and device memory different addresses, and programs and libraries tell one from the other by
 * the address alone; so does AddressSpace. Here the server chooses the addresses of the device and the client
 * those of the host: without the reservation a block of pinned memory of the client could be placed over device
 * memory, and the address of a kernel argument be taken for the wrong one. Never released: the server gives the
 * same addresses again.
 */
enum class Mapping { Done, InUse, Unknown };
Mapping map_new(std::uintptr_t first, std::uintptr_t last, int protection) {
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
#ifdef MAP_FIXED_NOREPLACE
    flags |= MAP_FIXED_NOREPLACE;
#endif
    void *address = reinterpret_cast<void *>(first);
    void *result = mmap(address, last - first, protection, flags, -1, 0);
    if (result == address) return Mapping::Done;
    const int error = errno;
    if (result != MAP_FAILED) {  // the address was only a hint for this system: in use, or out of reach
        munmap(result, last - first);
        return Mapping::Unknown;
    }
    return error == EEXIST ? Mapping::InUse : Mapping::Unknown;
}

/** Reserves the free pages of [first, last) and records them; false if the client uses some of them. */
bool reserve_free(std::uintptr_t first, std::uintptr_t last) {
    switch (map_new(first, last, PROT_NONE)) {
        case Mapping::Done:
            reserved()[first] = last;
            return true;
        case Mapping::Unknown:  // beyond the addresses of this process, or a system that cannot say
            return true;
        case Mapping::InUse:
            break;
    }
    if (last - first <= page_size()) return false;
    const std::uintptr_t middle = first + (last - first) / page_size() / 2 * page_size();
    const bool lower = reserve_free(first, middle);
    return reserve_free(middle, last) && lower;
}

/** Makes [first, last) reserved here, where it is not yet; false if the client uses a part of it. */
bool cover(std::uintptr_t first, std::uintptr_t last) {
    bool clear = true;
    auto it = reserved().upper_bound(first);
    if (it != reserved().begin() && std::prev(it)->second > first) --it;
    for (std::uintptr_t at = first; at < last;) {
        if (it != reserved().end() && it->first <= at) {
            at = std::max(at, it->second);
            ++it;
            continue;
        }
        const std::uintptr_t end = it == reserved().end() ? last : std::min(last, it->first);
        clear = reserve_free(at, end) && clear;  // what it adds lies before it: the iterator stays valid
        at = end;
    }
    return clear;
}

/** Whether every page of [first, last) is reserved here. */
bool covered(std::uintptr_t first, std::uintptr_t last) {
    auto it = reserved().upper_bound(first);
    if (it == reserved().begin()) return false;
    for (--it; it != reserved().end() && it->first <= first; ++it) {
        if (it->second <= first) return false;  // a gap: the intervals are disjoint and in order
        first = it->second;
        if (first >= last) return true;
    }
    return false;
}

/** Forgets the reservation of [first, last), all of which is reserved. */
void uncover(std::uintptr_t first, std::uintptr_t last) {
    auto it = reserved().upper_bound(first);
    if (it != reserved().begin()) --it;
    while (it != reserved().end() && it->first < last) {
        const std::uintptr_t from = it->first, to = it->second;
        it = reserved().erase(it);
        if (from < first) reserved()[from] = first;
        if (to > last) reserved()[last] = to;
    }
}

bool reserve_device(std::uintptr_t base, size_t size, bool warn) {
    const std::uintptr_t first = base / page_size() * page_size();
    const std::uintptr_t last = base + size < base ? 0 : (base + size + page_size() - 1) / page_size() * page_size();
    if (last <= first) return true;
    bool clear;
    {
        std::lock_guard<std::mutex> lock(reserved_mutex());
        clear = cover(first, last);
    }
    static std::atomic<bool> warned{false};
    if (!clear && warn && !warned.exchange(true))
        Frontend::Warn("the server placed device memory at addresses that this process uses for its own memory: a "
                       "pointer there may be taken for the wrong one");
    return clear;
}

/** Managed memory has the same address on both sides: it may replace a reservation, never memory in use. */
bool map_pages(std::uintptr_t first, std::uintptr_t last) {
    const Mapping mapping = map_new(first, last, PROT_READ);
    if (mapping == Mapping::Done) return true;
    if (mapping == Mapping::Unknown) return false;
    std::lock_guard<std::mutex> lock(reserved_mutex());
    if (!cover(first, last) || !covered(first, last)) return false;  // MAP_FIXED replaces only what is ours
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
    void *address = reinterpret_cast<void *>(first);
    if (mmap(address, last - first, PROT_READ, flags, -1, 0) != address) return false;  // still reserved
    uncover(first, last);
    return true;
}
}  // namespace

bool ManagedMemory::Map(void *address, size_t size, bool initialized) {
    std::uintptr_t first = page_of(address), last = page_after(address, size);
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());

    // Blocks already present in the first and in the last page.
    std::vector<std::uintptr_t> neighbours;
    for (std::uintptr_t page : {first, last - page_size()}) {
        auto it = regions().upper_bound(page);
        if (it == regions().begin()) continue;
        --it;
        if (it->second.owned && page < it->first + it->second.mapped &&
            (neighbours.empty() || neighbours.back() != it->first))
            neighbours.push_back(it->first);
    }
    std::uintptr_t from = first, to = last;  // pages to add
    for (std::uintptr_t n : neighbours) {
        const std::uintptr_t end = n + regions()[n].mapped;
        if (n <= from) from = std::max(from, end);
        if (end >= to) to = std::min(to, n);
    }
    if (from < to && !map_pages(from, to)) return false;
    extents().Add(first, last);

    const State state = initialized || !neighbours.empty() ? State::Device : State::Clean;
    Region region{0, state, true, {{address, address, size}}};
    region.fresh = region.state == State::Clean;
    for (std::uintptr_t n : neighbours) {
        Region &other = regions()[n];
        if (other.state == State::Dirty) {
            mprotect(reinterpret_cast<void *>(n), other.mapped, PROT_READ);  // as in release()
            push(other);
        }
        first = std::min(first, n);
        last = std::max(last, n + other.mapped);
        region.blocks.insert(region.blocks.end(), other.blocks.begin(), other.blocks.end());
        regions().erase(n);
        accessible().erase(n);
        region_count--;
    }
    region.mapped = last - first;
    if (region.state == State::Device) mprotect(reinterpret_cast<void *>(first), region.mapped, PROT_NONE);
    enter(first, region, region.state);
    regions()[first] = std::move(region);
    region_count++;
    return true;
}

void ManagedMemory::Attach(void *host, void *remote, size_t size, bool whole_pages) {
    const auto compare = [](std::uintptr_t block, std::uintptr_t copy, size_t length) {
        compared()[block] = {{reinterpret_cast<void *>(block), reinterpret_cast<void *>(copy), length}, {}};
        compared_count++;
    };
    const auto begin = reinterpret_cast<std::uintptr_t>(host), end = begin + size;
    const auto copy = reinterpret_cast<std::uintptr_t>(remote);
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    if (!whole_pages && size <= (size_t{1} << 20)) {
        compare(begin, copy, size);
        return;
    }
    std::uintptr_t first = page_of(host), last = page_after(host, size);
    if (!whole_pages) {
        // The first and the last page may hold data of others, such as the lists of malloc(): a fault there would come
        // from inside malloc(), with its lock taken, and could not be resolved. Only the pages between are protected.
        first = page_after(host, 0), last = end / page_size() * page_size();
        std::vector<void *> parts{reinterpret_cast<void *>(first)};
        if (begin < first) {
            compare(begin, copy, first - begin);
            parts.push_back(host);
        }
        if (last < end) {
            compare(last, copy + (last - begin), end - last);
            parts.push_back(reinterpret_cast<void *>(last));
        }
        divided()[begin] = std::move(parts);
        host = reinterpret_cast<void *>(first);
        remote = reinterpret_cast<void *>(copy + (first - begin));
        size = last - first;
    }
    extents().Add(first, last);  // before any page is protected
    Region region{last - first, State::Dirty, false, {{host, remote, size}}};
    region.twins.emplace_back();  // the device never saw this block
    lend(region, {});
    regions()[first] = std::move(region);
    accessible().insert(first);
    region_count++;
    static std::once_flag once;
    std::call_once(once, [] { gvirtus::frontend::StartHelperThread(renew_leases); });
}

void ManagedMemory::Unmap(void *address) {
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    const auto d = divided().find(reinterpret_cast<std::uintptr_t>(address));
    if (d != divided().end()) {
        const auto parts = std::move(d->second);
        divided().erase(d);  // first: a part may begin where the block does
        for (void *part : parts) Unmap(part);
        return;
    }
    const auto c = compared().find(reinterpret_cast<std::uintptr_t>(address));
    if (c != compared().end()) {
        merge_changes(c->second);
        compared().erase(c);
        compared_count--;
        return;
    }
    auto it = regions().upper_bound(reinterpret_cast<std::uintptr_t>(address));
    if (it == regions().begin()) return;
    --it;
    Region &region = it->second;
    const auto block = std::find_if(region.blocks.begin(), region.blocks.end(),
                                    [address](const Block &b) { return b.host == address; });
    if (block == region.blocks.end()) return;
    void *base = reinterpret_cast<void *>(it->first);
    if (!region.owned && region.state == State::Device) {  // the program keeps this memory
        if (!fetch(it->first, region)) Frontend::Warn("the content of a block of pinned memory was lost");
        mprotect(base, region.mapped, PROT_READ);
        for (const Block &b : region.blocks)
            region.twins.emplace_back(static_cast<const char *>(b.host), static_cast<const char *>(b.host) + b.size);
        mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
        enter(it->first, region, State::Dirty);
        pinned_in_use++;
    }
    if (!region.twins.empty()) region.twins.erase(region.twins.begin() + (block - region.blocks.begin()));
    region.blocks.erase(block);
    if (!region.blocks.empty()) return;
    if (!region.owned) pinned_in_use--;
    if (region.owned) {
        munmap(base, region.mapped);
        std::lock_guard<std::mutex> lock(reserved_mutex());
        cover(it->first, it->first + region.mapped);  // an address of the server, which may give it again
    } else
        mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
    extents().Remove(it->first, it->first + region.mapped);
    accessible().erase(it->first);
    regions().erase(it);
    region_count--;
}

unsigned long ManagedMemory::ReleaseToDevice(bool only_waits) {
    if (region_count == 0 && compared_count == 0) return shared_fetches;
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    static thread_local bool busy = false;  // push() itself sends requests
    if (busy) return shared_fetches;
    busy = true;
    for (auto &entry : compared())
        if (!kept.Has(entry.first) && !(only_waits && entry.second.twin.empty())) send_changes(entry.second);
    for (auto it = accessible().begin(); it != accessible().end();) {
        const std::uintptr_t address = *it++;  // release() removes it
        Region &region = regions()[address];
        if (kept.Has(address) || (only_waits && unseen(region))) continue;
        release(address, region);
        if (!region.owned) {
            pinned_in_use--;
            region.lease = {};
        }
    }
    busy = false;
    return shared_fetches;
}

void ManagedMemory::Recall(unsigned long released) {
    if (shared_fetches == released) return;
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    for (auto it = accessible().begin(); it != accessible().end();) {
        const std::uintptr_t address = *it++;
        Region &region = regions()[address];
        if (region.owned && region.blocks.size() > 1) release(address, region);
    }
}

void ManagedMemory::DeclareHelperThread() {
    helper_threads++;
    helpers_of = getpid();
}

bool ManagedMemory::Compares() { return compared_count > 0; }

void ManagedMemory::ReceiveFromDevice() {
    if (compared_count == 0) return;
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    for (auto &entry : compared()) merge_changes(entry.second);
}

bool ManagedMemory::Overlaps(const void *pointer, size_t size) {
    if (inside_transport > 0) return false;
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    return extents().Overlap(address, address + size);
}
