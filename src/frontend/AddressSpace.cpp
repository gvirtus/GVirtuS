#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>

#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <utility>
#include <vector>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;

namespace {
// Leaked on purpose: used from exit handlers.
std::shared_mutex &ranges_mutex() {
    static auto *mutex = new std::shared_mutex();
    return *mutex;
}
std::atomic<int> pinned_count{0};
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
    std::vector<std::vector<char>> twins{};  // pinned blocks as received, to find what the host changed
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
std::atomic<int> region_count{0};
std::atomic<int> pinned_in_use{0};  // pinned regions that the host can access
ManagedMemory::Callbacks callbacks{};
struct sigaction previous_segv, previous_bus;

void chain(int number, siginfo_t *info, void *context) {
    const struct sigaction &previous = number == SIGBUS ? previous_bus : previous_segv;
    if (previous.sa_flags & SA_SIGINFO) {
        previous.sa_sigaction(number, info, context);
    } else if (previous.sa_handler != SIG_DFL && previous.sa_handler != SIG_IGN) {
        previous.sa_handler(number);
    } else {
        signal(number, SIG_DFL);  // the faulting instruction runs again and dies
    }
}

bool pull(const Region &region) {
    if (callbacks.pull == nullptr) return false;
    for (const Block &b : region.blocks)
        if (!callbacks.pull(b.host, b.remote, b.size, region.owned)) return false;
    return true;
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
        if (region.twins.empty()) {
            callbacks.push(b.remote, b.host, b.size);
            continue;
        }
        const auto parts = changes(static_cast<const char *>(b.host), region.twins[i].data(), b.size);
        if (!parts.empty()) callbacks.patch(b.remote, b.host, parts);
    }
    region.twins.clear();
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

void send_changes(Compared &c) {
    const char *host = static_cast<const char *>(c.block.host);
    if (c.twin.empty()) {
        callbacks.push(c.block.remote, host, c.block.size);
    } else {
        const auto parts = changes(host, c.twin.data(), c.block.size);
        if (parts.empty()) return;
        callbacks.patch(c.block.remote, host, parts);
    }
    c.twin.assign(host, host + c.block.size);
}
void merge_changes(Compared &c) {
    if (c.twin.empty()) return;  // the device never saw it
    std::vector<char> current(c.block.size);
    if (!callbacks.pull(current.data(), c.block.remote, c.block.size, false)) return;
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
    region.state = State::Device;
    mprotect(base, region.mapped, PROT_NONE);
}

/**
 * Programs may wait for a kernel by reading pinned memory in a loop, without any
 * CUDA call that would refresh it. The lease grows at each renewal, so that the
 * cost stays proportional to the time spent waiting.
 */
void renew_leases() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (pinned_in_use == 0) continue;
        std::lock_guard<std::recursive_mutex> lock(regions_mutex());
        const auto now = Clock::now();
        for (auto &entry : regions()) {
            Region &region = entry.second;
            if (region.owned || region.state == State::Device || now - region.since < region.lease) continue;
            release(entry.first, region);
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
    {
        std::lock_guard<std::recursive_mutex> lock(regions_mutex());
        auto it = regions().upper_bound(address);
        if (it != regions().begin()) {
            --it;
            Region &region = it->second;
            void *base = reinterpret_cast<void *>(it->first);
            if (address < it->first + region.mapped) {
                if (region.state == State::Device) {
                    mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
                    region.state = State::Dirty;  // visible to nested requests of pull()
                    const auto start = Clock::now();
                    if (pull(region)) {
                        if (!region.owned) lend(region, Clock::now() - start);
                        region.state = State::Clean;
                        mprotect(base, region.mapped, PROT_READ);
                        return;
                    }
                } else {
                    // A write to a clean region, or a race already resolved.
                    if (!region.owned && region.state == State::Clean)
                        for (const Block &b : region.blocks)
                            region.twins.emplace_back(static_cast<const char *>(b.host),
                                                      static_cast<const char *>(b.host) + b.size);
                    region.state = State::Dirty;
                    mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
                    return;
                }
            }
        }
    }
    chain(number, info, context);
}
}  // namespace

void AddressSpace::Add(const void *base, size_t size, Kind kind, unsigned flags) {
    const auto address = reinterpret_cast<std::uintptr_t>(base);
    if (address == 0) return;
    const int device = Frontend::CurrentDevice() < 0 ? 0 : Frontend::CurrentDevice();
    std::unique_lock<std::shared_mutex> lock(ranges_mutex());
    if (kind == Kind::PinnedHost) pinned_count++;
    ranges()[address] = {address, size == 0 ? 1 : size, kind, device, flags, 0};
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
    if (it != ranges().end()) it->second.remote = reinterpret_cast<std::uintptr_t>(remote);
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

void ManagedMemory::SetCallbacks(const Callbacks &value) {
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    if (callbacks.pull == nullptr) {
        struct sigaction action {};
        action.sa_sigaction = on_fault;
        // SA_NODEFER: resolving the fault runs ordinary code.
        action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
        sigemptyset(&action.sa_mask);
        sigaction(SIGSEGV, &action, &previous_segv);
        sigaction(SIGBUS, &action, &previous_bus);  // macOS reports protection faults this way
    }
    callbacks = value;
}

namespace {
std::uintptr_t page_size() {
    static const auto size = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    return size;
}
std::uintptr_t page_of(const void *address) { return reinterpret_cast<std::uintptr_t>(address) / page_size() * page_size(); }
std::uintptr_t page_after(const void *address, size_t size) {
    return (reinterpret_cast<std::uintptr_t>(address) + size + page_size() - 1) / page_size() * page_size();
}
bool map_pages(std::uintptr_t first, std::uintptr_t last) {
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
#ifdef MAP_FIXED_NOREPLACE
    flags |= MAP_FIXED_NOREPLACE;
#endif
    void *address = reinterpret_cast<void *>(first);
    void *result = mmap(address, last - first, PROT_READ, flags, -1, 0);
    if (result == address) return true;
    if (result != MAP_FAILED) munmap(result, last - first);  // the address was only a hint for this system
    return false;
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

    Region region{0, initialized ? State::Device : State::Clean, true, {{address, address, size}}};
    if (!neighbours.empty()) region.state = State::Device;
    for (std::uintptr_t n : neighbours) {
        Region &other = regions()[n];
        if (other.state == State::Dirty) push(other);
        first = std::min(first, n);
        last = std::max(last, n + other.mapped);
        region.blocks.insert(region.blocks.end(), other.blocks.begin(), other.blocks.end());
        regions().erase(n);
        region_count--;
    }
    region.mapped = last - first;
    if (region.state == State::Device) mprotect(reinterpret_cast<void *>(first), region.mapped, PROT_NONE);
    regions()[first] = std::move(region);
    region_count++;
    return true;
}

void ManagedMemory::Attach(void *host, void *remote, size_t size, bool whole_pages) {
    const auto first = page_of(host), last = page_after(host, size);
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    if (!whole_pages && size <= (size_t{1} << 20)) {
        compared()[reinterpret_cast<std::uintptr_t>(host)] = {{host, remote, size}, {}};
        compared_count++;
        return;
    }
    // Registered blocks may share a page as well.
    auto it = regions().find(first);
    if (it != regions().end() && !it->second.owned) {
        Region &region = it->second;
        if (region.state == State::Device) {
            mprotect(reinterpret_cast<void *>(first), region.mapped, PROT_READ | PROT_WRITE);
            pull(region);
        }
        mprotect(reinterpret_cast<void *>(first), region.mapped, PROT_READ | PROT_WRITE);
        if (region.state == State::Device) lend(region, {});
        region.twins.clear();
        region.state = State::Dirty;
        region.mapped = std::max<size_t>(region.mapped, last - first);
        region.blocks.push_back({host, remote, size});
        return;
    }
    regions()[first] = {last - first, State::Dirty, false, {{host, remote, size}}};
    region_count++;
    lend(regions()[first], {});
    static std::once_flag once;
    std::call_once(once, [] { std::thread(renew_leases).detach(); });
}

void ManagedMemory::Unmap(void *address) {
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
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
        mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
        pull(region);
        region.state = State::Dirty;
        pinned_in_use++;
    }
    region.twins.clear();
    region.blocks.erase(block);
    if (!region.blocks.empty()) return;
    if (!region.owned) pinned_in_use--;
    if (region.owned)
        munmap(base, region.mapped);
    else
        mprotect(base, region.mapped, PROT_READ | PROT_WRITE);
    regions().erase(it);
    region_count--;
}

void ManagedMemory::ReleaseToDevice() {
    if (region_count == 0 && compared_count == 0) return;
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    static thread_local bool busy = false;  // push() itself sends requests
    if (busy) return;
    busy = true;
    for (auto &entry : compared()) send_changes(entry.second);
    for (auto &entry : regions()) {
        Region &region = entry.second;
        if (region.state == State::Device) continue;
        release(entry.first, region);
        if (!region.owned) {
            pinned_in_use--;
            region.lease = {};
        }
    }
    busy = false;
}

void ManagedMemory::ReceiveFromDevice() {
    if (compared_count == 0) return;
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    for (auto &entry : compared()) merge_changes(entry.second);
}

bool ManagedMemory::Overlaps(const void *pointer, size_t size) {
    if (region_count == 0) return false;
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    std::lock_guard<std::recursive_mutex> lock(regions_mutex());
    auto it = regions().upper_bound(address + size);
    if (it == regions().begin()) return false;
    --it;
    return it->first + it->second.mapped > address;
}
