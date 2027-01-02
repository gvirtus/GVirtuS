#include <gvirtus/common/HostPlaces.h>

#include <sys/mman.h>
#include <unistd.h>

#include <iterator>
#include <map>
#include <mutex>

namespace host_places = gvirtus::common::host_places;

namespace {
struct Places {
    std::mutex mutex;
    std::map<std::uint64_t, std::uint64_t> reserved;  // first address and the one after the last; they do not overlap
    std::map<std::uint64_t, std::uint64_t> runs;      // pages made accessible here, likewise
    std::multimap<std::uint64_t, std::uint64_t> blocks;  // address and size
};
Places &places() {
    static auto *instance = new Places();
    return *instance;
}

std::uint64_t page() {
    static const auto size = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    return size;
}

/** The part of [first, last) that one interval of the map covers from `first` on, or that none does: its end. */
std::uint64_t piece(const std::map<std::uint64_t, std::uint64_t> &map, std::uint64_t first, std::uint64_t last,
                    bool &inside) {
    auto next = map.upper_bound(first);
    inside = next != map.begin() && std::prev(next)->second > first;
    const std::uint64_t end = inside ? std::prev(next)->second : next == map.end() ? last : next->first;
    return end < last ? end : last;
}

void add(std::map<std::uint64_t, std::uint64_t> &map, std::uint64_t first, std::uint64_t last) {
    auto it = map.upper_bound(first);
    if (it != map.begin() && std::prev(it)->second >= first) it = std::prev(it), first = it->first;
    while (it != map.end() && it->first <= last) {
        if (it->second > last) last = it->second;
        it = map.erase(it);
    }
    map[first] = last;
}
void cut(std::map<std::uint64_t, std::uint64_t> &map, std::uint64_t first, std::uint64_t last) {
    auto it = map.upper_bound(first);
    if (it != map.begin() && std::prev(it)->second > first) it = std::prev(it);
    while (it != map.end() && it->first < last) {
        const auto [from, to] = *it;
        it = map.erase(it);
        if (from < first) map[from] = first;
        if (to > last) map[last] = to;
    }
}

bool map_at(std::uint64_t first, std::uint64_t last, int protection, int flags) {
    void *const wanted = reinterpret_cast<void *>(first);
    void *const result = mmap(wanted, last - first, protection, MAP_PRIVATE | MAP_ANONYMOUS | flags, -1, 0);
    if (result != MAP_FAILED && result != wanted) munmap(result, last - first);  // a system that ignores the flag
    return result == wanted;
}

/** Inaccessible again where the addresses are reserved, free elsewhere. */
void leave(Places &p, std::uint64_t first, std::uint64_t last) {
    for (std::uint64_t at = first, end; at < last; at = end) {
        bool reserved = false;
        end = piece(p.reserved, at, last, reserved);
        int flags = MAP_FIXED;
#ifdef MAP_NORESERVE
        flags |= MAP_NORESERVE;
#endif
        if (!reserved || !map_at(at, end, PROT_NONE, flags)) munmap(reinterpret_cast<void *>(at), end - at);
    }
    cut(p.runs, first, last);
}
}  // namespace

void host_places::Reserve(std::uint64_t first, std::uint64_t last) {
    if (first >= last) return;
    Places &p = places();
    std::lock_guard<std::mutex> lock(p.mutex);
    add(p.reserved, first, last);
}

bool host_places::Take(std::uint64_t address, std::uint64_t size) {
    // The address and the size arrive from the network.
    constexpr std::uint64_t kHighest = std::uint64_t{1} << 62;
    if (address < page() || size == 0 || address > kHighest || size > kHighest) return false;
    const std::uint64_t first = address / page() * page(), last = (address + size + page() - 1) / page() * page();
    Places &p = places();
    std::lock_guard<std::mutex> lock(p.mutex);
    std::map<std::uint64_t, std::uint64_t> fresh;
    for (std::uint64_t at = first, end; at < last; at = end) {
        bool mine = false, reserved = false;
        end = piece(p.runs, at, last, mine);
        if (mine) continue;
        end = piece(p.reserved, at, end, reserved);
        bool good = false;
        // What is mapped there is the reservation. Elsewhere it could be anything, which must stay.
        if (reserved) good = map_at(at, end, PROT_READ | PROT_WRITE, MAP_FIXED);
#ifdef MAP_FIXED_NOREPLACE
        else good = map_at(at, end, PROT_READ | PROT_WRITE, MAP_FIXED_NOREPLACE);
#endif
        if (!good) {
            for (const auto &[from, to] : fresh) leave(p, from, to);
            return false;
        }
        fresh[at] = end;
        add(p.runs, at, end);
    }
    p.blocks.emplace(address, size);
    return true;
}

bool host_places::Return(std::uint64_t address) {
    Places &p = places();
    std::lock_guard<std::mutex> lock(p.mutex);
    const auto it = p.blocks.find(address);
    if (it == p.blocks.end()) return false;
    const std::uint64_t first = address / page() * page(), last = (address + it->second + page() - 1) / page() * page();
    p.blocks.erase(it);
    // Without the pages of the blocks that remain.
    std::map<std::uint64_t, std::uint64_t> unused{{first, last}};
    for (const auto &[other, size] : p.blocks)
        cut(unused, other / page() * page(), (other + size + page() - 1) / page() * page());
    for (const auto &[from, to] : unused) leave(p, from, to);
    return true;
}

bool host_places::Taken(std::uint64_t address) {
    Places &p = places();
    std::lock_guard<std::mutex> lock(p.mutex);
    return p.blocks.count(address) != 0;
}
