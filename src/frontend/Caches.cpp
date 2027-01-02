#include <gvirtus/frontend/Caches.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <set>
#include <unordered_map>

namespace gvirtus::frontend::caches {
namespace {
// Primary contexts: one word for each device, read without a lock on every launch. 0: unknown; otherwise the
// flags shifted by one, with the lowest bit set. A forked child is another session, with contexts of its own.
constexpr int kDevices = 64;
std::atomic<std::uint64_t> primary[kDevices];
std::atomic<pid_t> primary_owner{0};

struct Modes {
    std::mutex mutex;
    struct Handle {
        int current;
        std::set<int> accepted;
    };
    std::unordered_map<const void *, Handle> handles;
    pid_t owner = 0;
};
Modes &modes() {
    static Modes *m = new Modes();  // used until the end of the process
    return *m;
}
}  // namespace

bool ActivePrimaryContext(int device, unsigned *flags) {
    if (device < 0 || device >= kDevices || primary_owner.load(std::memory_order_acquire) != getpid()) return false;
    const std::uint64_t word = primary[device].load(std::memory_order_acquire);
    if (word == 0) return false;
    *flags = static_cast<unsigned>(word >> 1);
    return true;
}

void RememberActivePrimaryContext(int device, unsigned flags) {
    if (device < 0 || device >= kDevices) return;
    const pid_t self = getpid();
    // First what the parent knew: another thread may look as soon as the owner is this process.
    if (primary_owner.load(std::memory_order_acquire) != self) ForgetPrimaryContexts(), primary_owner = self;
    primary[device].store((static_cast<std::uint64_t>(flags) << 1) | 1, std::memory_order_release);
}

void ForgetPrimaryContexts() {
    for (auto &word : primary) word.store(0, std::memory_order_release);
}

bool MathMode(const void *handle, int *mode) {
    Modes &m = modes();
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.owner != getpid()) return false;
    const auto i = m.handles.find(handle);
    if (i == m.handles.end()) return false;
    *mode = i->second.current;
    return true;
}

void RememberMathMode(const void *handle, int mode) {
    Modes &m = modes();
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.owner != getpid()) m.handles.clear(), m.owner = getpid();
    auto &h = m.handles[handle];
    h.current = mode;
    h.accepted.insert(mode);
}

bool AcceptedMathMode(const void *handle, int mode) {
    Modes &m = modes();
    std::lock_guard<std::mutex> lock(m.mutex);
    if (m.owner != getpid()) return false;
    const auto i = m.handles.find(handle);
    return i != m.handles.end() && i->second.accepted.count(mode) != 0;
}

void ForgetHandle(const void *handle) {
    Modes &m = modes();
    std::lock_guard<std::mutex> lock(m.mutex);
    m.handles.erase(handle);
}
}  // namespace gvirtus::frontend::caches
