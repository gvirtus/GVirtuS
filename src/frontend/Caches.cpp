#include <gvirtus/frontend/Caches.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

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
struct Known {
    std::shared_mutex mutex;
    std::map<std::pair<int, int>, int> attributes;
    std::map<std::pair<std::uint64_t, int>, Answer> blocks;
    std::set<const void *> contexts;
    std::map<const void *, unsigned> flags;
    std::atomic<std::uint64_t> moment{1};
    std::atomic<pid_t> owner{0};
    /** With the lock held for writing. */
    void Own() {
        if (owner == getpid()) return;
        attributes.clear(), blocks.clear(), contexts.clear(), flags.clear();
        owner = getpid();
    }
};
Known &known() {
    static Known *k = new Known();  // used until the end of the process
    return *k;
}
/** The value of `key`, if this process knows it. */
template <class Map, class Key, class Value>
bool look(const Map Known::*map, const Key &key, Value *value) {
    Known &k = known();
    std::shared_lock<std::shared_mutex> lock(k.mutex);
    if (k.owner != getpid()) return false;
    const auto i = (k.*map).find(key);
    if (i == (k.*map).end()) return false;
    *value = i->second;
    return true;
}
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
    Known &k = known();
    std::unique_lock<std::shared_mutex> lock(k.mutex);
    k.flags.clear();
}

bool DeviceAttribute(int device, int attribute, int *value) {
    return look(&Known::attributes, std::make_pair(device, attribute), value);
}
void RememberDeviceAttribute(int device, int attribute, int value) {
    constexpr int kComputeMode = 20;
    if (attribute == kComputeMode) return;
    Known &k = known();
    std::unique_lock<std::shared_mutex> lock(k.mutex);
    k.Own();
    k.attributes[{device, attribute}] = value;
}

void Answer::Give(void *data) const {
    for (unsigned i = 0; i < sizeof(bytes); i++)
        if (written >> i & 1) static_cast<unsigned char *>(data)[i] = bytes[i];
}
std::uint64_t Moment() { return known().moment; }
bool AboutBlock(std::uint64_t block, int question, Answer *answer) {
    return block != 0 && look(&Known::blocks, std::make_pair(block, question), answer);
}
void RememberAboutBlock(std::uint64_t block, int question, const Answer &answer, std::uint64_t moment) {
    constexpr size_t kMost = 65536;  // blocks that were freed are never looked for again: they go all together
    if (block == 0) return;
    Known &k = known();
    std::unique_lock<std::shared_mutex> lock(k.mutex);
    k.Own();
    if (k.moment != moment) return;
    if (k.blocks.size() >= kMost) k.blocks.clear();
    k.blocks[{block, question}] = answer;
}

bool GoodContext(const void *context) {
    Known &k = known();
    std::shared_lock<std::shared_mutex> lock(k.mutex);
    return k.owner == getpid() && k.contexts.count(context) != 0;
}
void RememberContext(const void *context, std::uint64_t moment) {
    Known &k = known();
    std::unique_lock<std::shared_mutex> lock(k.mutex);
    k.Own();
    if (k.moment == moment) k.contexts.insert(context);
}
bool ContextFlags(const void *context, unsigned *flags) { return look(&Known::flags, context, flags); }
void RememberContextFlags(const void *context, unsigned flags, std::uint64_t moment) {
    Known &k = known();
    std::unique_lock<std::shared_mutex> lock(k.mutex);
    k.Own();
    if (k.moment == moment) k.flags[context] = flags;
}
void ForgetContexts() {
    Known &k = known();
    std::unique_lock<std::shared_mutex> lock(k.mutex);
    k.moment++;
    k.blocks.clear(), k.contexts.clear(), k.flags.clear();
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
