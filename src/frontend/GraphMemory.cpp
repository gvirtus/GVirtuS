#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/GraphMemory.h>
#include <gvirtus/frontend/HostFunctions.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <set>

namespace gvirtus::frontend::graph_memory {
namespace {
constexpr ErrorCodes kErrors{801, 999, 999};
constexpr int kCaptureActive = 1;  // cudaStreamCaptureStatusActive, CU_STREAM_CAPTURE_STATUS_ACTIVE

using Nodes = std::map<const void *, Links>;
struct Records {
    std::mutex mutex;
    std::map<const void *, Nodes> graphs;                      // also the executable ones
    std::map<const void *, const void *> owners;               // node -> graph
    std::map<const void *, std::set<const void *>> contained;  // graph -> bodies of its conditional nodes
    Nodes orphans;  // nodes of graphs that are not known: any graph may have them
    std::map<unsigned long long, Links> captures;
    std::multimap<const void *, Links> running;
    std::set<const void *> recaptured;
};
Records &records() {
    static auto *instance = new Records();
    return *instance;
}
std::atomic<int> captures{0};

void append(Links &all, const Nodes &nodes) {
    for (const auto &entry : nodes) all.insert(all.end(), entry.second.begin(), entry.second.end());
}
/** What a graph uses, with the bodies of its conditional nodes. */
void collect(const void *graph, Nodes &nodes) {
    const auto it = records().graphs.find(graph);
    if (it != records().graphs.end()) nodes.insert(it->second.begin(), it->second.end());
    const auto bodies = records().contained.find(graph);
    if (bodies == records().contained.end()) return;
    for (const void *body : bodies->second) collect(body, nodes);
}

/** Memory that is written through a block must not be used through another. */
bool coherent(const Links &links) {
    Links sorted = links;
    const auto first = [](const std::shared_ptr<Link> &l) { return reinterpret_cast<std::uintptr_t>(l->host); };
    std::sort(sorted.begin(), sorted.end(), [&](const auto &a, const auto &b) { return first(a) < first(b); });
    for (size_t i = 0; i < sorted.size(); i++)
        for (size_t k = i + 1; k < sorted.size() && first(sorted[k]) < first(sorted[i]) + sorted[i]->size; k++)
            if (sorted[i]->block != sorted[k]->block && (sorted[i]->written || sorted[k]->written)) return false;
    return true;
}

/** The memory of the graphs that run is shared with the functions they call. */
void surround(const std::function<void()> &run) {
    Links links;
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        for (const auto &entry : records().running) links.insert(links.end(), entry.second.begin(), entry.second.end());
    }
    for (const auto &l : links) l->Pull();
    run();
    for (const auto &l : links) l->Push();
}
}  // namespace

Block::~Block() {
    if (address == nullptr) return;
    const servers::Scope scope(server);
    if (visible) AddressSpace::Remove(address);
    Call call(device ? "gvirtusWorkUnlink" : "cudaFreeHost");
    call.Remote(reinterpret_cast<std::uint64_t>(address));
    call.Invoke();
}
void Link::Push() const {
    if (size == 0) return;
    const servers::Scope scope(block->server);
    Call call(block->device ? "gvirtusWorkPoke" : "gvirtusHostPoke");
    call.Value(reinterpret_cast<std::uint64_t>(Address()));
    call.Value<std::uint64_t>(size);
    call.In(content.empty() ? host : content.data(), size);
    call.Invoke();
}
void Link::Pull() const {
    if (!written || size == 0) return;
    const servers::Scope scope(block->server);
    std::vector<char> received(unsure ? size : 0);
    Call call(block->device ? "gvirtusWorkPeek" : "gvirtusHostPeek");
    call.Value(reinterpret_cast<std::uint64_t>(Address()));
    call.Value<std::uint64_t>(size);
    call.Out(unsure ? received.data() : host, size);
    // Memory that was only read could be protected against writes.
    if (call.Invoke() && unsure && memcmp(host, received.data(), size) != 0) memcpy(host, received.data(), size);
}

namespace {
/** The blocks that exist, in the order in which they are searched: the mirrors are the first. */
struct Blocks {
    std::mutex mutex;
    std::vector<std::weak_ptr<Block>> mirrors, all;
};
Blocks &blocks() {
    static auto *value = new Blocks();
    return *value;
}
std::shared_ptr<Block> search(std::vector<std::weak_ptr<Block>> &list, std::uintptr_t first, std::uintptr_t last) {
    for (size_t i = 0; i < list.size();) {
        auto block = list[i].lock();
        if (block == nullptr) {
            list[i] = list.back();
            list.pop_back();
            continue;
        }
        if (block->server == servers::Current() && first < block->last && last > block->first && first >= block->host &&
            last <= block->host + block->size)
            return block;
        i++;
    }
    return nullptr;
}
int allocate(const char *routine, Block &block) {
    Call call(routine);
    call.InOut(&block.address, sizeof(void *));
    call.Value<std::uint64_t>(block.size);
    call.Invoke();
    const int error = call.Status(kErrors);
    if (error != 0) block.address = nullptr;
    return error;
}
}  // namespace

std::shared_ptr<Block> WorkBlock(size_t size) {
    auto block = std::make_shared<Block>();
    block->device = true;
    block->size = std::max<size_t>(size, 16);  // an empty array has an address too
    if (allocate("gvirtusWorkLink", *block) != 0) return nullptr;
    AddressSpace::Add(block->address, block->size, AddressSpace::Kind::Device);
    block->visible = true;
    return block;
}

std::shared_ptr<Block> Mirror(const void *pointer, size_t size) {
    const auto first = reinterpret_cast<std::uintptr_t>(pointer);
    std::lock_guard<std::mutex> lock(blocks().mutex);
    if (size > 0)
        if (auto block = search(blocks().mirrors, first, first + size)) return block;
    auto block = WorkBlock(size);
    if (block == nullptr) return block;
    block->host = block->first = first;
    block->last = first + size;
    blocks().mirrors.push_back(block);
    return block;
}

std::shared_ptr<Link> Use(const std::shared_ptr<Block> &block, const void *host, size_t size, bool written) {
    auto link = std::make_shared<Link>();
    link->host = const_cast<void *>(host), link->size = size, link->written = written, link->block = block;
    return link;
}

void *MakeList(const void *list, std::vector<char> content, Links &links, int &error) {
    if (error != 0 || content.empty()) return nullptr;
    auto block = std::make_shared<Block>();
    block->host = reinterpret_cast<std::uintptr_t>(list);
    block->size = content.size();
    error = allocate("gvirtusHostLink", *block);
    if (error != 0) return nullptr;
    auto link = Use(block, list, content.size(), false);
    link->original.assign(static_cast<const char *>(list), static_cast<const char *>(list) + content.size());
    link->content = std::move(content);
    links.push_back(link);
    return block->address;
}

void *Make(const void *pointer, size_t size, bool written, Links &links, int &error, bool kernel) {
    if (error != 0 || size == 0 || pointer == nullptr) return const_cast<void *>(pointer);
    auto entry = std::make_shared<Link>();
    entry->host = const_cast<void *>(pointer);
    entry->size = size;
    entry->written = written;
    const auto first = reinterpret_cast<std::uintptr_t>(pointer), last = first + size;

    std::lock_guard<std::mutex> lock(blocks().mutex);
    if (kernel) entry->block = search(blocks().mirrors, first, last);
    if (entry->block == nullptr) entry->block = search(blocks().all, first, last);
    if (entry->block == nullptr) {
        // Larger than needed, for other parts of the same memory; only what the links name is ever exchanged.
        constexpr std::uintptr_t kUnit = 64 * 1024;
        entry->block = std::make_shared<Block>();
        entry->block->host = first / kUnit * kUnit;
        entry->block->size = (last + kUnit - 1) / kUnit * kUnit - entry->block->host;
        error = allocate("gvirtusHostLink", *entry->block);
        if (error != 0) return nullptr;
        blocks().all.push_back(entry->block);
    }
    Block &block = *entry->block;
    block.first = block.first == 0 ? first : std::min(block.first, first);
    block.last = std::max(block.last, last);
    links.push_back(entry);
    return entry->Address();
}

void *MakeWork(const void *pointer, size_t size, Links &links, int &error) {
    if (error != 0 || pointer == nullptr) return nullptr;
    static auto *mutex = new std::mutex();
    static auto *areas = new std::map<const void *, std::weak_ptr<Block>>();
    std::lock_guard<std::mutex> lock(*mutex);
    auto entry = std::make_shared<Link>();  // of no size: there is nothing to exchange
    for (auto it = areas->begin(); it != areas->end();) it = it->second.expired() ? areas->erase(it) : std::next(it);
    const auto found = areas->find(pointer);
    if (found != areas->end()) entry->block = found->second.lock();
    if (entry->block == nullptr || entry->block->size < size || entry->block->server != servers::Current()) {
        entry->block = std::make_shared<Block>();
        entry->block->device = true;
        entry->block->size = size;
        error = allocate("gvirtusWorkLink", *entry->block);
        if (error != 0) return nullptr;
        (*areas)[pointer] = entry->block;
    }
    links.push_back(entry);
    return entry->block->address;
}

void Attach(const void *graph, const void *node, Links links) {
    Links released;  // destroyed without the lock
    std::lock_guard<std::mutex> lock(records().mutex);
    if (graph == nullptr) {
        const auto it = records().owners.find(node);
        if (it != records().owners.end()) graph = it->second;
    } else {
        records().owners[node] = graph;
    }
    Nodes &nodes = graph == nullptr ? records().orphans : records().graphs[graph];
    const auto it = nodes.find(node);
    if (it != nodes.end()) {
        released.swap(it->second);
        nodes.erase(it);
    }
    if (!links.empty()) nodes[node] = std::move(links);
}
void AttachMore(const void *graph, const void *key, Links links) {
    std::lock_guard<std::mutex> lock(records().mutex);
    auto &all = records().graphs[graph][key];
    all.insert(all.end(), links.begin(), links.end());
}
void AttachExecutable(const void *graph, const void *node, Links links) {
    std::lock_guard<std::mutex> lock(records().mutex);
    records().graphs[graph][node].swap(links);
}
void Contain(const void *graph, const void *body) {
    std::lock_guard<std::mutex> lock(records().mutex);
    records().contained[graph].insert(body);
}
void Inherit(const void *to, const void *from, const void *through) {
    Nodes source, released;
    std::lock_guard<std::mutex> lock(records().mutex);
    collect(from, source);
    source.insert(records().orphans.begin(), records().orphans.end());
    if (source.empty() && through != nullptr) return;
    if (to == nullptr) {  // a node is changed
        const auto owner = records().owners.find(through);
        if (owner != records().owners.end()) to = owner->second;
    }
    auto &target = to == nullptr ? records().orphans : records().graphs[to];
    if (through == nullptr) {
        released.swap(target);
        target = std::move(source);
        return;
    }
    Links all;
    append(all, source);
    target[through] = std::move(all);
}
void Forget(const void *graph) {
    Nodes released;
    std::lock_guard<std::mutex> lock(records().mutex);
    const auto it = records().graphs.find(graph);
    if (it != records().graphs.end()) {
        released.swap(it->second);
        records().graphs.erase(it);
    }
    // The bodies of its conditional nodes end with it.
    const auto bodies = records().contained.find(graph);
    if (bodies == records().contained.end()) return;
    for (const void *body : bodies->second) {
        const auto nodes = records().graphs.find(body);
        if (nodes == records().graphs.end()) continue;
        for (auto &entry : nodes->second) released[entry.first] = std::move(entry.second);
        records().graphs.erase(nodes);
    }
    records().contained.erase(bodies);
}

void Unlink(const void *node, void *&address) {
    std::lock_guard<std::mutex> lock(records().mutex);
    const auto found = [&](const Links &links) {
        for (const auto &l : links) {
            const auto offset = reinterpret_cast<std::uintptr_t>(address) - reinterpret_cast<std::uintptr_t>(l->Address());
            if (offset >= l->size) continue;
            address = static_cast<char *>(l->host) + offset;
            return true;
        }
        return false;
    };
    const auto owner = records().owners.find(node);
    if (owner != records().owners.end() && found(records().graphs[owner->second][node])) return;
    // The nodes made by a capture have no owner here.
    for (const auto &capture : records().captures)
        if (found(capture.second)) return;
    for (const auto &graph : records().graphs)
        for (const auto &entry : graph.second)
            if (found(entry.second)) return;
    for (const auto &entry : records().orphans)
        if (found(entry.second)) return;
    AddressSpace::Range range;
    if (AddressSpace::FindRemote(address, &range))  // pinned memory, which needs no link
        address = reinterpret_cast<void *>(range.base + (reinterpret_cast<std::uintptr_t>(address) - range.remote));
}

void CaptureBegins() { captures++; }
void RecaptureBegins(const void *graph) {
    captures++;
    std::lock_guard<std::mutex> lock(records().mutex);
    records().recaptured.insert(graph);
}
bool NoCapture() { return captures == 0; }
bool Capturing(bool per_thread, const void *stream, unsigned long long &id) {
    id = 0;
    if (captures == 0) return false;
    int state = 0;
    Call call("gvirtusCaptureState");
    call.Value<int>(per_thread);
    call.Value(stream);
    call.InOut(&state, sizeof(state));
    call.InOut(&id, sizeof(id));
    call.Invoke();
    return call.Status(kErrors) == 0 && state == kCaptureActive;
}
void Keep(unsigned long long id, const Links &links) {
    std::lock_guard<std::mutex> lock(records().mutex);
    auto &all = records().captures[id];
    all.insert(all.end(), links.begin(), links.end());
}
void CaptureEnds(bool active, unsigned long long id, const void *graph) {
    if (!active) return;
    captures--;
    Nodes released;
    Links links;
    std::lock_guard<std::mutex> lock(records().mutex);
    if (graph != nullptr && records().recaptured.erase(graph) != 0) released.swap(records().graphs[graph]);
    const auto it = records().captures.find(id);
    if (it == records().captures.end()) return;
    links.swap(it->second);
    records().captures.erase(it);
    if (graph != nullptr)
        for (const auto &l : links) records().graphs[graph][l.get()] = {l};
}

int Launch(const void *graph, const std::function<int()> &submit, const std::function<int()> &wait) {
    Links links;
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        const auto it = records().graphs.find(graph);
        if (it != records().graphs.end()) append(links, it->second);
    }
    if (links.empty()) return submit();
    for (const auto &l : links)
        if (!l->original.empty() && memcmp(l->host, l->original.data(), l->size) != 0) {
            Frontend::Warn("a list of addresses in host memory changed after the capture of a graph: not supported");
            return kErrors.unsupported;
        }
    if (!coherent(links)) {
        Frontend::Warn("a graph copies to and from parts of host memory that overlap in a way that is not supported");
        return kErrors.unsupported;
    }
    // Written blocks too: a copy with gaps must not alter what lies between rows.
    for (const auto &l : links) l->Push();
    std::multimap<const void *, Links>::iterator position;
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        position = records().running.emplace(graph, links);
    }
    int error = submit();
    if (error == 0) error = wait();
    {
        std::lock_guard<std::mutex> lock(records().mutex);
        records().running.erase(position);
    }
    if (error == 0)
        for (const auto &l : links) l->Pull();
    return error;
}

void *Publish(void (*function)(void *), void *data) {
    static std::once_flag once;
    std::call_once(once, [] { host_functions::SetSurroundings(surround); });
    return host_functions::Publish(function, data);
}
}  // namespace gvirtus::frontend::graph_memory
