#include <gvirtus/frontend/SparseObjects.h>

#include <algorithm>
#include <atomic>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Call;
using gvirtus::frontend::Extent;
using gvirtus::frontend::sparse::Array;
using gvirtus::frontend::sparse::Object;

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{801, 999, 999};
constexpr int kHostToDevice = 1, kDeviceToHost = 2, kDeviceToDevice = 3;

void *allocate(size_t size) {
    void *device = nullptr;
    size = std::max<size_t>(size, 16);  // an empty array has an address too
    Call call("cudaMalloc");
    call.InOut(&device, sizeof(device));
    call.Value<size_t>(size);
    if (!call.Invoke() || call.Status(kErrors) != 0) return nullptr;
    AddressSpace::Add(device, size, AddressSpace::Kind::Device);
    return device;
}

void release(const void *device) {
    AddressSpace::Remove(device);
    Call call("cudaFree");
    call.Opaque(device);
    call.Invoke();
}

bool upload(const void *device, const void *host, size_t size) {
    if (size == 0) return true;
    Call call("cudaMemcpy");
    call.Opaque(device);
    call.In(host, size);
    call.Value<size_t>(size);
    call.Value<int>(kHostToDevice);
    return call.Invoke() && call.Status(kErrors) == 0;
}

bool download(void *host, const void *device, size_t size) {
    if (size == 0) return true;
    Call call("cudaMemcpy");
    call.Out(host, size);
    call.Opaque(device);
    call.Value<size_t>(size);
    call.Value<int>(kDeviceToHost);
    return call.Invoke() && call.Status(kErrors) == 0;
}

struct Registry {
    std::mutex mutex;
    std::unordered_map<const void *, std::shared_ptr<Object>> objects;
};
Registry &registry() {
    static auto *value = new Registry();  // used until the process ends
    return *value;
}
/** Copies that exist: without any, operations have nothing to do. */
std::atomic<int> copies{0};

std::shared_ptr<Object> find(const void *handle) {
    std::lock_guard<std::mutex> lock(registry().mutex);
    const auto found = registry().objects.find(handle);
    return found == registry().objects.end() ? nullptr : found->second;
}
void keep(const void *handle, std::shared_ptr<Object> object) {
    std::lock_guard<std::mutex> lock(registry().mutex);
    std::swap(registry().objects[handle], object);  // the old one, a parameter, is destroyed after the lock
}

/** Gives a copy to an array of the program. Without one the address stays as it is, and the call is refused. */
void place(Array &array) {
    array.device = array.host;
    array.owned = false;
    if (array.host == nullptr) return;
    if (AddressSpace::Find(array.host)) {
        const auto address = reinterpret_cast<std::uintptr_t>(array.host);
        array.device = reinterpret_cast<const void *>(Call::DeviceAddress(address));
        return;
    }
    if (!array.extent.known) return;
    void *device = allocate(array.Size());
    if (device == nullptr) return;
    array.device = device;
    array.owned = true;
    copies++;
}

void drop(const Array &array) {
    if (!array.owned) return;
    release(array.device);
    copies--;
}

bool owns(const Object &object) {
    return std::any_of(object.arrays.begin(), object.arrays.end(), [](const Array &a) { return a.owned; });
}

void failed(const char *what) {
    gvirtus::frontend::Frontend::Warn(std::string("arrays in host memory could not be ") + what);
}

// Work areas
struct Area {
    const void *host, *handle;
    void *device;
    size_t size;
    std::set<const void *> states;
};
struct Areas {
    std::mutex mutex;
    std::map<std::string, std::int64_t> needs;
    std::list<Area> areas;    // the last used is the first
    std::list<Area> retired;  // no longer large enough, but something prepared still has their address
};
Areas &work() {
    static auto *value = new Areas();
    return *value;
}
/** Programs that take a new area for each operation do not fill the device. */
constexpr size_t kAreas = 16;
}  // namespace

namespace gvirtus::frontend::sparse {

Object::~Object() {
    for (const Array &array : arrays) drop(array);
}

New::New(std::int64_t rows, std::int64_t nonzeros, const char *setter) : mObject(std::make_shared<Object>()) {
    mObject->rows = rows, mObject->nonzeros = nonzeros, mObject->setter = setter;
}

const void *New::Place(const void *pointer, const Extent &extent, size_t element, bool entries) {
    Array array;
    array.host = pointer, array.extent = extent, array.element = element, array.entries = entries;
    place(array);
    mObject->arrays.push_back(array);
    return array.owned ? array.device : pointer;
}

void New::Keep(const void *handle) { keep(handle, std::move(mObject)); }

Change::Change(const void *handle) : mHandle(handle), mObject(find(handle)) {}

const void *Change::Place(int n, const void *pointer) {
    if (mObject == nullptr) return pointer;
    const int arrays = static_cast<int>(mObject->arrays.size());
    if (n < 0) n = arrays - 1;
    if (n < 0 || n >= arrays) return pointer;
    Array array = mObject->arrays[n];
    array.host = pointer;
    if (array.entries && pointer != nullptr && !AddressSpace::Find(pointer)) {
        if (!mObject->counted) {
            std::int64_t rows = 0, columns = 0, nonzeros = 0;
            Call call("cusparseSpMatGetSize");
            call.Value(mHandle);
            call.InOut(&rows, sizeof(rows));
            call.InOut(&columns, sizeof(columns));
            call.InOut(&nonzeros, sizeof(nonzeros));
            if (call.Invoke() && call.Status(kErrors) == 0) Counted(mHandle, &nonzeros);
        }
        array.extent = Line(mObject->counted ? mObject->nonzeros : kUnknown, array.element);
    }
    place(array);
    mChanges.emplace_back(n, array);
    return array.owned ? array.device : pointer;
}

void Change::Commit() {
    for (auto &change : mChanges) std::swap(mObject->arrays[change.first], change.second);
}

Change::~Change() {
    for (const auto &change : mChanges) drop(change.second);  // the old ones, or the new if the call failed
}

Use::Use(std::initializer_list<Operand> operands) {
    if (copies == 0) return;
    for (const Operand &operand : operands)
        if (const auto object = find(operand.handle)) Add(object, operand.written);
}

void Use::Add(const std::shared_ptr<Object> &object, bool written) {
    for (const auto &link : object->links) Add(link.object, link.written);
    if (!owns(*object)) return;
    if (!graph_memory::NoCapture()) {
        mRefused = true;
        return;
    }
    for (const Array &array : object->arrays)
        if (array.owned && !upload(array.device, array.host, array.Size())) failed("sent");
    mUsed.push_back({object, written});
}

void Use::Fetch() {
    if (std::none_of(mUsed.begin(), mUsed.end(), [](const Object::Link &used) { return used.written; })) return;
    {
        Call wait("cudaDeviceSynchronize");
        wait.Invoke();
    }
    for (const auto &used : mUsed) {
        if (!used.written) continue;
        for (const Array &array : used.object->arrays)
            if (array.owned && !download(const_cast<void *>(array.host), array.device, array.Size()))
                failed("received");
    }
}

void Link(const void *handle, std::initializer_list<Use::Operand> operands) {
    auto object = std::make_shared<Object>();
    for (const Use::Operand &operand : operands)
        if (const auto used = find(operand.handle)) object->links.push_back({used, operand.written});
    keep(handle, std::move(object));
}

void Uncounted(const void *handle) {
    if (const auto object = find(handle)) object->counted = false;
}

void Counted(const void *handle, const std::int64_t *nonzeros) {
    const auto object = find(handle);
    if (object != nullptr && nonzeros != nullptr) object->nonzeros = *nonzeros, object->counted = true;
}

bool CanBatch(const void *handle) {
    const auto object = find(handle);
    return object == nullptr || object->setter != nullptr || !owns(*object);
}

void Batch(const void *handle, std::int64_t count, std::initializer_list<std::int64_t> strides) {
    const auto object = find(handle);
    if (object == nullptr) return;
    const bool owned = owns(*object);
    const std::vector<Array> before = object->arrays;
    {
        Change change(handle);  // at its end releases the copies that were too small
        std::vector<const void *> addresses;
        for (size_t i = 0; i < object->arrays.size(); i++) {
            Array &array = object->arrays[i];
            array.count = std::max<std::int64_t>(count, 1);
            array.stride = *(strides.begin() + std::min(i, strides.size() - 1));
            if (owned) addresses.push_back(change.Set(static_cast<int>(i), array.host));
        }
        if (!owned) return;
        Call call(object->setter);
        call.Value(handle);
        for (const void *address : addresses) call.Opaque(address);
        if (call.Invoke() && call.Status(kErrors) == 0) return change.Commit();
    }
    object->arrays = before;
    failed("extended to the batch");
}

void Original(const void *handle, void *result, size_t size) {
    const auto object = result == nullptr ? nullptr : find(handle);
    if (object == nullptr) return;
    for (size_t i = 0; i + sizeof(void *) <= size; i += sizeof(void *)) {
        const void *address;
        memcpy(&address, static_cast<char *>(result) + i, sizeof(address));
        if (address == nullptr) continue;
        for (const Array &array : object->arrays)
            if (array.device == address) memcpy(static_cast<char *>(result) + i, &array.host, sizeof(address));
    }
}

Extent Factor(const void *handle, bool diagonal) {
    const auto object = find(handle);
    if (object == nullptr || object->links.empty() || object->links[0].object->arrays.empty()) return Line(kUnknown, 1);
    const Object &matrix = *object->links[0].object;
    return Line(diagonal ? matrix.rows : matrix.counted ? matrix.nonzeros : kUnknown, matrix.arrays.back().element);
}

void Destroy(const void *handle) {
    keep(handle, nullptr);
    {
        std::lock_guard<std::mutex> lock(registry().mutex);
        registry().objects.erase(handle);
    }
    std::lock_guard<std::mutex> lock(work().mutex);
    for (Area &area : work().areas) area.states.erase(handle);
    work().retired.remove_if([handle](Area &area) {
        if (area.states.erase(handle) == 0 || !area.states.empty()) return false;
        release(area.device);
        return true;
    });
}

void NeedWork(const char *family, std::int64_t size) {
    std::lock_guard<std::mutex> lock(work().mutex);
    std::int64_t &need = work().needs.emplace(family, size).first->second;
    need = std::max(need, size);
}

void *Work(void *pointer, const char *family, const void *handle, const void *state, bool first) {
    if (pointer == nullptr || AddressSpace::Find(pointer)) return pointer;
    if (!graph_memory::NoCapture()) return pointer;  // refused: a graph would use the area after it is released
    Areas &all = work();
    std::lock_guard<std::mutex> lock(all.mutex);
    const auto found =
        std::find_if(all.areas.begin(), all.areas.end(), [pointer](const Area &a) { return a.host == pointer; });
    if (found != all.areas.end()) {
        all.areas.splice(all.areas.begin(), all.areas, found);
        if (!first && found->states.count(state) != 0) return found->device;
    }
    const auto need = all.needs.find(family);
    if (need == all.needs.end() || need->second < 0) return pointer;  // nobody asked the size: the call is refused
    const auto size = static_cast<size_t>(need->second);
    if (found != all.areas.end() && found->size >= size) {
        found->handle = handle;
        return found->device;
    }
    void *device = allocate(size);
    if (device == nullptr) return pointer;
    if (found != all.areas.end()) {
        {
            Call copy("cudaMemcpy");
            copy.Opaque(device);
            copy.Opaque(found->device);
            copy.Value<size_t>(found->size);
            copy.Value<int>(kDeviceToDevice);
            copy.Invoke();
        }
        if (found->states.empty())
            release(found->device);
        else
            all.retired.push_back(*found);
        all.areas.erase(found);
    }
    all.areas.push_front({pointer, handle, device, std::max<size_t>(size, 16), {}});
    for (auto area = std::prev(all.areas.end()); all.areas.size() > kAreas && area != all.areas.begin();) {
        const auto last = area--;
        if (!last->states.empty()) continue;
        release(last->device);
        all.areas.erase(last);
    }
    return device;
}

void Prepared(const void *pointer, const void *state) {
    std::lock_guard<std::mutex> lock(work().mutex);
    for (Area &area : work().areas)
        if (area.device == pointer) area.states.insert(state);
}

void OriginalWork(void *result, size_t size) {
    if (result == nullptr || size != sizeof(void *)) return;
    std::lock_guard<std::mutex> lock(work().mutex);
    for (const Area &area : work().areas)
        if (memcmp(result, &area.device, sizeof(area.device)) == 0) {
            memcpy(result, &area.host, sizeof(area.host));
            return;
        }
    const void *address;
    memcpy(&address, result, sizeof(address));
    AddressSpace::Range range;
    // An address of the backend: that it could also be one of the client, for something else, means nothing.
    if (address == nullptr || !AddressSpace::FindRemote(address, &range)) return;
    address = reinterpret_cast<const void *>(range.base + (reinterpret_cast<std::uintptr_t>(address) - range.remote));
    memcpy(result, &address, sizeof(address));
}

void ForgetWork(const void *handle) {
    std::lock_guard<std::mutex> lock(work().mutex);
    for (auto *list : {&work().areas, &work().retired})
        list->remove_if([handle](const Area &area) {
            if (area.handle != handle) return false;
            release(area.device);
            return true;
        });
}
}  // namespace gvirtus::frontend::sparse
