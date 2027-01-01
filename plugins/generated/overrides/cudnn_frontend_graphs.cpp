/**
 * Operations described as graphs. The addresses of their tensors are in a list, and what each one means is in the
 * description of the graph: this file remembers the descriptors, to know which addresses are of numbers that the
 * library reads on the host, and how long are the tensors that a program left in its own memory.
 */
#include <cudnn_declared.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>

#include "cudnn_client.h"

using namespace gvirtus::frontend;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr ErrorCodes kErrors{3000, 4000, 4000};
enum Operation { kExecute, kPopulate, kUpdate };  // as in the backend
constexpr const char *kFunctions[] = {"cudnnBackendExecute", "cudnnBackendPopulateCudaGraph",
                                      "cudnnBackendUpdateCudaGraph"};

struct Attribute {
    int type = 0;
    std::int64_t count = 0;
    std::string content;
    std::vector<std::int64_t> Numbers() const {
        std::vector<std::int64_t> numbers(content.size() / sizeof(std::int64_t));
        if (!numbers.empty()) memcpy(numbers.data(), content.data(), numbers.size() * sizeof(std::int64_t));
        return numbers;
    }
};
struct Node {
    std::map<int, Attribute> attributes;
    std::map<int, std::vector<std::shared_ptr<Node>>> parts;  // descriptors that it is made of
    std::shared_ptr<Node> origin;                             // the one that the library filled it from
    bool on_host = false;                                     // a list with addresses that mean nothing to the device
    std::int64_t Number(int name, std::int64_t missing) const {
        const auto found = attributes.find(name);
        if (found == attributes.end() || found->second.content.empty()) return missing;
        std::int64_t value = 0;
        memcpy(&value, found->second.content.data(), std::min(found->second.content.size(), sizeof(value)));
        return value;
    }
};
std::mutex mutex;
std::unordered_map<const void *, std::shared_ptr<Node>> nodes;

std::shared_ptr<Node> node(const void *descriptor) {  // with the lock
    auto &found = nodes[descriptor];
    if (found == nullptr) found = std::make_shared<Node>();
    return found;
}

/** What may be asked later: of the tensors, and of the lists of addresses. */
bool matters(int name) { return name >= 900 && name < 1100; }

/** True if the device knows it. */
bool placed(std::int64_t address) {
    return address == 0 || AddressSpace::Find(reinterpret_cast<const void *>(address));
}

/** The tensors of a graph, by their number. */
void collect(const std::shared_ptr<Node> &from, std::set<const Node *> &seen,
             std::map<std::int64_t, std::shared_ptr<Node>> &tensors) {
    if (from == nullptr || !seen.insert(from.get()).second) return;
    if (from->attributes.count(CUDNN_ATTR_TENSOR_UNIQUE_ID) != 0)
        tensors[from->Number(CUDNN_ATTR_TENSOR_UNIQUE_ID, 0)] = from;
    collect(from->origin, seen, tensors);
    for (const auto &list : from->parts)
        for (const auto &part : list.second) collect(part, seen, tensors);
}

Extent numbers_of(const Node &tensor, std::int64_t n) {
    return dnn::Numbers(n, static_cast<cudnnDataType_t>(tensor.Number(CUDNN_ATTR_TENSOR_DATA_TYPE, -1)));
}

Extent extent(const Node &tensor) {
    const Extent unknown = Line(kUnknown, 1);
    const auto sizes = tensor.attributes.find(CUDNN_ATTR_TENSOR_DIMENSIONS);
    const auto strides = tensor.attributes.find(CUDNN_ATTR_TENSOR_STRIDES);
    if (sizes == tensor.attributes.end() || strides == tensor.attributes.end()) return unknown;
    const auto d = sizes->second.Numbers(), s = strides->second.Numbers();
    if (d.size() != s.size()) return unknown;
    std::int64_t last = 0;
    for (size_t i = 0; i < d.size(); i++) {
        if (d[i] <= 0 || s[i] < 0) return unknown;  // given later, or never
        last += (d[i] - 1) * s[i];
    }
    return numbers_of(tensor, (last + 1) * tensor.Number(CUDNN_ATTR_TENSOR_VECTOR_COUNT, 1));
}

/**
 * With a list that the backend builds for this call only. The numbers go with the request. The tensors have a copy on
 * the device or, if a graph of CUDA uses them later, one that is exchanged each time the graph is launched. The library
 * does not say which ones it writes: those that do not change are left alone.
 */
cudnnStatus_t run(Operation operation, cudnnHandle_t handle, cudnnBackendDescriptor_t plan,
                  const std::shared_ptr<Node> &list, cudaGraph_t graph) {
    std::map<std::int64_t, std::shared_ptr<Node>> tensors;
    std::map<int, Attribute> attributes;
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::set<const Node *> seen;
        collect(node(plan), seen, tensors);
        attributes = list->attributes;
    }
    const auto identifiers = attributes[CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS].Numbers();
    const auto addresses = attributes[CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS].Numbers();
    const auto area = attributes[CUDNN_ATTR_VARIANT_PACK_WORKSPACE].Numbers();
    attributes.erase(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS);
    attributes.erase(CUDNN_ATTR_VARIANT_PACK_WORKSPACE);
    const bool measurable = attributes.lower_bound(1010) == attributes.end();  // no sizes for this execution only
    bool waits = false;
    graph_memory::Links links;
    int error = 0;

    Call call("gvirtusGraphDnn", kFunctions[operation]);
    call.On(handle, dnn::StreamOf);
    call.Value<int>(operation);
    call.Value(handle);
    call.Value(plan);
    call.Value(graph);
    call.Value<std::uint64_t>(attributes.size());
    for (const auto &attribute : attributes) {
        call.Value<int>(attribute.first);
        call.Value<int>(attribute.second.type);
        call.Value<std::int64_t>(attribute.second.count);
        call.In(attribute.second.content.data(), attribute.second.content.size());
    }
    if (!list->parts.empty()) call.Refuse("host memory in a list with descriptors");
    call.Value<std::uint64_t>(addresses.size());
    for (size_t i = 0; i < addresses.size(); i++) {
        void *const pointer = reinterpret_cast<void *>(addresses[i]);
        if (call.Placed(pointer)) continue;
        const auto found = i < identifiers.size() ? tensors.find(identifiers[i]) : tensors.end();
        if (found == tensors.end()) {
            call.Refuse("host memory for a tensor that the graph does not describe");
            continue;
        }
        const Node &tensor = *found->second;
        if (tensor.Number(CUDNN_ATTR_TENSOR_IS_BY_VALUE, 0) != 0) {
            const Extent number = numbers_of(tensor, 1);
            number.known ? call.In(pointer, number.Span()) : call.Refuse("a number of unknown type");
            continue;
        }
        const Extent e = extent(tensor);
        if (!measurable || !e.known) {
            call.Refuse("host memory for a tensor of a graph");
            continue;
        }
        if (operation == kExecute) {
            call.Touched(pointer, e);
            waits = true;
            continue;
        }
        void *const copy = graph_memory::Make(pointer, e.Span(), true, links, error);
        if (error == 0 && !links.empty()) links.back()->unsure = true;
        call.Remote(reinterpret_cast<std::uint64_t>(copy));
    }
    void *const workspace = area.empty() ? nullptr : reinterpret_cast<void *>(area[0]);
    if (!call.Placed(workspace)) {
        std::int64_t size = -1, count = 0;
        const bool known = cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1,
                                                    &count, &size) == CUDNN_STATUS_SUCCESS;
        if (operation == kExecute || !known)
            call.WorkArea(known ? size : -1);
        else
            call.Remote(reinterpret_cast<std::uint64_t>(graph_memory::MakeWork(workspace, size, links, error)));
    }
    if (error != 0) call.Refuse("host memory for a graph");
    if (!waits && operation == kExecute) call.Post(); else call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS || operation == kExecute) return status;
    // The same plan can be added more than once; an update gives new addresses to what it added.
    if (operation == kPopulate)
        graph_memory::AttachMore(graph, plan, std::move(links));
    else
        graph_memory::Attach(graph, plan, std::move(links));
    return status;
}

/** The list, if the library cannot use it as it is. */
std::shared_ptr<Node> ours(const void *list) {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = nodes.find(list);
    return found != nodes.end() && found->second->on_host ? found->second : nullptr;
}
}  // namespace

OVERRIDE(cudnnStatus_t, cudnnBackendSetAttribute, cudnnBackendDescriptor_t descriptor, cudnnBackendAttributeName_t name,
         cudnnBackendAttributeType_t type, int64_t count, const void *elements) {
    const size_t size = count > 0 && elements != nullptr ? count * CudnnTypeSize(type) : 0;
    std::vector<std::uint64_t> addresses;
    if (type == CUDNN_TYPE_VOID_PTR && size > 0) {
        addresses.resize(count);
        memcpy(addresses.data(), elements, size);
        for (std::uint64_t &address : addresses) address = Call::DeviceAddress(address);
    }
    Call call("cudnnBackendSetAttribute");
    call.Value(descriptor);
    call.Value(name);
    call.Value(type);
    call.Value(count);
    call.In(addresses.empty() ? elements : addresses.data(), size);
    call.Post();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS || size == 0) return status;

    std::lock_guard<std::mutex> lock(mutex);
    if (type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
        std::vector<std::shared_ptr<Node>> parts;
        for (int64_t i = 0; i < count; i++)
            parts.push_back(node(static_cast<const cudnnBackendDescriptor_t *>(elements)[i]));
        node(descriptor)->parts[name] = std::move(parts);
    } else if (matters(name)) {
        const auto n = node(descriptor);
        n->attributes[name] = {static_cast<int>(type), count, std::string(static_cast<const char *>(elements), size)};
        if (type == CUDNN_TYPE_VOID_PTR) {
            n->on_host = false;
            for (const auto &attribute : n->attributes) {
                if (attribute.second.type != CUDNN_TYPE_VOID_PTR) continue;
                const auto list = attribute.second.Numbers();
                n->on_host = n->on_host || !std::all_of(list.begin(), list.end(), placed);
            }
        }
    }
    return status;
}

OVERRIDE(cudnnStatus_t, cudnnBackendGetAttribute, cudnnBackendDescriptor_t const descriptor,
         cudnnBackendAttributeName_t const name, cudnnBackendAttributeType_t const type, int64_t const requested,
         int64_t *count, void *elements) {
    const bool filled = type == CUDNN_TYPE_BACKEND_DESCRIPTOR;
    Call call("cudnnBackendGetAttribute");
    call.Value(descriptor);
    call.Value(name);
    call.Value(type);
    call.Value(requested);
    call.InOut(count, sizeof(*count));
    call.OutCounted(elements, static_cast<size_t>(requested), count, CudnnTypeSize(type), filled);
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status != CUDNN_STATUS_SUCCESS || elements == nullptr) return status;
    const int64_t n = count == nullptr ? requested : std::min<int64_t>(requested, *count);
    if (filled) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto origin = node(descriptor);
        for (int64_t i = 0; i < n; i++) {
            const auto part = node(static_cast<cudnnBackendDescriptor_t *>(elements)[i]);
            if (part != origin) part->origin = origin;
        }
    } else if (type == CUDNN_TYPE_VOID_PTR) {
        for (int64_t i = 0; i < n; i++) sparse::OriginalWork(static_cast<void **>(elements) + i, sizeof(void *));
    }
    return status;
}

OVERRIDE(cudnnStatus_t, cudnnBackendDestroyDescriptor, cudnnBackendDescriptor_t descriptor) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        nodes.erase(descriptor);  // those made of it keep what they need
    }
    Call call("cudnnBackendDestroyDescriptor");
    call.Value(descriptor);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

OVERRIDE(cudnnStatus_t, cudnnBackendExecute, cudnnHandle_t handle, cudnnBackendDescriptor_t plan,
         cudnnBackendDescriptor_t list) {
    if (const auto own = ours(list)) return run(kExecute, handle, plan, own, nullptr);
    Call call("cudnnBackendExecute");
    call.Value(handle);
    call.Value(plan);
    call.Value(list);
    call.Post();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}

#ifdef GVIRTUS_HAS_cudnnBackendPopulateCudaGraph
OVERRIDE(cudnnStatus_t, cudnnBackendPopulateCudaGraph, cudnnHandle_t handle, cudnnBackendDescriptor_t plan,
         cudnnBackendDescriptor_t list, cudaGraph_t graph) {
    if (const auto own = ours(list)) return run(kPopulate, handle, plan, own, graph);
    Call call("cudnnBackendPopulateCudaGraph");
    call.Value(handle);
    call.Value(plan);
    call.Value(list);
    call.Value(graph);
    call.Invoke();
    return static_cast<cudnnStatus_t>(call.Status(kErrors));
}
#endif
#ifdef GVIRTUS_HAS_cudnnBackendUpdateCudaGraph
OVERRIDE(cudnnStatus_t, cudnnBackendUpdateCudaGraph, cudnnHandle_t handle, cudnnBackendDescriptor_t plan,
         cudnnBackendDescriptor_t list, cudaGraph_t graph) {
    if (const auto own = ours(list)) return run(kUpdate, handle, plan, own, graph);
    Call call("cudnnBackendUpdateCudaGraph");
    call.Value(handle);
    call.Value(plan);
    call.Value(list);
    call.Value(graph);
    call.Invoke();
    const auto status = static_cast<cudnnStatus_t>(call.Status(kErrors));
    if (status == CUDNN_STATUS_SUCCESS) graph_memory::Attach(graph, plan, {});  // no host memory any more
    return status;
}
#endif
