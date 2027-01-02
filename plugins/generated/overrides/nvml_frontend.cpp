/**
 * Functions of NVML that fill an array whose address and size are in a structure.
 * The array travels after the structure, and the client keeps its own address.
 *
 * Functions of NVML that name processes. A program looks for its own number in the
 * lists, but the GPU is used by the process of the server that works for it: the two
 * numbers are exchanged, in both directions.
 */
#include <gvirtus/frontend/Call.h>
#include <nvml.h>
#include <nvml_declared.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using gvirtus::frontend::Call;
namespace servers = gvirtus::frontend::servers;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{NVML_ERROR_NOT_SUPPORTED, NVML_ERROR_DRIVER_NOT_LOADED,
                                                NVML_ERROR_UNKNOWN};

/** The array is copied first: it may be in memory that the device shares, which has an address of its own there. */
template <class S, class E, class... Values>
nvmlReturn_t filled(const char *routine, S *s, E *S::*array, unsigned S::*count, Values... values) {
    Call call(routine);
    (call.Value(values), ...);
    S copy{};
    std::vector<E> elements;
    if (s != nullptr) {
        copy = *s;
        if (s->*array != nullptr) elements.assign(s->*array, s->*array + s->*count);
    }
    call.InOut(s == nullptr ? nullptr : &copy, sizeof(copy));
    if (!elements.empty()) {
        call.In(elements.data(), elements.size() * sizeof(E));
        call.Out(elements.data(), elements.size() * sizeof(E));
    }
    if (call.Invoke() && s != nullptr) {
        if (call.Status(kErrors) == NVML_SUCCESS) std::copy(elements.begin(), elements.end(), s->*array);
        copy.*array = s->*array;
        *s = copy;
    }
    return static_cast<nvmlReturn_t>(call.Status(kErrors));
}

/** The process of the server that works for this one, or 0. A forked process has another. */
unsigned server_process() {
    static std::atomic<std::uint64_t> all[servers::kLimit];  // this process, and the one of each server
    auto &known = all[servers::Current()];
    const auto self = static_cast<std::uint64_t>(getpid());
    const std::uint64_t pair = known.load();
    if (pair >> 32 == self) return static_cast<unsigned>(pair);
    unsigned process = 0;
    Call call("gvirtusServerProcess");
    call.Out(&process, sizeof(process));
    if (!call.Invoke() || call.Status(kErrors) != NVML_SUCCESS || process == 0) return 0;
    known.store(self << 32 | process);
    return process;
}
/**
 * The number of a process on the other side. An exchange, because another process of
 * the server may have the number of this one: two would look the same otherwise.
 */
unsigned translated(unsigned process) {
    const unsigned server = server_process(), self = static_cast<unsigned>(getpid());
    if (server == 0) return process;
    return process == server ? self : process == self ? server : process;
}
void translate(unsigned &process) { process = translated(process); }
template <class T>
void translate(T &entry) {
    translate(entry.pid);
}

template <class T>
nvmlReturn_t processes(const char *routine, nvmlDevice_t device, unsigned *count, T *list) {
    const servers::Scope scope(servers::Of(device));
    const unsigned room = count == nullptr ? 0 : *count;
    nvmlReturn_t status;
    {
        Call call(routine);
        call.Value(device);
        call.InOut(count, sizeof(*count));
        call.InOut(list, room * sizeof(*list));
        call.Invoke();
        status = static_cast<nvmlReturn_t>(call.Status(kErrors));
    }
    if (status == NVML_SUCCESS && list != nullptr && count != nullptr)
        for (unsigned i = 0; i < std::min(room, *count); i++) translate(list[i]);
    return status;
}
template <class S, class E>
nvmlReturn_t translated_list(nvmlReturn_t status, S *s, E *S::*array, unsigned S::*count) {
    if (status == NVML_SUCCESS && s != nullptr && s->*array != nullptr)
        for (unsigned i = 0; i < s->*count; i++) translate((s->*array)[i]);
    return status;
}
}  // namespace

#define OVERRIDE_LIST(type, name, element)                                           \
    OVERRIDE(type, name, nvmlDevice_t device, unsigned *count, element *list) {      \
        return processes(#name, device, count, list);                                \
    }
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetComputeRunningProcesses, nvmlProcessInfo_v1_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetComputeRunningProcesses_v2, nvmlProcessInfo_v2_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetComputeRunningProcesses_v3, nvmlProcessInfo_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetGraphicsRunningProcesses, nvmlProcessInfo_v1_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetGraphicsRunningProcesses_v2, nvmlProcessInfo_v2_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetGraphicsRunningProcesses_v3, nvmlProcessInfo_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetMPSComputeRunningProcesses, nvmlProcessInfo_v1_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetMPSComputeRunningProcesses_v2, nvmlProcessInfo_v2_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetMPSComputeRunningProcesses_v3, nvmlProcessInfo_t)
OVERRIDE_LIST(nvmlReturn_t, nvmlDeviceGetAccountingPids, unsigned)

OVERRIDE(nvmlReturn_t, nvmlDeviceGetProcessUtilization, nvmlDevice_t device, nvmlProcessUtilizationSample_t *list,
         unsigned *count, unsigned long long since) {
    const servers::Scope scope(servers::Of(device));
    const unsigned room = count == nullptr ? 0 : *count;
    nvmlReturn_t status;
    {
        Call call("nvmlDeviceGetProcessUtilization");
        call.Value(device);
        call.InOut(list, room * sizeof(*list));
        call.InOut(count, sizeof(*count));
        call.Value(since);
        call.Invoke();
        status = static_cast<nvmlReturn_t>(call.Status(kErrors));
    }
    if (status == NVML_SUCCESS && list != nullptr && count != nullptr)
        for (unsigned i = 0; i < std::min(room, *count); i++) translate(list[i]);
    return status;
}
OVERRIDE(nvmlReturn_t, nvmlDeviceGetAccountingStats, nvmlDevice_t device, unsigned process,
         nvmlAccountingStats_t *stats) {
    const servers::Scope scope(servers::Of(device));
    translate(process);
    Call call("nvmlDeviceGetAccountingStats");
    call.Value(device);
    call.Value(process);
    call.InOut(stats, sizeof(*stats));
    call.Invoke();
    return static_cast<nvmlReturn_t>(call.Status(kErrors));
}
#ifdef GVIRTUS_HAS_nvmlDeviceGetAccountingStats_v2
OVERRIDE(nvmlReturn_t, nvmlDeviceGetAccountingStats_v2, nvmlDevice_t device, nvmlAccountingStats_v2_t *stats) {
    const servers::Scope scope(servers::Of(device));
    nvmlAccountingStats_v2_t copy{};
    if (stats != nullptr) copy = *stats, translate(copy);
    nvmlReturn_t status;
    {
        Call call("nvmlDeviceGetAccountingStats_v2");
        call.Value(device);
        call.InOut(stats == nullptr ? nullptr : &copy, sizeof(copy));
        call.Invoke();
        status = static_cast<nvmlReturn_t>(call.Status(kErrors));
    }
    if (stats != nullptr) translate(copy), *stats = copy;
    return status;
}
#endif
/** The name is the command line of the process, which for this one is known here. */
OVERRIDE(nvmlReturn_t, nvmlSystemGetProcessName, unsigned process, char *name, unsigned length) {
    const bool own = process == static_cast<unsigned>(getpid()) && name != nullptr && length > 0;
    translate(process);
    char ignored[64];
    const unsigned room = own ? std::min<unsigned>(length, sizeof(ignored)) : length;
    nvmlReturn_t status;
    {
        Call call("nvmlSystemGetProcessName");
        call.Value(process);
        call.Out(own ? ignored : name, room);
        call.Value(room);
        call.Invoke();
        status = static_cast<nvmlReturn_t>(call.Status(kErrors));
    }
    if (!own || status != NVML_SUCCESS) return status;
    std::ifstream file("/proc/self/cmdline", std::ios::binary);
    const std::string line((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const size_t size = std::min<size_t>(line.size(), length - 1);
    memcpy(name, line.data(), size);
    name[size] = 0;
    return status;
}

#ifdef nvmlProcessDetailList_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetRunningProcessDetailList, nvmlDevice_t device, nvmlProcessDetailList_t *list) {
    using List = nvmlProcessDetailList_t;
    const servers::Scope scope(servers::Of(device));
    const auto status =
        filled("nvmlDeviceGetRunningProcessDetailList", list, &List::procArray, &List::numProcArrayEntries, device);
    return translated_list(status, list, &List::procArray, &List::numProcArrayEntries);
}
#endif
#ifdef nvmlProcessesUtilizationInfo_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetProcessesUtilizationInfo, nvmlDevice_t device,
         nvmlProcessesUtilizationInfo_t *info) {
    using Info = nvmlProcessesUtilizationInfo_t;
    const servers::Scope scope(servers::Of(device));
    const auto status = filled("nvmlDeviceGetProcessesUtilizationInfo", info, &Info::procUtilArray,
                               &Info::processSamplesCount, device);
    return translated_list(status, info, &Info::procUtilArray, &Info::processSamplesCount);
}
#endif
#ifdef nvmlVgpuInstancesUtilizationInfo_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetVgpuInstancesUtilizationInfo, nvmlDevice_t device,
         nvmlVgpuInstancesUtilizationInfo_t *info) {
    using Info = nvmlVgpuInstancesUtilizationInfo_t;
    return filled("nvmlDeviceGetVgpuInstancesUtilizationInfo", info, &Info::vgpuUtilArray, &Info::vgpuInstanceCount,
                  device);
}
#endif
#ifdef nvmlVgpuProcessesUtilizationInfo_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetVgpuProcessesUtilizationInfo, nvmlDevice_t device,
         nvmlVgpuProcessesUtilizationInfo_t *info) {
    using Info = nvmlVgpuProcessesUtilizationInfo_t;
    return filled("nvmlDeviceGetVgpuProcessesUtilizationInfo", info, &Info::vgpuProcUtilArray, &Info::vgpuProcessCount,
                  device);
}
#endif
#ifdef nvmlEccSramUniqueUncorrectedErrorCounts_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts, nvmlDevice_t device,
         nvmlEccSramUniqueUncorrectedErrorCounts_t *counts) {
    using Counts = nvmlEccSramUniqueUncorrectedErrorCounts_t;
    return filled("nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts", counts, &Counts::entries, &Counts::entryCount,
                  device);
}
#endif
#ifdef nvmlVgpuPlacementList_v2
OVERRIDE(nvmlReturn_t, nvmlDeviceGetVgpuTypeSupportedPlacements, nvmlDevice_t device, nvmlVgpuTypeId_t type,
         nvmlVgpuPlacementList_t *list) {
    using List = nvmlVgpuPlacementList_t;
    return filled("nvmlDeviceGetVgpuTypeSupportedPlacements", list, &List::placementIds, &List::count, device, type);
}
OVERRIDE(nvmlReturn_t, nvmlDeviceGetVgpuTypeCreatablePlacements, nvmlDevice_t device, nvmlVgpuTypeId_t type,
         nvmlVgpuPlacementList_t *list) {
    using List = nvmlVgpuPlacementList_t;
    return filled("nvmlDeviceGetVgpuTypeCreatablePlacements", list, &List::placementIds, &List::count, device, type);
}
#endif
#ifdef nvmlActiveVgpuInstanceInfo_v1
OVERRIDE(nvmlReturn_t, nvmlGpuInstanceGetActiveVgpus, nvmlGpuInstance_t instance, nvmlActiveVgpuInstanceInfo_t *info) {
    using Info = nvmlActiveVgpuInstanceInfo_t;
    return filled("nvmlGpuInstanceGetActiveVgpus", info, &Info::vgpuInstances, &Info::vgpuCount, instance);
}
OVERRIDE(nvmlReturn_t, nvmlGpuInstanceGetCreatableVgpus, nvmlGpuInstance_t instance, nvmlVgpuTypeIdInfo_t *info) {
    using Info = nvmlVgpuTypeIdInfo_t;
    return filled("nvmlGpuInstanceGetCreatableVgpus", info, &Info::vgpuTypeIds, &Info::vgpuCount, instance);
}
OVERRIDE(nvmlReturn_t, nvmlGpuInstanceGetVgpuTypeCreatablePlacements, nvmlGpuInstance_t instance,
         nvmlVgpuCreatablePlacementInfo_t *info) {
    using Info = nvmlVgpuCreatablePlacementInfo_t;
    return filled("nvmlGpuInstanceGetVgpuTypeCreatablePlacements", info, &Info::placementIds, &Info::count, instance);
}
#endif
#ifdef nvmlSystemEventSetWaitRequest_v1
OVERRIDE(nvmlReturn_t, nvmlSystemEventSetWait, nvmlSystemEventSetWaitRequest_t *request) {
    using Request = nvmlSystemEventSetWaitRequest_t;
    return filled("nvmlSystemEventSetWait", request, &Request::data, &Request::dataSize);
}
#endif
#ifdef GVIRTUS_NVML_PRM
OVERRIDE(nvmlReturn_t, nvmlDeviceReadPRMCounters_v1, nvmlDevice_t device, nvmlPRMCounterList_v1_t *list) {
    using List = nvmlPRMCounterList_v1_t;
    return filled("nvmlDeviceReadPRMCounters_v1", list, &List::counters, &List::numCounters, device);
}
#endif
#ifdef GVIRTUS_HAS_nvmlSystemGetCPER_v1
OVERRIDE(nvmlReturn_t, nvmlSystemGetCPER_v1, nvmlGetCPER_v1_t *request) {
    using Request = nvmlGetCPER_v1_t;
    return filled("nvmlSystemGetCPER_v1", request, &Request::buffer, &Request::bufferSize);
}
#endif
#ifdef GVIRTUS_HAS_nvmlDeviceGetNvLinkTelemetrySamples_v1
/** Each element of the array has an array. */
OVERRIDE(nvmlReturn_t, nvmlDeviceGetNvLinkTelemetrySamples_v1, nvmlDevice_t device,
         nvmlNvlinkTelemetrySamples_v1_t *request) {
    Call call("nvmlDeviceGetNvLinkTelemetrySamples_v1");
    call.Value(device);
    std::vector<nvmlNvlinkTelemetrySample_v1_t> list;
    if (request != nullptr && request->telemetrySamples != nullptr)
        list.assign(request->telemetrySamples, request->telemetrySamples + request->telemetryCount);
    std::vector<std::vector<unsigned long long>> values;
    for (const auto &one : list) {
        values.emplace_back();
        if (one.samples != nullptr) values.back().assign(one.samples, one.samples + one.sampleCount);
    }
    call.In(request, sizeof(*request));
    auto both = [&call](void *data, size_t size) {
        if (size == 0) return;
        call.In(data, size);
        call.Out(data, size);
    };
    both(list.data(), list.size() * sizeof(list[0]));
    for (auto &some : values) both(some.data(), some.size() * sizeof(some[0]));
    if (call.Invoke())
        for (size_t i = 0; i < list.size(); i++) {
            auto &one = request->telemetrySamples[i];
            std::copy(values[i].begin(), values[i].end(), one.samples);
            list[i].samples = one.samples;
            one = list[i];
        }
    return static_cast<nvmlReturn_t>(call.Status(kErrors));
}
#endif
#ifdef NVML_GPM_METRICS_GET_VERSION
/** The names of the metrics are strings of the library: they are returned one by one. */
OVERRIDE(nvmlReturn_t, nvmlGpmMetricsGet, nvmlGpmMetricsGet_t *request) {
    Call call("nvmlGpmMetricsGet");
    call.InOut(request, sizeof(*request));
    const unsigned count = request == nullptr ? 0 : std::min<unsigned>(request->numMetrics, NVML_GPM_METRIC_MAX);
    std::vector<const char *> texts(3 * count);
    for (const char *&text : texts) call.OutString(&text);
    if (call.Invoke())
        for (unsigned i = 0; i < count; i++) {
            auto &names = request->metrics[i].metricInfo;
            names.shortName = const_cast<char *>(texts[3 * i]);
            names.longName = const_cast<char *>(texts[3 * i + 1]);
            names.unit = const_cast<char *>(texts[3 * i + 2]);
        }
    return static_cast<nvmlReturn_t>(call.Status(kErrors));
}
#endif
