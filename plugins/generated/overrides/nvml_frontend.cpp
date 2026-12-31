/**
 * Functions of NVML that fill an array whose address and size are in a structure.
 * The array travels after the structure, and the client keeps its own address.
 */
#include <gvirtus/frontend/Call.h>
#include <nvml.h>
#include <nvml_declared.h>

#include <algorithm>
#include <vector>

using gvirtus::frontend::Call;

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
}  // namespace

#ifdef nvmlProcessDetailList_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetRunningProcessDetailList, nvmlDevice_t device, nvmlProcessDetailList_t *list) {
    using List = nvmlProcessDetailList_t;
    return filled("nvmlDeviceGetRunningProcessDetailList", list, &List::procArray, &List::numProcArrayEntries, device);
}
#endif
#ifdef nvmlProcessesUtilizationInfo_v1
OVERRIDE(nvmlReturn_t, nvmlDeviceGetProcessesUtilizationInfo, nvmlDevice_t device,
         nvmlProcessesUtilizationInfo_t *info) {
    using Info = nvmlProcessesUtilizationInfo_t;
    return filled("nvmlDeviceGetProcessesUtilizationInfo", info, &Info::procUtilArray, &Info::processSamplesCount,
                  device);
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
