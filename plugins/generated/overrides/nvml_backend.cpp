/**
 * NVML lists every GPU of the machine, while CUDA only those of CUDA_VISIBLE_DEVICES,
 * in an order of its own. A client must see one set of GPUs: the ones of CUDA.
 */
#include <dlfcn.h>
#include <gvirtus/backend/Arguments.h>
#include <nvml.h>
#include <nvml_declared.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <tuple>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
/** UUIDs of the GPUs visible to CUDA; none if CUDA does not work. */
const std::vector<std::string> &visible() {
    static const std::vector<std::string> list = [] {
        std::vector<std::string> found;
        void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (driver == nullptr) return found;
        const auto init = reinterpret_cast<int (*)(unsigned)>(dlsym(driver, "cuInit"));
        const auto count = reinterpret_cast<int (*)(int *)>(dlsym(driver, "cuDeviceGetCount"));
        const auto get = reinterpret_cast<int (*)(int *, int)>(dlsym(driver, "cuDeviceGet"));
        auto uuid = reinterpret_cast<int (*)(void *, int)>(dlsym(driver, "cuDeviceGetUuid_v2"));
        if (uuid == nullptr) uuid = reinterpret_cast<int (*)(void *, int)>(dlsym(driver, "cuDeviceGetUuid"));
        int devices = 0;
        if (!init || !count || !get || !uuid || init(0) != 0 || count(&devices) != 0) return found;
        for (int i = 0; i < devices; i++) {
            unsigned char b[16];
            int device;
            if (get(&device, i) != 0 || uuid(b, device) != 0) return std::vector<std::string>();
            char digits[37];
            int n = 0;
            for (int k = 0; k < 16; k++) {
                if (k == 4 || k == 6 || k == 8 || k == 10) digits[n++] = '-';
                n += snprintf(digits + n, sizeof(digits) - n, "%02x", b[k]);
            }
            // Instances of a partitioned GPU have UUIDs with another prefix.
            nvmlDevice_t handle;
            const std::string gpu = std::string("GPU-") + digits, instance = std::string("MIG-") + digits;
            found.push_back(nvmlDeviceGetHandleByUUID(gpu.c_str(), &handle) == NVML_SUCCESS ? gpu : instance);
        }
        return found;
    }();
    return list;
}

ROUTINE(count) {
    Arguments a(input);
    auto *result = a.Pointer<unsigned *>();
    const nvmlReturn_t error = nvmlDeviceGetCount_v2(result);
    if (error == NVML_SUCCESS && result != nullptr && !visible().empty()) *result = visible().size();
    return a.Finish(error);
}
ROUTINE(by_index) {
    Arguments a(input);
    const auto index = a.Value<unsigned>();
    auto *device = a.Pointer<nvmlDevice_t *>();
    if (visible().empty()) return a.Finish(nvmlDeviceGetHandleByIndex_v2(index, device));
    if (index >= visible().size()) return a.Finish(NVML_ERROR_INVALID_ARGUMENT);
    return a.Finish(nvmlDeviceGetHandleByUUID(visible()[index].c_str(), device));
}
ROUTINE(index_of) {
    Arguments a(input);
    const auto device = a.Value<nvmlDevice_t>();
    auto *index = a.Pointer<unsigned *>();
    nvmlReturn_t error = nvmlDeviceGetIndex(device, index);
    if (error == NVML_SUCCESS && index != nullptr)
        for (unsigned i = 0; i < visible().size(); i++) {
            nvmlDevice_t other;
            if (nvmlDeviceGetHandleByUUID(visible()[i].c_str(), &other) == NVML_SUCCESS && other == device) *index = i;
        }
    return a.Finish(error);
}

/** NVML names this process where a client expects to find itself. */
ROUTINE(server_process) {
    Arguments a(input);
    if (auto *process = a.Pointer<unsigned *>()) *process = static_cast<unsigned>(getpid());
    return a.Finish(NVML_SUCCESS);
}

/** The driver may be older than the header. */
template <class... Parameters>
nvmlReturn_t invoke(const char *name, Parameters... parameters) {
    const auto function = reinterpret_cast<nvmlReturn_t (*)(Parameters...)>(dlsym(RTLD_DEFAULT, name));
    return function == nullptr ? NVML_ERROR_FUNCTION_NOT_FOUND : function(parameters...);
}

/** A structure with the address and the size of an array, see the client side. */
template <class... Values, class S, class E>
std::shared_ptr<Result> filled(Buffer &input, const char *name, E *S::*array, unsigned S::*count) {
    Arguments a(input);
    const std::tuple<Values...> values{a.Value<Values>()...};
    auto *s = a.Pointer<S *>();
    E *address = s == nullptr ? nullptr : s->*array;
    E none{};
    if (address != nullptr) {
        s->*array = &none;
        if (s->*count > 0) {
            size_t size = 0;
            const char *content = a.Content(size);
            if (size != static_cast<size_t>(s->*count) * sizeof(E))
                throw std::string("malformed request: size of an array");
            char *space = a.Space(size);
            memcpy(space, content, size);
            s->*array = reinterpret_cast<E *>(space);
        }
    }
    const nvmlReturn_t error = std::apply([&](auto... v) { return invoke(name, v..., s); }, values);
    if (s != nullptr) s->*array = address;
    return a.Finish(error);
}
#define FILLED(name, S, array, count, ...) \
    ROUTINE(name##_filled) { return filled<__VA_ARGS__>(input, #name, &S::array, &S::count); }
#ifdef nvmlProcessDetailList_v1
FILLED(nvmlDeviceGetRunningProcessDetailList, nvmlProcessDetailList_t, procArray, numProcArrayEntries, nvmlDevice_t)
#endif
#ifdef nvmlProcessesUtilizationInfo_v1
FILLED(nvmlDeviceGetProcessesUtilizationInfo, nvmlProcessesUtilizationInfo_t, procUtilArray, processSamplesCount,
       nvmlDevice_t)
#endif
#ifdef nvmlVgpuInstancesUtilizationInfo_v1
FILLED(nvmlDeviceGetVgpuInstancesUtilizationInfo, nvmlVgpuInstancesUtilizationInfo_t, vgpuUtilArray, vgpuInstanceCount,
       nvmlDevice_t)
#endif
#ifdef nvmlVgpuProcessesUtilizationInfo_v1
FILLED(nvmlDeviceGetVgpuProcessesUtilizationInfo, nvmlVgpuProcessesUtilizationInfo_t, vgpuProcUtilArray,
       vgpuProcessCount, nvmlDevice_t)
#endif
#ifdef nvmlEccSramUniqueUncorrectedErrorCounts_v1
FILLED(nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts, nvmlEccSramUniqueUncorrectedErrorCounts_t, entries, entryCount,
       nvmlDevice_t)
#endif
#ifdef nvmlVgpuPlacementList_v2
FILLED(nvmlDeviceGetVgpuTypeSupportedPlacements, nvmlVgpuPlacementList_t, placementIds, count, nvmlDevice_t,
       nvmlVgpuTypeId_t)
FILLED(nvmlDeviceGetVgpuTypeCreatablePlacements, nvmlVgpuPlacementList_t, placementIds, count, nvmlDevice_t,
       nvmlVgpuTypeId_t)
#endif
#ifdef nvmlActiveVgpuInstanceInfo_v1
FILLED(nvmlGpuInstanceGetActiveVgpus, nvmlActiveVgpuInstanceInfo_t, vgpuInstances, vgpuCount, nvmlGpuInstance_t)
FILLED(nvmlGpuInstanceGetCreatableVgpus, nvmlVgpuTypeIdInfo_t, vgpuTypeIds, vgpuCount, nvmlGpuInstance_t)
FILLED(nvmlGpuInstanceGetVgpuTypeCreatablePlacements, nvmlVgpuCreatablePlacementInfo_t, placementIds, count,
       nvmlGpuInstance_t)
#endif
#ifdef nvmlSystemEventSetWaitRequest_v1
FILLED(nvmlSystemEventSetWait, nvmlSystemEventSetWaitRequest_t, data, dataSize, )
#endif
#ifdef GVIRTUS_NVML_PRM
FILLED(nvmlDeviceReadPRMCounters_v1, nvmlPRMCounterList_v1_t, counters, numCounters, nvmlDevice_t)
#endif
#ifdef GVIRTUS_HAS_nvmlSystemGetCPER_v1
FILLED(nvmlSystemGetCPER_v1, nvmlGetCPER_v1_t, buffer, bufferSize, )
#endif
#ifdef GVIRTUS_HAS_nvmlDeviceGetNvLinkTelemetrySamples_v1
/** Input and result of the same size, which must be the one that the structure states. */
char *both(Arguments &a, size_t expected) {
    size_t size = 0;
    const char *content = a.Content(size);
    if (size != expected) throw std::string("malformed request: size of an array");
    char *space = a.Space(size);
    memcpy(space, content, size);
    return space;
}
ROUTINE(telemetry) {
    using Sample = nvmlNvlinkTelemetrySample_v1_t;
    using Value = unsigned long long;
    Arguments a(input);
    const auto device = a.Value<nvmlDevice_t>();
    auto *request = a.Pointer<nvmlNvlinkTelemetrySamples_v1_t *>();
    if (request != nullptr && request->telemetrySamples != nullptr && request->telemetryCount > 0) {
        const size_t count = request->telemetryCount;
        auto *list = reinterpret_cast<Sample *>(both(a, count * sizeof(Sample)));
        request->telemetrySamples = list;
        for (size_t i = 0; i < count; i++)
            if (list[i].samples != nullptr && list[i].sampleCount > 0)
                list[i].samples = reinterpret_cast<Value *>(both(a, list[i].sampleCount * sizeof(Value)));
    }
    return a.Finish(invoke("nvmlDeviceGetNvLinkTelemetrySamples_v1", device, request));
}
#endif
#ifdef NVML_GPM_METRICS_GET_VERSION
ROUTINE(metrics) {
    Arguments a(input);
    auto *request = a.Pointer<nvmlGpmMetricsGet_t *>();
    const unsigned count = request == nullptr ? 0 : std::min<unsigned>(request->numMetrics, NVML_GPM_METRIC_MAX);
    std::vector<const char **> texts(3 * count);
    for (const char **&text : texts) text = a.Pointer<const char **>();
    for (unsigned i = 0; i < count; i++) request->metrics[i].metricInfo = {};  // addresses of the client
    const nvmlReturn_t error = invoke("nvmlGpmMetricsGet", request);
    for (unsigned i = 0; i < count; i++) {
        const auto &names = request->metrics[i].metricInfo;
        *texts[3 * i] = names.shortName, *texts[3 * i + 1] = names.longName, *texts[3 * i + 2] = names.unit;
    }
    return a.Finish(error);
}
#endif
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["nvmlDeviceGetCount"] = table["nvmlDeviceGetCount_v2"] = count;
    table["nvmlDeviceGetHandleByIndex"] = table["nvmlDeviceGetHandleByIndex_v2"] = by_index;
    table["nvmlDeviceGetIndex"] = index_of;
    table["gvirtusServerProcess"] = server_process;
#ifdef nvmlProcessDetailList_v1
    table["nvmlDeviceGetRunningProcessDetailList"] = nvmlDeviceGetRunningProcessDetailList_filled;
#endif
#ifdef nvmlProcessesUtilizationInfo_v1
    table["nvmlDeviceGetProcessesUtilizationInfo"] = nvmlDeviceGetProcessesUtilizationInfo_filled;
#endif
#ifdef nvmlVgpuInstancesUtilizationInfo_v1
    table["nvmlDeviceGetVgpuInstancesUtilizationInfo"] = nvmlDeviceGetVgpuInstancesUtilizationInfo_filled;
#endif
#ifdef nvmlVgpuProcessesUtilizationInfo_v1
    table["nvmlDeviceGetVgpuProcessesUtilizationInfo"] = nvmlDeviceGetVgpuProcessesUtilizationInfo_filled;
#endif
#ifdef nvmlEccSramUniqueUncorrectedErrorCounts_v1
    table["nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts"] = nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts_filled;
#endif
#ifdef nvmlVgpuPlacementList_v2
    table["nvmlDeviceGetVgpuTypeSupportedPlacements"] = nvmlDeviceGetVgpuTypeSupportedPlacements_filled;
    table["nvmlDeviceGetVgpuTypeCreatablePlacements"] = nvmlDeviceGetVgpuTypeCreatablePlacements_filled;
#endif
#ifdef nvmlActiveVgpuInstanceInfo_v1
    table["nvmlGpuInstanceGetActiveVgpus"] = nvmlGpuInstanceGetActiveVgpus_filled;
    table["nvmlGpuInstanceGetCreatableVgpus"] = nvmlGpuInstanceGetCreatableVgpus_filled;
    table["nvmlGpuInstanceGetVgpuTypeCreatablePlacements"] = nvmlGpuInstanceGetVgpuTypeCreatablePlacements_filled;
#endif
#ifdef nvmlSystemEventSetWaitRequest_v1
    table["nvmlSystemEventSetWait"] = nvmlSystemEventSetWait_filled;
#endif
#ifdef GVIRTUS_NVML_PRM
    table["nvmlDeviceReadPRMCounters_v1"] = nvmlDeviceReadPRMCounters_v1_filled;
#endif
#ifdef GVIRTUS_HAS_nvmlSystemGetCPER_v1
    table["nvmlSystemGetCPER_v1"] = nvmlSystemGetCPER_v1_filled;
#endif
#ifdef GVIRTUS_HAS_nvmlDeviceGetNvLinkTelemetrySamples_v1
    table["nvmlDeviceGetNvLinkTelemetrySamples_v1"] = telemetry;
#endif
#ifdef NVML_GPM_METRICS_GET_VERSION
    table["nvmlGpmMetricsGet"] = metrics;
#endif
}
