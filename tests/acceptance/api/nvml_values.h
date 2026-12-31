/** Objects of NVML for the sequences of calls; see core_sequences.py. */
#pragma once
#include "sequence.h"
#include <nvml.h>
namespace api {
/** The GPU of the test: the first one that CUDA sees, which may not be the first of NVML. */
template <class T>
void make(Env&, nvmlDevice_t* device, const std::string&) {
    static const nvmlDevice_t shared = [] {
        nvmlDevice_t d = nullptr;
        nvmlInit_v2();
        const char* index = getenv("API_NVML_INDEX");
        nvmlDeviceGetHandleByIndex_v2(index ? atoi(index) : 0, &d);
        return d;
    }();
    *device = shared;
}
MAKE(nvmlEventSet_t, nvmlEventSetCreate)
#ifdef NVML_GPM_METRICS_GET_VERSION
MAKE(nvmlGpmSample_t, nvmlGpmSampleAlloc)
#endif
/** NVML refuses everything before it is initialized. */
inline void start(Env& e) { e.Object<nvmlDevice_t>("device", make<float>); }
/** Zeros, but for the version that many structures start with. */
template <class T>
T* structure(Env& e, const char* name, unsigned version) {
    std::vector<char> content(sizeof(T));
    const unsigned word = static_cast<unsigned>(sizeof(T)) | version << 24;
    if (version != 0) memcpy(content.data(), &word, sizeof(word));
    return reinterpret_cast<T*>(e.Given<char>(name, content));
}
/** The identifiers of the GPU, as the library writes them. */
inline const char* identity(Env& e, int which) {
    static char text[3][96];
    const nvmlDevice_t d = e.Object<nvmlDevice_t>("device", make<float>);
    nvmlPciInfo_t pci{};
    nvmlDeviceGetUUID(d, text[0], sizeof(text[0]));
    nvmlDeviceGetSerial(d, text[1], sizeof(text[1]));
    if (nvmlDeviceGetPciInfo_v3(d, &pci) == NVML_SUCCESS) memcpy(text[2], pci.busId, sizeof(pci.busId));
    return text[which];
}
/** Four constant properties: ECC mode, pending ECC mode, links, sum of their errors. */
inline nvmlFieldValue_t* fields(Env& e) {
    std::vector<nvmlFieldValue_t> v(4);
    memset(v.data(), 0, v.size() * sizeof(v[0]));
    v[0].fieldId = NVML_FI_DEV_ECC_CURRENT, v[1].fieldId = NVML_FI_DEV_ECC_PENDING;
    v[2].fieldId = NVML_FI_DEV_NVLINK_LINK_COUNT, v[3].fieldId = NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL;
    return e.Given<nvmlFieldValue_t>("values", v);
}
/** Zeros after a version that is a small number. */
template <class T>
T* plain(Env& e, const char* name) {
    T value{};
    value.version = 1;
    return e.Given<T>(name, {value});
}
/** A structure with room for some elements; not compared, for it contains an address. */
template <class T, class E>
T* array(Env& e, E* T::*elements, unsigned T::*count, unsigned version) {
    T* s = structure<T>(e, "structure", version);
    // Bytes: a vector of structures would have anything in the padding.
    s->*elements = reinterpret_cast<E*>(e.Given<char>("elements", std::vector<char>(64 * sizeof(E))));
    s->*count = 64;
    e.Ignore("structure");
    return s;
}
inline nvmlGpmMetricsGet_t* metrics(Env& e) {
    nvmlGpmMetricsGet_t* m = plain<nvmlGpmMetricsGet_t>(e, "metrics");
    m->numMetrics = 2;
    m->sample1 = e.Object<nvmlGpmSample_t>("gpmSample", make<float>);
    m->sample2 = e.Object<nvmlGpmSample_t>("second", make<float>);
    m->metrics[0].metricId = NVML_GPM_METRIC_GRAPHICS_UTIL, m->metrics[1].metricId = NVML_GPM_METRIC_SM_UTIL;
    return m;
}
/** Two samples, one with room for its values. A template, because older headers do not have the structure. */
template <class T>
T* telemetry(Env& e) {
    T* s = structure<T>(e, "structure", 0);
    using Sample = std::remove_pointer_t<decltype(s->telemetrySamples)>;
    std::vector<Sample> samples(2);
    samples[1].sampleCount = 4;
    samples[1].samples = e.Given<unsigned long long>("values", {1, 2, 3, 4});
    s->telemetrySamples = e.Given<Sample>("samples", samples);
    s->telemetryCount = 2;
    e.Ignore("structure"), e.Ignore("samples");
    return s;
}
inline nvmlPciInfo_t* address(Env& e) {
    nvmlPciInfo_t* pci = structure<nvmlPciInfo_t>(e, "pciInfo", 0);
    nvmlDeviceGetPciInfo_v3(e.Object<nvmlDevice_t>("device", make<float>), pci);
    return pci;
}
}  // namespace api
