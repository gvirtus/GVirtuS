/**
 * NVML lists every GPU of the machine, while CUDA only those of CUDA_VISIBLE_DEVICES,
 * in an order of its own. A client must see one set of GPUs: the ones of CUDA.
 */
#include <dlfcn.h>
#include <gvirtus/backend/Arguments.h>
#include <nvml.h>

#include <cstdio>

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
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["nvmlDeviceGetCount"] = table["nvmlDeviceGetCount_v2"] = count;
    table["nvmlDeviceGetHandleByIndex"] = table["nvmlDeviceGetHandleByIndex_v2"] = by_index;
    table["nvmlDeviceGetIndex"] = index_of;
}
