/** Constant tables of cuRAND, copied once into the client. */
#include <curand.h>
#include <gvirtus/frontend/Call.h>

#include <map>
#include <mutex>
#include <vector>

using gvirtus::frontend::Call;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{999, 999, 999};
constexpr size_t kDimensions = 20000;  // fixed by the documentation

template <typename T>
curandStatus_t table(int kind, int set, size_t size, T **result) {
    if (result == nullptr) return CURAND_STATUS_INTERNAL_ERROR;
    static std::mutex mutex;
    static auto *tables = new std::map<std::pair<int, int>, std::vector<char>>();
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<char> &content = (*tables)[{kind, set}];
    if (content.empty()) {
        std::vector<char> received(size);
        Call call("gvirtusRandomTable");
        call.Value(kind);
        call.Value(set);
        call.Out(received.data(), received.size());
        call.Invoke();
        const int status = call.Status(kErrors);
        if (status != 0) return static_cast<curandStatus_t>(status);
        content.swap(received);
    }
    *result = reinterpret_cast<T *>(content.data());
    return CURAND_STATUS_SUCCESS;
}
}  // namespace

OVERRIDE(curandStatus_t, curandGetDirectionVectors32, curandDirectionVectors32_t *vectors[], curandDirectionVectorSet_t set) {
    return table(0, set, kDimensions * sizeof(curandDirectionVectors32_t), vectors);
}
OVERRIDE(curandStatus_t, curandGetDirectionVectors64, curandDirectionVectors64_t *vectors[], curandDirectionVectorSet_t set) {
    return table(1, set, kDimensions * sizeof(curandDirectionVectors64_t), vectors);
}
OVERRIDE(curandStatus_t, curandGetScrambleConstants32, unsigned int **constants) {
    return table(2, 0, kDimensions * sizeof(unsigned int), constants);
}
OVERRIDE(curandStatus_t, curandGetScrambleConstants64, unsigned long long **constants) {
    return table(3, 0, kDimensions * sizeof(unsigned long long), constants);
}
