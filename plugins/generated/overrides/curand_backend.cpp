/** Constant tables of cuRAND. */
#include <curand.h>
#include <gvirtus/backend/Arguments.h>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
constexpr size_t kDimensions = 20000;

ROUTINE(gvirtusRandomTable) {
    Arguments a(input);
    const int kind = a.Value<int>();
    const auto set = static_cast<curandDirectionVectorSet_t>(a.Value<int>());
    char *target = a.Pointer<char *>();
    const void *source = nullptr;
    size_t size = 0;
    curandStatus_t status;
    if (kind == 0) {
        curandDirectionVectors32_t *v = nullptr;
        status = curandGetDirectionVectors32(&v, set);
        source = v, size = sizeof(*v);
    } else if (kind == 1) {
        curandDirectionVectors64_t *v = nullptr;
        status = curandGetDirectionVectors64(&v, set);
        source = v, size = sizeof(*v);
    } else if (kind == 2) {
        unsigned int *v = nullptr;
        status = curandGetScrambleConstants32(&v);
        source = v, size = sizeof(*v);
    } else {
        unsigned long long *v = nullptr;
        status = curandGetScrambleConstants64(&v);
        source = v, size = sizeof(*v);
    }
    if (status == CURAND_STATUS_SUCCESS) memcpy(target, source, kDimensions * size);
    return a.Finish(status);
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) { table["gvirtusRandomTable"] = gvirtusRandomTable; }
