/** Factors of cusolverRf extracted to host memory; see cusolver_frontend.cpp. */
#include <cusolverRf.h>
#include <gvirtus/backend/Arguments.h>
#include <malloc.h>

#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer& input)

namespace {
std::mutex extracted_mutex;
std::map<cusolverRfHandle_t, std::vector<std::vector<char>>> extracted;

ROUTINE(gvirtusRfExtract) {
    Arguments a(input);
    const auto handle = a.Value<cusolverRfHandle_t>();
    const auto rows = a.Value<std::uint64_t>();
    const auto matrices = a.Value<std::uint64_t>();
    int* counts = a.Pointer<int*>();
    int *row[2] = {}, *column[2] = {};
    double* value[2] = {};
    const cusolverStatus_t status =
        matrices == 1 ? cusolverRfExtractBundledFactorsHost(handle, &counts[0], &row[0], &column[0], &value[0])
                      : cusolverRfExtractSplitFactorsHost(handle, &counts[0], &row[0], &column[0], &value[0],
                                                          &counts[1], &row[1], &column[1], &value[1]);
    if (status == CUSOLVER_STATUS_SUCCESS) {
        std::vector<std::vector<char>> arrays;
        // The number of rows comes from the client.
        if (rows >= malloc_usable_size(row[0]) / sizeof(int)) return a.Finish(CUSOLVER_STATUS_INVALID_VALUE);
        const auto keep = [&arrays](void* data, size_t size) {
            const char* first = static_cast<const char*>(data);
            arrays.emplace_back(first, first + size);
            free(data);
        };
        for (std::uint64_t i = 0; i < matrices && i < 2; i++) {
            keep(row[i], (rows + 1) * sizeof(int));
            keep(column[i], counts[i] * sizeof(int));
            keep(value[i], counts[i] * sizeof(double));
        }
        std::lock_guard<std::mutex> lock(extracted_mutex);
        extracted[handle] = std::move(arrays);
    }
    return a.Finish(status);
}

ROUTINE(gvirtusRfFetch) {
    Arguments a(input);
    const auto handle = a.Value<cusolverRfHandle_t>();
    std::lock_guard<std::mutex> lock(extracted_mutex);
    const auto found = extracted.find(handle);
    if (found == extracted.end()) return a.Finish(CUSOLVER_STATUS_INTERNAL_ERROR);
    for (const auto& array : found->second) memcpy(a.Space(array.size()), array.data(), array.size());
    extracted.erase(found);
    return a.Finish(CUSOLVER_STATUS_SUCCESS);
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table& table) {
    table["gvirtusRfExtract"] = gvirtusRfExtract;
    table["gvirtusRfFetch"] = gvirtusRfFetch;
}
