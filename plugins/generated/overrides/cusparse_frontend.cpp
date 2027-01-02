/** The logger of cuSPARSE. */
#include <cusparse.h>

#include "gvirtus_logger.h"

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

namespace logger = gvirtus::logger;
namespace {
constexpr gvirtus::frontend::ErrorCodes kErrors{CUSPARSE_STATUS_NOT_SUPPORTED, CUSPARSE_STATUS_INTERNAL_ERROR,
                                                CUSPARSE_STATUS_INTERNAL_ERROR};
}

OVERRIDE(cusparseStatus_t, cusparseLoggerSetCallback, cusparseLoggerCallback_t callback) {
    return static_cast<cusparseStatus_t>(logger::set_callback("gvirtusSparseLog", callback, kErrors));
}
OVERRIDE(cusparseStatus_t, cusparseLoggerSetFile, FILE *file) {
    return static_cast<cusparseStatus_t>(logger::set_file("gvirtusSparseLog", file, false, kErrors));
}
OVERRIDE(cusparseStatus_t, cusparseLoggerOpenFile, const char *name) {
    FILE *const file = name == nullptr ? nullptr : fopen(name, "w");
    if (file == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    return static_cast<cusparseStatus_t>(logger::set_file("gvirtusSparseLog", file, true, kErrors));
}
