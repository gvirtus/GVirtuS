#include <cublasLt.h>

#include "gvirtus_logger_backend.h"

using gvirtus::backend::TableHandler;

static std::shared_ptr<gvirtus::communicators::Result> gvirtusMatmulLog(gvirtus::communicators::Buffer &input) {
    return gvirtus::logger::listen(input, cublasLtLoggerSetCallback, cublasLtLoggerSetFile);
}

void gvirtus_register_overrides(TableHandler::Table &table) { table["gvirtusMatmulLog"] = gvirtusMatmulLog; }
