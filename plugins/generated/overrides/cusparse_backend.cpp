#include <cusparse.h>

#include "gvirtus_logger_backend.h"

using gvirtus::backend::TableHandler;

static std::shared_ptr<gvirtus::communicators::Result> gvirtusSparseLog(gvirtus::communicators::Buffer &input) {
    return gvirtus::logger::listen(input, cusparseLoggerSetCallback, cusparseLoggerSetFile);
}

void gvirtus_register_overrides(TableHandler::Table &table) { table["gvirtusSparseLog"] = gvirtusSparseLog; }
