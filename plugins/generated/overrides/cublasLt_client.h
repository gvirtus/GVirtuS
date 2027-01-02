/** How much memory the matrices of cuBLASLt take, for programs that leave them in their own: see Call::Array. */
#pragma once
#include <cublasLt.h>
#include <gvirtus/frontend/SparseObjects.h>

namespace gvirtus::frontend::lt {
Extent Matrix(const cublasLtMatrixLayout_t layout);
}  // namespace gvirtus::frontend::lt
