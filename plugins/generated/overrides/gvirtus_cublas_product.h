/** What the backend sends of a product that cublasXt leaves to the CPU, followed by A, B and C without gaps. */
#pragma once
#include <cstddef>
#include <cstdint>

namespace gvirtus::product {
struct Product {
    std::int32_t type;  // a cublasXtOpType_t
    char transa, transb, padding[2];
    std::int32_t m, n, k, reserved;
    double alpha[2], beta[2];  // large enough for each type
};

inline size_t element(int type) { return type == 0 ? 4 : type == 3 ? 16 : 8; }
inline bool as_is(char operation) { return operation == 'N' || operation == 'n'; }
inline size_t rows(const Product &p, bool b) { return b ? (as_is(p.transb) ? p.k : p.n) : as_is(p.transa) ? p.m : p.k; }
inline size_t columns(const Product &p, bool b) {
    return b ? (as_is(p.transb) ? p.n : p.k) : as_is(p.transa) ? p.k : p.m;
}
}  // namespace gvirtus::product
