/** Generators of cuRAND for the sequences of calls; see core_sequences.py. */
#pragma once
#include "sequence.h"
#include <curand.h>
namespace api {
template <class T>
void make(Env&, curandGenerator_t* g, const std::string&) {
    curandCreateGenerator(g, CURAND_RNG_PSEUDO_PHILOX4_32_10);
}
}  // namespace api
