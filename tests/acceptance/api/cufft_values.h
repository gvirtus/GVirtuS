/** Plans of cuFFT for the sequences of calls; see core_sequences.py. */
#pragma once
#include "sequence.h"
#include <cufft.h>
#include <cufftXt.h>
#include <cudalibxt.h>
namespace api {
/** Two transforms of 16 complex numbers. */
template <class T>
void make(Env&, cufftHandle* plan, const std::string&) {
    cufftPlan1d(plan, 16, CUFFT_C2C, 2);
}
}  // namespace api
/** A callback compiled for the linker of cuFFT, see functions.py. */
extern "C" const unsigned char api_callback[];
extern "C" const size_t api_callback_size;
