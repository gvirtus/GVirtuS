/** Callback for cufftXtSetJITCallback: twice the input. */
#include <cufftXt.h>
__device__ cufftComplex api_load(void *data, unsigned long long offset, void *, void *) {
    cufftComplex c = static_cast<cufftComplex *>(data)[offset];
    c.x *= 2, c.y *= 2;
    return c;
}
