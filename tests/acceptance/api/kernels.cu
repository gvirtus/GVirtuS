/** Code and variables of the device for the tests of the runtime and of the driver. */
extern "C" {
__device__ float api_variable[64];
__constant__ float api_constant[16] = {1, 2, 3, 4};
__managed__ int api_managed[16];

/** out = a * in + constant */
__global__ void api_kernel(float *out, const float *in, int n, float a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a * in[i] + api_constant[i % 4];
}
/** Reads what the host wrote into the variable. */
__global__ void api_read(float *out) {
    if (threadIdx.x < 64) out[threadIdx.x] = api_variable[threadIdx.x];
}
__global__ void api_texture(float *out, cudaTextureObject_t texture) {
    if (threadIdx.x < 16) out[threadIdx.x] = tex2D<float>(texture, threadIdx.x + 0.5f, 1.5f);
}
__global__ void api_surface(cudaSurfaceObject_t surface) {
    if (threadIdx.x < 16) surf2Dwrite(100.f + threadIdx.x, surface, 4 * threadIdx.x, 2);
}
}

/** The addresses that the host knows: with these names a program calls the runtime. */
extern "C" void *api_symbol(int which) {
    switch (which) {
        case 0: return (void *)&api_variable;
        case 1: return (void *)&api_constant;
        case 2: return (void *)&api_managed;
        case 3: return (void *)api_kernel;
        case 4: return (void *)api_read;
        case 5: return (void *)api_texture;
        default: return (void *)api_surface;
    }
}
extern "C" int *api_managed_values() { return api_managed; }
