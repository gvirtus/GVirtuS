/**
 * Milliseconds of each of the first large copies of a process, which also pay for what the client opens and the server
 * pins. Random bytes cannot be packed; "sparse" ones, 40 bits of zeros in 64, can. Prints "ok" if what came back is right.
 *
 *   first_copy SIZE_MIB up|down random|sparse        Build: nvcc -cudart shared first_copy.cpp
 */
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int, char **a) {
    size_t n = atof(a[1]) * (1 << 20); bool up = a[2][0] == 'u', rnd = a[3][0] == 'r';
    std::vector<unsigned long long> h(n / 8), g(n / 8); unsigned long long x = 88172645463325252ull;
    for (auto &v : h) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = rnd ? x : x >> 40; }
    void *d; if (cudaMalloc(&d, n)) return 1;
    for (size_t o = 0; o < n; o += 2 << 20) if (cudaMemcpy((char *)d + o, (char *)h.data() + o, n - o < (2 << 20) ? n - o : (2 << 20), cudaMemcpyHostToDevice)) return 1;
    cudaDeviceSynchronize();
    for (int i = 0; i < 4; i++) {
        auto t = std::chrono::steady_clock::now();
        if (up ? cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice) : cudaMemcpy(g.data(), d, n, cudaMemcpyDeviceToHost)) return 1;
        cudaDeviceSynchronize();
        printf("%.1f ", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    puts(up || !memcmp(h.data(), g.data(), n) ? "ok" : "WRONG");
}
