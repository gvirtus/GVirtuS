/**
 * Measures what a remote GPU costs: latency of calls, of launches and of
 * synchronisation, bandwidth of transfers, and a computation with few calls.
 * Prints CSV: metric,size,value,unit. Build with -cudart shared.
 */
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(e));
        exit(1);
    }
}

/** Median over repetitions that fill about 0.15 s, or of three slow ones. */
template <class F>
static double median(F f, int least = 7) {
    std::vector<double> t;
    const double begin = now();
    while (static_cast<int>(t.size()) < (now() - begin > 1 ? 3 : least) || (now() - begin < 0.15 && t.size() < 20000)) {
        const double start = now();
        f();
        t.push_back(now() - start);
    }
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2];
}

__global__ void empty() {}
__global__ void nbody(const float4 *p, float4 *a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 s = {0, 0, 0};
    for (int j = 0; j < n; j++) {
        const float x = p[j].x - p[i].x, y = p[j].y - p[i].y, z = p[j].z - p[i].z;
        const float d = x * x + y * y + z * z + 0.01f, r = 1.0f / sqrtf(d), f = p[j].w * r * r * r;
        s.x += f * x, s.y += f * y, s.z += f * z;
    }
    a[i] = {s.x, s.y, s.z, 0};
}

int main() {
    size_t free_bytes, total;
    check(cudaMemGetInfo(&free_bytes, &total));
    const size_t largest = free_bytes > (size_t{3} << 30) ? size_t{256} << 20 : size_t{64} << 20;
    char *device, *pinned;
    check(cudaMalloc(&device, largest));
    check(cudaMallocHost(&pinned, largest));
    std::vector<char> pageable(largest);
    // Random, or the lanes would pack it to nothing: these are the bandwidths of the worst content.
    unsigned long long x = 88172645463325252ULL;
    for (size_t i = 0; i < largest; i += sizeof(x)) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        memcpy(pinned + i, &x, sizeof(x));
    }
    memcpy(pageable.data(), pinned, largest);
    check(cudaMemcpy(device, pinned, largest, cudaMemcpyHostToDevice));

    printf("metric,size,value,unit\n");
    printf("query,0,%.3f,us\n", 1e6 * median([&] { check(cudaMemGetInfo(&free_bytes, &total)); }));
    empty<<<1, 1>>>();
    check(cudaDeviceSynchronize());
    printf("launch_sync,0,%.3f,us\n", 1e6 * median([&] {
        empty<<<1, 1>>>();
        check(cudaDeviceSynchronize());
    }));
    printf("launch_burst_1000,0,%.3f,us\n", 1e3 * median([&] {
        for (int i = 0; i < 1000; i++) empty<<<1, 1>>>();
        check(cudaDeviceSynchronize());
    }));
    for (size_t size = 4; size <= largest; size *= 4) {
        const double gb = size / 1e9;
        const double hd = median([&] { check(cudaMemcpy(device, pageable.data(), size, cudaMemcpyHostToDevice)); check(cudaDeviceSynchronize()); });
        const double dh = median([&] { check(cudaMemcpy(pageable.data(), device, size, cudaMemcpyDeviceToHost)); });
        const double ph = median([&] { check(cudaMemcpy(device, pinned, size, cudaMemcpyHostToDevice)); check(cudaDeviceSynchronize()); });
        const double hp = median([&] { check(cudaMemcpy(pinned, device, size, cudaMemcpyDeviceToHost)); });
        printf("h2d_pageable,%zu,%.4f,GB/s\nd2h_pageable,%zu,%.4f,GB/s\nh2d_pinned,%zu,%.4f,GB/s\nd2h_pinned,%zu,%.4f,GB/s\n",
               size, gb / hd, size, gb / dh, size, gb / ph, size, gb / hp);
        fflush(stdout);
    }

    const int n = 65536;
    std::vector<float4> position(n), acceleration(n);
    srand(1);
    for (auto &p : position) p = {rand() / float(RAND_MAX), rand() / float(RAND_MAX), rand() / float(RAND_MAX), 1.0f / n};
    float4 *p, *a;
    check(cudaMalloc(&p, n * sizeof(*p)));
    check(cudaMalloc(&a, n * sizeof(*a)));
    printf("nbody_10_steps,%d,%.3f,ms\n", n, 1e3 * median([&] {
        for (int i = 0; i < 10; i++) {
            check(cudaMemcpy(p, position.data(), n * sizeof(*p), cudaMemcpyHostToDevice));
            nbody<<<(n + 255) / 256, 256>>>(p, a, n);
            check(cudaMemcpy(acceleration.data(), a, n * sizeof(*a), cudaMemcpyDeviceToHost));
        }
    }, 3));
    double sum = 0;
    for (const auto &v : acceleration) sum += fabs(v.x) + fabs(v.y) + fabs(v.z);
    if (!(sum > 0) || std::isnan(sum)) return 1;
    fprintf(stderr, "checksum %.9g\n", sum);
    return 0;
}
