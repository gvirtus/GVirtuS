/**
 * Bandwidth of copies with real contents: copies FILE... [random]. The files are arrays that LAMMPS copied to and from
 * the GPU. Prints for each: name, bytes, median GB/s to the device and to the host, and ok if what came back is the same.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "%s\n", cudaGetErrorString(e));
    exit(1);
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        const std::string path = argv[i];
        std::vector<char> content;
        if (path == "random") {
            content.resize(96000000);
            unsigned long long x = 88172645463325252ULL;
            for (size_t k = 0; k < content.size(); k += sizeof(x)) {
                x ^= x << 13, x ^= x >> 7, x ^= x << 17;
                memcpy(&content[k], &x, sizeof(x));
            }
        } else {
            std::ifstream file(path, std::ios::binary);
            content.assign(std::istreambuf_iterator<char>(file), {});
        }
        const size_t size = content.size();
        char *from, *back;
        void *device;
        check(cudaMallocHost(reinterpret_cast<void **>(&from), size));
        check(cudaMallocHost(reinterpret_cast<void **>(&back), size));
        check(cudaMalloc(&device, size));
        memcpy(from, content.data(), size);
        std::vector<double> up, down;
        const auto begin = std::chrono::steady_clock::now();
        const auto time_left = [&] { return std::chrono::steady_clock::now() - begin < std::chrono::seconds(4); };
        while (up.size() < 3 || (up.size() < 41 && time_left())) {
            const auto a = std::chrono::steady_clock::now();
            check(cudaMemcpy(device, from, size, cudaMemcpyHostToDevice));
            check(cudaDeviceSynchronize());
            const auto b = std::chrono::steady_clock::now();
            check(cudaMemcpy(back, device, size, cudaMemcpyDeviceToHost));
            const auto c = std::chrono::steady_clock::now();
            up.push_back(std::chrono::duration<double>(b - a).count());
            down.push_back(std::chrono::duration<double>(c - b).count());
        }
        std::sort(up.begin(), up.end());
        std::sort(down.begin(), down.end());
        printf("%s,%zu,%.3f,%.3f,%s\n", path.substr(path.rfind('/') + 1).c_str(), size, size / up[up.size() / 2] / 1e9,
               size / down[down.size() / 2] / 1e9, memcmp(back, content.data(), size) == 0 ? "ok" : "WRONG");
        check(cudaFreeHost(from));
        check(cudaFreeHost(back));
        check(cudaFree(device));
    }
}
