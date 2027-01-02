/**
 * Copies of every size and kind by several threads at once, each with its content verified, while kernels run.
 *
 *   concurrent_copies [threads] [seconds] [largest in MiB] [idle seconds before the end]
 *
 * Prints "ok" and the bytes moved, or the first error. The exit status is 0, 1 if a content is wrong, 2 if a call fails:
 * protocol_faults.py stops the server, or the network, while it runs, and expects 2.
 */
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

__global__ void add(unsigned *data, size_t count, unsigned value) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) data[i] += value;
}

static std::atomic<int> result{0};
static std::atomic<long long> moved{0};
static const auto start = std::chrono::steady_clock::now();
static double elapsed() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }

static bool failed(cudaError_t error, const char *what) {
    if (error == cudaSuccess) return false;
    int none = 0;
    if (result.compare_exchange_strong(none, 2)) printf("%s: %s\n", what, cudaGetErrorName(error));
    return true;
}
#define CALL(call) \
    if (failed(call, #call)) return

static void work(int id, double seconds, size_t largest) {
    std::minstd_rand random(id + 1);
    const size_t capacity = largest / 4;
    std::vector<unsigned> pageable(capacity), back(capacity);
    unsigned *pinned, *device, *other;
    cudaStream_t stream;
    CALL(cudaMallocHost(&pinned, largest));
    CALL(cudaMalloc(&device, largest));
    CALL(cudaMalloc(&other, largest));
    CALL(cudaStreamCreate(&stream));
    for (int turn = 0; result == 0 && (turn < 8 || elapsed() < seconds); turn++) {
        // From a few bytes to the largest, as many small as large.
        size_t count = 1 + random() % capacity;
        count = (count >> (random() % 20)) + 1;
        if (count > capacity) count = capacity;
        const unsigned seed = random(), value = random();
        unsigned *from = turn % 2 ? pinned : pageable.data(), *to = turn % 3 ? back.data() : pinned;
        for (size_t i = 0; i < count; i++) from[i] = seed + static_cast<unsigned>(i) * 2654435761u;
        const size_t size = count * 4;
        if (turn % 4 == 0) {
            CALL(cudaMemcpyAsync(device, from, size, cudaMemcpyHostToDevice, stream));
        } else {
            CALL(cudaMemcpy(device, from, size, cudaMemcpyHostToDevice));
        }
        if (turn % 5 == 0) CALL(cudaStreamSynchronize(stream));
        add<<<64, 256, 0, stream>>>(device, count, value);
        CALL(cudaMemcpyAsync(other, device, size, cudaMemcpyDeviceToDevice, stream));
        memset(to, 0, size);
        if (turn % 4 == 1) {
            CALL(cudaMemcpyAsync(to, other, size, cudaMemcpyDeviceToHost, stream));
            CALL(cudaStreamSynchronize(stream));
        } else {
            CALL(cudaStreamSynchronize(stream));
            CALL(cudaMemcpy(to, other, size, cudaMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < count; i++)
            if (to[i] != seed + static_cast<unsigned>(i) * 2654435761u + value) {
                int none = 0;
                if (result.compare_exchange_strong(none, 1))
                    printf("thread %d turn %d: element %zu of %zu is wrong\n", id, turn, i, count);
                return;
            }
        moved += 2 * size;
    }
    CALL(cudaGetLastError());
    CALL(cudaFree(device));
    CALL(cudaFree(other));
    CALL(cudaFreeHost(pinned));
    CALL(cudaStreamDestroy(stream));
}

int main(int argc, char **argv) {
    const int count = argc > 1 ? atoi(argv[1]) : 4;
    const double seconds = argc > 2 ? atof(argv[2]) : 5;
    const size_t largest = static_cast<size_t>(argc > 3 ? atoi(argv[3]) : 64) << 20;
    const int idle = argc > 4 ? atoi(argv[4]) : 0;
    int devices = 0;
    if (failed(cudaGetDeviceCount(&devices), "cudaGetDeviceCount")) return 2;
    puts("started");
    fflush(stdout);
    std::vector<std::thread> threads;
    for (int i = 0; i < count; i++) threads.emplace_back(work, i, seconds, largest);
    for (auto &thread : threads) thread.join();
    if (idle > 0 && result == 0) {
        std::this_thread::sleep_for(std::chrono::seconds(idle));
        work(count, 0, largest);
    }
    if (result == 0) printf("ok\n");
    fprintf(stderr, "%.1f GB, %.1f s\n", moved.load() / 1e9, elapsed());
    return result;
}
