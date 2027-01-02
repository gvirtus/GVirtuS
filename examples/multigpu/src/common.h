/** What the programs share. With -DWITH_MPI they are parallel programs of several processes, otherwise of one. */
#pragma once

#include <cuda_runtime.h>
#ifdef WITH_MPI
#include <mpi.h>
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] inline void fail(const char *what, const char *why) {
    fprintf(stderr, "%s: %s\n", what, why);
#ifdef WITH_MPI
    MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    exit(1);
}
#define CHECK(call)                                                       \
    do {                                                                  \
        const cudaError_t error_ = (call);                                \
        if (error_ != cudaSuccess) fail(#call, cudaGetErrorString(error_)); \
    } while (0)

struct World {
    int rank = 0, size = 1;
    World(int &argc, char **&argv) {
#ifdef WITH_MPI
        int given;
        MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &given);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
#else
        (void)argc, (void)argv;
#endif
    }
    ~World() {
#ifdef WITH_MPI
        MPI_Finalize();
#endif
    }
    void barrier() const {
#ifdef WITH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
    }
    double max(double x) const {
#ifdef WITH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        return x;
    }
    std::uint64_t sum(std::uint64_t x) const {
#ifdef WITH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
        return x;
    }
};

/**
 * The devices of this process. A program of one process uses `asked` of them, or all. One built for MPI uses one,
 * as MPI programs do: the one in $BENCH_DEVICE, which scripts/rank.sh sets, modulo their number.
 */
inline std::vector<int> my_devices(const World &world, int asked) {
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count == 0) fail("devices", "none");
#ifdef WITH_MPI
    constexpr bool kParallel = true;  // also if there is only one
#else
    constexpr bool kParallel = false;
#endif
    if (kParallel) {
        const char *chosen = getenv("BENCH_DEVICE");
        return {(chosen != nullptr ? atoi(chosen) : world.rank) % count};
    }
    if (asked > count) fail("devices", "fewer than asked");
    std::vector<int> devices;
    for (int i = 0; i < (asked > 0 ? asked : count); i++) devices.push_back(i);
    return devices;
}

/** A number for a value and its place. The sum over all places does not depend on who computed which. */
inline std::uint64_t mix(std::uint64_t value, std::uint64_t place) {
    std::uint64_t x = value ^ (place * 0x9e3779b97f4a7c15u);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
    return x ^ (x >> 31);
}
template <class T>
std::uint64_t digest(const T *data, size_t count, std::uint64_t first = 0) {
    std::uint64_t total = 0;
    for (size_t i = 0; i < count; i++) {
        std::uint64_t bits = 0;
        memcpy(&bits, data + i, sizeof(T));
        total += mix(bits, first + i);
    }
    return total;
}
/** Bytes that cannot be packed: with others, the copies through a network would look faster than they are. */
inline void randomize(void *data, size_t bytes, std::uint64_t seed) {
    auto *words = static_cast<std::uint64_t *>(data);
    for (size_t i = 0; i < bytes / 8; i++) words[i] = mix(seed, i + 1);
}
