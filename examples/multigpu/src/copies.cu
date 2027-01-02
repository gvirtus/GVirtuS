/**
 * Latency and bandwidth, of one device and of all those of the program at the same time, with bytes that cannot be
 * packed.
 *
 *     copies [-m MIB] [-g DEVICES]
 *
 * Prints: metric,processes,devices,bytes,value,unit. The bandwidth is the sum of that of the devices, from a common
 * start to the end of the last. A thread drives each device of a process.
 */
#include "common.h"

#include <algorithm>
#include <thread>

__global__ void nothing() {}

template <class F>
static double median(int times, F f) {
    std::vector<double> t;
    for (int i = 0; i < times; i++) {
        const double start = now();
        f();
        t.push_back(now() - start);
    }
    std::nth_element(t.begin(), t.begin() + times / 2, t.end());
    return t[times / 2];
}

int main(int argc, char **argv) {
    World world(argc, argv);
    size_t bytes = size_t{256} << 20;
    int asked = 0;
    for (int i = 1; i < argc; i++) {
        const std::string option = argv[i];
        if (i + 1 < argc && option == "-m") bytes = static_cast<size_t>(atoi(argv[++i])) << 20;
        else if (i + 1 < argc && option == "-g") asked = atoi(argv[++i]);
        else fail(argv[i], "unknown option");
    }
    const std::vector<int> devices = my_devices(world, asked);
    const int count = static_cast<int>(devices.size()), workers = world.size * count;
    auto print = [&](const char *metric, size_t size, double value, const char *unit) {
        if (world.rank == 0) printf("%s,%d,%d,%zu,%.3f,%s\n", metric, world.size, workers, size, value, unit);
    };
    std::vector<char *> device(count), pinned(count);
    std::vector<std::vector<char>> pageable(count), back(count);
    for (int k = 0; k < count; k++) {
        CHECK(cudaSetDevice(devices[k]));
        CHECK(cudaMalloc(&device[k], bytes));
        CHECK(cudaMallocHost(&pinned[k], bytes));
        pageable[k].resize(bytes);
        back[k].resize(bytes);
        randomize(pageable[k].data(), bytes, world.rank * 64 + k + 1);
        memcpy(pinned[k], pageable[k].data(), bytes);
        CHECK(cudaMemcpy(device[k], pinned[k], bytes, cudaMemcpyHostToDevice));
        nothing<<<1, 1>>>();
        CHECK(cudaDeviceSynchronize());
    }
    /** All the devices of all the processes copy at the same time, `times` times. */
    auto together = [&](const char *metric, int times, auto copy) {
        auto run = [&](int repetitions) {
            world.barrier();
            const double start = now();
            std::vector<std::thread> threads;
            for (int k = 0; k < count; k++)
                threads.emplace_back([&, k] {
                    CHECK(cudaSetDevice(devices[k]));
                    for (int i = 0; i < repetitions; i++) copy(k);
                });
            for (auto &thread : threads) thread.join();
            return world.max(now() - start);
        };
        run(1);  // opens connections and pins buffers
        std::vector<double> t;
        for (int i = 0; i < 3; i++) t.push_back(run(times));
        std::sort(t.begin(), t.end());
        print(metric, bytes, static_cast<double>(bytes) * times * workers / t[1] / 1e9, "GB/s");
    };
    together("to_device_pinned", 4,
             [&](int k) { CHECK(cudaMemcpy(device[k], pinned[k], bytes, cudaMemcpyHostToDevice)); });
    together("to_device_pageable", 4,
             [&](int k) { CHECK(cudaMemcpy(device[k], pageable[k].data(), bytes, cudaMemcpyHostToDevice)); });
    together("from_device_pinned", 4,
             [&](int k) { CHECK(cudaMemcpy(pinned[k], device[k], bytes, cudaMemcpyDeviceToHost)); });
    together("from_device_pageable", 4,
             [&](int k) { CHECK(cudaMemcpy(back[k].data(), device[k], bytes, cudaMemcpyDeviceToHost)); });
    for (int k = 0; k < count; k++)
        if (memcmp(back[k].data(), pageable[k].data(), bytes) != 0) fail("copies", "the content has changed");

    CHECK(cudaSetDevice(devices[0]));
    int word = 0;
    print("read_4_bytes", 4,
          world.max(median(2000, [&] { CHECK(cudaMemcpy(&word, device[0], 4, cudaMemcpyDeviceToHost)); })) * 1e6, "us");
    print("launch_and_wait", 0, world.max(median(2000, [&] {
        nothing<<<1, 1>>>();
        CHECK(cudaDeviceSynchronize());
    })) * 1e6, "us");
    if (count > 1) {  // from the first to the last: with GPUs of several machines, to another one
        const int last = count - 1;
        CHECK(cudaSetDevice(devices[last]));
        const double t = median(9, [&] {
            CHECK(cudaMemcpyPeer(device[last], devices[last], device[0], devices[0], bytes));
            CHECK(cudaDeviceSynchronize());
        });
        print("device_to_device", bytes, bytes / t / 1e9, "GB/s");
    }
    return 0;
}
