/**
 * The ways in which OpenMP programs use a GPU: a stream for each thread, one context for all, teams of other sizes,
 * teams inside teams, tasks that any thread may run, and host memory that threads and kernels use in turn.
 *
 *   openmp_threads [threads]
 *
 * Prints a line for each part, the same natively and through GVirtuS for any number of threads. The exit status is the
 * number of parts that fail. Build: nvcc -cudart shared -Xcompiler -fopenmp openmp_threads.cu -lgomp
 */
#include <cuda_runtime.h>
#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void combine(unsigned *to, const unsigned *from, int count, unsigned value) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) to[i] = from[i] * 3 + value;
}

static int errors = 0;
static void call(cudaError_t error, int line) {
    if (error == cudaSuccess) return;
#pragma omp critical(report)
    if (errors++ < 5) printf("line %d: %s\n", line, cudaGetErrorName(error));
}
#define CALL(c) call(c, __LINE__)

/** The elements of a block that are not what they should be, after `times` applications of the kernel. */
static long wrong(const unsigned *data, int first, int count, unsigned value, int times) {
    long bad = 0;
    for (int i = 0; i < count; i++) {
        unsigned expected = first + i;
        for (int t = 0; t < times; t++) expected = expected * 3 + value;
        bad += data[i] != expected;
    }
    return bad;
}

static int parts = 0;
static void report(const char *name, long bad) {
    const bool good = bad == 0 && errors == 0;
    printf("%s: %s\n", name, good ? "ok" : "FAILED");
    parts += !good;
    errors = 0;
}

int main(int argc, char **argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 8;
    const int total = 1 << 22;
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    std::vector<unsigned> host(total);
    unsigned *device;
    CALL(cudaMalloc(&device, total * 4L));

    // One array on the device, a piece and a stream for each thread; the teams change from one turn to the next.
    long bad = 0;
    for (int turn = 0; turn < 12; turn++) {
        const int team = turn % 3 == 2 ? 1 + threads / 2 : threads;
#pragma omp parallel for
        for (int i = 0; i < total; i++) host[i] = i;
#pragma omp parallel num_threads(team) reduction(+ : bad)
        {
            const int n = omp_get_num_threads(), id = omp_get_thread_num();
            const int first = static_cast<long>(total) * id / n, count = static_cast<long>(total) * (id + 1) / n - first;
            bad += n != team;
            cudaStream_t stream;
            CALL(cudaStreamCreate(&stream));
            CALL(cudaMemcpyAsync(device + first, &host[first], count * 4L, cudaMemcpyHostToDevice, stream));
            for (int k = 0; k < 5; k++) combine<<<64, 128, 0, stream>>>(device + first, device + first, count, 7);
            CALL(cudaMemcpyAsync(&host[first], device + first, count * 4L, cudaMemcpyDeviceToHost, stream));
            CALL(cudaStreamSynchronize(stream));
            bad += wrong(&host[first], first, count, 7, 5);
            CALL(cudaStreamDestroy(stream));
        }
    }
    report("pieces", bad);

    // A thread launches, another one waits: the order between them comes from the barriers.
    bad = 0;
#pragma omp parallel for
    for (int i = 0; i < total; i++) host[i] = i;
    for (int turn = 0; turn < 10; turn++) {
#pragma omp parallel reduction(+ : bad)
        {
            const int n = omp_get_num_threads(), id = omp_get_thread_num();
            const int first = static_cast<long>(total) * id / n, count = static_cast<long>(total) * (id + 1) / n - first;
#pragma omp single
            CALL(cudaMemcpy(device, host.data(), total * 4L, cudaMemcpyHostToDevice));
            combine<<<64, 128>>>(device + first, device + first, count, 1);
#pragma omp barrier
#pragma omp master
            CALL(cudaDeviceSynchronize());
#pragma omp barrier
            std::vector<unsigned> back(count);
            CALL(cudaMemcpy(back.data(), device + first, count * 4L, cudaMemcpyDeviceToHost));
            bad += wrong(back.data(), first, count, 1, 1);
        }
    }
    report("order", bad);

    // Teams inside teams: their threads are other ones each time.
    bad = 0;
    omp_set_max_active_levels(2);
#pragma omp parallel num_threads(3) reduction(+ : bad)
    for (int turn = 0; turn < 4; turn++) {
        const int outer = omp_get_thread_num();
#pragma omp parallel num_threads(4) reduction(+ : bad)
        {
            const int first = (outer * 4 + omp_get_thread_num()) * 100000, count = 100000;
            std::vector<unsigned> mine(count);
            for (int i = 0; i < count; i++) mine[i] = first + i;
            unsigned *memory;
            CALL(cudaMalloc(&memory, count * 4L));
            CALL(cudaMemcpy(memory, mine.data(), count * 4L, cudaMemcpyHostToDevice));
            combine<<<32, 128>>>(memory, memory, count, 2);
            CALL(cudaMemcpy(mine.data(), memory, count * 4L, cudaMemcpyDeviceToHost));
            bad += wrong(mine.data(), first, count, 2, 1);
            CALL(cudaFree(memory));
        }
    }
    report("nested", bad);

    // Tasks that depend on each other, run by whoever is free.
    bad = 0;
    constexpr int kChains = 16, kLinks = 8, kCount = 50000;
    std::vector<unsigned *> chain(kChains);
    std::vector<cudaStream_t> streams(kChains);
    std::vector<unsigned> results(kChains * kCount);
    for (size_t i = 0; i < results.size(); i++) results[i] = i;
#pragma omp parallel
#pragma omp single
    for (int c = 0; c < kChains; c++) {
        unsigned **memory = &chain[c];
        cudaStream_t *stream = &streams[c];
        unsigned *content = &results[c * kCount];
#pragma omp task depend(out : memory[0]) firstprivate(memory, stream, content)
        {
            CALL(cudaStreamCreate(stream));
            CALL(cudaMalloc(memory, kCount * 4L));
            CALL(cudaMemcpyAsync(*memory, content, kCount * 4L, cudaMemcpyHostToDevice, *stream));
        }
        for (int k = 0; k < kLinks; k++)
#pragma omp task depend(inout : memory[0]) firstprivate(memory, stream)
            combine<<<32, 128, 0, *stream>>>(*memory, *memory, kCount, 3);
#pragma omp task depend(inout : memory[0]) firstprivate(memory, stream, content)
        {
            CALL(cudaMemcpyAsync(content, *memory, kCount * 4L, cudaMemcpyDeviceToHost, *stream));
            CALL(cudaStreamSynchronize(*stream));
            CALL(cudaFree(*memory));
            CALL(cudaStreamDestroy(*stream));
        }
    }
    for (int c = 0; c < kChains; c++) bad += wrong(&results[c * kCount], c * kCount, kCount, 3, kLinks);
    report("tasks", bad);

    // Managed and pinned memory, written by the team, then by kernels, then read by the team.
    bad = 0;
    unsigned *managed, *pinned;
    const int count = 1 << 20;
    CALL(cudaMallocManaged(&managed, count * 4L));
    CALL(cudaHostAlloc(&pinned, count * 4L, cudaHostAllocMapped));
    for (int turn = 0; turn < 5; turn++)
        for (unsigned *shared : {managed, pinned}) {
#pragma omp parallel for
            for (int i = 0; i < count; i++) shared[i] = i;
            combine<<<64, 128>>>(shared, shared, count, turn);
            CALL(cudaDeviceSynchronize());
#pragma omp parallel for reduction(+ : bad) schedule(dynamic, 5000)
            for (int i = 0; i < count; i++) bad += shared[i] != i * 3u + turn;
        }
    CALL(cudaFree(managed));
    CALL(cudaFreeHost(pinned));
    report("shared memory", bad);

    CALL(cudaFree(device));
    return parts;
}
