/**
 * Three levels of parallelism: processes of MPI, each with a team of OpenMP threads, each with a stream on a GPU. A
 * stencil on a grid of integers: its rows are divided among the processes, then among their threads, which exchange the
 * borders. The result is exact, and it is compared with the one of a loop on the processor.
 *
 *   mpirun -n 4 mpi_openmp [pageable|pinned|mapped|managed|all|device] [threads] [steps] [columns]
 *
 * The word says where the borders for MPI are: kernels read and write them directly if they are mapped or managed. The
 * last word, not a part of `all`, needs an MPI that accepts addresses of the device. Prints a line for each, the same
 * natively and through GVirtuS, for any number of processes and threads. Process i uses GPU i, modulo their number.
 * Build: nvcc -cudart shared -Xcompiler -fopenmp $(mpicxx --showme:compile) mpi_openmp.cu -lgomp and the libraries of
 * MPI.
 */
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

__device__ __host__ inline unsigned next(unsigned up, unsigned left, unsigned centre, unsigned right, unsigned down) {
    return up * 3 + left * 5 + centre * 7 + right * 11 + down * 13 + 1;
}
__global__ void stencil(unsigned *to, const unsigned *from, int first, int last, int columns) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    for (int row = first + blockIdx.y; row < last; row += gridDim.y) {
        const unsigned *r = from + static_cast<size_t>(row) * columns;
        to[static_cast<size_t>(row) * columns + column] =
            next(r[column - columns], r[(column + columns - 1) % columns], r[column], r[(column + 1) % columns], r[column + columns]);
    }
}
__global__ void move(unsigned *to, const unsigned *from, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) to[i] = from[i];
}

static int rank, size;
static void fail(const char *what, int line) {
    fprintf(stderr, "process %d, line %d: %s\n", rank, line, what);
    MPI_Abort(MPI_COMM_WORLD, 2);
}
#define CALL(c)                                                                      \
    do {                                                                             \
        if (const cudaError_t error = c) fail(cudaGetErrorName(error), __LINE__);    \
    } while (false)

static unsigned initial(int row, int column) { return row * 2654435761u + column * 40503u; }

static bool solve(const std::string &kind, int threads, int steps, int columns) {
    const int each = 16 * threads, rows = each * size;  // for each process; in all
    const size_t border = columns * sizeof(unsigned);
    const bool direct = kind == "mapped" || kind == "managed" || kind == "device";
    unsigned *grid[2], *out[2], *in[2];  // towards the previous process, and the next
    for (auto &g : grid) CALL(cudaMalloc(&g, (each + 2) * border));
    for (unsigned **b : {&out[0], &out[1], &in[0], &in[1]}) {
        if (kind == "pageable") *b = static_cast<unsigned *>(malloc(border));
        else if (kind == "managed") CALL(cudaMallocManaged(b, border));
        else if (kind == "device") CALL(cudaMalloc(b, border));
        else CALL(cudaHostAlloc(b, border, kind == "mapped" ? cudaHostAllocMapped : cudaHostAllocDefault));
    }
    std::vector<unsigned> content(static_cast<size_t>(each) * columns);
    const int top = rank * each;
    for (int r = 0; r < each; r++)
        for (int c = 0; c < columns; c++) content[static_cast<size_t>(r) * columns + c] = initial(top + r, c);
    CALL(cudaMemcpy(grid[0] + columns, content.data(), content.size() * 4, cudaMemcpyHostToDevice));
    const int previous = (rank + size - 1) % size, following = (rank + 1) % size;

#pragma omp parallel num_threads(threads)
    {
        const int id = omp_get_thread_num();
        CALL(cudaSetDevice([] { int n = 1; cudaGetDeviceCount(&n); return rank % n; }()));
        cudaStream_t stream;
        CALL(cudaStreamCreate(&stream));
        for (int step = 0; step < steps; step++) {
            unsigned *from = grid[step % 2], *to = grid[(step + 1) % 2];
            // The first and the last thread talk with the other processes, at the same time.
            std::vector<int> sides;
            if (id == 0) sides.push_back(0);
            if (id == threads - 1) sides.push_back(1);
            for (int side : sides) {
                const unsigned *row = from + static_cast<size_t>(side == 0 ? 1 : each) * columns;
                if (direct) move<<<64, 256, 0, stream>>>(out[side], row, columns);
                else CALL(cudaMemcpyAsync(out[side], row, border, cudaMemcpyDeviceToHost, stream));
            }
            CALL(cudaStreamSynchronize(stream));
            std::vector<MPI_Request> requests(2 * sides.size());
            for (size_t i = 0; i < sides.size(); i++) {
                const int side = sides[i], peer = side == 0 ? previous : following;
                MPI_Irecv(in[side], columns, MPI_UNSIGNED, peer, 1 - side, MPI_COMM_WORLD, &requests[2 * i]);
                MPI_Isend(out[side], columns, MPI_UNSIGNED, peer, side, MPI_COMM_WORLD, &requests[2 * i + 1]);
            }
            MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
            for (int side : sides) {
                unsigned *halo = from + static_cast<size_t>(side == 0 ? 0 : each + 1) * columns;
                if (direct) move<<<64, 256, 0, stream>>>(halo, in[side], columns);
                else CALL(cudaMemcpyAsync(halo, in[side], border, cudaMemcpyHostToDevice, stream));
            }
            CALL(cudaStreamSynchronize(stream));
#pragma omp barrier
            stencil<<<dim3((columns + 255) / 256, 4), 256, 0, stream>>>(to, from, 1 + id * 16, 1 + (id + 1) * 16, columns);
            CALL(cudaStreamSynchronize(stream));
#pragma omp barrier
        }
        CALL(cudaStreamDestroy(stream));
    }
    CALL(cudaMemcpy(content.data(), grid[steps % 2] + columns, content.size() * 4, cudaMemcpyDeviceToHost));
    for (auto &g : grid) CALL(cudaFree(g));
    for (unsigned *b : {out[0], out[1], in[0], in[1]}) {
        if (kind == "pageable") free(b);
        else if (kind == "managed" || kind == "device") CALL(cudaFree(b));
        else CALL(cudaFreeHost(b));
    }

    // The same without a GPU, with as many more rows on each side as there are steps.
    const int margin = steps, height = each + 2 * margin;
    std::vector<unsigned> a(static_cast<size_t>(height) * columns), b(a.size());
#pragma omp parallel for num_threads(threads)
    for (int r = 0; r < height; r++)
        for (int c = 0; c < columns; c++)
            a[static_cast<size_t>(r) * columns + c] = initial(((top + r - margin) % rows + rows) % rows, c);
    for (int step = 0; step < steps; step++) {
#pragma omp parallel for num_threads(threads)
        for (int r = step + 1; r < height - step - 1; r++) {
            const unsigned *p = &a[static_cast<size_t>(r) * columns];
            for (int c = 0; c < columns; c++)
                b[static_cast<size_t>(r) * columns + c] =
                    next(p[c - columns], p[(c + columns - 1) % columns], p[c], p[(c + 1) % columns], p[c + columns]);
        }
        a.swap(b);
    }
    long bad = 0, all = 0;
    for (size_t i = 0; i < content.size(); i++) bad += content[i] != a[static_cast<size_t>(margin) * columns + i];
    MPI_Allreduce(&bad, &all, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) printf("%s: %s\n", kind.c_str(), all == 0 ? "ok" : "FAILED");
    return all == 0;
}

int main(int argc, char **argv) {
    const std::string kind = argc > 1 ? argv[1] : "all";
    const int threads = argc > 2 ? atoi(argv[2]) : 4, steps = argc > 3 ? atoi(argv[3]) : 20;
    const int columns = argc > 4 ? atoi(argv[4]) : 1 << 16;
    // Before MPI, as programs that choose the GPU of each process do: what MPI installs comes after.
    unsigned *first;
    if (cudaMallocManaged(&first, 4096) != cudaSuccess) return 2;
    first[0] = 1;
    int provided = 0;
    // Some transports of MPI, such as UCX in many installations, are used only if a single thread calls it.
    const int level = threads > 1 ? MPI_THREAD_MULTIPLE : MPI_THREAD_FUNNELED;
    MPI_Init_thread(&argc, &argv, level, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < level) fail("this MPI does not support calls from several threads", __LINE__);
    int devices = 0;
    CALL(cudaGetDeviceCount(&devices));
    CALL(cudaFree(first));
    CALL(cudaSetDevice(rank % devices));
    bool good = true;
    for (const char *each : {"pageable", "pinned", "mapped", "managed", "device"})
        if (kind == each || (kind == "all" && strcmp(each, "device") != 0)) good = solve(each, threads, steps, columns) && good;
    MPI_Finalize();
    return good ? 0 : 1;
}
