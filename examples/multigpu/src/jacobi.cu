/**
 * Heat on a square plate: Jacobi iterations in double precision. The rows are shared out among the devices, which
 * exchange the rows at the border at each iteration: many short kernels and small copies, the hard case for a remote
 * GPU.
 *
 *     jacobi [-n SIDE] [-i ITERATIONS] [-g DEVICES] [-w]      -w: SIDE x SIDE for each device, not in all
 *
 * Between devices of a process the rows are copied from one to the other; between processes they pass through the
 * memory of the host and MPI. Prints: program,processes,devices,side,iterations,seconds,residual,digest. The last two
 * do not depend on the number of devices.
 */
#include "common.h"

#include <algorithm>

__global__ void fill(double *u, int columns, long rows, long first, long all) {
    const long i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows || j >= columns) return;
    const long row = first + i;
    u[i * columns + j] = row == 0 ? 1.0 : row == all - 1 ? -1.0 : j == 0 ? 0.5 : 0.0;
}
__global__ void step(const double *u, double *v, int columns, long from, long to) {
    const long i = from + blockIdx.y * blockDim.y + threadIdx.y;
    const int j = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= to || j >= columns - 1) return;
    const double *c = u + i * columns + j;
    v[i * columns + j] = 0.25 * (c[-1] + c[1] + c[-columns] + c[columns]);
}
/** The largest change in each row: the host takes the largest of these. */
__global__ void change(const double *u, const double *v, double *largest, int columns, long rows) {
    const long i = 1 + blockIdx.x;
    if (i > rows) return;
    __shared__ double shared[256];
    double mine = 0;
    for (int j = threadIdx.x; j < columns; j += blockDim.x)
        mine = fmax(mine, fabs(u[i * columns + j] - v[i * columns + j]));
    shared[threadIdx.x] = mine;
    for (int s = 128; s > 0; s /= 2) {
        __syncthreads();
        if (threadIdx.x < s) shared[threadIdx.x] = fmax(shared[threadIdx.x], shared[threadIdx.x + s]);
    }
    if (threadIdx.x == 0) largest[i - 1] = shared[0];
}

struct Part {
    int device;
    long first, rows;  // of its own, without the one above and the one below
    double *u, *v, *largest;
    cudaStream_t border, inside;
};

int main(int argc, char **argv) {
    World world(argc, argv);
    int side = 16384, iterations = 400, asked = 0;
    bool weak = false;
    for (int i = 1; i < argc; i++) {
        const std::string option = argv[i];
        if (option == "-w") weak = true;
        else if (i + 1 < argc && option == "-n") side = atoi(argv[++i]);
        else if (i + 1 < argc && option == "-i") iterations = atoi(argv[++i]);
        else if (i + 1 < argc && option == "-g") asked = atoi(argv[++i]);
        else fail(argv[i], "unknown option");
    }
    const std::vector<int> devices = my_devices(world, asked);
    const int workers = world.size * static_cast<int>(devices.size());
    const int columns = side;
    const long all = weak ? static_cast<long>(side) * workers : side;  // rows, the fixed ones included
    const long inner = all - 2;

    std::vector<Part> parts;
    for (size_t k = 0; k < devices.size(); k++) {
        const int w = world.rank * static_cast<int>(devices.size()) + static_cast<int>(k);
        Part p{};
        p.device = devices[k];
        p.first = 1 + inner * w / workers;
        p.rows = inner * (w + 1) / workers - inner * w / workers;
        CHECK(cudaSetDevice(p.device));
        const size_t bytes = (p.rows + 2) * columns * sizeof(double);
        CHECK(cudaMalloc(&p.u, bytes));
        CHECK(cudaMalloc(&p.v, bytes));
        CHECK(cudaMalloc(&p.largest, p.rows * sizeof(double)));
        CHECK(cudaStreamCreate(&p.border));
        CHECK(cudaStreamCreate(&p.inside));
        CHECK(cudaMemset(p.u, 0xff, bytes));  // not a number: what is never written would spoil the result
        CHECK(cudaMemset(p.v, 0xff, bytes));
        const dim3 block(32, 8), grid((columns + 31) / 32, (p.rows + 2 + 7) / 8);
        fill<<<grid, block, 0, p.inside>>>(p.u, columns, p.rows + 2, p.first - 1, all);
        fill<<<grid, block, 0, p.inside>>>(p.v, columns, p.rows + 2, p.first - 1, all);
        CHECK(cudaStreamSynchronize(p.inside));
        parts.push_back(p);
    }

    const size_t row = columns * sizeof(double);
    std::vector<double> up(columns), down(columns), above(columns), below(columns);
    auto sweep = [&](const Part &p, long from, long to, cudaStream_t stream) {
        if (from >= to) return;
        const dim3 block(128, 2), grid((columns - 2 + 127) / 128, (to - from + 1) / 2);
        step<<<grid, block, 0, stream>>>(p.u, p.v, columns, from, to);
    };
    world.barrier();
    const double start = now();
    for (int n = 0; n < iterations; n++) {
        for (const Part &p : parts) {
            CHECK(cudaSetDevice(p.device));
            sweep(p, 1, 2, p.border);
            if (p.rows > 1) sweep(p, p.rows, p.rows + 1, p.border);
            sweep(p, 2, p.rows, p.inside);
        }
        for (const Part &p : parts) CHECK(cudaStreamSynchronize(p.border));
        for (size_t k = 0; k + 1 < parts.size(); k++) {
            const Part &a = parts[k], &b = parts[k + 1];
            CHECK(cudaMemcpyPeerAsync(b.v, b.device, a.v + a.rows * columns, a.device, row, a.border));
            CHECK(cudaMemcpyPeerAsync(a.v + (a.rows + 1) * columns, a.device, b.v + columns, b.device, row, b.border));
        }
#ifdef WITH_MPI
        const Part &top = parts.front(), &bottom = parts.back();
        const int previous = world.rank > 0 ? world.rank - 1 : MPI_PROC_NULL;
        const int next = world.rank + 1 < world.size ? world.rank + 1 : MPI_PROC_NULL;
        if (world.size > 1) {
            if (previous != MPI_PROC_NULL)
                CHECK(cudaMemcpyAsync(up.data(), top.v + columns, row, cudaMemcpyDeviceToHost, top.border));
            if (next != MPI_PROC_NULL)
                CHECK(cudaMemcpyAsync(down.data(), bottom.v + bottom.rows * columns, row, cudaMemcpyDeviceToHost,
                                      bottom.border));
            CHECK(cudaStreamSynchronize(top.border));
            CHECK(cudaStreamSynchronize(bottom.border));
            MPI_Request requests[4];
            MPI_Irecv(above.data(), columns, MPI_DOUBLE, previous, 1, MPI_COMM_WORLD, &requests[0]);
            MPI_Irecv(below.data(), columns, MPI_DOUBLE, next, 2, MPI_COMM_WORLD, &requests[1]);
            MPI_Isend(up.data(), columns, MPI_DOUBLE, previous, 2, MPI_COMM_WORLD, &requests[2]);
            MPI_Isend(down.data(), columns, MPI_DOUBLE, next, 1, MPI_COMM_WORLD, &requests[3]);
            MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
            if (previous != MPI_PROC_NULL)
                CHECK(cudaMemcpyAsync(top.v, above.data(), row, cudaMemcpyHostToDevice, top.border));
            if (next != MPI_PROC_NULL)
                CHECK(cudaMemcpyAsync(bottom.v + (bottom.rows + 1) * columns, below.data(), row, cudaMemcpyHostToDevice,
                                      bottom.border));
        }
#endif
        for (Part &p : parts) {
            CHECK(cudaStreamSynchronize(p.border));
            CHECK(cudaStreamSynchronize(p.inside));
            std::swap(p.u, p.v);
        }
    }
    const double seconds = world.max(now() - start);
    CHECK(cudaGetLastError());  // of the kernels

    double residual = 0;
    std::uint64_t total = 0;
    for (const Part &p : parts) {
        CHECK(cudaSetDevice(p.device));
        change<<<p.rows, 256>>>(p.u, p.v, p.largest, columns, p.rows);
        CHECK(cudaGetLastError());
        std::vector<double> rows(p.rows);
        CHECK(cudaMemcpy(rows.data(), p.largest, p.rows * sizeof(double), cudaMemcpyDeviceToHost));
        for (const double x : rows) residual = std::max(residual, x);
        // A thousand rows at a time: the host of the client may have less memory than the GPU.
        std::vector<double> some(1024 * static_cast<size_t>(columns));
        for (long i = 0; i < p.rows; i += 1024) {
            const size_t count = std::min(1024L, p.rows - i) * columns;
            CHECK(cudaMemcpy(some.data(), p.u + (i + 1) * columns, count * sizeof(double), cudaMemcpyDeviceToHost));
            total += digest(some.data(), count, static_cast<std::uint64_t>(p.first + i) * columns);
        }
    }
    residual = world.max(residual);
    total = world.sum(total);
    if (world.rank == 0)
        printf("jacobi,%d,%d,%d,%d,%.4f,%.12e,%016llx\n", world.size, workers, side, iterations, seconds, residual,
               static_cast<unsigned long long>(total));
    return 0;
}
