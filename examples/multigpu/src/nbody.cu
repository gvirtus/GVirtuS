/**
 * Gravity among bodies, each with each other: long kernels and few copies, the easy case for a remote GPU. Each device
 * moves a part of the bodies, and then all positions are exchanged.
 *
 *     nbody [-n BODIES] [-i STEPS] [-g DEVICES]
 *
 * Prints: program,processes,devices,bodies,steps,seconds,energy,digest. Each body adds the forces in the same order
 * whoever computes it, hence the digest does not depend on the number of devices.
 */
#include "common.h"

__global__ void move(const float4 *p, float4 *mine, float4 *velocity, int first, int count, int bodies) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const float4 me = p[first + k];
    float ax = 0, ay = 0, az = 0;
    for (int j = 0; j < bodies; j++) {
        const float4 o = p[j];
        const float x = o.x - me.x, y = o.y - me.y, z = o.z - me.z;
        const float r = rsqrtf(x * x + y * y + z * z + 1e-4f), f = o.w * r * r * r;
        ax += f * x, ay += f * y, az += f * z;
    }
    constexpr float dt = 1e-3f;
    float4 v = velocity[k];
    v.x += dt * ax, v.y += dt * ay, v.z += dt * az;
    velocity[k] = v;
    mine[k] = {me.x + dt * v.x, me.y + dt * v.y, me.z + dt * v.z, me.w};
}

struct Part {
    int device, first, count;
    float4 *all, *mine, *velocity;
    cudaStream_t stream;
};

int main(int argc, char **argv) {
    World world(argc, argv);
    int bodies = 262144, steps = 20, asked = 0;
    for (int i = 1; i < argc; i++) {
        const std::string option = argv[i];
        if (i + 1 < argc && option == "-n") bodies = atoi(argv[++i]);
        else if (i + 1 < argc && option == "-i") steps = atoi(argv[++i]);
        else if (i + 1 < argc && option == "-g") asked = atoi(argv[++i]);
        else fail(argv[i], "unknown option");
    }
    const std::vector<int> devices = my_devices(world, asked);
    const int workers = world.size * static_cast<int>(devices.size());
    std::vector<float4> positions(bodies);
    for (int i = 0; i < bodies; i++) {
        auto coordinate = [&](int axis) { return static_cast<float>(mix(axis, i + 1) >> 40) / (1 << 24) - 0.5f; };
        positions[i] = {coordinate(1), coordinate(2), coordinate(3), 1.0f / bodies};
    }
    auto begin = [&](int w) { return static_cast<int>(static_cast<long>(bodies) * w / workers); };
    std::vector<Part> parts;
    for (size_t k = 0; k < devices.size(); k++) {
        const int w = world.rank * static_cast<int>(devices.size()) + static_cast<int>(k);
        Part p{};
        p.device = devices[k], p.first = begin(w), p.count = begin(w + 1) - begin(w);
        CHECK(cudaSetDevice(p.device));
        CHECK(cudaMalloc(&p.all, bodies * sizeof(float4)));
        CHECK(cudaMalloc(&p.mine, p.count * sizeof(float4)));
        CHECK(cudaMalloc(&p.velocity, p.count * sizeof(float4)));
        CHECK(cudaMemset(p.velocity, 0, p.count * sizeof(float4)));
        CHECK(cudaStreamCreate(&p.stream));
        parts.push_back(p);
    }
#ifdef WITH_MPI
    std::vector<int> counts(world.size), offsets(world.size);  // of floats
    for (int r = 0; r < world.size; r++)
        offsets[r] = 4 * begin(r * devices.size()), counts[r] = 4 * begin((r + 1) * devices.size()) - offsets[r];
#endif
    world.barrier();
    const double start = now();
    for (int n = 0; n < steps; n++) {
        for (const Part &p : parts) {
            CHECK(cudaSetDevice(p.device));
            CHECK(cudaMemcpyAsync(p.all, positions.data(), bodies * sizeof(float4), cudaMemcpyHostToDevice, p.stream));
            move<<<(p.count + 255) / 256, 256, 0, p.stream>>>(p.all, p.mine, p.velocity, p.first, p.count, bodies);
        }
        for (const Part &p : parts) {
            CHECK(cudaSetDevice(p.device));
            CHECK(cudaMemcpyAsync(&positions[p.first], p.mine, p.count * sizeof(float4), cudaMemcpyDeviceToHost,
                                  p.stream));
            CHECK(cudaStreamSynchronize(p.stream));
        }
#ifdef WITH_MPI
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, positions.data(), counts.data(), offsets.data(), MPI_FLOAT,
                       MPI_COMM_WORLD);
#endif
    }
    const double seconds = world.max(now() - start);
    double spread = 0;  // in order, hence the same for all
    for (const float4 &p : positions)
        spread +=
            p.w * (static_cast<double>(p.x) * p.x + static_cast<double>(p.y) * p.y + static_cast<double>(p.z) * p.z);
    if (world.rank == 0)
        printf("nbody,%d,%d,%d,%d,%.4f,%.12e,%016llx\n", world.size, workers, bodies, steps, seconds, spread,
               static_cast<unsigned long long>(
                   digest(reinterpret_cast<const float *>(positions.data()), positions.size() * 4)));
    return 0;
}
