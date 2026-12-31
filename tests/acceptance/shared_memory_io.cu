/**
 * Files read into, and written from, memory that the GPU has just used: the kernel
 * of the operating system accesses it, not the program. Build with -cudart shared.
 */
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

constexpr int N = 1 << 20;
constexpr size_t BYTES = N * sizeof(int);

__global__ void add(int *data, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += 1;
}

static int failures = 0;
static void check(const char *memory, const char *what, bool ok) {
    printf("%-10s %-10s %s\n", memory, what, ok ? "ok" : "FAILED");
    failures += !ok;
}
static void launch(int *data) {
    add<<<(N + 255) / 256, 256>>>(data, N);
    cudaDeviceSynchronize();
}
static bool equals(const int *data, int offset) {
    for (int i = 0; i < N; i++)
        if (data[i] != i + offset) return false;
    return true;
}

static void test(const char *name, int *data) {
    std::vector<int> file(N);
    for (int i = 0; i < N; i++) data[i] = file[i] = i;
    const char *directory = getenv("TMPDIR");
    std::string path = std::string(directory == nullptr ? "/tmp" : directory) + "/gvirtus-io-XXXXXX";
    const int fd = mkstemp(&path[0]);
    if (fd < 0) {
        perror(path.c_str());
        exit(2);
    }
    unlink(path.c_str());

    launch(data);
    check(name, "write", write(fd, data, BYTES) == (ssize_t)BYTES);
    check(name, "pread", pread(fd, file.data(), BYTES, 0) == (ssize_t)BYTES && equals(file.data(), 1));
    launch(data);
    lseek(fd, 0, SEEK_SET);
    check(name, "read", read(fd, data, BYTES) == (ssize_t)BYTES && equals(data, 1));
    launch(data);  // must use what was read, not the previous copy of the device
    check(name, "kernel", equals(data, 2));

    launch(data);
    FILE *stream = fdopen(fd, "r+");
    rewind(stream);
    check(name, "fwrite", fwrite(data, sizeof(int), N, stream) == (size_t)N && fflush(stream) == 0);
    launch(data);
    rewind(stream);
    check(name, "fread", fread(data, sizeof(int), N, stream) == (size_t)N && equals(data, 3));
    fclose(stream);

    int ends[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, ends);
    launch(data);
    check(name, "send", send(ends[0], data, 4096, 0) == 4096);
    launch(data);
    check(name, "recv", recv(ends[1], data, 4096, MSG_WAITALL) == 4096 && data[0] == 4 && data[1023] == 1027 && data[1024] == 1029);
    close(ends[0]), close(ends[1]);
}

int main() {
    int *managed, *pinned;
    if (cudaMallocManaged(&managed, BYTES) != cudaSuccess || cudaMallocHost(&pinned, BYTES) != cudaSuccess) return 2;
    test("managed", managed);
    test("pinned", pinned);
    printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
    return failures != 0;
}
