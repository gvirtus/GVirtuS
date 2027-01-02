// Registers blocks of the heap that share their first and last page with others, and uses the heap while the device
// owns them, as llama.cpp does when it saves the state of a conversation. The client of GVirtuS must not protect the
// data of malloc(): free() would stop for ever. The output must be that of the native execution.
//
//     g++ -O1 registered_heap.cpp -I$CUDA/include -L$CUDA/lib64 -lcudart -lpthread -o registered_heap
#include <cuda_runtime.h>
#include <malloc.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(call)                                                                       \
    do {                                                                                  \
        const cudaError_t error = call;                                                   \
        if (error != cudaSuccess) {                                                       \
            printf("line %d: %s\n", __LINE__, cudaGetErrorString(error));                 \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

// Too large for the cache of each thread: free() takes the lock of the heap, and looks at the next block.
constexpr size_t kSmall = 2000;

// Copies from the device into registered memory, in parts, while another thread gives the device other work. What the
// parts do not cover must stay, here and for the device.
int parts(unsigned long &errors) {
    constexpr size_t kPart = 333568, kGap = 12;
    std::atomic<bool> stop{false};
    std::thread other([&] {
        void *mine;
        cudaMalloc(&mine, 4096);
        while (!stop) cudaMemset(mine, 1, 4096);
        cudaFree(mine);
    });
    cudaStream_t stream;
    void *source;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaMalloc(&source, kPart));
    for (int round = 0; round < 10; round++) {
        const size_t count = 12, size = count * (kPart + kGap) + 500;
        char *const block = static_cast<char *>(malloc(size + 40)) + 24;
        memset(block, 5, size);
        CHECK(cudaHostRegister(block, size, cudaHostRegisterDefault));
        void *device;
        CHECK(cudaHostGetDevicePointer(&device, block, 0));
        const int rewritten = round % 2;  // every second time, also after the device saw the block
        for (int again = 0; again <= rewritten; again++) {
            for (size_t i = 0; i < count; i++) {
                CHECK(cudaMemsetAsync(source, 10 + i + again, kPart, stream));
                CHECK(cudaMemcpyAsync(block + i * (kPart + kGap), source, kPart, cudaMemcpyDeviceToHost, stream));
            }
            CHECK(cudaStreamSynchronize(stream));
            for (size_t k = 0; k < size; k++) {
                const size_t i = k / (kPart + kGap);
                const bool covered = i < count && k % (kPart + kGap) < kPart;
                errors += block[k] != (covered ? static_cast<char>(10 + i + again) : 5);
            }
            void *copy;
            CHECK(cudaMalloc(&copy, size));
            CHECK(cudaMemcpyAsync(copy, device, size, cudaMemcpyDeviceToDevice, stream));
            CHECK(cudaStreamSynchronize(stream));
            std::vector<char> back(size);
            CHECK(cudaMemcpy(back.data(), copy, size, cudaMemcpyDeviceToHost));
            errors += memcmp(back.data(), block, size) != 0;
            CHECK(cudaFree(copy));
        }
        CHECK(cudaHostUnregister(block));
        free(block - 24);
    }
    stop = true;
    other.join();
    CHECK(cudaFree(source));
    return 0;
}

int main() {
    alarm(60);  // a deadlock is a failure, not a wait
    // Large blocks in the heap too, side by side. 32 MiB is the most that glibc accepts.
    if (mallopt(M_MMAP_THRESHOLD, 32 << 20) != 1 || mallopt(M_TRIM_THRESHOLD, 1 << 30) != 1) return 1;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    unsigned long errors = 0, sum = 0;
    for (int round = 0; round < 20; round++) {
        const size_t size = (size_t{3} << 20) + 1000 * round + 24;  // never a whole number of pages
        std::vector<char *> blocks, small;
        for (int i = 0; i < 4; i++) {
            small.push_back(static_cast<char *>(malloc(kSmall)));
            blocks.push_back(static_cast<char *>(malloc(size)));
            small.push_back(static_cast<char *>(malloc(kSmall)));
            memset(small[2 * i], 1, kSmall);
            memset(small[2 * i + 1], 2, kSmall);
            memset(blocks[i], 3, size);
        }
        for (char *b : blocks) CHECK(cudaHostRegister(b, size, cudaHostRegisterDefault));
        for (size_t i = 0; i < blocks.size(); i++) {
            void *device;
            CHECK(cudaHostGetDevicePointer(&device, blocks[i], 0));
            // All but the first and last 8 bytes, which stay as the host wrote them.
            CHECK(cudaMemsetAsync(static_cast<char *>(device) + 8, 10 + i, size - 16, stream));
        }
        // The pages belong to the device now. The heap around them must still work, and the neighbours be intact.
        for (size_t i = 0; i < small.size(); i++) {
            for (size_t k = 0; k < kSmall; k++) errors += small[i][k] != 1 + static_cast<char>(i % 2);
            free(small[i]);
        }
        for (int i = 0; i < 100; i++) free(malloc(100 + 37 * i));
        CHECK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < blocks.size(); i++) {
            const char *b = blocks[i];
            for (size_t k = 0; k < size; k++)
                errors += b[k] != (k < 8 || k >= size - 8 ? 3 : 10 + static_cast<char>(i));
            // What the host writes now, at the edges and inside, is for the device to read.
            memset(blocks[i], 20 + i, 16);
            memset(blocks[i] + size / 2, 30 + i, 16);
            memset(blocks[i] + size - 16, 40 + i, 16);
        }
        void *copy;
        CHECK(cudaMalloc(&copy, size));
        for (size_t i = 0; i < blocks.size(); i++) {
            void *device;
            CHECK(cudaHostGetDevicePointer(&device, blocks[i], 0));
            CHECK(cudaMemcpyAsync(copy, device, size, cudaMemcpyDeviceToDevice, stream));
            CHECK(cudaStreamSynchronize(stream));
            std::vector<unsigned char> back(size);
            CHECK(cudaMemcpy(back.data(), copy, size, cudaMemcpyDeviceToHost));
            errors += memcmp(back.data(), blocks[i], size) != 0;
            for (unsigned char c : back) sum += c;
        }
        CHECK(cudaFree(copy));
        for (char *b : blocks) {
            CHECK(cudaHostUnregister(b));
            sum += static_cast<unsigned char>(b[size - 20]);
            free(b);
        }
    }
    if (parts(errors) != 0) return 1;
    printf("registered heap: %lu errors, sum %lu\n", errors, sum);
    return errors != 0;
}
