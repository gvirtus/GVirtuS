/**
 * Coherence of the memory shared with a device, here an array of this process. The
 * transfers are slow on purpose: who reads too early finds a part of the old content.
 */
#include <gvirtus/frontend/AddressSpace.h>

#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

using gvirtus::frontend::ManagedMemory;

namespace {
std::mutex device_mutex;
std::map<char *, std::vector<char>> device;  // by address of the host
std::atomic<size_t> sent{0};
std::atomic<int> fetched{0};
std::atomic<bool> broken{false};

std::vector<char> &copy_of(const void *remote) { return device[static_cast<char *>(const_cast<void *>(remote))]; }

/** The answer takes its time: meanwhile other threads may write, and what they write has not been sent. */
void answer() { std::this_thread::sleep_for(std::chrono::microseconds(300)); }

bool push(void *remote, const void *host, size_t size) {
    {
        std::lock_guard<std::mutex> lock(device_mutex);
        const char *from = static_cast<const char *>(host);
        copy_of(remote).assign(from, from + size);
        sent += size;
    }
    answer();
    return true;
}
bool pull(void *host, const void *remote, size_t size, bool, ManagedMemory::Store store) {
    std::vector<char> content;
    {
        std::lock_guard<std::mutex> lock(device_mutex);
        content = copy_of(remote);
    }
    if (broken) return false;
    content.resize(size);
    fetched++;
    for (size_t done = 0, piece = size / 4 + 1; done < size; done += piece) {
        const size_t n = std::min(piece, size - done);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        if (store != nullptr)
            store(static_cast<char *>(host) + done, content.data() + done, n);
        else
            memcpy(static_cast<char *>(host) + done, content.data() + done, n);
    }
    return true;
}
bool patch(void *remote, const void *host, const std::vector<std::pair<size_t, size_t>> &parts) {
    {
        std::lock_guard<std::mutex> lock(device_mutex);
        for (const auto &part : parts) {
            memcpy(copy_of(remote).data() + part.first, static_cast<const char *>(host) + part.first, part.second);
            sent += part.second;
        }
    }
    answer();
    return true;
}

/** What a kernel does. */
void increment(int *block, size_t count) {
    const unsigned long released = ManagedMemory::ReleaseToDevice();
    {
        std::lock_guard<std::mutex> lock(device_mutex);
        int *data = reinterpret_cast<int *>(copy_of(block).data());
        for (size_t i = 0; i < count; i++) data[i]++;
    }
    ManagedMemory::Recall(released);
}

/** An address where nothing is mapped. */
void *free_address(size_t size) {
    void *address = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(address != MAP_FAILED);
    munmap(address, size);
    return address;
}

void look_together(int *block, size_t count) {
    constexpr int kThreads = 8, kTurns = 20;
    std::atomic<long> stale{0};
    for (int turn = 1; turn <= kTurns; turn++) {
        increment(block, count);
        std::atomic<int> ready{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < kThreads; t++)
            pool.emplace_back([&, t] {
                ready++;
                while (ready < kThreads) std::this_thread::yield();
                for (size_t i = count * (t + 1) / kThreads; i-- > count * t / kThreads;) {
                    if (block[i] != 2 * turn - 1) stale++;
                    block[i]++;
                }
            });
        for (auto &t : pool) t.join();
    }
    assert(stale == 0);
    for (size_t i = 0; i < count; i++) assert(block[i] == 2 * kTurns);
}
/** New blocks arrive in a page while a thread writes into its own. */
void neighbours() {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE)), each = page / 16;
    for (int turn = 0; turn < 3; turn++) {
        auto *all = static_cast<char *>(free_address(page));
        copy_of(all).resize(each);
        assert(ManagedMemory::Map(all, each));
        auto *mine = reinterpret_cast<volatile int *>(all);
        std::atomic<bool> stop{false};
        std::atomic<long> lost{0}, rounds{0};
        std::thread writer([&] {
            for (int i = 1; !stop; i = i % 1000000 + 1) {
                for (size_t k = 0; k < each / sizeof(int); k++) mine[k] = i;
                for (size_t k = 0; k < each / sizeof(int); k++) lost += mine[k] != i;
                rounds++;
            }
        });
        for (size_t b = 1; b < 16; b++) {
            for (const long before = rounds; rounds < before + 2;) std::this_thread::yield();
            copy_of(all + b * each).resize(each);
            assert(ManagedMemory::Map(all + b * each, each));
        }
        stop = true;
        writer.join();
        assert(lost == 0);
        for (size_t b = 0; b < 16; b++) ManagedMemory::Unmap(all + b * each);
    }
}

/** A thread fills its registered block while another one gives work to the device. */
void registered() {
    std::vector<int> block(100000);
    ManagedMemory::Attach(block.data(), block.data(), block.size() * sizeof(int), false);
    std::atomic<bool> stop{false};
    std::thread other([&] {
        while (!stop) {
            ManagedMemory::ReleaseToDevice();
            std::this_thread::sleep_for(std::chrono::microseconds(50));  // locks are not fair
        }
    });
    for (int turn = 1; turn < 100; turn++) {
        for (size_t i = 0; i < block.size(); i++) {
            block[i] = turn;
            if (i % 20000 == 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        ManagedMemory::ReleaseToDevice();
        std::lock_guard<std::mutex> lock(device_mutex);
        const auto &copy = copy_of(block.data());
        assert(memcmp(copy.data(), block.data(), copy.size()) == 0);
    }
    stop = true;
    other.join();
    ManagedMemory::Unmap(block.data());
}

/** Large registered blocks, one after the other, whose limits are inside a page. */
void slices() {
    const size_t size = (size_t{1} << 20) + 1000, count = size / sizeof(int);
    std::vector<int> array(4 * count, 0);
    for (int b : {2, 0, 1, 3}) ManagedMemory::Attach(&array[b * count], &array[b * count], size, true);
    for (int turn = 1; turn <= 3; turn++) {
        for (int b = 0; b < 4; b++) increment(&array[b * count], count);
        for (int b = 3; b >= 0; b--)
            for (size_t i : {size_t{0}, count / 2, count - 1}) assert(array[b * count + i]++ == 2 * turn - 1);
    }
    for (int b : {1, 3, 0, 2}) ManagedMemory::Unmap(&array[b * count]);
    for (int b = 0; b < 4; b++) assert(array[b * count] == 6 && array[b * count + count - 1] == 6);
}

std::atomic<bool> function_done{false};
/** The device waits for a function of the program, which writes a file. */
bool wait_for_function() {
    std::thread function([] {
        static int other;
        ManagedMemory::Overlaps(&other, sizeof(other));
        ManagedMemory::ReleaseToDevice();
        function_done = true;
    });
    function.join();
    return true;
}
void functions(int *block, size_t count) {
    ManagedMemory::SetCallbacks({push, pull, patch, [] { return 1ul; }, wait_for_function});
    increment(block, count);
    const int before = block[3];
    assert(function_done);
    increment(block, count);
    assert(block[3] == before + 1);
    ManagedMemory::SetCallbacks({push, pull, patch});
}

/** A process is born while another thread waits for a page. */
void children(int *block, size_t count) {
    for (int turn = 0; turn < 5; turn++) {
        increment(block, count);
        std::thread reader([&] { assert(block[0] != -1); });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const pid_t child = fork();
        if (child == 0) {
            alarm(5);
            ManagedMemory::Overlaps(&turn, sizeof(turn));
            _exit(0);
        }
        int status = -1;
        assert(waitpid(child, &status, 0) == child && status == 0);
        reader.join();
    }
}

/** Without the content the program must not go on. */
void failure(int *block, size_t count) {
    increment(block, count);
    int status = -1;
    const pid_t other = fork();
    if (other == 0) {
        broken = true;
        static_cast<void>(*const_cast<volatile int *>(block));
        _exit(0);
    }
    assert(waitpid(other, &status, 0) == other && !(WIFEXITED(status) && WEXITSTATUS(status) == 0));
}
}  // namespace

int main() {
    alarm(100);
    ManagedMemory::SetCallbacks({push, pull, patch});
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE)), count = 64 * page / sizeof(int);

    // Managed memory, looked at by several threads as soon as the device has written it.
    auto *managed = static_cast<int *>(free_address(count * sizeof(int)));
    assert(ManagedMemory::Map(managed, count * sizeof(int)));
    for (size_t i = 0; i < count; i++) managed[i] = 0;
    look_together(managed, count);

    // Only what changed is sent.
    increment(managed, count);
    managed[5] = 1000;
    sent = 0;
    increment(managed, count);
    assert(sent == sizeof(int));
    assert(managed[5] == 1001 && managed[6] == 42);
    fetched = 0;
    increment(managed, count);
    increment(managed, count);
    assert(fetched == 0);
    functions(managed, count);
    children(managed, count);
    failure(managed, count);
    ManagedMemory::Unmap(managed);
    neighbours();
    registered();
    slices();

    // Memory of the program, private and shared with other processes.
    void *pinned = nullptr;
    assert(posix_memalign(&pinned, page, count * sizeof(int)) == 0);
    memset(pinned, 0, count * sizeof(int));
    ManagedMemory::Attach(pinned, pinned, count * sizeof(int), true);
    look_together(static_cast<int *>(pinned), count);
    ManagedMemory::Unmap(pinned);
    free(pinned);
    void *common = mmap(nullptr, count * sizeof(int), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    assert(common != MAP_FAILED);
    ManagedMemory::Attach(common, common, count * sizeof(int), true);
    look_together(static_cast<int *>(common), count);
    ManagedMemory::Unmap(common);
    munmap(common, count * sizeof(int));

    // Blocks that share pages, each used by its own thread.
    constexpr size_t kBlocks = 6;
    const size_t each = 300;
    auto *all = static_cast<int *>(free_address(kBlocks * each * sizeof(int)));
    for (size_t b = 0; b < kBlocks; b++) {
        copy_of(all + b * each).resize(each * sizeof(int));  // the allocation of the device
        assert(ManagedMemory::Map(all + b * each, each * sizeof(int)));
    }
    std::vector<std::thread> pool;
    std::atomic<long> wrong{0};
    for (size_t b = 0; b < kBlocks; b++)
        pool.emplace_back([&, b] {
            int *mine = all + b * each;
            for (size_t i = 0; i < each; i++) mine[i] = static_cast<int>(b);
            for (int turn = 1; turn <= 15; turn++) {
                increment(mine, each);
                for (size_t i = 0; i < each; i++) {
                    if (mine[i] != static_cast<int>(b) + 2 * turn - 1) wrong++;
                    mine[i]++;
                }
            }
        });
    for (auto &t : pool) t.join();
    assert(wrong == 0);
    for (size_t b = 0; b < kBlocks; b++) ManagedMemory::Unmap(all + b * each);
    puts("shared memory: ok");
    return 0;
}
