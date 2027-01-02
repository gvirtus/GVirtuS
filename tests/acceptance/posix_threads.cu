/**
 * What programs written with POSIX threads do around CUDA, each in a process of its own:
 *
 *   posix_threads [test...]     without a name, all of them
 *
 * Prints a line for each test, the same natively and through GVirtuS. The exit status is the number of those that fail.
 * Build: nvcc -cudart shared posix_threads.cu -lpthread
 */
#include <cuda_runtime.h>

#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

__global__ void combine(unsigned *to, const unsigned *from, int count, unsigned value) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) to[i] = from[i] * 3 + value;
}

namespace {
std::atomic<int> problems{0};
bool failed(cudaError_t error, const char *what, int line) {
    if (error == cudaSuccess) return false;
    if (problems++ < 5) printf("line %d: %s: %s\n", line, what, cudaGetErrorName(error));
    return true;
}
#define CALL(call) \
    if (failed(call, #call, __LINE__)) return
#define CHECK(condition) \
    if (!(condition) && problems++ < 5) printf("line %d: %s is false\n", __LINE__, #condition)

template <class F>
struct Threads {
    F function;
    std::vector<std::pair<Threads *, int>> arguments;
    std::vector<pthread_t> ids;
    Threads(int count, F f) : function(f), ids(count) {
        for (int i = 0; i < count; i++) arguments.emplace_back(this, i);
        for (int i = 0; i < count; i++) pthread_create(&ids[i], nullptr, run, &arguments[i]);
    }
    static void *run(void *argument) {
        auto *a = static_cast<std::pair<Threads *, int> *>(argument);
        a->first->function(a->second);
        return nullptr;
    }
    void Join() {
        for (pthread_t id : ids) pthread_join(id, nullptr);
    }
};
template <class F>
void together(int count, F f) {
    Threads<F>(count, f).Join();
}

/** Copies, a kernel and copies again, with memory and a stream of its own. */
void round_trip(int seed, int count) {
    std::vector<unsigned> in(count), out(count);
    for (int i = 0; i < count; i++) in[i] = seed * 7919u + i;
    unsigned *a, *b;
    cudaStream_t stream;
    CALL(cudaMalloc(&a, count * 4));
    CALL(cudaMalloc(&b, count * 4));
    CALL(cudaStreamCreate(&stream));
    CALL(cudaMemcpyAsync(a, in.data(), count * 4, cudaMemcpyHostToDevice, stream));
    combine<<<16, 128, 0, stream>>>(b, a, count, seed);
    CALL(cudaMemcpyAsync(out.data(), b, count * 4, cudaMemcpyDeviceToHost, stream));
    CALL(cudaStreamSynchronize(stream));
    for (int i = 0; i < count; i++)
        if (out[i] != in[i] * 3 + seed) {
            problems++;
            break;
        }
    CALL(cudaStreamDestroy(stream));
    CALL(cudaFree(a));
    CALL(cudaFree(b));
}

/** Many threads that end soon, as in programs that make one for each piece of work. */
void short_lived() {
    for (int wave = 0; wave < 30; wave++) together(8, [=](int i) { round_trip(wave * 8 + i, 300000); });
}

/** One block of pinned memory, that the kernels of all the threads read for the first time at the same moment. */
void first_use() {
    constexpr int kThreads = 8, kEach = 4096;
    for (int turn = 0; turn < 40; turn++) {
        unsigned *host;
        CALL(cudaHostAlloc(&host, kThreads * kEach * 4, cudaHostAllocMapped));
        for (int i = 0; i < kThreads * kEach; i++) host[i] = turn * 31 + i;
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, nullptr, kThreads);
        together(kThreads, [&](int id) {
            unsigned *out, back[kEach];
            CALL(cudaMalloc(&out, kEach * 4));
            pthread_barrier_wait(&barrier);
            combine<<<4, 128>>>(out, host + id * kEach, kEach, id);
            CALL(cudaMemcpy(back, out, sizeof(back), cudaMemcpyDeviceToHost));
            for (int i = 0; i < kEach; i++)
                if (back[i] != (turn * 31u + id * kEach + i) * 3 + id) {
                    problems++;
                    break;
                }
            CALL(cudaFree(out));
        });
        pthread_barrier_destroy(&barrier);
        CALL(cudaFreeHost(host));
    }
}

/** What a thread leaves is used, then released, by the destructors that run when it ends. */
struct Kept {
    unsigned *data = nullptr;
    void Release() {
        if (data == nullptr) return;
        unsigned in[256], out[256];
        for (int i = 0; i < 256; i++) in[i] = i;
        CALL(cudaMemcpy(data, in, sizeof(in), cudaMemcpyHostToDevice));
        combine<<<1, 256>>>(data, data, 256, 5);
        CALL(cudaMemcpy(out, data, sizeof(out), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; i++) CHECK(out[i] == i * 3u + 5);
        CALL(cudaFree(data));
        data = nullptr;
    }
};
struct KeptByThread : Kept {
    ~KeptByThread() { Release(); }
};
thread_local KeptByThread kept;
pthread_key_t key;
void destructors() {
    pthread_key_create(&key, [](void *value) {
        static_cast<Kept *>(value)->Release();
        delete static_cast<Kept *>(value);
    });
    for (int wave = 0; wave < 10; wave++)
        together(8, [](int) {
            kept.data = nullptr;  // exists before the first call to CUDA: hence it is destroyed after what CUDA has
            auto *other = new Kept;
            pthread_setspecific(key, other);
            CALL(cudaMalloc(&kept.data, 1024));
            CALL(cudaMalloc(&other->data, 1024));
        });
    round_trip(1, 1000);
}

/** Threads cancelled while they work: the others, and those that come later, go on. */
void cancelled() {
    for (int wave = 0; wave < 10; wave++) {
        std::atomic<int> working{0};
        Threads<std::function<void(int)>> others(6, [&](int id) {
            unsigned *device;
            CALL(cudaMalloc(&device, 1 << 20));
            std::vector<unsigned> host(1 << 18);
            working++;
            for (;;) {
                CALL(cudaMemcpy(device, host.data(), 1 << 20, cudaMemcpyHostToDevice));
                combine<<<8, 128>>>(device, device, 1 << 18, id);
                CALL(cudaMemcpy(host.data(), device, 1 << 20, cudaMemcpyDeviceToHost));
                pthread_testcancel();
            }
        });
        while (working < 6 && problems == 0) usleep(100);
        usleep(3000 + wave * 700);
        for (pthread_t id : others.ids) pthread_cancel(id);
        round_trip(wave, 100000);
        others.Join();
        round_trip(wave, 300000);
    }
}

/** Threads that block every signal, as those of programs with one that waits for them, and managed memory. */
void blocked_signals() {
    unsigned *shared;
    constexpr int kEach = 65536;
    CALL(cudaMallocManaged(&shared, 4 * kEach * 4));
    together(4, [=](int id) {
        sigset_t all;
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, nullptr);
        unsigned *mine = shared + id * kEach;
        for (int i = 0; i < kEach; i++) mine[i] = i + id;
    });
    combine<<<16, 128>>>(shared, shared, 4 * kEach, 1);
    CALL(cudaDeviceSynchronize());
    together(4, [=](int id) {
        sigset_t all;
        sigfillset(&all);
        sigprocmask(SIG_BLOCK, &all, nullptr);
        for (int i = 0; i < kEach; i++)
            if (shared[id * kEach + i] != (i + id) * 3u + 1) {
                problems++;
                break;
            }
    });
    CALL(cudaFree(shared));
}

/** The program, or a library such as MPI, handles page faults of its own, and begins after CUDA. */
sigjmp_buf escape;
std::atomic<int> faults{0};
void handler(int) {
    faults++;
    siglongjmp(escape, 1);
}
void own_handler() {
    unsigned *shared;
    CALL(cudaMallocManaged(&shared, 1 << 20));
    for (int i = 0; i < 1 << 18; i++) shared[i] = i;
    for (int turn = 0; turn < 2; turn++) {
        struct sigaction action {}, before {};
        if (turn == 0) {
            action.sa_handler = handler;
            sigaction(SIGSEGV, &action, &before);
            CHECK(before.sa_handler == SIG_DFL);
        } else {
            CHECK(signal(SIGSEGV, handler) == handler);
        }
        sigaction(SIGSEGV, nullptr, &before);
        CHECK(before.sa_handler == handler);
        combine<<<16, 128>>>(shared, shared, 1 << 18, 0);
        CALL(cudaDeviceSynchronize());
        if (sigsetjmp(escape, 1) == 0) {
            unsigned factor = turn == 0 ? 3 : 9;
            for (int i = 0; i < 1 << 18; i++)
                if (shared[i] != i * factor) {
                    problems++;
                    break;
                }
        }
        CHECK(faults == turn);
        void *nothing = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sigsetjmp(escape, 1) == 0) *static_cast<volatile int *>(nothing) = 1;
        CHECK(faults == turn + 1);
    }
    CALL(cudaFree(shared));
}

/**
 * One thread waits for the signals of the process, which all the others block, those of the libraries included: they
 * inherit it, because the native ones take signals otherwise.
 */
void waiter() {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR1);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    unsigned *host, *device;
    CALL(cudaHostAlloc(&host, 1 << 20, cudaHostAllocMapped));
    memset(host, 0, 1 << 20);
    CALL(cudaMalloc(&device, 1 << 20));
    combine<<<16, 128>>>(device, host, 1 << 18, 0);
    CALL(cudaDeviceSynchronize());
    std::vector<char> large(64 << 20);
    unsigned *wide;
    CALL(cudaMalloc(&wide, large.size()));
    CALL(cudaMemcpy(wide, large.data(), large.size(), cudaMemcpyHostToDevice));
    for (int i = 0; i < 200; i++) {
        kill(getpid(), SIGUSR1);  // who does not block it ends the process
        int number = 0;
        sigwait(&set, &number);
        CHECK(number == SIGUSR1);
    }
    CALL(cudaFree(wide));
    CALL(cudaFree(device));
    CALL(cudaFreeHost(host));
}

/** Errors, and the device in use, belong to a thread. */
void own_state() {
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, nullptr, 8);
    together(8, [&](int id) {
        CALL(cudaSetDevice(0));
        for (int turn = 0; turn < 50; turn++) {
            pthread_barrier_wait(&barrier);
            if (id % 2 == 0) CHECK(cudaSetDevice(1000) == cudaErrorInvalidDevice);
            pthread_barrier_wait(&barrier);
            CHECK(cudaGetLastError() == (id % 2 == 0 ? cudaErrorInvalidDevice : cudaSuccess));
            CHECK(cudaGetLastError() == cudaSuccess);
            int device = -1;
            CALL(cudaGetDevice(&device));
            CHECK(device == 0);
        }
    });
}

/** The first thread ends before the others, which go on. The last one ends the process. */
void first_thread_ends() {
    round_trip(3, 1000);
    atexit([] {
        round_trip(4, 300000);
        fflush(stdout);
        _exit(problems == 0 ? 0 : 1);
    });
    for (int i = 0; i < 4; i++) {
        pthread_t id;
        pthread_create(&id, nullptr, [](void *) -> void * {
            usleep(20000);
            for (int turn = 0; turn < 10; turn++) round_trip(turn, 200000);
            static std::atomic<int> done{0};
            if (++done == 4) exit(problems == 0 ? 0 : 1);
            return nullptr;
        }, nullptr);
        pthread_detach(id);
    }
    pthread_exit(nullptr);
}

const struct {
    const char *name;
    void (*run)();
} tests[] = {{"short_lived", short_lived}, {"first_use", first_use},     {"destructors", destructors},
             {"cancelled", cancelled},     {"blocked_signals", blocked_signals}, {"own_handler", own_handler},
             {"waiter", waiter},           {"own_state", own_state},     {"first_thread_ends", first_thread_ends}};
}  // namespace

int main(int argc, char **argv) {
    int bad = 0;
    for (const auto &test : tests) {
        bool wanted = argc == 1;
        for (int i = 1; i < argc; i++) wanted = wanted || strcmp(argv[i], test.name) == 0;
        if (!wanted) continue;
        fflush(stdout);
        const pid_t child = fork();  // before this process uses CUDA
        if (child == 0) {
            alarm(120);
            test.run();
            fflush(stdout);
            exit(problems == 0 ? 0 : 1);
        }
        int status = -1;
        waitpid(child, &status, 0);
        if (WIFSIGNALED(status)) printf("%s: killed by signal %d\n", test.name, WTERMSIG(status));
        else printf("%s: %s\n", test.name, WEXITSTATUS(status) == 0 ? "ok" : "FAILED");
        bad += status != 0;
    }
    return bad;
}
