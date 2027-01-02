/**
 * What the client does for the threads of the program, and what its own threads must not do to them. Without a server:
 * the device is an array of this process.
 */
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Threads.h>

#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>
#include <vector>

using gvirtus::frontend::ManagedMemory;
using gvirtus::frontend::NotCancelled;
using gvirtus::frontend::StartHelperThread;
using gvirtus::frontend::ThreadOwned;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);  \
            _exit(1);                                                        \
        }                                                                    \
    } while (false)

namespace {
template <class F>
bool soon(F condition) {
    for (int i = 0; i < 5000 && !condition(); i++) usleep(1000);
    return condition();
}

// Objects of the client, used by the destructors of the program
std::atomic<int> alive{0}, late_uses{0};
struct Owned {
    std::vector<int> content = std::vector<int>(100, 7);
    Owned() { alive++; }
    ~Owned() { alive--; }
};
struct Mine;
void use() {
    CHECK((ThreadOwned<Mine, Owned>().content[99] == 7));
    late_uses++;
}
struct User {
    int value = 1;
    ~User() { use(); }
};
thread_local User user;
pthread_key_t key;

void destructors() {
    pthread_key_create(&key, [](void *) { use(); });
    for (int i = 0; i < 20; i++) {
        late_uses = 0;
        std::thread([] {
            CHECK(user.value == 1);  // made before the object of the client, hence destroyed after those like it
            pthread_setspecific(key, &key);
            use();
        }).join();
        CHECK(late_uses == 3);
#ifdef __linux__
        CHECK(alive == 0);  // macOS destroys thread_local objects after all the rounds of the keys: one remains
#endif
    }
}

void cancellation() {
    std::atomic<int> state{0};
    std::thread thread([&] {
        {
            const NotCancelled whole;
            state = 1;
            CHECK(soon([&] { return state == 2; }));
            for (int i = 0; i < 10; i++) {
                const NotCancelled nested;
                pthread_testcancel();
            }
            pthread_testcancel();
            state = 3;
        }
        for (;;) pthread_testcancel();
    });
    CHECK(soon([&] { return state == 1; }));
    pthread_cancel(thread.native_handle());
    state = 2;
    thread.join();
    CHECK(state == 3);
}

/** A helper thread does not take the signals of the program, nor the processor of who starts it. */
void helpers() {
    std::atomic<int> done{0};
    std::thread([&] {
#ifdef __linux__
        cpu_set_t all, one;
        CHECK(sched_getaffinity(0, sizeof(all), &all) == 0);
        CPU_ZERO(&one);
        for (int i = 0; i < CPU_SETSIZE; i++)
            if (CPU_ISSET(i, &all)) {
                CPU_SET(i, &one);
                break;
            }
        CHECK(pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0);
        CHECK(gvirtus::frontend::Processors() == static_cast<unsigned>(CPU_COUNT(&all)));
#endif
        StartHelperThread([&] {
            sigset_t blocked;
            pthread_sigmask(SIG_SETMASK, nullptr, &blocked);
            CHECK(sigismember(&blocked, SIGUSR1) && sigismember(&blocked, SIGTERM) && !sigismember(&blocked, SIGSEGV));
#ifdef __linux__
            cpu_set_t now;
            CHECK(sched_getaffinity(0, sizeof(now), &now) == 0 && CPU_EQUAL(&now, &all));
#endif
            done = 1;
            for (;;) pause();
        });
        CHECK(soon([&] { return done == 1; }));
        sigset_t blocked;
        pthread_sigmask(SIG_SETMASK, nullptr, &blocked);
        CHECK(!sigismember(&blocked, SIGUSR1));
    }).join();
}

/** A process made by the program ends with exit(): no library may wait for threads that only its parent has. */
void child_exits() {
    const pid_t child = fork();
    if (child == 0) {
        alarm(10);
        exit(0);
    }
    int status = -1;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

// Page faults
std::map<void *, std::vector<char>> device;
bool push(void *remote, const void *host, size_t size) {
    device[remote].assign(static_cast<const char *>(host), static_cast<const char *>(host) + size);
    return true;
}
bool pull(void *host, const void *remote, size_t size, bool, ManagedMemory::Store store) {
    const auto &content = device[const_cast<void *>(remote)];
    store == nullptr ? static_cast<void>(memcpy(host, content.data(), size)) : store(host, content.data(), size);
    return true;
}
bool patch(void *remote, const void *host, const std::vector<std::pair<size_t, size_t>> &parts) {
    for (const auto &part : parts)
        memcpy(device[remote].data() + part.first, static_cast<const char *>(host) + part.first, part.second);
    return true;
}

sigjmp_buf escape;
volatile sig_atomic_t faults = 0;
void handler(int) {
    faults = faults + 1;
    siglongjmp(escape, 1);
}

/** The signals of page faults, when the program blocks everything or has a handler of its own: see SystemCalls.cpp. */
void signals() {
#ifdef __linux__
    ManagedMemory::SetCallbacks({push, pull, patch});
    const size_t size = 1 << 20, count = size / sizeof(int);
    auto *shared = static_cast<int *>(mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    munmap(shared, size);
    CHECK(ManagedMemory::Map(shared, size));
    const auto touch = [&](int expected) {
        ManagedMemory::ReleaseToDevice();
        CHECK(shared[count - 1] == expected);
        shared[count - 1]++;
    };
    shared[count - 1] = 0;
    for (const bool process : {false, true})
        std::thread([&] {
            sigset_t all, now;
            sigfillset(&all);
            CHECK((process ? sigprocmask : pthread_sigmask)(SIG_BLOCK, &all, nullptr) == 0);
            pthread_sigmask(SIG_BLOCK, nullptr, &now);
            CHECK(sigismember(&now, SIGUSR1) && !sigismember(&now, SIGSEGV));
            touch(process);
        }).join();

    struct sigaction action {}, before {};
    action.sa_handler = handler;
    CHECK(sigaction(SIGSEGV, &action, &before) == 0 && before.sa_handler == SIG_DFL);
    touch(2);
    CHECK(signal(SIGSEGV, handler) == handler);
    touch(3);
    CHECK(faults == 0);
    void *nothing = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (sigsetjmp(escape, 1) == 0) *static_cast<volatile int *>(nothing) = 1;
    CHECK(faults == 1);
    touch(4);

    // Without a handler of the program, an error still ends it with the right signal.
    const pid_t child = fork();
    if (child == 0) {
        alarm(10);
        signal(SIGSEGV, SIG_DFL);
        *static_cast<volatile int *>(nothing) = 1;
        _exit(0);
    }
    int status = -1;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV);
    ManagedMemory::Unmap(shared);
#else
    (void)push, (void)pull, (void)patch, (void)handler;
#endif
}
}  // namespace

int main() {
    alarm(60);
    child_exits();
    destructors();
    cancellation();
    helpers();
    signals();
    child_exits();
    puts("ok");
    return 0;
}
