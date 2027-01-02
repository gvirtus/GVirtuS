#include <gvirtus/frontend/Threads.h>

#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <atomic>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace gvirtus::frontend {
namespace {
struct Ending {
    std::vector<std::pair<void (*)(void *), void *>> functions;
    int rounds = 0;
};
thread_local Ending *ending = nullptr;
thread_local bool ended = false;  // what comes now is not postponed any more

bool first_thread() {
#ifdef __linux__
    return syscall(SYS_gettid) == getpid();
#else
    return pthread_main_np() != 0;
#endif
}

pthread_key_t key() {
    static const pthread_key_t value = [] {
        pthread_key_t k;
        const int error = pthread_key_create(&k, [](void *argument) {
            auto *mine = static_cast<Ending *>(argument);
            // The system calls the destructors of all the keys at least four times, if they set their values again.
            // They are in no order: those of the program, that may call CUDA, have the first rounds.
            if (!ended && ++mine->rounds < 3 && pthread_setspecific(key(), mine) == 0) return;
            // After pthread_exit() in the first thread the process goes on, and ends with exit(): as if it were alive.
            if (first_thread()) return;
            ended = true;
            while (!mine->functions.empty()) {  // the last made is the first to go; it may make others
                const auto last = mine->functions.back();
                mine->functions.pop_back();
                last.first(last.second);
            }
            ending = nullptr;
            delete mine;
        });
        if (error != 0) throw std::system_error(error, std::generic_category(), "pthread_key_create");
        return k;
    }();
    return value;
}
}  // namespace

void AtThreadEnd(void (*function)(void *), void *argument) {
    if (ending == nullptr) {
        ending = new Ending();
        pthread_setspecific(key(), ending);
    }
    ending->functions.emplace_back(function, argument);
}

#ifdef __linux__
namespace {
// Plain data: a library may bind its threads before the constructors of this one have run.
cpu_set_t processors;
std::atomic<int> remembered{0};  // 1: being written, 2: there
}  // namespace

void RememberProcessors() {
    int none = 0;
    if (!remembered.compare_exchange_strong(none, 1)) return;
    remembered = sched_getaffinity(0, sizeof(processors), &processors) == 0 ? 2 : 3;
}
namespace {
[[gnu::constructor]] void remember() { RememberProcessors(); }
}  // namespace

unsigned Processors() {
    return remembered == 2 ? CPU_COUNT(&processors) : std::max(1u, std::thread::hardware_concurrency());
}
#else
void RememberProcessors() {}
unsigned Processors() { return std::max(1u, std::thread::hardware_concurrency()); }
#endif

std::thread HelperThread(std::function<void()> run) {
    sigset_t all, previous;
    sigfillset(&all);
    for (int fault : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) sigdelset(&all, fault);
    pthread_sigmask(SIG_SETMASK, &all, &previous);  // inherited
    std::thread thread;
    try {
        thread = std::thread([run = std::move(run)] {
#ifdef __linux__
            if (remembered == 2) syscall(SYS_sched_setaffinity, 0, sizeof(processors), &processors);
#endif
            run();
        });
    } catch (...) {
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
        throw;
    }
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    return thread;
}
void StartHelperThread(std::function<void()> run) { HelperThread(std::move(run)).detach(); }

NotCancelled::NotCancelled() { pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &mPrevious); }
NotCancelled::~NotCancelled() { pthread_setcancelstate(mPrevious, nullptr); }
}  // namespace gvirtus::frontend
