/**
 * Memory shared with the GPU is protected while the device owns it, and an access
 * of the program is resolved by the page fault it causes. The kernel does not
 * fault: a read() into such memory just fails with EFAULT. Here the usual input and
 * output functions of the C library are given another buffer in that case; the copy
 * between the two faults as any other access.
 *
 * The rest of the time the cost is the check of a counter.
 *
 * For the same reason the signals of page faults are never blocked, since the kernel would end the process, and who
 * installs a handler for them later does not take the place of the one of GVirtuS. Programs with a thread that waits
 * for the signals block all of them in the others; the libraries under MPI install such handlers.
 */
#ifdef __linux__
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Threads.h>

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {
template <class F>
F next(const char *name) {
    return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}
// Resolved at the first use, which may precede the constructors of this library.
#define ORIGINAL(name) static const auto original = next<decltype(&name)>(#name)

/** Another buffer in place of one that the kernel may be unable to access. */
class Detour {
 public:
    Detour(const void *user, size_t size) {
        if (size == 0 || !gvirtus::frontend::ManagedMemory::Overlaps(user, size)) return;
        void *data = nullptr;  // aligned, for files opened with O_DIRECT
        if (posix_memalign(&data, 4096, size) == 0) mData = static_cast<char *>(data);
    }
    ~Detour() { free(mData); }
    Detour(const Detour &) = delete;
    Detour &operator=(const Detour &) = delete;

    explicit operator bool() const { return mData != nullptr; }
    char *data() const { return mData; }

 private:
    char *mData = nullptr;
};

template <class F>
ssize_t input(void *user, size_t size, F call) {
    const Detour detour(user, size);
    if (!detour) return call(user);
    const ssize_t count = call(detour.data());
    const int error = errno;
    if (count > 0) memcpy(user, detour.data(), static_cast<size_t>(count) < size ? static_cast<size_t>(count) : size);
    errno = error;
    return count;
}

template <class F>
ssize_t output(const void *user, size_t size, F call) {
    const Detour detour(user, size);
    if (!detour) return call(user);
    memcpy(detour.data(), user, size);
    return call(detour.data());
}

/** The same for the buffers of a list. */
class Detours {
 public:
    Detours(const iovec *parts, size_t count) {
        if (parts == nullptr || count > IOV_MAX) return;
        bool needed = false;
        for (size_t i = 0; i < count && !needed; i++)
            needed = parts[i].iov_len > 0 && gvirtus::frontend::ManagedMemory::Overlaps(parts[i].iov_base, parts[i].iov_len);
        if (!needed) return;
        mUser.assign(parts, parts + count);
        mParts = mUser;
        for (iovec &part : mParts) {
            mDetours.push_back(std::make_unique<Detour>(part.iov_base, part.iov_len));
            if (*mDetours.back()) part.iov_base = mDetours.back()->data();
        }
    }
    explicit operator bool() const { return !mParts.empty(); }
    iovec *parts() { return mParts.data(); }
    void Gather() {
        for (size_t i = 0; i < mParts.size(); i++)
            if (*mDetours[i]) memcpy(mParts[i].iov_base, mUser[i].iov_base, mUser[i].iov_len);
    }
    void Scatter(ssize_t count) {
        size_t left = count > 0 ? static_cast<size_t>(count) : 0;
        for (size_t i = 0; i < mParts.size() && left > 0; i++) {
            const size_t size = left < mUser[i].iov_len ? left : mUser[i].iov_len;
            if (*mDetours[i]) memcpy(mUser[i].iov_base, mParts[i].iov_base, size);
            left -= size;
        }
    }

 private:
    std::vector<iovec> mUser, mParts;
    std::vector<std::unique_ptr<Detour>> mDetours;
};

template <class F>
ssize_t input(const iovec *parts, size_t count, F call) {
    Detours detours(parts, count);
    if (!detours) return call(parts);
    const ssize_t result = call(detours.parts());
    const int error = errno;
    detours.Scatter(result);
    errno = error;
    return result;
}
template <class F>
ssize_t output(const iovec *parts, size_t count, F call) {
    Detours detours(parts, count);
    if (!detours) return call(parts);
    detours.Gather();
    return call(detours.parts());
}

void WithoutFaults(sigset_t &set) {
    sigdelset(&set, SIGSEGV);
    sigdelset(&set, SIGBUS);
}
/** The signals that a thread may block. */
struct Blockable {
    sigset_t changed;
    const sigset_t *set;
    Blockable(int how, const sigset_t *wanted) : set(wanted) {
        if (wanted == nullptr || how == SIG_UNBLOCK) return;
        changed = *wanted;
        WithoutFaults(changed);
        set = &changed;
    }
};
}  // namespace

extern "C" {
ssize_t read(int fd, void *buffer, size_t size) {
    ORIGINAL(read);
    return input(buffer, size, [&](void *b) { return original(fd, b, size); });
}
ssize_t pread(int fd, void *buffer, size_t size, off_t offset) {
    ORIGINAL(pread);
    return input(buffer, size, [&](void *b) { return original(fd, b, size, offset); });
}
ssize_t pread64(int fd, void *buffer, size_t size, off64_t offset) {
    ORIGINAL(pread64);
    return input(buffer, size, [&](void *b) { return original(fd, b, size, offset); });
}
ssize_t recv(int fd, void *buffer, size_t size, int flags) {
    ORIGINAL(recv);
    return input(buffer, size, [&](void *b) { return original(fd, b, size, flags); });
}
ssize_t write(int fd, const void *buffer, size_t size) {
    ORIGINAL(write);
    return output(buffer, size, [&](const void *b) { return original(fd, b, size); });
}
ssize_t pwrite(int fd, const void *buffer, size_t size, off_t offset) {
    ORIGINAL(pwrite);
    return output(buffer, size, [&](const void *b) { return original(fd, b, size, offset); });
}
ssize_t pwrite64(int fd, const void *buffer, size_t size, off64_t offset) {
    ORIGINAL(pwrite64);
    return output(buffer, size, [&](const void *b) { return original(fd, b, size, offset); });
}
ssize_t send(int fd, const void *buffer, size_t size, int flags) {
    ORIGINAL(send);
    return output(buffer, size, [&](const void *b) { return original(fd, b, size, flags); });
}
// Large writes of a C++ stream arrive at writev().
ssize_t readv(int fd, const iovec *parts, int count) {
    ORIGINAL(readv);
    return input(parts, static_cast<size_t>(count), [&](const iovec *p) { return original(fd, p, count); });
}
ssize_t writev(int fd, const iovec *parts, int count) {
    ORIGINAL(writev);
    return output(parts, static_cast<size_t>(count), [&](const iovec *p) { return original(fd, p, count); });
}
ssize_t preadv(int fd, const iovec *parts, int count, off_t offset) {
    ORIGINAL(preadv);
    return input(parts, static_cast<size_t>(count), [&](const iovec *p) { return original(fd, p, count, offset); });
}
ssize_t preadv64(int fd, const iovec *parts, int count, off64_t offset) {
    ORIGINAL(preadv64);
    return input(parts, static_cast<size_t>(count), [&](const iovec *p) { return original(fd, p, count, offset); });
}
ssize_t pwritev(int fd, const iovec *parts, int count, off_t offset) {
    ORIGINAL(pwritev);
    return output(parts, static_cast<size_t>(count), [&](const iovec *p) { return original(fd, p, count, offset); });
}
ssize_t pwritev64(int fd, const iovec *parts, int count, off64_t offset) {
    ORIGINAL(pwritev64);
    return output(parts, static_cast<size_t>(count), [&](const iovec *p) { return original(fd, p, count, offset); });
}
ssize_t recvfrom(int fd, void *buffer, size_t size, int flags, sockaddr *address, socklen_t *length) {
    ORIGINAL(recvfrom);
    return input(buffer, size, [&](void *b) { return original(fd, b, size, flags, address, length); });
}
ssize_t sendto(int fd, const void *buffer, size_t size, int flags, const sockaddr *address, socklen_t length) {
    ORIGINAL(sendto);
    return output(buffer, size, [&](const void *b) { return original(fd, b, size, flags, address, length); });
}
ssize_t recvmsg(int fd, msghdr *message, int flags) {
    ORIGINAL(recvmsg);
    if (message == nullptr) return original(fd, message, flags);
    iovec *const parts = message->msg_iov;
    const ssize_t result = input(parts, message->msg_iovlen, [&](const iovec *p) {
        message->msg_iov = const_cast<iovec *>(p);
        return original(fd, message, flags);
    });
    message->msg_iov = parts;
    return result;
}
ssize_t sendmsg(int fd, const msghdr *message, int flags) {
    ORIGINAL(sendmsg);
    if (message == nullptr) return original(fd, message, flags);
    return output(message->msg_iov, message->msg_iovlen, [&](const iovec *p) {
        msghdr other = *message;
        other.msg_iov = const_cast<iovec *>(p);
        return original(fd, &other, flags);
    });
}
size_t fread(void *buffer, size_t size, size_t count, FILE *file) {
    ORIGINAL(fread);
    const size_t total = size * count;
    const Detour detour(buffer, total);
    if (!detour) return original(buffer, size, count, file);
    // By bytes, because the last element may be incomplete and yet be stored.
    const size_t done = original(detour.data(), 1, total, file);
    const int error = errno;
    memcpy(buffer, detour.data(), done);
    errno = error;
    return done / size;
}
size_t fwrite(const void *buffer, size_t size, size_t count, FILE *file) {
    ORIGINAL(fwrite);
    const Detour detour(buffer, size * count);
    if (!detour) return original(buffer, size, count, file);
    memcpy(detour.data(), buffer, size * count);
    return original(detour.data(), size, count, file);
}

// How the processes of MPI on a machine read the buffers of each other. Only the memory of this one can be given
// another buffer: see gvirtus-run for that of the other.
ssize_t process_vm_readv(pid_t pid, const iovec *parts, unsigned long count, const iovec *others, unsigned long number,
                         unsigned long flags) noexcept {
    ORIGINAL(process_vm_readv);
    return input(parts, count, [&](const iovec *p) { return original(pid, p, count, others, number, flags); });
}
ssize_t process_vm_writev(pid_t pid, const iovec *parts, unsigned long count, const iovec *others, unsigned long number,
                          unsigned long flags) noexcept {
    ORIGINAL(process_vm_writev);
    return output(parts, count, [&](const iovec *p) { return original(pid, p, count, others, number, flags); });
}

// Signals
int sigaction(int number, const struct sigaction *action, struct sigaction *old) noexcept {
    ORIGINAL(sigaction);
    struct sigaction changed;
    if (action != nullptr) {
        changed = *action;
        WithoutFaults(changed.sa_mask);
        action = &changed;
    }
    return gvirtus::frontend::ManagedMemory::Handler(number, action, old) ? 0 : original(number, action, old);
}
sighandler_t signal(int number, sighandler_t handler) noexcept {
    ORIGINAL(signal);
    struct sigaction action {}, old {};
    action.sa_handler = handler;
    action.sa_flags = SA_RESTART;
    return gvirtus::frontend::ManagedMemory::Handler(number, &action, &old) ? old.sa_handler : original(number, handler);
}
int pthread_sigmask(int how, const sigset_t *set, sigset_t *old) noexcept {
    ORIGINAL(pthread_sigmask);
    return original(how, Blockable(how, set).set, old);
}
int sigprocmask(int how, const sigset_t *set, sigset_t *old) noexcept {
    ORIGINAL(sigprocmask);
    return original(how, Blockable(how, set).set, old);
}

// Who binds the threads of the program, such as OpenMP, may do it before anything else runs.
int sched_setaffinity(pid_t pid, size_t size, const cpu_set_t *set) noexcept {
    ORIGINAL(sched_setaffinity);
    gvirtus::frontend::RememberProcessors();
    return original(pid, size, set);
}
int pthread_setaffinity_np(pthread_t thread, size_t size, const cpu_set_t *set) noexcept {
    ORIGINAL(pthread_setaffinity_np);
    gvirtus::frontend::RememberProcessors();
    return original(thread, size, set);
}

// What the compiler calls instead of the above when it knows the size of the buffer.
[[noreturn]] void __chk_fail(void);
ssize_t __read_chk(int fd, void *buffer, size_t size, size_t capacity) {
    if (size > capacity) __chk_fail();
    return read(fd, buffer, size);
}
ssize_t __pread_chk(int fd, void *buffer, size_t size, off_t offset, size_t capacity) {
    if (size > capacity) __chk_fail();
    return pread(fd, buffer, size, offset);
}
ssize_t __pread64_chk(int fd, void *buffer, size_t size, off64_t offset, size_t capacity) {
    if (size > capacity) __chk_fail();
    return pread64(fd, buffer, size, offset);
}
ssize_t __recv_chk(int fd, void *buffer, size_t size, size_t capacity, int flags) {
    if (size > capacity) __chk_fail();
    return recv(fd, buffer, size, flags);
}
ssize_t __recvfrom_chk(int fd, void *buffer, size_t size, size_t capacity, int flags, sockaddr *address,
                       socklen_t *length) {
    if (size > capacity) __chk_fail();
    return recvfrom(fd, buffer, size, flags, address, length);
}
size_t __fread_chk(void *buffer, size_t capacity, size_t size, size_t count, FILE *file) {
    if (size != 0 && count > capacity / size) __chk_fail();
    return fread(buffer, size, count, file);
}
}
#endif
