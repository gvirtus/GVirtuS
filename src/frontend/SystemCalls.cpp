/**
 * Memory shared with the GPU is protected while the device owns it, and an access
 * of the program is resolved by the page fault it causes. The kernel does not
 * fault: a read() into such memory just fails with EFAULT. Here the usual input and
 * output functions of the C library are given another buffer in that case; the copy
 * between the two faults as any other access.
 *
 * The rest of the time the cost is the check of a counter.
 */
#ifdef __linux__
#include <gvirtus/frontend/AddressSpace.h>

#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/types.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
size_t __fread_chk(void *buffer, size_t capacity, size_t size, size_t count, FILE *file) {
    if (size != 0 && count > capacity / size) __chk_fail();
    return fread(buffer, size, count, file);
}
}
#endif
