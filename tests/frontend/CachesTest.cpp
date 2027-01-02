/** What the client remembers of blocks and contexts must be forgotten in time. No server is needed. */
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Caches.h>
#include <gvirtus/frontend/Frontend.h>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstring>

using gvirtus::frontend::AddressSpace;
using gvirtus::frontend::Frontend;
namespace caches = gvirtus::frontend::caches;

namespace {
std::uint64_t id_of(const void *address) {
    AddressSpace::Range range{};
    return AddressSpace::Find(address, &range) ? range.id : 0;
}
caches::Answer answer_of(unsigned char value, unsigned written) {
    caches::Answer answer{};
    memset(answer.bytes, value, sizeof(answer.bytes));
    answer.written = written;
    return answer;
}
}  // namespace

int main() {
    // An address that this process does not use, as those of the device.
    constexpr size_t kSize = 1 << 20;
    char *device = static_cast<char *>(mmap(nullptr, kSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    assert(device != MAP_FAILED);
    munmap(device, kSize);

    assert(AddressSpace::AddDevice(device, kSize));
    const std::uint64_t first = id_of(device + 100);
    assert(first != 0);
    caches::Answer found{};
    assert(!caches::AboutBlock(first, 2, &found));
    caches::RememberAboutBlock(first, 2, answer_of(7, 0xf), caches::Moment());
    assert(caches::AboutBlock(first, 2, &found) && !caches::AboutBlock(first, 9, &found));
    unsigned char data[8];
    memset(data, 1, sizeof(data));
    found.Give(data);
    for (int i = 0; i < 8; i++) assert(data[i] == (i < 4 ? 7 : 1));  // only what the driver wrote

    // The same address, given to another block, has nothing of the first.
    assert(AddressSpace::Remove(device));
    assert(id_of(device) == 0 && AddressSpace::AddDevice(device, kSize));
    const std::uint64_t second = id_of(device);
    assert(second != 0 && second != first && !caches::AboutBlock(second, 2, &found));

    // Blocks of other kinds have no identity: nothing is remembered of them.
    AddressSpace::Remove(device);
    AddressSpace::Add(device, kSize, AddressSpace::Kind::Device);
    assert(id_of(device) == 0);
    caches::RememberAboutBlock(0, 2, answer_of(7, 0xf), caches::Moment());
    assert(!caches::AboutBlock(0, 2, &found));

    // What is released takes everything with it, also an answer that was already on its way.
    int a = 0, b = 0;
    unsigned flags = 0;
    caches::RememberContext(&a, caches::Moment());
    caches::RememberContextFlags(&a, 4, caches::Moment());
    caches::RememberAboutBlock(second, 2, answer_of(7, 0xf), caches::Moment());
    assert(caches::GoodContext(&a) && !caches::GoodContext(&b) && caches::ContextFlags(&a, &flags) && flags == 4);
    const std::uint64_t before = caches::Moment();
    caches::ForgetContexts();
    assert(!caches::GoodContext(&a) && !caches::ContextFlags(&a, &flags) && !caches::AboutBlock(second, 2, &found));
    caches::RememberContext(&a, before);
    caches::RememberContextFlags(&a, 4, before);
    caches::RememberAboutBlock(second, 2, answer_of(7, 0xf), before);
    assert(!caches::GoodContext(&a) && !caches::ContextFlags(&a, &flags) && !caches::AboutBlock(second, 2, &found));

    // The flags of a primary context can be changed by other functions: then only these are forgotten.
    caches::RememberContext(&a, caches::Moment());
    caches::RememberContextFlags(&a, 4, caches::Moment());
    caches::ForgetPrimaryContexts();
    assert(caches::GoodContext(&a) && !caches::ContextFlags(&a, &flags));

    // Attributes of a device stay, except the mode of computation.
    int value = 0;
    caches::RememberDeviceAttribute(0, 10, 32);
    caches::RememberDeviceAttribute(0, 20, 3);
    caches::ForgetContexts();
    assert(caches::DeviceAttribute(0, 10, &value) && value == 32);
    assert(!caches::DeviceAttribute(1, 10, &value) && !caches::DeviceAttribute(0, 20, &value));

    // The stack of contexts is unknown after a call that may change it.
    Frontend::CoveredContexts().count = 2;
    Frontend::ForgetCurrent();
    assert(Frontend::CoveredContexts().count == 0);

    // A child is another session.
    const pid_t child = fork();
    if (child == 0) _exit(caches::DeviceAttribute(0, 10, &value) || caches::GoodContext(&a) ? 1 : 0);
    int status = -1;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    puts("ok");
}
