/** Requests whose sizes make no sense are refused before any memory is written. */
#include <gvirtus/backend/Arguments.h>
#include <gvirtus/common/DeviceStage.h>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

using gvirtus::backend::Arguments;
using gvirtus::common::PointerTag;
using gvirtus::communicators::Buffer;

namespace {
constexpr std::uint64_t kLargest = std::numeric_limits<std::uint64_t>::max();

template <class T>
void Append(Buffer& request, T value) {
    memcpy(request.AppendAligned(sizeof(value)), &value, sizeof(value));
}

/** Decodes one pointer: `announced` bytes of results, `size` for this one. */
bool Accepted(std::uint64_t announced, PointerTag tag, std::uint64_t size) {
    Buffer request;
    request.Add<std::uint64_t>(announced);
    Append(request, tag);
    Append(request, size);
    try {
        Arguments arguments(request);
        return arguments.Pointer<char*>() != nullptr;
    } catch (const std::string&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

/** Stands for the device: counts what is allocated and not released. */
int staged = 0, waits = 0;

void UseFakeDevice() {
    auto& functions = gvirtus::common::device_stage::Functions();
    functions.allocate = [](size_t size, const void* content) -> void* {
        void* device = size > 4096 ? nullptr : calloc(1, size + 1);
        if (device != nullptr && content != nullptr) memcpy(device, content, size);
        staged += device != nullptr;
        return device;
    };
    functions.wait = [] { return ++waits > 0; };
    functions.fetch = [](void* target, const void* device, size_t size) { return memcpy(target, device, size), true; };
    functions.release = [](void* device) { staged--, free(device); };
}

void AppendStaged(Buffer& request, const char* content, std::uint64_t size, std::uint32_t flags) {
    Append(request, PointerTag::Staged);
    Append(request, size);
    Append(request, flags);
    if (flags & gvirtus::common::kStagedSent) memcpy(request.AppendAligned(size), content, size);
}

/** Host memory for a kernel: the array reaches the device and what the kernel writes comes back. */
void TestStaged() {
    using namespace gvirtus::common;
    Buffer request;
    request.Add<std::uint64_t>(16 + 8);
    AppendStaged(request, "kernels", 8, kStagedSent | kStagedReturned);
    AppendStaged(request, nullptr, 32, 0);
    Append(request, PointerTag::StagedList);
    Append<std::uint32_t>(request, 1);
    Append<std::uint64_t>(request, 2);
    AppendStaged(request, "a", 2, kStagedSent);
    AppendStaged(request, "b", 2, kStagedSent);
    {
        Arguments arguments(request);
        char* array = arguments.Pointer<char*>();
        assert(strcmp(array, "kernels") == 0);
        assert(arguments.Pointer<char*>()[31] == 0);
        char** list = arguments.Pointer<char**>();
        assert(strcmp(list[0], "a") == 0 && strcmp(list[1], "b") == 0);
        assert(staged == 5);
        memcpy(array, "results", 8);
        const auto result = arguments.Finish(0);
        assert(result != nullptr && staged == 0 && waits == 1);
    }
    for (const std::uint64_t size : {kLargest, kLargest - 15, kLargest / 2, std::uint64_t{4097}})
        for (const std::uint32_t flags : {0u, 1u, 2u, 3u}) {
            Buffer bad;
            bad.Add<std::uint64_t>(80);
            Append(bad, PointerTag::Staged);
            Append(bad, size);
            Append(bad, flags);
            bool accepted = true;
            try {
                Arguments arguments(bad);
                arguments.Pointer<char*>();
            } catch (const std::string&) {
                accepted = false;
            } catch (const std::bad_alloc&) {
                accepted = false;
            }
            assert(!accepted);
        }
    // A list longer than the request.
    Buffer endless;
    endless.Add<std::uint64_t>(0);
    Append(endless, PointerTag::StagedList);
    Append<std::uint32_t>(endless, 1);
    Append<std::uint64_t>(endless, kLargest);
    bool accepted = true;
    try {
        Arguments arguments(endless);
        arguments.Pointer<char**>();
    } catch (const std::string&) {
        accepted = false;
    }
    assert(!accepted && staged == 0);
}
}  // namespace

int main() {
    UseFakeDevice();
    TestStaged();
    assert(Accepted(80, PointerTag::Out, 64));
    assert(!Accepted(79, PointerTag::Out, 64));
    assert(!Accepted(0, PointerTag::Out, 0));
    // Sums that wrap around: the size of an array taken from a variable never set.
    for (const std::uint64_t size : {kLargest, kLargest - 15, kLargest - 16, kLargest - 76, kLargest / 2}) {
        assert(!Accepted(80, PointerTag::Out, size));
        assert(!Accepted(size, PointerTag::Out, size));
        assert(!Accepted(size + 16, PointerTag::Out, size));
        assert(!Accepted(80, PointerTag::In, size));
        assert(!Accepted(80, PointerTag::InOut, size));
        assert(!Accepted(80, PointerTag::Scratch, size));
    }
    return 0;
}
