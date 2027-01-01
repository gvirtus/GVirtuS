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

void AppendStaged(Buffer& request, const char* content, std::uint64_t size, std::uint32_t flags, std::int64_t start = 0) {
    Append(request, PointerTag::Staged);
    Append(request, size);
    Append(request, flags);
    Append(request, start);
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
            Append<std::int64_t>(bad, 0);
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

/** An array that begins before, or after, the address that the function receives. */
void TestStagedStart() {
    using namespace gvirtus::common;
    for (const std::int64_t start : {std::int64_t{-4}, std::int64_t{4}}) {
        Buffer request;
        request.Add<std::uint64_t>(0);
        AppendStaged(request, "kernels", 8, kStagedSent, start);
        Arguments arguments(request);
        const auto received = reinterpret_cast<std::uintptr_t>(arguments.Pointer<char*>());
        assert(strcmp(reinterpret_cast<const char*>(received + start), "kernels") == 0);
    }
    for (const std::int64_t start : {std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()}) {
        Buffer request;
        request.Add<std::uint64_t>(0);
        AppendStaged(request, "kernels", 8, kStagedSent, start);
        bool accepted = true;
        try {
            Arguments arguments(request);
            arguments.Pointer<char*>();
        } catch (const std::string&) {
            accepted = false;
        }
        assert(!accepted);
    }
    assert(staged == 0);
}

/** Structures that contain addresses: these become the ones of the arrays on the device. */
void TestStagedStructures() {
    using namespace gvirtus::common;
    struct Item {
        void* address;
        std::uint64_t value;
    };
    const auto request = [](Buffer& to, std::uint64_t size, std::uint64_t offset) {
        const Item items[2] = {{nullptr, 7}, {nullptr, 8}};
        to.Add<std::uint64_t>(0);
        Append(to, PointerTag::StagedStructures);
        Append(to, size);
        Append(to, kStagedSent);
        memcpy(to.AppendAligned(sizeof(items)), items, sizeof(items));
        Append<std::uint64_t>(to, 1);
        Append(to, offset);
        AppendStaged(to, "image", 6, kStagedSent);
    };
    {
        Buffer good;
        request(good, 2 * sizeof(Item), sizeof(Item));
        Arguments arguments(good);
        const Item* items = arguments.Pointer<Item*>();
        assert(items[0].address == nullptr && items[0].value == 7 && items[1].value == 8);
        assert(strcmp(static_cast<const char*>(items[1].address), "image") == 0);
    }
    const auto refused = [&](std::uint64_t size, std::uint64_t offset) {
        Buffer bad;
        request(bad, size, offset);
        try {
            Arguments arguments(bad);
            arguments.Pointer<Item*>();
        } catch (const std::string&) {
            return true;
        }
        return false;
    };
    for (const std::uint64_t offset : {std::uint64_t{25}, std::uint64_t{32}, kLargest, kLargest - 7})
        assert(refused(2 * sizeof(Item), offset));
    for (const std::uint64_t size : {kLargest, kLargest - 15, std::uint64_t{4096}}) assert(refused(size, 0));
    assert(staged == 0);
}
}  // namespace

int main() {
    UseFakeDevice();
    TestStaged();
    TestStagedStart();
    TestStagedStructures();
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
