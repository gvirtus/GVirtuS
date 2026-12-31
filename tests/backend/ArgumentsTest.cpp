/** Requests whose sizes make no sense are refused before any memory is written. */
#include <gvirtus/backend/Arguments.h>

#include <cassert>
#include <cstdint>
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
}  // namespace

int main() {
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
