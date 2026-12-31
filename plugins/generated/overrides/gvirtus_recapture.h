/**
 * A node that changed while a stream is captured again into a graph: the server asks the client whether to go on.
 * The message has a header, then for each version of the node its parameters and the arrays they point to.
 */
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace gvirtus::recapture {

struct Header {
    std::uint64_t node;
    std::uint64_t size[2];  // of the arrays
    std::int64_t status;
};
constexpr std::uint64_t kAbsent = UINT64_MAX;
constexpr size_t aligned(size_t size) { return (size + 7) / 8 * 8; }

template <class T>
void append(std::string &message, int which, const T *params, const void *content, size_t size) {
    static_assert(sizeof(T) % 8 == 0, "what follows stays aligned");
    auto *header = reinterpret_cast<Header *>(&message[0]);
    header->size[which] = params == nullptr ? kAbsent : size;
    if (params == nullptr) return;
    message.append(reinterpret_cast<const char *>(params), sizeof(T));
    if (size > 0) message.append(static_cast<const char *>(content), size);
    message.resize(aligned(message.size()));
}

/** Reads one version; `content` is aligned for whatever it is. False if there is none. */
template <class T>
bool extract(const Header &header, int which, const char *&next, const char *end, T &params,
             std::vector<std::uint64_t> &content) {
    const std::uint64_t size = header.size[which];
    if (size == kAbsent || static_cast<size_t>(end - next) < sizeof(T) ||
        size > static_cast<size_t>(end - next) - sizeof(T))
        return false;
    memcpy(&params, next, sizeof(T));
    content.assign(size / 8 + 1, 0);
    memcpy(content.data(), next + sizeof(T), size);
    next += sizeof(T) + aligned(size);
    return true;
}
}  // namespace gvirtus::recapture
