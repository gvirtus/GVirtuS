/** Device code given to the driver or to the runtime, and the options to compile it: client side. */
#pragma once
#include <gvirtus/frontend/Call.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

namespace gvirtus::images {
using frontend::Call;
// The same numbers in CUjit_option and in cudaJitOption.
enum { kInfo = 3, kInfoSize = 4, kError = 5, kErrorSize = 6 };

struct Image {
    const void *data = nullptr;
    size_t size = 0;
};

/** Finds the extent of an image given only its address, as the driver does. */
inline Image describe(const void *image) {
    if (image == nullptr) return {};
    std::uint32_t magic;
    memcpy(&magic, image, sizeof(magic));
    if (magic == 0x466243B1) {  // wrapper emitted by the compiler: the binary is elsewhere
        const void *inner;
        memcpy(&inner, static_cast<const char *>(image) + 8, sizeof(inner));
        return describe(inner);
    }
    if (magic == 0xBA55ED50) {
        std::uint16_t header;
        std::uint64_t payload;
        memcpy(&header, static_cast<const char *>(image) + 6, sizeof(header));
        memcpy(&payload, static_cast<const char *>(image) + 8, sizeof(payload));
        return {image, header + static_cast<size_t>(payload)};
    }
    if (memcmp(image, "\177ELF", 4) == 0) {
        // 64-bit ELF: the file ends with a header table or with the last section.
        const char *e = static_cast<const char *>(image);
        std::uint64_t phoff, shoff;
        std::uint16_t phentsize, phnum, shentsize, shnum;
        memcpy(&phoff, e + 32, 8);
        memcpy(&shoff, e + 40, 8);
        memcpy(&phentsize, e + 54, 2);
        memcpy(&phnum, e + 56, 2);
        memcpy(&shentsize, e + 58, 2);
        memcpy(&shnum, e + 60, 2);
        size_t size = std::max<size_t>(phoff + size_t{phentsize} * phnum, shoff + size_t{shentsize} * shnum);
        for (unsigned i = 0; i < shnum; i++) {
            std::uint32_t type;
            std::uint64_t offset, length;
            const char *section = e + shoff + size_t{shentsize} * i;
            memcpy(&type, section + 4, 4);
            memcpy(&offset, section + 24, 8);
            memcpy(&length, section + 32, 8);
            if (type != 8) size = std::max<size_t>(size, offset + length);  // 8: occupies no space
        }
        return {image, size};
    }
    return {image, strlen(static_cast<const char *>(image)) + 1};  // PTX
}

inline bool read_file(const char *path, std::string &content) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    content.assign(std::istreambuf_iterator<char>(file), {});
    return true;
}

/**
 * Options of the compiler in the driver. Values are packed in pointers; the ones
 * that are pointers refer to log buffers of the caller.
 */
template <class Option>
struct Options {
    unsigned count;
    Option *options;
    void **values;
    void *info = nullptr, *error = nullptr;
    size_t infoSize = 0, errorSize = 0;

    Options(unsigned n, Option *o, void **v) : count(o == nullptr || v == nullptr ? 0 : n), options(o), values(v) {
        for (unsigned i = 0; i < count; i++) switch (static_cast<int>(options[i])) {
                case kInfo: info = values[i]; break;
                case kError: error = values[i]; break;
                case kInfoSize: infoSize = reinterpret_cast<std::uintptr_t>(values[i]); break;
                case kErrorSize: errorSize = reinterpret_cast<std::uintptr_t>(values[i]); break;
                default: break;
            }
    }
    void Send(Call &call) {
        call.Value<unsigned>(count);
        call.In(options, count * sizeof(*options));
        call.InOut(values, count * sizeof(*values));
        SendLogs(call);
    }
    void SendLogs(Call &call) const {
        call.Out(info, infoSize);
        call.Out(error, errorSize);
    }
};
}  // namespace gvirtus::images
