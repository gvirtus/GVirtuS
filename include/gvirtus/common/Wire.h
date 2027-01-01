#pragma once

#include <cstddef>
#include <cstdint>

namespace gvirtus::common {
/**
 * Encoding of a pointer argument in generated wrappers. The frontend decides,
 * because only the frontend knows whether an address is host or device memory;
 * the backend follows the tag blindly.
 */
enum class PointerTag : std::uint32_t {
  Null = 0,
  Opaque = 1,  ///< device address or handle, passed by value (u64)
  In = 2,      ///< u64 size, then the content
  InOut = 3,   ///< as In; the content is also returned
  Out = 4,     ///< u64 size; the content is only returned
  OutString = 5,  ///< a string pointer set by the routine, returned as text
  Strings = 6,    ///< u64 count, then u64 size and content of each string
  Scratch = 7,    ///< u64 size; work area whose content does not matter
  Staged = 8,     ///< u64 size, u32 kStaged* flags, i64 position of its first byte with respect to the address that
                  ///< the function receives, content if sent; to be copied in device memory
  StagedList = 9,  ///< u32 1 if the list is for a kernel, u64 count, then as many pointers
  StagedStructures = 10,  ///< u64 size, u32 flags, content, u64 count, then as many u64 offset and pointer to put there
};
constexpr std::uint32_t kStagedSent = 1;      ///< the kernel reads it
constexpr std::uint32_t kStagedReturned = 2;  ///< the kernel writes it

/**
 * Every request is this header, the routine name and the payload. A one-way
 * request has no reply: its error, if any, is reported by the next reply on the
 * same connection. One-way requests are numbered across the whole client process
 * and any request executes after the ones issued before it, so work submitted by
 * different threads reaches the device in the order the program established.
 */
struct RequestHeader {
  static constexpr std::uint32_t kMagic = 0x32535647;  // "GVS2"
  static constexpr std::uint16_t kOneWay = 1;
  static constexpr std::uint16_t kAnswering = 2;  ///< from the thread that runs functions for the server
  std::uint32_t magic;
  std::uint16_t nameLength;
  std::uint16_t flags;
  std::uint64_t payload;
  std::uint64_t order;  ///< number of this one-way request, or 0
  std::uint64_t after;  ///< one-way requests that must have completed before
};

/** Arguments of gvirtusMemcpyUpload, before the content, and gvirtusMemcpyDownload. */
struct BulkCopy {
  static constexpr size_t kOffset = 16;  ///< position in the payload
  std::uint64_t device, size, stream;
  std::uint32_t driver;      ///< called through the driver, not the runtime
  std::uint32_t per_thread;  ///< the default stream is the one of the thread
  std::uint32_t async;
  std::uint32_t reserved;
};

struct ReplyHeader {
  std::int32_t code;
  std::int32_t deferred;  ///< first error of the one-way requests, or 0
  double seconds;
  std::uint64_t payload;
  std::uint32_t output;  ///< text for the standard output, right after this header
  std::uint32_t errors;  ///< text for the standard error, after the previous one
};
}  // namespace gvirtus::common
