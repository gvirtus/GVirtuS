/**
 * Lossless packing of the parts that travel on the lanes, see common::LaneHeader.
 *
 * Arrays of numbers waste bits: coordinates that are close have the same exponent, a fourth component is always the
 * same, a double that is a sum of floats ends with zeros. The part is seen as rows of 1 to 4 words of 64 bits. In each
 * frame of 128 rows, and for each column, only the bits that change are sent, after the first value and a mask.
 * It works at the speed of a copy, which is what it replaces, and needs no history: each part stands alone.
 */
#pragma once

#include <cstddef>

namespace gvirtus::communicators::pack {
/** Room that Pack needs for a part. */
constexpr size_t Room(size_t size) { return size + size / 32 + 64; }

/**
 * Writes the packed form of `size` bytes, and returns its length, or 0 if it is not worth it: a sample says so before
 * any work is done. `out` has Room(size) bytes.
 */
size_t Pack(const char *in, size_t size, char *out);

/** The opposite. False if the content is malformed: never reads or writes outside the two arrays. */
bool Unpack(const char *in, size_t packed, char *out, size_t size);
}  // namespace gvirtus::communicators::pack
