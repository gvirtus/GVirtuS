/**
 * Packing of the parts of a large copy: what comes back is what was sent, for any content, size and alignment, and
 * malformed input is refused without touching anything else.
 */
#include <gvirtus/communicators/Pack.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace pack = gvirtus::communicators::pack;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);     \
            abort();                                                            \
        }                                                                       \
    } while (0)

namespace {
constexpr char kGuard = 0x5a;

/** Packs and unpacks with guards around each array. Returns the packed length, 0 if it was left as it is. */
size_t round_trip(const std::vector<char> &content, size_t shift = 0) {
    const size_t size = content.size();
    std::vector<char> in(shift + size), packed(pack::Room(size) + 16, kGuard), out(shift + size + 16, kGuard);
    memcpy(in.data() + shift, content.data(), size);
    const size_t length = pack::Pack(in.data() + shift, size, packed.data());
    CHECK(length <= pack::Room(size));
    for (size_t i = pack::Room(size); i < packed.size(); i++) CHECK(packed[i] == kGuard);
    if (length == 0) return 0;
    CHECK(length < size);
    const std::vector<char> exact(packed.begin(), packed.begin() + static_cast<long>(length));
    CHECK(pack::Unpack(exact.data(), length, out.data() + shift, size));
    CHECK(memcmp(out.data() + shift, content.data(), size) == 0);
    for (size_t i = 0; i < 16; i++) CHECK(out[shift + size + i] == kGuard);
    for (size_t i = 0; i < shift; i++) CHECK(out[i] == kGuard);
    return length;
}

template <class T, class Make>
std::vector<char> array(size_t bytes, Make make) {
    std::vector<char> content(bytes);
    for (size_t i = 0; (i + 1) * sizeof(T) <= bytes; i++) {
        const T value = make(i);
        memcpy(&content[i * sizeof(T)], &value, sizeof(T));
    }
    return content;
}
}  // namespace

int main() {
    std::mt19937_64 random(1);
    std::normal_distribution<double> normal;
    constexpr size_t kMega = size_t{1} << 20;

    for (const size_t size : {kMega, kMega - 1, kMega - 4097, size_t{200001}}) {
        for (const size_t shift : {0, 1, 4}) {
            // Arrays as programs have them: each must become smaller.
            CHECK(round_trip(std::vector<char>(size), shift) < size / 20);
            const auto counts = array<std::int32_t>(size, [](size_t i) { return static_cast<int>(i); });
            CHECK(round_trip(counts, shift) < size / 2);
            const auto points = array<float>(size, [&](size_t i) {
                return i % 4 == 3 ? 1.0f : static_cast<float>(static_cast<double>(i) * 1e-4 + 0.1 * normal(random));
            });
            const size_t length = round_trip(points, shift);
            CHECK(length > 0 && length < size * 3 / 4);
            const auto sums = array<double>(size, [&](size_t) { return double{static_cast<float>(normal(random))}; });
            CHECK(round_trip(sums, shift) > 0);
            // All the bits change: it must not be tried.
            CHECK(round_trip(array<std::uint64_t>(size, [&](size_t) { return random(); }), shift) == 0);
        }
    }
    // Special values, and each number of bits from 0 to 64 in a word.
    round_trip(array<double>(kMega, [&](size_t i) {
        return i % 7 == 0 ? NAN : i % 5 == 0 ? -0.0 : i % 3 == 0 ? INFINITY : 1e-310;
    }));
    for (unsigned bits = 0; bits <= 64; bits++)
        for (const unsigned other : {0u, 64 - bits}) {
            const std::uint64_t mask = bits == 0 ? 0 : ~std::uint64_t{0} >> (64 - bits);
            const std::uint64_t moved = other == 64 ? 0 : mask << other;
            round_trip(array<std::uint64_t>(kMega / 4, [&](size_t i) { return i % 4 == 0 ? random() & moved : 0; }));
        }
    // A mask with holes, a content that is regular only where the sample looks, and sizes that are too small.
    round_trip(array<std::uint64_t>(kMega, [&](size_t) { return random() & 0x5555000011110f0fULL; }));
    for (const size_t place : {size_t{0}, kMega / 2, kMega - 300000})
        round_trip(array<std::uint64_t>(kMega, [&](size_t i) {
            return i * 8 > place && i * 8 < place + 200000 ? random() : 7;
        }));
    for (size_t size = 0; size < 600; size += 7) CHECK(round_trip(std::vector<char>(size)) == 0);

    // What is malformed is refused, or gives some content of the right size: never a write or a read elsewhere.
    const auto good = array<float>(kMega / 4, [&](size_t i) { return static_cast<float>(i); });
    std::vector<char> packed(pack::Room(good.size()));
    packed.resize(pack::Pack(good.data(), good.size(), packed.data()));
    CHECK(!packed.empty());
    std::vector<char> out(good.size() + 64, kGuard);
    const auto attempt = [&](const std::vector<char> &content) {
        const std::vector<char> exact(content);
        const bool accepted = pack::Unpack(exact.data(), exact.size(), out.data(), good.size());
        for (size_t i = good.size(); i < out.size(); i++) CHECK(out[i] == kGuard);
        return accepted;
    };
    CHECK(attempt(packed));
    for (const size_t length : {size_t{0}, size_t{1}, size_t{8}, size_t{24}, packed.size() / 2, packed.size() - 1})
        CHECK(!attempt(std::vector<char>(packed.begin(), packed.begin() + static_cast<long>(length))));
    auto longer = packed;
    longer.resize(packed.size() + 8);
    CHECK(!attempt(longer));
    for (int i = 0; i < 3000; i++) {
        auto wrong = packed;
        const size_t near = i % 2 == 0 ? 4096 : wrong.size();
        for (int k = 0; k <= i % 3; k++) wrong[random() % near] ^= static_cast<char>(1 + random() % 255);
        attempt(wrong);
    }
    puts("pack: ok");
    return 0;
}
