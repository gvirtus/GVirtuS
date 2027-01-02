#include <gvirtus/communicators/Pack.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#define GVIRTUS_BMI2 __attribute__((target("bmi2")))
#define GVIRTUS_AVX2 __attribute__((target("avx2")))
#endif

// The words are those of the processor: all the systems that GVirtuS supports are little-endian.
namespace {
using Word = std::uint64_t;
constexpr size_t kRows = 128, kColumns = 4, kWord = sizeof(Word);

/** Part of the original size that must be saved: below this the time is better spent on the network. */
constexpr size_t kLeastSaving = 8;

inline Word load(const char *p) {
    Word w;
    memcpy(&w, p, kWord);
    return w;
}
inline void store(char *p, Word w) { memcpy(p, &w, kWord); }
inline unsigned ones(Word w) { return static_cast<unsigned>(__builtin_popcountll(w)); }

/*
 * Numbers on the two sides of a power of two, such as 1.9 and 2.1, differ in all the bits of the exponent. In a Gray
 * code they differ in one. Each half of a word has its own: it may be a float.
 */
constexpr Word kHalves = 0x0000000100000001;  // times a mask of 32 bits: that mask in both halves

void gray(const char *in, Word *out, size_t words) {
    for (size_t i = 0; i < words; i++) {
        const Word w = load(in + i * kWord);
        out[i] = w ^ (w >> 1 & kHalves * 0x7fffffff);
    }
}
void plain(const Word *in, char *out, size_t words) {
    for (size_t i = 0; i < words; i++) {
        Word w = in[i];
        w ^= w >> 1 & kHalves * 0x7fffffff;
        w ^= w >> 2 & kHalves * 0x3fffffff;
        w ^= w >> 4 & kHalves * 0x0fffffff;
        w ^= w >> 8 & kHalves * 0x00ffffff;
        w ^= w >> 16 & kHalves * 0x0000ffff;
        store(out + i * kWord, w);
    }
}
#if defined(__x86_64__)
// The number of words is a multiple of 128.
GVIRTUS_AVX2 void gray_avx2(const char *in, Word *out, size_t words) {
    for (size_t i = 0; i < words; i += 4) {
        const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + i * kWord));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), _mm256_xor_si256(w, _mm256_srli_epi32(w, 1)));
    }
}
GVIRTUS_AVX2 void plain_avx2(const Word *in, char *out, size_t words) {
    for (size_t i = 0; i < words; i += 4) {
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + i));
        w = _mm256_xor_si256(w, _mm256_srli_epi32(w, 1));
        w = _mm256_xor_si256(w, _mm256_srli_epi32(w, 2));
        w = _mm256_xor_si256(w, _mm256_srli_epi32(w, 4));
        w = _mm256_xor_si256(w, _mm256_srli_epi32(w, 8));
        w = _mm256_xor_si256(w, _mm256_srli_epi32(w, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i * kWord), w);
    }
}
#endif

/** The bits that change in a column of a frame. */
inline Word changing(const Word *in, size_t columns) {
    Word mask = 0;
    for (size_t row = 1; row < kRows; row++) mask |= in[row * columns] ^ in[0];
    return mask;
}

/** Moves the bits of a mask to the right and back, for processors that have no instruction for it. */
class Runs {
 public:
    explicit Runs(Word mask) {
        for (unsigned to = 0; mask != 0;) {
            const unsigned from = static_cast<unsigned>(__builtin_ctzll(mask));
            const Word above = ~(mask >> from);
            const unsigned length = above == 0 ? 64 : static_cast<unsigned>(__builtin_ctzll(above));
            const Word bits = length == 64 ? ~Word{0} : (Word{1} << length) - 1;
            mRuns[mCount++] = {bits << from, from - to};
            to += length;
            mask &= ~(bits << from);
        }
    }
    Word Extract(Word w) const {
        Word result = 0;
        for (unsigned i = 0; i < mCount; i++) result |= (w & mRuns[i].mask) >> mRuns[i].shift;
        return result;
    }
    Word Deposit(Word w) const {
        Word result = 0;
        for (unsigned i = 0; i < mCount; i++) result |= (w << mRuns[i].shift) & mRuns[i].mask;
        return result;
    }

 private:
    struct Run {
        Word mask;
        unsigned shift;
    };
    Run mRuns[32];
    unsigned mCount = 0;
};

// The same loops with and without the instructions of the processor: 128 values of n bits fill 2n words.
#define GVIRTUS_EXTRACT(EXTRACT)                                       \
    Word pending = 0;                                                  \
    unsigned used = 0;                                                 \
    for (size_t row = 0; row < kRows; row++) {                         \
        const Word bits = EXTRACT;                                     \
        pending |= bits << used;                                       \
        used += count;                                                 \
        if (used >= 64) {                                              \
            store(out, pending);                                       \
            out += kWord;                                              \
            used -= 64;                                                \
            pending = used == 0 ? 0 : bits >> (count - used);          \
        }                                                              \
    }

#define GVIRTUS_DEPOSIT(DEPOSIT)                                       \
    Word pending = 0;                                                  \
    unsigned left = 0;                                                 \
    const Word low = count == 64 ? ~Word{0} : (Word{1} << count) - 1;  \
    for (size_t row = 0; row < kRows; row++) {                         \
        Word bits = pending;                                           \
        if (left < count) {                                            \
            const Word next = load(in);                                \
            in += kWord;                                               \
            bits |= next << left;                                      \
            const unsigned taken = count - left;                       \
            pending = taken == 64 ? 0 : next >> taken;                 \
            left = 64 - taken;                                         \
        } else {                                                       \
            pending = count == 64 ? 0 : pending >> count;              \
            left -= count;                                             \
        }                                                              \
        bits &= low;                                                   \
        out[row * columns] = first ^ (DEPOSIT);                        \
    }

void extract(const Word *in, size_t columns, Word first, Word mask, unsigned count, char *out) {
    const Runs runs(mask);
    GVIRTUS_EXTRACT(runs.Extract(in[row * columns] ^ first))
}
void deposit(const char *in, size_t columns, Word first, Word mask, unsigned count, Word *out) {
    const Runs runs(mask);
    GVIRTUS_DEPOSIT(runs.Deposit(bits))
}
#if defined(__x86_64__)
GVIRTUS_BMI2 void extract_bmi2(const Word *in, size_t columns, Word first, Word mask, unsigned count, char *out) {
    GVIRTUS_EXTRACT(_pext_u64(in[row * columns] ^ first, mask))
}
GVIRTUS_BMI2 void deposit_bmi2(const char *in, size_t columns, Word first, Word mask, unsigned count, Word *out) {
    GVIRTUS_DEPOSIT(_pdep_u64(bits, mask))
}
#endif

struct Loops {
    decltype(&extract) extract_bits = extract;
    decltype(&deposit) deposit_bits = deposit;
    decltype(&gray) to_gray = gray;
    decltype(&plain) from_gray = plain;
    Loops() {
#if defined(__x86_64__)
        if (__builtin_cpu_supports("bmi2")) extract_bits = extract_bmi2, deposit_bits = deposit_bmi2;
        if (__builtin_cpu_supports("avx2")) to_gray = gray_avx2, from_gray = plain_avx2;
#endif
    }
};
const Loops &loops() {
    static const Loops instance;
    return instance;
}

// A sample of the part: some places, each with a whole number of frames for any number of columns.
constexpr size_t kPlaces = 4, kPlace = 12 * kRows, kSampled = kPlaces * kPlace;  // words

/** The number of columns that takes the fewest words, and how many for the sample. */
size_t choose(const char *in, size_t size, size_t &columns) {
    Word words[kPlace];
    size_t taken[kColumns + 1] = {};
    for (size_t place = 0; place < kPlaces; place++) {
        const size_t unit = 12 * kWord;  // where a row starts, for any number of columns
        loops().to_gray(in + (size - sizeof(words)) / (kPlaces - 1) * place / unit * unit, words, kPlace);
        for (size_t c = 1; c <= kColumns; c++)
            for (size_t at = 0; at < kPlace; at += c * kRows)
                for (size_t column = 0; column < c; column++)
                    taken[c] += 2 + 2 * ones(changing(words + at + column, c));
    }
    columns = static_cast<size_t>(std::min_element(taken + 1, taken + kColumns + 1) - taken);
    return taken[columns];
}
}  // namespace

size_t gvirtus::communicators::pack::Pack(const char *in, size_t size, char *out) {
    if (size < 2 * kSampled * kWord) return 0;
    size_t columns = 1;
    if (choose(in, size, columns) > kSampled - kSampled / kLeastSaving) return 0;

    const Loops &l = loops();
    const size_t words = columns * kRows, limit = size - size / kLeastSaving;
    Word rows[kColumns * kRows];
    char *const begin = out;
    store(out, columns);
    out += kWord;
    size_t at = 0;
    for (; size - at >= words * kWord; at += words * kWord) {
        if (static_cast<size_t>(out - begin) > limit) return 0;  // the sample was wrong
        l.to_gray(in + at, rows, words);
        for (size_t column = 0; column < columns; column++) {
            const Word first = rows[column], mask = changing(rows + column, columns);
            store(out, first);
            store(out + kWord, mask);
            out += 2 * kWord;
            if (mask == 0) continue;
            const unsigned count = ones(mask);
            l.extract_bits(rows + column, columns, first, mask, count, out);
            out += 2 * count * kWord;
        }
    }
    memcpy(out, in + at, size - at);
    return static_cast<size_t>(out - begin) + (size - at);
}

bool gvirtus::communicators::pack::Unpack(const char *in, size_t packed, char *out, size_t size) {
    const char *const end = in + packed;
    if (packed < kWord) return false;
    const Word columns = load(in);
    in += kWord;
    if (columns == 0 || columns > kColumns) return false;
    const Loops &l = loops();
    const size_t words = columns * kRows;
    Word rows[kColumns * kRows];
    size_t at = 0;
    for (; size - at >= words * kWord; at += words * kWord) {
        for (size_t column = 0; column < columns; column++) {
            if (static_cast<size_t>(end - in) < 2 * kWord) return false;
            const Word first = load(in), mask = load(in + kWord);
            in += 2 * kWord;
            const unsigned count = ones(mask);
            if (static_cast<size_t>(end - in) < 2 * count * kWord) return false;
            if (count == 0)
                for (size_t row = 0; row < kRows; row++) rows[row * columns + column] = first;
            else
                l.deposit_bits(in, columns, first, mask, count, rows + column);
            in += 2 * count * kWord;
        }
        l.from_gray(rows, out + at, words);
    }
    if (static_cast<size_t>(end - in) != size - at) return false;
    memcpy(out + at, in, size - at);
    return true;
}
