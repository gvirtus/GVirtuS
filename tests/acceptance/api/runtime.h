/** Support for the programs written by functions.py; see there. */
#pragma once
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <signal.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <type_traits>
#include <vector>

namespace api {
constexpr size_t kSlot = size_t{1} << 20, kScratch = size_t{64} << 20;
constexpr int kSlots = 24, kStep = 4096;
constexpr size_t kShift = 240;                 // a multiple of the size of every element
constexpr size_t kInside = 32 * kStep + 1024;  // images have room on every side

enum Fill { Random, Ascending, Small, Coordinates, Weights, Fills };

inline void need(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    printf("FATAL %s: %s\n", what, cudaGetErrorString(e));
    fflush(stdout);
    _exit(3);
}
inline std::uint64_t hash(const void* data, size_t size, std::uint64_t h = 1469598103934665603ull) {
    const char* p = static_cast<const char*>(data);
    for (; size >= 8; size -= 8, p += 8) {
        std::uint64_t w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 1099511628211ull, h ^= h >> 29;
    }
    for (; size > 0; size--, p++) h = (h ^ static_cast<unsigned char>(*p)) * 1099511628211ull;
    return h;
}

/** API_MEMORY: where the arrays for the kernels are. The program may have them in its own memory, pinned or not. */
enum Place { InDevice, Pageable, Pinned };
inline Place place() {
    static const Place value = [] {
        const char* text = getenv("API_MEMORY");
        return text == nullptr ? InDevice : strcmp(text, "pinned") == 0 ? Pinned : Pageable;
    }();
    return value;
}
inline char* host_memory(size_t size) {
    void* a = nullptr;
    if (place() == Pinned)
        need(cudaMallocHost(&a, size), "pinned allocation");
    else
        a = aligned_alloc(4096, (size + 4095) / 4096 * 4096);  // as device memory: NPP refuses less
    memset(a, 0, size);
    return static_cast<char*>(a);
}

/** The device memory given to one call, and what it left there. */
class Memory {
 public:
    void Start() {
        if (base == nullptr) {
            need(cudaMalloc(&base, kSlots * kSlot), "allocation");
            need(cudaMalloc(&scratch, kScratch + kSlot), "allocation");  // some functions also read what precedes it
            need(cudaMemset(scratch, 0, kSlot), "memset");
            scratch += kSlot;
            host.resize(kSlot);
        }
        need(cudaMemset(scratch, 0, kScratch), "memset");  // some functions read it before writing
        if (host_scratch_used) memset(host_scratch, 0, kScratch), host_scratch_used = false;
        for (const Copy& c : copies) free_copies.push_back(c.host);
        copies.clear();
        used.clear();
        outputs.clear();
        owned.clear();
        notes = 0;
    }
    /** An address inside a slot filled with values fit for the type. */
    template <class T>
    T* Device(Fill fill = Random, bool inside = true) {
        const int i = static_cast<int>(used.size());
        if (i >= kSlots) need(cudaErrorMemoryAllocation, "too many slots");
        // No two buffers of a call hold the same values: differences would vanish.
        const Bytes& p = pattern<T>(fill);
        const int shift = fill == Ascending ? 0 : i;
        char* slot = base + i * kSlot;
        need(cudaMemcpy(slot, p.device + shift * kShift, kSlot, cudaMemcpyDeviceToDevice), "reset");
        used.push_back({slot, p.hash[shift], true});
        return reinterpret_cast<T*>(slot + (inside ? kInside : 0));
    }
    /** The same, holding the given values; `compare` is false if they are addresses. */
    template <class T>
    T* Device(const std::vector<T>& values, bool compare = true) {
        T* address = Device<T>(Random, false);
        need(cudaMemcpy(address, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        if (compare) {
            need(cudaMemcpy(host.data(), used.back().slot, kSlot, cudaMemcpyDeviceToHost), "download");
            used.back().before = hash(host.data(), kSlot);
        }
        used.back().compare = compare;
        return address;
    }
    /** An array for a kernel: its copy in host memory, if this is what the test is about. */
    template <class T>
    T* Mine(T* address) {
        const char* a = reinterpret_cast<const char*>(address);
        if (place() == InDevice || a == nullptr) return address;
        if (a >= scratch && a < scratch + kScratch) {
            if (host_scratch == nullptr) host_scratch = host_memory(kScratch + kSlot) + kSlot;
            host_scratch_used = true;
            return reinterpret_cast<T*>(host_scratch + (a - scratch));
        }
        if (a < base || a >= base + kSlots * kSlot) return address;
        char* slot = base + (a - base) / kSlot * kSlot;
        for (const Copy& c : copies)
            if (c.slot == slot) return reinterpret_cast<T*>(c.host + (a - slot));
        if (free_copies.empty()) free_copies.push_back(host_memory(kSlot));
        copies.push_back({slot, free_copies.back()});
        free_copies.pop_back();
        need(cudaMemcpy(copies.back().host, slot, kSlot, cudaMemcpyDeviceToHost), "download");
        return reinterpret_cast<T*>(copies.back().host + (a - slot));
    }
    template <class T>
    T* MineList(T* list, int count) {
        for (int i = 0; i < count; i++) const_cast<std::remove_const_t<T>&>(list[i]) = Mine(list[i]);
        return list;
    }
    void* Scratch(int part = 0) { return static_cast<char*>(scratch) + part * (kScratch / 4); }
    /** Host memory that outlives the call; `output` if the call may write it. */
    template <class T>
    T* Host(size_t count, std::initializer_list<T> values = {}, bool output = true) {
        owned.emplace_back(count * sizeof(T) + 64);
        T* address = reinterpret_cast<T*>(owned.back().data());
        size_t i = 0;
        if (output && values.size() == 0) memset(owned.back().data(), 0x5a, count * sizeof(T));
        for (const T& v : values) address[i++] = v;
        if (output) Output(address, count * sizeof(T));
        return address;
    }
    /** Host memory whose final content is part of the result. */
    void Output(const void* data, size_t size) { outputs.push_back({data, size, hash(data, size)}); }
    void Note(std::uint64_t value) { notes = hash(&value, sizeof(value), notes ^ 77); }

    std::uint64_t Result(bool& changed) {
        for (const Copy& c : copies) need(cudaMemcpy(c.slot, c.host, kSlot, cudaMemcpyHostToDevice), "upload");
        std::uint64_t all = notes;
        changed = notes != 0;
        for (const Used& u : used) {
            if (!u.compare) continue;
            need(cudaMemcpy(host.data(), u.slot, kSlot, cudaMemcpyDeviceToHost), "download");
            const std::uint64_t h = hash(host.data(), kSlot);
            changed = changed || h != u.before;
            all = hash(&h, sizeof(h), all);
        }
        for (const Out& o : outputs) {
            const std::uint64_t h = hash(o.data, o.size);
            changed = changed || h != o.before;
            all = hash(&h, sizeof(h), all);
        }
        return all;
    }

 private:
    struct Bytes {
        char* device = nullptr;
        std::uint64_t hash[kSlots] = {};
    };
    struct Used {
        char* slot;
        std::uint64_t before;
        bool compare;
    };
    struct Out {
        const void* data;
        size_t size;
        std::uint64_t before;
    };

    template <class T>
    static T value(size_t i, Fill fill);
    template <class T>
    const Bytes& pattern(Fill fill) {
        static Bytes patterns[Fills];
        Bytes& p = patterns[fill];
        if (p.device == nullptr) {
            constexpr size_t size = kSlot + kSlots * kShift;
            std::vector<T> v(size / sizeof(T) + 1);
            for (size_t i = 0; i < v.size(); i++) v[i] = value<T>(i, fill);
            need(cudaMalloc(&p.device, size), "allocation");
            need(cudaMemcpy(p.device, v.data(), size, cudaMemcpyHostToDevice), "upload");
            for (int i = 0; i < kSlots; i++)
                p.hash[i] = hash(reinterpret_cast<const char*>(v.data()) + i * kShift, kSlot);
        }
        return p;
    }

    struct Copy {
        char *slot, *host;
    };
    std::vector<Copy> copies;
    std::vector<char*> free_copies;
    char *base = nullptr, *scratch = nullptr, *host_scratch = nullptr;
    bool host_scratch_used = false;
    std::vector<char> host;
    std::vector<Used> used;
    std::vector<Out> outputs;
    std::list<std::vector<char>> owned;
    std::uint64_t notes = 0;
};

/** Arithmetic types; complex ones and structures see their elements. */
template <class T, bool = std::is_arithmetic<T>::value>
struct Fillers {
    static T make(size_t i, Fill fill) {
        T t;
        if (sizeof(T) == 16) {
            const double v[2] = {Fillers<double>::make(2 * i, fill), Fillers<double>::make(2 * i + 1, fill)};
            memcpy(&t, v, sizeof(T));
        } else {
            memset(&t, static_cast<int>(i * 7 % 100), sizeof(T));
        }
        return t;
    }
};
template <class T>
struct Fillers<T, true> {
    static T make(size_t i, Fill fill) {
        const std::uint64_t r = (i * 2654435761ull >> 7) % 251;
        switch (fill) {
            case Ascending:
                return static_cast<T>(i * 15);
            case Small:
                return static_cast<T>(1 + r % 3);
            case Weights:  // of a filter with some tens of them: the results do not saturate
                return static_cast<T>((1 + r % 3) / (std::is_floating_point<T>::value ? 32.0 : 1));
            case Coordinates:
                return static_cast<T>(r % 60 + 0.25);
            default:
                return std::is_unsigned<T>::value ? static_cast<T>(r) : static_cast<T>(static_cast<double>(r) - 100.5);
        }
    }
};
template <class T>
T Memory::value(size_t i, Fill fill) {
    return Fillers<T>::make(i, fill);
}

struct Test {
    const char* name;
    int (*run)(Memory&, int variant);
    int variants;
};
constexpr int kAbsent = -987654;

/**
 * Prints for each function: name, variant used, status, whether something was
 * written, digest of all that the call could write. A variant is one choice for
 * the parameters with several legal values: the first accepted is kept.
 */
inline int run(const std::vector<Test>& tests, int argc, char** argv, bool (*good)(int)) {
    const size_t first = argc > 1 ? strtoul(argv[1], nullptr, 10) : 0,
                 last = argc > 2 ? strtoul(argv[2], nullptr, 10) : tests.size();
    Memory memory;
    for (size_t i = first; i < last && i < tests.size(); i++) {
        const Test& t = tests[i];
        printf("> %zu %s\n", i, t.name);
        fflush(stdout);
        int status = 0, variant = 0;
        for (; variant < t.variants; variant++) {
            memory.Start();
            status = t.run(memory, variant);
            need(cudaDeviceSynchronize(), "after the call");
            if (status == kAbsent || good(status)) break;
        }
        bool changed = false;
        const std::uint64_t digest = status == kAbsent ? 0 : memory.Result(changed);
        cudaGetLastError();
        printf("= %s %d %d %d %016llx\n", t.name, variant, status, changed, static_cast<unsigned long long>(digest));
    }
    printf("END\n");
    return 0;
}
}  // namespace api

#define FIND(name)                                                                              \
    static const auto function = reinterpret_cast<decltype(&name)>(dlsym(RTLD_DEFAULT, #name)); \
    if (function == nullptr) return api::kAbsent
