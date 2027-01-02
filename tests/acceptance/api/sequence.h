/**
 * Support for the libraries whose functions depend on one another. A sequence of
 * calls shares the memory and the objects of an environment, where they have the
 * name of the parameter: what a call writes in csrRowPtrC, the next one reads.
 */
#pragma once
#include <cuComplex.h>
#include <cuda_bf16.h>
#include <library_types.h>
#if __has_include(<cusparse.h>)  // an installation can lack it
#include <cusparse.h>
#define API_HAS_SPARSE
#endif

#include <map>

#include "runtime.h"

namespace api {
constexpr int kRows = 8, kBlocks = 4, kNonZeros = 22, kBlockNonZeros = 10;

/** Content of a buffer. All of them describe the same tridiagonal matrix. */
enum Kind {
    Junk,
    Constant,
    Vector,
    Iota,
    IotaOne,
    Even,
    Dense,
    RowPtr,
    RowEnd,
    ColInd,
    RowInd,
    Values,
    BlockRowPtr,
    BlockRowEnd,
    BlockColInd,
    BlockValues,
    Diagonal,
    General,
    LowerRowPtr,
    LowerColInd,
    LowerValues,
    UpperRowPtr,
    UpperColInd,
    UpperValues,
    Parity
};

struct Number {
    double re, im;
};
inline Number element(int i, int j) {
    if (i == j) return {4 + 0.25 * i, 0};
    if (i - j == 1) return {-1, -0.5};
    if (j - i == 1) return {-1, 0.5};
    return {0, 0};
}
struct Pattern {
    std::vector<int> row, col, ptr{0}, block_col, block_ptr{0};
    std::vector<Number> value, block_value;
    double lower[kRows] = {}, pivot[kRows] = {};
    Pattern() {
        for (int i = 0; i < kRows; i++) {
            for (int j = 0; j < kRows; j++)
                if (abs(i - j) <= 1) row.push_back(i), col.push_back(j), value.push_back(element(i, j));
            ptr.push_back(static_cast<int>(col.size()));
        }
        for (int i = 0; i < kBlocks; i++) {
            for (int j = 0; j < kBlocks; j++) {
                if (abs(i - j) > 1) continue;
                block_col.push_back(j);
                for (int k = 0; k < 4; k++) block_value.push_back(element(2 * i + k / 2, 2 * j + k % 2));
            }
            block_ptr.push_back(static_cast<int>(block_col.size()));
        }
        for (int i = 0; i < kRows; i++) {
            lower[i] = i ? -1 / pivot[i - 1] : 0;
            pivot[i] = element(i, i).re + lower[i];
        }
    }
};
inline Number content(Kind kind, double constant, size_t k) {
    static const Pattern p;
    const auto at = [k](const auto& v) { return k < v.size() ? Number{static_cast<double>(v[k]), 0} : Number{0, 0}; };
    const auto number = [k](const std::vector<Number>& v) { return k < v.size() ? v[k] : Number{0, 0}; };
    const int i = static_cast<int>(k % kRows), j = static_cast<int>(k / kRows % kRows),
              half = static_cast<int>((k + 1) / 2);
    switch (kind) {
        case Constant:
            return {constant, 0};
        case Vector:
            return {1 + 0.5 * (k % 7), 0.25 * (k % 3)};
        case Iota:
            return {static_cast<double>(k), 0};
        case IotaOne:
            return {static_cast<double>(k + 1), 0};
        case Even:
            return {static_cast<double>(2 * k), 0};
        case Parity:
            return {static_cast<double>(k % 4), 0};
        case Dense:
            return {1.0 / (1 + abs(i - j)) + (i == j ? 8 : 0), 0.125 * (j - i)};
        case RowPtr:
            return at(p.ptr);
        case RowEnd:
            return k < kRows ? Number{static_cast<double>(p.ptr[k + 1]), 0} : Number{0, 0};
        case ColInd:
            return at(p.col);
        case RowInd:
            return at(p.row);
        case Values:
            return number(p.value);
        case BlockRowPtr:
            return at(p.block_ptr);
        case BlockRowEnd:
            return k < kBlocks ? Number{static_cast<double>(p.block_ptr[k + 1]), 0} : Number{0, 0};
        case BlockColInd:
            return at(p.block_col);
        case BlockValues:
            return number(p.block_value);
        case Diagonal:
            return {6, 0};
        case General:
            return {static_cast<double>((3 * i * i + 5 * j + i * j) % 13 - 6),
                    static_cast<double>((i + 2 * j) % 5)};  // needs pivoting
        // Factors with the diagonal of ones stored in L: rows of one, then two, entries.
        case LowerRowPtr:
            return {k == 0 ? 0.0 : k <= kRows ? 2.0 * k - 1 : 0, 0};
        case LowerColInd:
            return {static_cast<double>(k == 0 ? 0 : (k - 1) / 2 + (k + 1) % 2), 0};
        case LowerValues:
            return {k % 2 == 0 ? 1.0 : half < kRows ? p.lower[half] : 0, 0};
        case UpperRowPtr:
            return {k < kRows ? 2.0 * k : k == kRows ? 2.0 * kRows - 1 : 0, 0};
        case UpperColInd:
            return {static_cast<double>(half), 0};
        case UpperValues:
            return {k % 2 ? -1.0 : k / 2 < kRows ? p.pivot[k / 2] : 0, 0};
        case Junk:
            break;
    }
    return {-77.5, 3};
}

template <class T>
auto assign(T& t, Number n, int) -> decltype(t.x, void()) {
    t.x = static_cast<decltype(t.x)>(n.re), t.y = static_cast<decltype(t.y)>(n.im);
}
template <class T>
void assign(T& t, Number, long) {
    memset(&t, 0x5a, sizeof(t));
}  // enumerations, handles
template <class T, bool = std::is_arithmetic<T>::value>
struct To {
    static T from(Number n) {
        T t;
        memset(static_cast<void*>(&t), 0, sizeof(t));  // structures may have more than x and y
        assign(t, n, 0);
        return t;
    }
};
template <class T>
struct To<T, true> {
    static T from(Number n) { return static_cast<T>(n.re); }
};
template <>
struct To<__half, false> {
    static __half from(Number n) {
        __half h;
        const float f = static_cast<float>(n.re);
        std::uint32_t b;
        memcpy(&b, &f, 4);
        const unsigned short v = f == 0
                                     ? 0
                                     : static_cast<unsigned short>(
                                           (b >> 16 & 0x8000) | (((b >> 23 & 0xff) - 112) << 10) | (b >> 13 & 0x3ff));
        memcpy(&h, &v, 2);
        return h;
    }
};
template <>
struct To<__nv_bfloat16, false> {
    static __nv_bfloat16 from(Number n) {
        __nv_bfloat16 h;
        const float f = static_cast<float>(n.re);
        std::uint32_t b;
        memcpy(&b, &f, 4);
        const unsigned short v = static_cast<unsigned short>(b >> 16);
        memcpy(&h, &v, 2);
        return h;
    }
};
template <class T>
cudaDataType data_type();
template <>
inline cudaDataType data_type<float>() {
    return CUDA_R_32F;
}
template <>
inline cudaDataType data_type<double>() {
    return CUDA_R_64F;
}
template <>
inline cudaDataType data_type<cuComplex>() {
    return CUDA_C_32F;
}
template <>
inline cudaDataType data_type<cuDoubleComplex>() {
    return CUDA_C_64F;
}

class Env {
 public:
    static constexpr size_t kBuffer = 16384, kWork = size_t{64} << 20, kHostWork = size_t{4} << 20;

    void Start(const char* flow) {
        name = flow, capturing = false;
        for (auto& b : buffers)
            if (b.second.device)
                free_list.push_back(b.second.address);
            else
                free(b.second.address);
        for (auto& c : copies) free_copies.push_back(c.second.host);
        copies.clear();
        buffers.clear(), objects.clear(), notes.clear();
        if (work == nullptr) need(cudaMalloc(&work, kWork), "allocation"), host_work = calloc(1, kHostWork);
        need(cudaMemset(work, 0, kWork), "memset");
        memset(host_work, 0, kHostWork);
        if (copied_work_used) memset(copied_work, 0, kWork), copied_work_used = false;
    }
    template <class T>
    T* Device(const std::string& key, Kind kind, double constant = 0) {
        return static_cast<T*>(Get<T>("d:" + key, true, kind, constant));
    }
    template <class T>
    T* Host(const std::string& key, Kind kind, double constant = 0) {
        return static_cast<T*>(Get<T>("h:" + key, false, kind, constant));
    }
    /** An array that holds these values. */
    template <class T>
    T* Given(const std::string& key, const std::vector<T>& values, bool device = false) {
        T* a = device ? Device<T>(key, Constant) : Host<T>(key, Constant);
        Buffer& b = buffers[(device ? "d:" : "h:") + key];
        std::vector<char> all(kBuffer);
        need(cudaMemcpy(all.data(), a, kBuffer, cudaMemcpyDefault), "download");
        memcpy(all.data(), values.data(), values.size() * sizeof(T));
        need(cudaMemcpy(a, all.data(), kBuffer, cudaMemcpyDefault), "upload");
        b.last = hash(all.data(), kBuffer);
        return a;
    }
    /** Addresses, which are not the same in another process. */
    void** Addresses(const std::string& key, const std::vector<void*>& values) {
        void** a = Given<void*>(key, values);
        buffers["h:" + key].compare = false;
        return a;
    }
    /** A structure in host memory that contains addresses: what they point to is compared, not the structure. */
    void Ignore(const std::string& key) { buffers["h:" + key].compare = false; }
    /** An array for a kernel, or a list of them: the copy in host memory, if this is what the test is about. */
    template <class P>
    P Mine(P address) {
        if (place() == InDevice || address == nullptr) return address;
        using T = std::remove_const_t<std::remove_pointer_t<P>>;
        if constexpr (std::is_pointer<T>::value) {
            constexpr size_t kMost = 64;
            T* list = reinterpret_cast<T*>(host_memory(kMost * sizeof(T)));
            need(cudaMemcpy(list, address, kMost * sizeof(T), cudaMemcpyDefault), "download");
            for (size_t i = 0; i < kMost && Holder(list[i]) != nullptr; i++) list[i] = Mine(list[i]);
            return const_cast<P>(list);
        } else {
            const char* a = reinterpret_cast<const char*>(address);
            const char* w = static_cast<const char*>(work);
            if (a >= w && a < w + kWork) {
                if (copied_work == nullptr) copied_work = host_memory(kWork);
                copied_work_used = true;
                return reinterpret_cast<P>(copied_work + (a - w));
            }
            const Buffer* b = Holder(address);
            if (b == nullptr) return address;
            char* device = static_cast<char*>(b->address);
            Copy& c = copies[device];
            if (c.host == nullptr) {
                if (free_copies.empty()) free_copies.push_back(host_memory(kBuffer));
                c.host = free_copies.back(), free_copies.pop_back();
            }
            if (!c.used) Refresh(*copies.find(device));
            return reinterpret_cast<P>(c.host + (a - device));
        }
    }
    /** The same for an address that an object keeps: any call of the sequence may use it. */
    template <class P>
    P Hold(P address) {
        const P mine = Mine(address);
        for (auto& c : copies)
            if (c.second.used) c.second.held = true;
        return mine;
    }
    /** For what GVirtuS refuses in the other memory of the host. */
    template <class P>
    P Pinned(P address) {
        return place() == api::Pinned ? Hold(address) : address;
    }
    void* Work() { return work; }
    void* HostWork() { return host_work; }
    void** WorkList() {
        static void* list[1];
        list[0] = work;
        return list;
    }
    /** Array, in device memory or not, of the addresses of `count` matrices, whose data are or are not in device
     * memory. */
    template <class T>
    T** Batch(const std::string& key, Kind kind, size_t stride, bool device = true, bool data = true, int count = 2) {
        T* first = data ? Device<T>(key, kind) : Host<T>(key, kind);
        std::vector<T*> v(count);
        for (int i = 0; i < count; i++) v[i] = first + i * stride;
        void* a = device ? Device<char>(key + "[]", Junk) : Host<char>(key + "[]", Junk);
        need(cudaMemcpy(a, v.data(), v.size() * sizeof(T*), cudaMemcpyDefault), "upload");
        buffers[(device ? "d:" : "h:") + key + "[]"].compare = false;
        return static_cast<T**>(a);
    }
    /** An object of the library, made when first used unless a call of the sequence made it. */
    template <class T>
    T& Object(const std::string& key, void (*make)(Env&, T*, const std::string&) = nullptr) {
        auto found = objects.find(key);
        if (found == objects.end()) {
            found = objects.emplace(key, nullptr).first;
            if (make != nullptr) {
                T made{};
                make(*this, &made, key);
                memcpy(&objects[key], &made, sizeof(made));
            }
        }
        return *reinterpret_cast<T*>(&objects[key]);
    }
    void Begin(const char* function) {
        printf("> %zu %s/%s\n", index, name, function), fflush(stdout);
        for (auto& c : copies)
            if (c.second.held) Refresh(c);
    }
    void Absent(const char* function) { printf("= %s/%s 0 -987654 0 0\n", name, function); }
    void Note(std::uint64_t value) { notes.push_back(value + 1); }
    template <class T>
    void Value(const T& value) {
        Note(hash(&value, sizeof(value)));
    }
    void Text(const char* text) { Note(text == nullptr ? 0 : hash(text, strlen(text))); }
    /** Address returned by a call: which buffer, and where in it. */
    void Address(const void* p) {
        for (const auto& b : buffers) {
            const char* a = static_cast<const char*>(b.second.address);
            const auto copy = copies.find(static_cast<char*>(b.second.address));
            const char* c = b.second.device && copy != copies.end() ? copy->second.host : nullptr;
            for (const char* start : {a, c})
                if (start != nullptr && p >= start && p < start + kBuffer)
                    return Note(hash(b.first.data(), b.first.size()) + (static_cast<const char*>(p) - start));
        }
        Note(p != nullptr);
    }
    /** Host arrays made by the library: the first `n` elements. */
    template <class T>
    void Contents(const void* p, size_t n) {
        if (p != nullptr) Note(hash(p, n * sizeof(T)));
    }
    /** The call that ends returned measurements or addresses: only its status can be compared. */
    void Loosely() { loosely = true; }
    /** After a reset of the device: its memory does not exist any more. */
    void Forget() { buffers.clear(), objects.clear(), free_list.clear(), work = nullptr; }
    void Step(const char* function, int status) {
        // GVirtuS tells the failure of a call that nobody waits for at the next one that waits: this is it.
        const int late = capturing ? 0 : cudaDeviceSynchronize();
        if (status == 0)
            status = late;
        else
            need(late, "after the call");
        for (auto& c : copies) {
            if (c.second.used) need(cudaMemcpy(c.first, c.second.host, kBuffer, cudaMemcpyHostToDevice), "upload");
            c.second.used = false;
        }
        std::uint64_t all = 0;
        bool changed = !notes.empty();
        for (auto n : notes) all = hash(&n, sizeof(n), all ^ 5);
        notes.clear();
        std::vector<char> copy(kBuffer);
        for (auto& b : buffers) {
            if (!b.second.compare || (capturing && b.second.device)) continue;
            const void* data = b.second.address;
            if (b.second.device)
                need(cudaMemcpy(copy.data(), data, kBuffer, cudaMemcpyDeviceToHost), "download"), data = copy.data();
            const std::uint64_t h = hash(data, kBuffer);
            // API_DUMP=1 tells which array differs, API_DUMP=2 also how it begins.
            if (getenv("API_DUMP") != nullptr && h != b.second.last)
                fprintf(stderr, "%s/%s writes %s: %016llx\n", name, function, b.first.c_str(),
                        static_cast<unsigned long long>(h));
            if (getenv("API_DUMP") != nullptr && h != b.second.last && atoi(getenv("API_DUMP")) > 1) {
                for (int i = 0; i < 256; i++) fprintf(stderr, "%02x", static_cast<const unsigned char*>(data)[i]);
                fprintf(stderr, "\n");
            }
            changed = changed || h != b.second.last;
            b.second.last = h;
            all = hash(&h, sizeof(h), all);
        }
        cudaGetLastError();
        if (loosely) all = 1, changed = true;
        loosely = false;
        printf("= %s/%s 0 %d %d %016llx\n", name, function, status, changed, static_cast<unsigned long long>(all));
        fflush(stdout);
    }
    size_t index = 0;
    bool loosely = false;
    bool capturing = false;  // a stream records its work: waiting for the device would be an error

 private:
    struct Buffer {
        void* address;
        bool device;
        bool compare;
        std::uint64_t last;
    };
    /** The buffer in device memory that contains an address. */
    const Buffer* Holder(const void* p) const {
        for (const auto& b : buffers) {
            const char* a = static_cast<const char*>(b.second.address);
            if (b.second.device && p >= a && p < a + kBuffer) return &b.second;
        }
        return nullptr;
    }
    template <class T>
    void* Get(const std::string& key, bool device, Kind kind, double constant) {
        auto found = buffers.find(key);
        if (found != buffers.end()) return found->second.address;
        std::vector<T> v(kBuffer / sizeof(T) + 1);  // the last one may be cut
        for (size_t i = 0; i < v.size(); i++) v[i] = To<T>::from(content(kind, constant, i));
        void* a = nullptr;
        if (device) {
            if (free_list.empty())
                need(cudaMalloc(&a, kBuffer), "allocation");
            else
                a = free_list.back(), free_list.pop_back();
            need(cudaMemcpy(a, v.data(), kBuffer, cudaMemcpyHostToDevice), "upload");
        } else {
            a = malloc(kBuffer);
            memcpy(a, v.data(), kBuffer);
        }
        buffers[key] = {a, device, true, hash(v.data(), kBuffer)};
        return a;
    }
    struct Copy {
        char* host = nullptr;
        bool used = false;  // by the call in progress
        bool held = false;  // by an object
    };
    /** Brings what the sequence wrote in device memory. */
    static void Refresh(std::pair<char* const, Copy>& c) {
        if (!c.second.used) need(cudaMemcpy(c.second.host, c.first, kBuffer, cudaMemcpyDeviceToHost), "download");
        c.second.used = true;
    }
    std::map<char*, Copy> copies;
    std::vector<char*> free_copies;
    char* copied_work = nullptr;
    bool copied_work_used = false;
    const char* name = "";
    void *work = nullptr, *host_work = nullptr;
    std::map<std::string, Buffer> buffers;
    std::map<std::string, void*> objects;
    std::vector<void*> free_list;
    std::vector<std::uint64_t> notes;
};

struct Flow {
    const char* name;
    void (*run)(Env&);
};
inline int run(const std::vector<Flow>& flows, int argc, char** argv, bool (*)(int)) {
    const size_t first = argc > 1 ? strtoul(argv[1], nullptr, 10) : 0,
                 last = argc > 2 ? strtoul(argv[2], nullptr, 10) : flows.size();
    static Env env;
    for (size_t i = first; i < last && i < flows.size(); i++) {
        env.index = i;
        env.Start(flows[i].name);
        flows[i].run(env);
    }
    printf("END\n");
    fflush(stdout);
    _exit(0);
}

#ifdef API_HAS_SPARSE
// Objects of cuSPARSE. T is the type of the numbers of the sequence.
template <class T>
void make(Env& e, cusparseSpMatDescr_t* m, const std::string& key) {
    const bool output = key == "matC" || key == "result";
    cusparseCreateCsr(m, kRows, kRows, output ? 0 : kNonZeros,
                      e.Hold(e.Device<int>(output ? "outRowPtr" : "csrRowPtr", output ? Junk : RowPtr)),
                      output ? nullptr : e.Hold(e.Device<int>("csrColInd", ColInd)),
                      output ? nullptr : e.Hold(e.Device<T>("csrVal", Values)), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, data_type<T>());
}
template <class T>
void make(Env& e, cusparseSpVecDescr_t* v, const std::string& key) {
    cusparseCreateSpVec(v, kRows, 4, e.Hold(e.Device<int>(key + ".indices", Even)),
                        e.Hold(e.Device<T>(key + ".values", Vector)),
                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, data_type<T>());
}
template <class T>
void make(Env& e, cusparseDnVecDescr_t* v, const std::string& key) {
    cusparseCreateDnVec(v, kRows, e.Hold(e.Device<T>(key + ".values", Vector)), data_type<T>());
}
template <class T>
void make(Env& e, cusparseDnMatDescr_t* m, const std::string& key) {
    cusparseCreateDnMat(m, kRows, kRows, kRows,
                        e.Hold(e.Device<T>(key + ".values", key == "sparse" ? Constant : Dense)),
                        data_type<T>(), CUSPARSE_ORDER_COL);
}
template <class T>
void make(Env&, cusparseMatDescr_t* d, const std::string&) {
    cusparseCreateMatDescr(d);
}
template <class T>
void make(Env&, cusparseHandle_t* h, const std::string&) {
    static const cusparseHandle_t shared = [] {
        cusparseHandle_t s;
        cusparseCreate(&s);
        return s;
    }();
    *h = shared;
}
#endif
#define MAKE(type, function)                       \
    template <class T>                             \
    void make(Env&, type* o, const std::string&) { \
        function(o);                               \
    }
}  // namespace api

#define CALL(name, ...) CALL_AS(name, decltype(&name), __VA_ARGS__)
#define CALL_AS(name, type, ...)                                                             \
    {                                                                                        \
        using Function = std::common_type_t<type>;                                           \
        static const auto function = reinterpret_cast<Function>(dlsym(RTLD_DEFAULT, #name)); \
        if (function == nullptr) {                                                           \
            e.Absent(#name);                                                                 \
        } else {                                                                             \
            e.Begin(#name);                                                                  \
            int status = 0;                                                                  \
            __VA_ARGS__;                                                                     \
            e.Step(#name, status);                                                           \
        }                                                                                    \
    }
