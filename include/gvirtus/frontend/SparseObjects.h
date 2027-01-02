/**
 * The objects of cuSPARSE keep the addresses of arrays between one call and the next. Where the GPU reaches all the
 * memory of the host, a program can leave these arrays in its own memory: then each of them has a copy on the device,
 * whose address the object receives in the backend. An operation on the object finds there what the program has
 * written, and the program finds the results in its memory when the call returns. The same holds for the work areas,
 * which also keep their content from the analysis to the solution.
 */
#pragma once

#include <gvirtus/frontend/Call.h>

#include <initializer_list>
#include <memory>

namespace gvirtus::frontend::sparse {

/** What an object is made of, as the program declared it. */
struct Array {
    const void *host = nullptr;    // as the program knows it
    const void *device = nullptr;  // as the library knows it
    Extent extent;                 // without the batches that are set later
    size_t element = 0;
    bool entries = false;                // one element for each non-zero, whose number may change
    std::shared_ptr<graph_memory::Block> copy;  // where `device` is, if it is a copy
    std::int64_t count = 1, stride = 0;  // of the batches, in elements
    size_t Size() const { return count > 1 ? Repeated(extent, stride, count, element).Span() : extent.Span(); }
};
struct Object {
    std::vector<Array> arrays;
    std::int64_t rows = 0, nonzeros = 0;
    bool counted = true;           // `nonzeros` is right
    const char *setter = nullptr;  // function that changes all the addresses
    struct Link {
        std::shared_ptr<Object> object;
        bool written;
    };
    std::vector<Link> links;  // objects that this one goes on using
    std::vector<std::shared_ptr<graph_memory::Block>> areas;  // work areas whose address it keeps
};

/** The arrays of an object that is about to be created. */
class New {
 public:
    New(std::int64_t rows, std::int64_t nonzeros, const char *setter);
    template <class T>
    T *Add(T *pointer, const Extent &extent, size_t element, bool entries = false) {
        return const_cast<T *>(static_cast<const T *>(Place(pointer, extent, element, entries)));
    }
    template <class Handle>
    void Bind(const Handle *handle) {
        Keep(static_cast<const void *>(*handle));
    }

 private:
    const void *Place(const void *pointer, const Extent &extent, size_t element, bool entries);
    void Keep(const void *handle);
    std::shared_ptr<Object> mObject;
};

/** Other addresses for the arrays of an object: the n-th, or the last if n is negative. */
class Change {
 public:
    explicit Change(const void *handle);
    Change(const Change &) = delete;
    Change &operator=(const Change &) = delete;
    template <class T>
    T *Set(int n, T *pointer) {
        return const_cast<T *>(static_cast<const T *>(Place(n, pointer)));
    }
    void Commit();

 private:
    const void *Place(int n, const void *pointer);
    const void *mHandle;
    std::shared_ptr<Object> mObject;
    std::vector<std::pair<size_t, Array>> mChanges;
};

/**
 * An operation on some objects: brings what the program has written to the device, and the results back. While a stream
 * is being captured Attach() does it, or leaves it to the launches of the graph.
 */
class Use {
 public:
    struct Operand {
        const void *handle;
        bool written;
    };
    Use(std::initializer_list<Operand> operands);
    /** The results must be there when the call returns. */
    bool Waits() const { return !mUsed.empty(); }
    void Fetch();
    void Attach(Call &call) const;

 private:
    const bool mCapturing = !graph_memory::NoCapture();
    graph_memory::Links mLinks;  // during a capture
    void Add(const std::shared_ptr<Object> &object, bool written);
    std::vector<Object::Link> mUsed;
};

/** `handle`, just created, goes on using the objects of the operands. */
void Link(const void *handle, std::initializer_list<Use::Operand> operands);
/** The number of non-zeros: when a function computes it, and when the program learns it. */
void Uncounted(const void *handle);
void Counted(const void *handle, const std::int64_t *nonzeros);
/** Batches, whose strides are in elements; not possible if the library cannot receive the addresses again. */
bool CanBatch(const void *handle);
void Batch(const void *handle, std::int64_t count, std::initializer_list<std::int64_t> strides);
/** Replaces the addresses of the library with those of the program, in `size` bytes of results. */
void Original(const void *handle, void *result, size_t size);
/** New values for a factor: of its diagonal, or all. The object is the one that was analysed. */
Extent Factor(const void *handle, bool diagonal);
void Destroy(const void *handle);

/**
 * Work areas. The size is the largest that the library told for this family of functions: the program had to ask it
 * too. `state` is what the analysis prepares: once it has, the area that it uses does not move.
 */
void NeedWork(const char *family, std::int64_t size);
void *Work(void *pointer, const char *family, const void *handle, const void *state, bool first);
void Prepared(const void *pointer, const void *state);
/** A captured function uses the areas given by Work() until the graph is destroyed. */
void AttachWork(Call &call);
/** The address of an area, or of pinned memory, in a result of the backend: as the program knows it. */
void OriginalWork(void *result, size_t size);
/** When the library is closed. */
void ForgetWork(const void *handle);

/** An address in a structure: pinned memory has another one in the backend. */
inline void Translate(void *&address) {
    address = reinterpret_cast<void *>(Call::DeviceAddress(reinterpret_cast<std::uintptr_t>(address)));
}

/** Size of a cusparseIndexType_t. */
inline size_t IndexSize(int type) { return type == 1 ? 2 : type == 3 ? 8 : 4; }
/** Parts of `size` elements that contain n. */
inline std::int64_t Parts(std::int64_t n, std::int64_t size) { return n > 0 && size > 0 ? (n + size - 1) / size : 0; }

}  // namespace gvirtus::frontend::sparse
