#pragma once

#include <atomic>

#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>

#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace gvirtus::frontend {

/** Codes a library uses for failures that originate in GVirtuS. */
struct ErrorCodes {
  int unsupported;
  int unavailable;
  int internal;
};

/**
 * One remote call. Arguments are added in declaration order, then Invoke() sends
 * the request and copies the results back into the caller's memory.
 */
class Call {
 public:
  explicit Call(const char *routine)
      : mRoutine(routine), mFrontend(Frontend::GetFrontend()), mInput(Acquire(mFrontend)) {
    mInput->Add<std::uint64_t>(0);  // total size of the results, see Invoke()
  }

  ~Call() { Depth()--; }
  Call(const Call &) = delete;
  Call &operator=(const Call &) = delete;

  template <class T>
  void Value(const T &value) {
    static_assert(std::is_trivially_copyable<T>::value, "cannot be sent by value");
    memcpy(mInput->AppendAligned(sizeof(T), mShift), &value, sizeof(T));
  }

  /** A handle or a device address, never dereferenced here. */
  void Opaque(const void *pointer) {
    if (pointer == nullptr) return Tag(common::PointerTag::Null);
    Remote(DeviceAddress(reinterpret_cast<std::uint64_t>(pointer)));
  }
  /** An address of the backend, not to be translated. */
  void Remote(std::uint64_t address) {
    Tag(common::PointerTag::Opaque);
    Value(address);
  }
  /**
   * Pinned host memory is also a valid address for the device: gives the one of the
   * copy in the backend, and leaves every other address as it is.
   */
  static std::uint64_t DeviceAddress(std::uint64_t address) {
    return AddressSpace::HasPinned() ? PinnedAddress(address) : address;
  }

  void In(const void *pointer, size_t size) {
    if (Direct(pointer)) return;
    Tag(common::PointerTag::In);
    Value<std::uint64_t>(size);
    AppendContent(pointer, size);
  }

  void InOut(void *pointer, size_t size) {
    if (Direct(pointer)) return;
    Tag(common::PointerTag::InOut);
    Value<std::uint64_t>(size);
    AppendContent(pointer, size);
    ExpectResult(pointer, size, size, 1);
  }

  void InOut(const void *pointer, size_t size) { In(pointer, size); }

  void Out(void *pointer, size_t size) {
    if (Direct(pointer)) return;
    Tag(common::PointerTag::Out);
    Value<std::uint64_t>(size);
    ExpectResult(pointer, size, size, 1, 0, true);
  }

  /**
   * A result that a kernel writes after the call has returned. A program that wants it in host memory gets it
   * before the call returns: the kernel writes to memory of the backend, and FetchResults() waits and copies.
   */
  void Result(void *pointer, size_t size);
  void FetchResults();
  bool HasResults() const { return !mResults.empty(); }

  /** One or more numbers passed by address, in host or device memory. */
  template <class T>
  void Scalar(const T *pointer, size_t count = 1) {
    In(pointer, count * sizeof(T));
  }
  template <class T>
  void ScalarInOut(T *pointer) {
    InOut(pointer, sizeof(T));
  }
  template <class T>
  void ScalarInOut(const T *pointer) {
    In(pointer, sizeof(T));
  }
  void ScalarInOut(const void *pointer) { Scalar(pointer); }
  void ScalarInOut(void *pointer) { Unbounded(pointer, "host number of unknown type"); }
  /** Untyped number: no CUDA type is larger than 16 bytes. */
  void Scalar(const void *pointer, size_t = 1);

  /** Copy functions: kind is a cudaMemcpyKind and settles unknown addresses. */
  void CopySource(const void *pointer, size_t size, int kind) {
    if (kind == 2 || kind == 3) return Opaque(pointer);
    In(pointer, size);
  }
  void CopyTarget(void *pointer, size_t pitch, size_t width, size_t rows, int kind) {
    if (kind == 1 || kind == 3) return Opaque(pointer);
    if (rows == 1) return Out(pointer, width);
    OutRows(pointer, pitch, width, rows);
  }

  /** Work area in host memory, not worth sending in either direction. */
  void Scratch(const void *pointer, size_t size) {
    if (pointer == nullptr) return Opaque(static_cast<const void *>(nullptr));
    Value(common::PointerTag::Scratch);
    Value<std::uint64_t>(size);
  }
  /** Largest work area requested by host solvers so far. */
  static std::atomic<size_t> &HostWorkspace();
  static void NeedHostWorkspace(size_t size) {
    size_t current = HostWorkspace().load();
    while (size > current && !HostWorkspace().compare_exchange_weak(current, size)) {
    }
  }
  /** Rows and non-zeros of the factors behind an opaque solver object, matrices or devices it works on. */
  struct Factors {
    size_t rows, lower, upper, count;
  };
  static Factors &FactorsOf(const void *info);

  /** Memory named by a graph is used when the graph runs, not now. */
  void GraphHost(const void *pointer, int kind) {
    if (Direct(pointer)) return;
    if (kind == 3) return Opaque(pointer);
    Refuse("host memory in a graph");
  }

  /** The address of a kernel stub or of a variable, a key for the backend. */
  void Symbol(const void *pointer) { Opaque(pointer); }
  /** Makes the module of a symbol available; before the call that names it. */
  static void NeedSymbol(const void *pointer) {
    if (SymbolHook() != nullptr && pointer != nullptr) SymbolHook()(pointer);
  }
  static void (*&SymbolHook())(const void *);

  static std::uint64_t PinnedAddress(std::uint64_t address);

  /** Uninitialised, aligned space in the request. */
  char *Bytes(size_t size) { return mInput->AppendAligned(size, mShift); }

  /** A result owned by the library: the caller receives a persistent copy. */
  void OutString(const char **pointer);

  /** Array of strings, for example compiler options. */
  void Strings(const char *const *strings, size_t count);

  /** Array of host arrays, each with its own number of elements. */
  template <class T>
  void Arrays(T *const *arrays, const int *elements, size_t count) {
    if (elements == nullptr) return Tag(common::PointerTag::Null);
    Arrays(arrays, [elements](size_t i) { return elements[i]; }, count);
  }
  template <class T>
  void Arrays(T *const *arrays, int elements, size_t count) {
    Arrays(arrays, [elements](size_t) { return elements; }, count);
  }
  template <class T, class Elements>
  auto Arrays(T *const *arrays, Elements elements, size_t count) -> decltype(elements(count), void()) {
    if (arrays == nullptr) return Tag(common::PointerTag::Null);
    Tag(common::PointerTag::Strings);
    Value<std::uint64_t>(count);
    for (size_t i = 0; i < count; i++) {
      const size_t size = elements(i) > 0 ? static_cast<size_t>(elements(i)) * sizeof(T) : 0;
      Value<std::uint64_t>(size);
      char *content = mInput->AppendAligned(size, mShift);
      if (size > 0) memcpy(content, arrays[i], size);
    }
  }

  /** Vector whose elements are increment elements apart. */
  void OutStrided(void *pointer, std::int64_t count, std::int64_t increment, size_t element) {
    if (increment < 0) increment = -increment;
    OutRows(pointer, increment * element, element, count < 0 ? 0 : count);
  }

  /**
   * An array of which the library fills a part, and tells how much in *count.
   * Only that part is written: programs may pass less memory than they declare.
   * The content is sent if the library reads it, as it does with objects to fill.
   */
  template <class Count>
  void OutCounted(void *pointer, size_t capacity, const Count *count, size_t element, bool send = false) {
    static_assert(sizeof(Count) == 4 || sizeof(Count) == 8, "unexpected counter");
    if (Direct(pointer)) return;
    Tag(send ? common::PointerTag::InOut : common::PointerTag::Out);
    Value<std::uint64_t>(capacity * element);
    if (send) AppendContent(pointer, capacity * element);
    ExpectResult(pointer, capacity * element, element, capacity, element, true);
    mPending.back().count = count;
    mPending.back().wide = sizeof(Count) == 8;
  }

  /** Room for a text: what follows its end keeps its value, as with the real library. */
  void OutText(char *pointer, std::int64_t size) {
    Out(pointer, size > 0 ? size : 0);
    if (!mPending.empty() && mPending.back().destination == pointer) mPending.back().text = true;
  }

  /** Pitched output: bytes between the rows keep their value in the caller. */
  void OutRows(void *pointer, size_t pitch, size_t width, size_t height) {
    if (Direct(pointer)) return;
    if (height == 0 || width == 0) return Out(pointer, 0);
    const size_t size = pitch * (height - 1) + width;
    Tag(common::PointerTag::Out);
    Value<std::uint64_t>(size);
    ExpectResult(pointer, size, width, height, pitch, true);
  }

  void String(const char *text) {
    if (text == nullptr) return Tag(common::PointerTag::Null);
    const size_t size = strlen(text) + 1;
    Tag(common::PointerTag::In);
    Value<std::uint64_t>(size);
    memcpy(mInput->AppendAligned(size, mShift), text, size);
  }

  void String(const unsigned char *text) { String(reinterpret_cast<const char *>(text)); }

  /**
   * A pointer whose extent is unknown. Device addresses are fine; guessing the
   * size of host memory would corrupt data silently, so the call is refused.
   */
  void Unbounded(const void *pointer, const char *parameter) {
    if (!Direct(pointer)) Refuse(parameter);
  }

  void Refuse(const char *reason);
  /** A structure that means something on the server only if its lists are empty. */
  void WithoutLists(const void *pointer, size_t size, bool empty, const char *reason) {
    empty ? In(pointer, size) : Refuse(reason);
  }

  /**
   * Issues a copy between host and device that is large enough to be worth a
   * pipeline. Null if it is not such a copy: the caller proceeds as usual.
   */
  static std::unique_ptr<Call> Bulk(const void *target, const void *source, size_t size, bool driver, bool per_thread,
                                    bool async, const void *stream);

  /** Returns true if the backend executed the routine. */
  bool Invoke();

  /** Like Invoke(), but does not wait: a failure is reported by a later call. */
  void Post();
  /** From now on Post() waits: the program listens to what the libraries do, and hears of a call before its end. */
  static void Listen();

  /** Reports the use of an entry point that has no public declaration. */
  static void Missing(const char *routine);

  /** Status() for the CUDA runtime, which remembers the last error. */
  int RuntimeStatus(const ErrorCodes &codes);
  /** For the driver functions that report the failures of earlier asynchronous work. */
  int DriverStatus(const ErrorCodes &codes);
  static int &LastRuntimeError();

  /** Exit code of the routine, or the library code of a GVirtuS failure. */
  int Status(const ErrorCodes &codes) const {
    if (mRefused) return codes.unsupported;
    switch (mFrontend->GetExitCode()) {
      case common::kUnknownRoutine: return codes.unsupported;
      case common::kHandlerFailure: return codes.internal;
      case common::kTransportFailure: return codes.unavailable;
      default: return mFrontend->GetExitCode();
    }
  }

  /** Return value of routines that do not return a status. */
  template <class T>
  T Return() {
    T value{};
    if (!mDone) return value;
    memcpy(&value, mFrontend->GetOutputBuffer()->ConsumeAligned(sizeof(T)), sizeof(T));
    return value;
  }

  /** Returned strings are interned: they stay valid, as with the real library. */
  const char *ReturnString();

 private:
  struct Pending {
    void *destination;
    size_t size;
    size_t width;
    size_t rows;
    size_t pitch;
    bool only_written;  // nothing was sent: a failed call leaves what the caller had
    const void *count = nullptr;  // number of rows that are valid, once received
    bool wide = false;            // of 64 bits
    const char *source = nullptr;
    bool text = false;  // only valid up to its end
  };

  /** Buffer for a request; preparing one may require others in the meantime. */
  static communicators::Buffer *Acquire(Frontend *frontend);
  static size_t &Depth();
  bool Exchange();
  void Tag(common::PointerTag tag) { Value(tag); }
  bool Direct(const void *pointer);
  static constexpr size_t kDirectTransfer = 64 * 1024;
  static constexpr size_t kStringReserve = 1024;
  void AppendContent(const void *pointer, size_t size);
  void ExpectResult(void *pointer, size_t size, size_t width, size_t rows, size_t pitch = 0,
                    bool only_written = false) {
    mPending.push_back({pointer, size, width, rows, pitch, only_written});
    mResultSize += size + 16;  // alignment included
  }

  const char *mRoutine;
  Frontend *mFrontend;
  communicators::Buffer *mInput;
  size_t mShift = 0;  // bytes in mExternals
  std::vector<Frontend::External> mExternals;
  std::vector<Pending> mPending;
  struct Staged {
    void *destination;
    std::uint64_t address;
    size_t size;
  };
  std::vector<Staged> mResults;
  std::uint64_t mResultSize = 0;
  bool mRefused = false;
  bool mDone = false;
};

/** Records device memory of unknown extent, after asking the backend. */
void AdoptDeviceMemory(const void *address);
/** A variable shared with the device that belongs to code loaded by the program. */
void AdoptManagedMemory(void *address, size_t size);
/** Forgets memory released by the program. */
void ForgetDeviceMemory(const void *address);

/** Bytes spanned by a strided host vector. */
inline size_t StridedSize(std::int64_t count, std::int64_t increment, size_t element) {
  if (count <= 0) return 0;
  return ((count - 1) * (increment < 0 ? -increment : increment) + 1) * element;
}
/** Bytes spanned by a column-major host matrix. */
inline size_t MatrixSize(std::int64_t rows, std::int64_t columns, std::int64_t ld, size_t element) {
  if (rows <= 0 || columns <= 0) return 0;
  return ((columns - 1) * ld + rows) * element;
}
/** Size of a cudaDataType. */
size_t DataTypeSize(int type);
/** Size of a cudnnBackendAttributeType_t. */
size_t CudnnTypeSize(int type);
void HideSharedMemory(int *value, int attribute);
template <class Properties>
void HideSharedMemory(Properties *p) {
  p->hostNativeAtomicSupported = p->pageableMemoryAccess = p->concurrentManagedAccess = 0;
  p->pageableMemoryAccessUsesHostPageTables = p->directManagedMemAccessFromHost = 0;
}
}  // namespace gvirtus::frontend
