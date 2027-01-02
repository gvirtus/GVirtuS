#pragma once

#include <atomic>

#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>
#include <gvirtus/frontend/GraphMemory.h>
#include <gvirtus/frontend/Servers.h>
#include <gvirtus/frontend/Threads.h>

#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gvirtus::frontend {
namespace lanes {
class Turn;
}

/** Codes a library uses for failures that originate in GVirtuS. */
struct ErrorCodes {
  int unsupported;
  int unavailable;
  int internal;
};

/** Parts of an array that a function uses: blocks, `stride` bytes apart, of rows of `width` bytes, `pitch` apart. */
struct Extent {
  size_t width = 0, pitch = 0, rows = 0, stride = 0, blocks = 1;
  bool known = true;
  std::int64_t start = 0;  ///< of the first byte, with respect to the address that the function receives
  size_t Span() const {
    return width == 0 || rows == 0 || blocks == 0 ? 0 : (blocks - 1) * stride + (rows - 1) * pitch + width;
  }
};
constexpr std::int64_t kUnknown = INT64_MIN;  // a count that could not be determined

/**
 * One remote call. Arguments are added in declaration order, then Invoke() sends
 * the request and copies the results back into the caller's memory.
 */
class Call {
 public:
  /** `function`: what the program called, if the backend has a routine of another name for it. */
  explicit Call(const char *routine, const char *function = nullptr)
      : mRoutine(routine), mFunction(function == nullptr ? routine : function), mFrontend(Frontend::GetFrontend()), mInput(Acquire(mFrontend)) {
    mInput->Add<std::uint64_t>(0);  // total size of the results, see Invoke()
  }

  ~Call() {
    Leave();
    Depth()--;
  }
  Call(const Call &) = delete;
  Call &operator=(const Call &) = delete;

  template <class T>
  void Value(const T &value) {
    static_assert(std::is_trivially_copyable<T>::value, "cannot be sent by value");
    if (servers::Several()) {
      if constexpr (std::is_pointer<T>::value) Belongs(reinterpret_cast<const void *>(value));
      // A device address; a count never is so large.
      if constexpr (std::is_integral<T>::value && sizeof(T) == sizeof(void *))
        BelongsAddress(reinterpret_cast<const void *>(static_cast<std::uintptr_t>(value)));
    }
    memcpy(mInput->AppendAligned(sizeof(T), mShift), &value, sizeof(T));
  }

  // Programs whose devices belong to several servers, see Servers.h. The arguments tell to which one the request goes.
  /** The number of a device: the server has its own numbers. */
  void Device(int device) {
    int number = device;
    if (servers::Several()) OnDevice(device, number);
    Value<int>(number);
  }
  /** The inverse, for a result. */
  void DeviceResult(int *device) {
    InOut(device, sizeof(*device));
    if (servers::Several() && device != nullptr) mDevices.push_back(device);
  }
  /** A list of devices: a function that works on several needs them on one server. */
  void DeviceList(const int *devices, size_t count);
  void DeviceIndex(unsigned device) {
    int number = static_cast<int>(device);
    if (servers::Several()) OnDevice(number, number);
    Value<unsigned>(static_cast<unsigned>(number));
  }
  /** What a handle, or an address, tells about the server of this call, though it is not one of its arguments. */
  void Near(const void *value) {
    if (servers::Several()) Belongs(value);
  }
  /** A place, if the type of structure says that it is a device. */
  template <class T>
  T AtPlace(T location) {
    if (servers::Several() && static_cast<int>(location.type) == 1) OnDevice(location.id, location.id);
    return location;
  }
  /** Places, or structures with one. */
  template <class T>
  void Places(const T *list, size_t size) {
    if (!servers::Several() || list == nullptr || size % sizeof(T) != 0) return In(list, size);
    std::vector<T> copy(list, list + size / sizeof(T));
    for (T &item : copy) SetPlace(item, 0);
    In(copy.data(), size);
  }
  /** The context of a function of NPP names the device. */
  template <class T>
  T OnItsDevice(T context) {
    if (servers::Several()) OnDevice(context.nCudaDeviceId, context.nCudaDeviceId);
    return context;
  }
  /** Plans of cuFFT are small numbers, the same on all the servers: the client adds the server. */
  static constexpr int kPlanBits = 24;
  void Plan(int plan) {
      if (servers::Several())
          Only(servers::Set{1} << (plan >> kPlanBits & (servers::kLimit - 1))), plan &= (1 << kPlanBits) - 1;
      Value<int>(plan);
  }
  void PlanResult(int *plan) {
    InOut(plan, sizeof(*plan));
    if (servers::Several() && plan != nullptr) mPlans.push_back(plan);
  }
  /** A handle that is a number. */
  void Object(unsigned long long object) {
    if (servers::Several()) Belongs(reinterpret_cast<const void *>(static_cast<std::uintptr_t>(object)));
    Value(object);
  }
  void ObjectResult(unsigned long long *object) {
    InOut(object, sizeof(*object));
    if (servers::Several()) mCreated.push_back({object, sizeof(*object)});
  }
  /** The addresses and the handles in a structure. */
  void Inside(const void *structure, size_t size) {
    if (servers::Several()) LookInside(structure, size);
  }

  /** A handle or a device address, never dereferenced here. */
  void Opaque(const void *pointer) {
    if (pointer == nullptr && mAddress == nullptr) return Tag(common::PointerTag::Null);
    Remote(DeviceAddress(reinterpret_cast<std::uint64_t>(pointer)));
  }
  /** An address of the backend, not to be translated. */
  void Remote(std::uint64_t address) {
    if (servers::Several()) Belongs(reinterpret_cast<const void *>(address));
    if (mAddress != nullptr) return static_cast<void>(*mAddress = address);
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
  /** Handles that the function may create. */
  template <class T>
  void InOut(T **handles, size_t size) {
    InOut(static_cast<void *>(handles), size);
    if constexpr (std::is_void<T>::value || std::is_same<T, char>::value) return;  // an address, or a text
    if (servers::Several() && handles != nullptr) mCreated.push_back({handles, size});
  }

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
  /** The server refused this very call; the status can also be the one of an earlier, asynchronous call. */
  bool Failed() const { return mFrontend->GetExitCode() != 0; }
  bool HasResults() const { return !mResults.empty(); }

  /**
   * An array for a kernel. Where the GPU reaches all the memory of the host, programs can keep it wherever they want:
   * the backend puts a copy in the memory of the device, and the results come back before the call returns. The
   * extent, which may cost a request, is only needed if Placed() says that the address means nothing to the device.
   */
  bool Placed(const void *pointer);
  void Array(const void *pointer, const Extent &extent) { Stage(pointer, nullptr, extent); }
  void Array(void *pointer, const Extent &extent) { Stage(pointer, pointer, extent); }
  /** One that the function may only read: it is left alone if its content is still the same. */
  void Touched(void *pointer, const Extent &extent) { Stage(pointer, pointer, extent, true); }
  /**
   * The stream on which the function works, told by `stream` if it is needed. While a stream is being captured the
   * device cannot be awaited, and a captured function runs later, more than once: its arrays are then exchanged at
   * each launch, as those of the other nodes of the graph. Without this, arrays are refused during a capture.
   */
  using StreamOf = const void *(*)(const void *handle);
  void On(const void *handle, StreamOf stream, bool numbers_on_device = false) {
    Near(handle);
    mHandle = handle, mStreamOf = stream, mNumbersOnDevice = numbers_on_device;
  }
  /** A number for the function or, as the pointer mode of the handle can say, for the kernel. */
  void Number(void *pointer, size_t size);
  void Number(const void *pointer, size_t size);  // 0: of unknown type
  /** What a captured function also uses, such as the copies of an object. Without On() the call is refused. */
  void Include(const graph_memory::Links &links);
  /** The same, for a list of arrays, wherever it is. `extent` gives the one of each. */
  template <class T, class Each>
  void ArrayList(T *const *arrays, std::int64_t count, Each extent) {
    if (!PlacedList(reinterpret_cast<const void *const *>(arrays), count)) SendList(arrays, count, extent, true);
  }
  /** Here the function reads the list, and only the arrays are for the kernel. */
  template <class T, class Each>
  void HostList(T *const *arrays, std::int64_t count, Each extent) {
    if (arrays == nullptr) return Tag(common::PointerTag::Null);
    SendList(arrays, count, extent, false);
  }
  /**
   * Structures with addresses of arrays for the kernel. `each` passes these to Relocate(), with their extents. If the
   * function changes the structures, `result` is true; the addresses stay those of the program.
   */
  template <class T, class Each>
  void Structures(T *list, std::int64_t count, bool result, Each each) {
    if (!OnHost(list)) return Opaque(list);
    if (count < 0) count = 0;
    using Plain = typename std::remove_cv<T>::type;
    const size_t size = count * sizeof(T);
    if (!graph_memory::NoCapture()) {
      if (result) return Refuse(kCapturing);
      std::vector<char> content(reinterpret_cast<const char *>(list), reinterpret_cast<const char *>(list) + size);
      std::vector<std::pair<const void *, std::function<void()>>> found;
      mRelocated = &found;
      for (std::int64_t i = 0; i < count; i++) each(list[i], i);
      mRelocated = nullptr;
      for (const auto &array : found) {
        const std::uint64_t address = AddressOf(array.second);
        const auto offset = static_cast<const char *>(array.first) - reinterpret_cast<const char *>(list);
        memcpy(content.data() + offset, &address, sizeof(address));
      }
      return ShareList(list, std::move(content));
    }
    Tag(common::PointerTag::StagedStructures);
    Value<std::uint64_t>(size);
    Value<std::uint32_t>(common::kStagedSent | (result ? common::kStagedReturned : 0));
    if (size > 0) memcpy(mInput->AppendAligned(size, mShift), static_cast<const void *>(list), size);
    if (result) ExpectResult(const_cast<Plain *>(list), size, size, 1);
    std::vector<std::pair<const void *, std::function<void()>>> arrays;
    mRelocated = &arrays;
    for (std::int64_t i = 0; i < count; i++) each(list[i], i);
    mRelocated = nullptr;
    Value<std::uint64_t>(arrays.size());
    for (const auto &array : arrays) {
      Value<std::uint64_t>(static_cast<const char *>(array.first) - reinterpret_cast<const char *>(list));
      array.second();
      if (!result) continue;
      const void *address;
      memcpy(&address, array.first, sizeof(address));
      mKept.push_back({const_cast<void *>(array.first), address});
    }
  }
  /** A list, that the function reads, of lists of structures for the kernel. */
  template <class T, class Each>
  void StructuresList(T *const *lists, std::int64_t n, std::int64_t count, Each each) {
    if (lists == nullptr) return Tag(common::PointerTag::Null);
    Tag(common::PointerTag::StagedList);
    Value<std::uint32_t>(0);
    Value<std::uint64_t>(n);
    for (std::int64_t plane = 0; plane < n; plane++)
      Structures(lists[plane], count, false, [&](auto &item, std::int64_t i) { each(item, i, plane); });
  }
  template <class T>
  void Relocate(T *const &address, const Extent &extent) {
    T *const value = address;
    if (value == nullptr) return;
    mRelocated->push_back({&address, [this, value, extent] {
      if (!Placed(value)) Array(value, extent);
    }});
  }
  void RelocateWork(void *const &address, std::int64_t size) {
    void *const value = address;
    if (value == nullptr) return;
    mRelocated->push_back({&address, [this, value, size] {
      if (!Placed(value)) WorkArea(size);
    }});
  }
  /** An element of a list, wherever it is, that gives the size of something. */
  template <class T>
  T Item(const T *list, std::int64_t i) {
    T item{};
    if (list != nullptr && !Peek(&item, list + i, sizeof(item))) Refuse("a list that cannot be read");
    return item;
  }
  /** A work area for a kernel, of `size` bytes; negative if unknown. */
  void WorkArea(std::int64_t size);
  /**
   * Reads memory of the program, wherever it is, once the device has finished to write it. During a capture the device
   * cannot be awaited: what is in its memory is not read.
   */
  static bool Peek(void *target, const void *address, size_t size);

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
  void Symbol(const void *pointer) {
    Opaque(pointer);
    if (servers::Several()) mSymbols.push_back(pointer);  // loaded where the call goes, once it is known
  }
  /** Makes the module of a symbol available; before the call that names it. */
  static void NeedSymbol(const void *pointer) {
    if (!servers::Several() && SymbolHook() != nullptr && pointer != nullptr) SymbolHook()(pointer);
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
    if (!Placed(pointer)) Refuse(parameter);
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
  /** Sends the request of a large copy, and its content on the lanes. */
  void ByLanes(lanes::Turn &turn, char *host, size_t size, bool upload);
  /** Where the program reads it, and the device does not with the same address. */
  static bool OnHost(const void *pointer);
  /** True if the device can use the list, and the arrays, as they are. */
  bool PlacedList(const void *const *arrays, std::int64_t count);
  template <class T, class Each>
  void SendList(T *const *arrays, std::int64_t count, Each extent, bool for_kernel) {
    if (count < 0) count = 0;
    if (for_kernel && !graph_memory::NoCapture()) {
      std::vector<char> content(count * sizeof(std::uint64_t));
      for (std::int64_t i = 0; i < count; i++) {
        const std::uint64_t address = AddressOf([&] {
          if (!Placed(arrays[i])) Array(arrays[i], extent(i));
        });
        memcpy(content.data() + i * sizeof(address), &address, sizeof(address));
      }
      return ShareList(arrays, std::move(content));
    }
    Tag(common::PointerTag::StagedList);
    Value<std::uint32_t>(for_kernel);
    Value<std::uint64_t>(count);
    for (std::int64_t i = 0; i < count; i++)
      if (!Placed(arrays[i])) Array(arrays[i], extent(i));
  }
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
    size_t stride = 0, blocks = 1;
    bool unsure = false;  // perhaps only read
  };

  // See Servers.h.
  void Only(servers::Set set);
  void Belongs(const void *value);
  void BelongsAddress(const void *address);
  void OnDevice(int device, int &number);
  void LookInside(const void *structure, size_t size);
  template <class T>
  auto SetPlace(T &item, int) -> decltype(item.location, void()) {
    item.location = AtPlace(item.location);
  }
  template <class T>
  void SetPlace(T &item, long) {
    item = AtPlace(item);
  }
  /** Settles on a server before the request leaves. False if it cannot. */
  bool Choose();
  /** What the server returned becomes what the program sees. */
  void Adopt();

  /** Buffer for a request; preparing one may require others in the meantime. */
  static communicators::Buffer *Acquire(Frontend *frontend);
  static size_t &Depth();
  bool Exchange();
  void Tag(common::PointerTag tag) { Value(tag); }
  bool Direct(const void *pointer);
  /** The copy of Bulk(), once it is known which side is the host. */
  /** The next requests of the thread are no longer for the server of this one. For a call that outlives who made it. */
  void Leave() {
    if (mRouted) servers::Leave(mOuter);
    mRouted = false;
  }
  static std::unique_ptr<Call> Transfer(const void *target, const void *source, size_t size, bool upload, bool driver,
                                        bool per_thread, bool async, const void *stream, bool lanes);
  void Stage(const void *source, void *destination, Extent extent, bool unsure = false);
  /** The same during a capture; without an address of the program, a work area. */
  void Share(const void *source, std::int64_t start, size_t size, bool written, bool unsure);
  void ShareList(const void *list, std::vector<char> content);
  /** The address that `encode` would send. */
  template <class Encode>
  std::uint64_t AddressOf(Encode encode) {
    std::uint64_t address = 0;
    mAddress = &address;
    encode();
    mAddress = nullptr;
    return address;
  }
  static constexpr const char *kCapturing = "host memory during the capture of a stream";
  static constexpr size_t kDirectTransfer = 64 * 1024;
  static constexpr size_t kStringReserve = 1024;
  void AppendContent(const void *pointer, size_t size);
  void ExpectResult(void *pointer, size_t size, size_t width, size_t rows, size_t pitch = 0,
                    bool only_written = false) {
    mPending.push_back({pointer, size, width, rows, pitch, only_written});
    mResultSize += size + 16;  // alignment included
  }

  const NotCancelled mWhole;  // the first: also while the connection is opened
  /** Addresses of pinned memory, or of its copies, that this thread has sent: this call too, if the number changes. */
  static unsigned &Translations();
  const unsigned mTranslations = Translations();
  const char *mRoutine;
  const char *mFunction;
  Frontend *mFrontend;
  communicators::Buffer *mInput;
  size_t mShift = 0;  // bytes in mExternals
  std::vector<Frontend::External> mExternals;
  std::vector<Pending> mPending;
  std::vector<std::pair<const void *, std::function<void()>>> *mRelocated = nullptr;
  std::vector<std::pair<void *, const void *>> mKept;  // addresses of the program in structures that come back
  struct Staged {
    void *destination;
    std::uint64_t address;
    size_t size;
  };
  std::vector<Staged> mResults;
  const void *mHandle = nullptr;
  StreamOf mStreamOf = nullptr;
  bool mNumbersOnDevice = false;
  std::uint64_t *mAddress = nullptr;  // see AddressOf()
  const void *mStream = nullptr;
  enum { kNotAsked, kNotCaptured, kCaptured } mCapture = kNotAsked;
  unsigned long long mCaptureId = 0;
  graph_memory::Links mShared;  // of a function that runs now, although another stream is being captured
  const void *mUnplaced = nullptr;  // the last address that Placed() refused
  servers::Set mServers = servers::kAll;  // that the arguments admit
  int mOuter = -1;
  bool mRouted = false;
  std::vector<int *> mDevices, mPlans;
  std::vector<const void *> mSymbols;
  std::vector<std::pair<const void *, size_t>> mCreated;
  std::uint64_t mResultSize = 0;
  bool mRefused = false;
  bool mDone = false;
};

/** The stream of the handles of the libraries, see Call::On(). */
namespace streams {
const void *Itself(const void *stream);
const void *Blas(const void *handle);
const void *Sparse(const void *handle);
const void *SolverDense(const void *handle);
const void *SolverSparse(const void *handle);
const void *Npp(const void *);
}  // namespace streams
/** Whether the numbers given by address to the functions of a handle are for the kernels. */
void PointerMode(const void *handle, bool device);
bool NumbersOnDevice(const void *handle);

/** Records device memory of unknown extent, after asking the backend. */
void AdoptDeviceMemory(const void *address);
/**
 * Allocates device memory with `allocate`, which returns a status, and records it. An allocation at addresses that
 * this process uses for memory of its own is kept while another is asked for, then given back with `release`: the
 * program must never see an address that is both.
 */
int AllocateDevice(void **pointer, size_t size, const std::function<int(void **)> &allocate,
                   const std::function<void(void *)> &release);
/** A variable shared with the device that belongs to code loaded by the program. */
void AdoptManagedMemory(void *address, size_t size);
/**
 * Memory that the program releases. It is forgotten before the server releases it: afterwards another thread can
 * receive the same address, or ask for a page that contains it.
 */
class ReleasedMemory {
 public:
  explicit ReleasedMemory(const void *address);
  /** The server refused to release it. */
  void Restore();

 private:
  AddressSpace::Range mRange{};
    bool mKnown = false;
};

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
/** Size of a number; 0 if its type is not known. */
template <class T>
constexpr size_t NumberSize(const T *) {
  return sizeof(T);
}
constexpr size_t NumberSize(const void *) { return 0; }
inline std::int64_t Long(std::int64_t value) { return value; }  // products of sizes may not fit in an int
inline std::int64_t Least(std::int64_t a, std::int64_t b) { return a < b ? a : b; }
inline std::int64_t Most(std::int64_t a, std::int64_t b) { return a < b ? b : a; }
/** n elements, one after another. */
inline Extent Line(std::int64_t n, size_t element) {
  Extent e;
  e.known = n != kUnknown;
  if (n > 0) e.width = n * element, e.rows = 1;
  return e;
}
/** n elements, `increment` elements apart in either direction: the address is the one of the lowest. */
inline Extent Vector(std::int64_t n, std::int64_t increment, size_t element) {
  Extent e;
  if (n > 0) e.width = element, e.rows = n, e.pitch = (increment < 0 ? -increment : increment) * element;
  if (increment == 0 && n > 0) e.rows = 1;
  return e;
}
/** Columns of `rows` elements. With a leading dimension too small the function fails, and nothing is sent. */
inline Extent Grid(std::int64_t rows, std::int64_t columns, std::int64_t ld, size_t element) {
  Extent e;
  e.known = rows != kUnknown && columns != kUnknown;
  if (rows > 0 && columns > 0 && ld >= rows) e.width = rows * element, e.rows = columns, e.pitch = ld * element;
  return e;
}
/** A triangle without the other half of the matrix. */
inline Extent Packed(std::int64_t n, size_t element) { return Line(n > 0 ? n * (n + 1) / 2 : 0, element); }
/** `count` of them, `stride` elements apart. */
inline Extent Repeated(Extent e, std::int64_t stride, std::int64_t count, size_t element) {
  e.blocks = count > 0 ? count : 0;
  e.stride = stride > 0 ? stride * element : 0;
  return e;
}
/** Rows of an image; the step is in bytes. */
inline Extent Image(std::int64_t step, std::int64_t width, std::int64_t height, size_t element) {
  Extent e;
  if (width > 0 && height > 0 && step > 0) e.width = width * element, e.rows = height, e.pitch = step;
  return e;
}
/**
 * Pixels of an image, `channels` elements each, that start x columns and y rows after the address that the function
 * receives: filters read before it. With one channel selected, the address is the one of its first element.
 */
inline Extent Region(std::int64_t step, std::int64_t x, std::int64_t y, std::int64_t width, std::int64_t height,
                     std::int64_t channels, size_t element, bool selected = false) {
  Extent e = Image(step, selected ? (width - 1) * channels + 1 : width * channels, height, element);
  if (e.width > 0) e.start = y * step + x * channels * static_cast<std::int64_t>(element);
  return e;
}
/** How far the filters of NPP reach on each side, for a NppiMaskSize. */
inline std::int64_t MaskRadius(int size) {
  switch (size) {
    case 0: case 100: case 200: return 1;
    case 1: case 101: case 201: return 2;
    default: return size >= 400 && size <= 800 ? size / 100 - 1 : 0;  // from 7 x 7 to 15 x 15
  }
}
/** Size of a NppDataType, and number of elements of a NppiChannels. */
size_t NppTypeSize(int type);
inline std::int64_t NppChannels(int channels) {
    return channels == 4 ? 4 : channels >= 0 && channels < 4 ? channels + 1 : 0;
}
/** The first BLAS has characters where the second has enumerations, that start from these values. */
template <class T>
bool Normal(T operation) {
  return std::is_same<T, char>::value ? operation == T('N') || operation == T('n') : operation == T(0);
}
template <class T>
bool Left(T side) {
  return std::is_same<T, char>::value ? side == T('L') || side == T('l') : side == T(0);
}
/** Non-zeros of a compressed matrix, from the offsets of its rows, which a previous call may have computed. */
std::int64_t Entries(const int *offsets, std::int64_t rows);
/** The sum of n numbers. */
std::int64_t Total(const int *counts, std::int64_t n);
/** Arrays in groups of different size: the group of the i-th. */
template <class T>
std::int64_t GroupOf(const T *sizes, std::int64_t i) {
  std::int64_t group = 0;
  for (; i >= sizes[group]; group++) i -= sizes[group];
  return group;
}
template <class T>
std::int64_t Sum(const T *values, std::int64_t n) {
  std::int64_t sum = 0;
  for (std::int64_t i = 0; i < n; i++) sum += values[i];
  return sum;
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
