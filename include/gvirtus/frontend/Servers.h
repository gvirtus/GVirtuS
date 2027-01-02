/**
 * Programs whose devices belong to more than one server.
 *
 * The server of the configuration can expose GPUs of other machines, which have servers of their own. The client opens
 * a session with each server that it needs, and talks to it directly. Every request goes to one of them: the one that
 * owns the handles and the device memory among its arguments or, if there are none, that of the device that the thread
 * has selected. What belongs to two servers at once is refused, except for copies, which pass through the client.
 *
 * With one server, the usual case, all this is one test of a flag.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace gvirtus::frontend::servers {
constexpr int kLimit = 32;  // as common::kServersLimit: a set of servers is a word
using Set = std::uint32_t;
constexpr Set kAll = ~Set{0};

/** Where a server listens. Empty for the one of the configuration. */
struct Place {
    std::string suite, protocol, address, port;
};
/** What the first server answers: servers after itself, and for each device its server and its number there. */
void Configure(std::vector<Place> others, std::vector<std::pair<int, int>> devices);
const Place &PlaceOf(int server);
/** Number of servers, the first included. */
int Number();

extern std::atomic<bool> several;
/** False as long as the first server was not asked: nothing belongs to anybody before. */
inline bool Several() { return several.load(std::memory_order_acquire); }
/** The same, after asking if necessary. */
bool Discover();

/** The server for a request whose arguments do not tell. */
int Current();
/** Changes the server of the selected device, for this thread. */
void Select(int server);

/** What a function that changes the current context does to the selected device; called while its Call exists. */
inline void Follow() {
    if (Several()) Select(Current());
}
void Pushed();
void Popped();

/** Meanwhile the requests of this thread go to a server, unless their arguments tell otherwise. Nothing if negative. */
class Scope {
 public:
    explicit Scope(int server);
    ~Scope();
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

 private:
    int mPrevious;
};
/** The same without an object. Returns what to give back to Leave(). */
int Enter(int server);
void Leave(int previous);

/** The server of an address of a device, or of a handle; -1 if nothing is known. */
int Of(const void *value);

// Devices -------------------------------------------------------------------------------------------------------------
size_t Devices();
/** Server of a device of the program, and its number there. False if there is no such device. */
bool Locate(int device, int &server, int &number);
/** The inverse; -1 if the program does not see that device. */
int Global(int server, int number);
inline void GlobalHere(int *device) {
    if (Several() && device != nullptr && *device >= 0) *device = Global(Current(), *device);
}
inline void GlobalHere(unsigned *device) { GlobalHere(reinterpret_cast<int *>(device)); }
/** The same for a place, if it is a device. */
template <class T>
void GlobalPlace(T *location) {
    if (Several() && location != nullptr && static_cast<int>(location->type) == 1) GlobalHere(&location->id);
}
/** The same for the value of an attribute of a range of memory: some are devices. */
void GlobalAttribute(void *value, size_t size, int attribute);
/** The devices have different servers, hence nothing between them. */
bool DifferentServers(int device, int other);
inline bool Elsewhere(int device) {
    int server, number;
    return Several() && Locate(device, server, number) && server != Current();
}
inline bool Elsewhere(const void *handle) { return Several() && Of(handle) >= 0 && Of(handle) != Current(); }
/** An event of a server and a stream, perhaps a default one, of another. */
bool ApartFromStream(const void *stream, const void *event);

/** After a successful cudaGetDeviceCount(). */
template <class T>
void Total(T *count) {
    if (count != nullptr && Discover()) *count = static_cast<T>(Devices());
}

/** On each server that has devices, until one fails. */
int Everywhere(const std::function<int()> &call);
/** On the only one of them that knows the answer: a name that more than one knows is refused with `ambiguous`. */
int Search(const std::function<int()> &call, int ambiguous);

// Owners --------------------------------------------------------------------------------------------------------------
/** A handle that the current server has just created. */
void Own(const void *handle);
/** The servers that created a handle with this value; kAll if none did. */
Set Owners(const void *handle);
int OfAddress(const void *address);
/** True if both are known and no server has both. */
bool Apart(const void *a, const void *b);
/**
 * A copy for a stream of a server, of memory of another, as when a library uses a stream of the first device for
 * everything. Who copies then waits for the stream, and goes on without it: the order is the same.
 */
bool ApartFromCopy(const void *stream, const void *target, const void *source);
inline bool Many(Set set) { return (set & (set - 1)) != 0; }
int Only(Set set);

/** Calls `each` with every server that this process has talked to, as the current one. */
void ForEach(const std::function<void()> &each);
void Used(int server);

// Copies from a server to another
// --------------------------------------------------------------------------------------
/** Rows of `width` bytes: between two servers there are no others. A plain copy has one row. */
struct Rows {
    size_t width, count, target_pitch, source_pitch;
};
/** True if the two addresses are memory of devices of different servers. */
bool Between(const void *target, const void *source);
/**
 * Copies through the client, which receives a part while it sends the previous one. Returns when the source can be
 * reused. `everything`: first waits for all the work of the two devices, as the functions without a stream do.
 * Returns an error of the runtime or 0.
 */
int Copy(void *target, const void *source, const Rows &rows, bool everything);
/** The same for boxes, whose slices are `target_slice` and `source_slice` bytes apart. */
int Copy(void *target, const void *source, const Rows &rows, size_t slices, size_t target_slice, size_t source_slice,
         bool everything);
}  // namespace gvirtus::frontend::servers
