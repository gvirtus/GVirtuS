#pragma once

#include <cstddef>
#include <cstdint>

/**
 * Answers that the client keeps, because frameworks ask for them around every call and they change only through
 * functions that the client sees. Each would otherwise cost a round trip: PyTorch asks for the state of the
 * primary context about three times for each kernel it launches, and sets the math mode of cuBLAS around each
 * product. The runtime of OpenACC asks for an attribute of the device before each kernel, and UCX, under MPI, asks
 * what an address is before each message. The state is in the frontend library, shared by the clients of all the CUDA
 * libraries.
 */
namespace gvirtus::frontend::caches {
/**
 * The flags of the primary context of a device, as cuDevicePrimaryCtxGetState gives them, if that context is
 * known to be active. An inactive one is never remembered: any call of the runtime may activate it.
 */
bool ActivePrimaryContext(int device, unsigned *flags);
void RememberActivePrimaryContext(int device, unsigned flags);
/** After a call that may deactivate a primary context or change its flags. Those of all contexts are forgotten. */
void ForgetPrimaryContexts();

/** An attribute of a device, which never changes. The mode of computation does, from outside: it is never kept. */
bool DeviceAttribute(int device, int attribute, int *value);
void RememberDeviceAttribute(int device, int attribute, int value);

/**
 * What the driver said of a block of device memory, AddressSpace::Range::id. Attributes have their own numbers. An
 * answer is made of at most 16 bytes, of which the driver wrote those in `written`: the others are left as they are.
 */
enum { kAddressRange = -1, kNotMapped = -2 };
struct Answer {
    unsigned char bytes[16];
    unsigned written;
    void Give(void *data) const;
};
bool AboutBlock(std::uint64_t block, int question, Answer *answer);
/** `moment`: that of Moment() before the driver was asked. If something was released since, nothing is kept. */
void RememberAboutBlock(std::uint64_t block, int question, const Answer &answer, std::uint64_t moment);
std::uint64_t Moment();

/** This context has been the current one of a thread: it can be again, and that needs no answer. */
bool GoodContext(const void *context);
void RememberContext(const void *context, std::uint64_t moment);
/** The flags of a context, if this process set them. */
bool ContextFlags(const void *context, unsigned *flags);
void RememberContextFlags(const void *context, unsigned flags, std::uint64_t moment);
/** After a call that may end a context, and with it its memory: nothing is known of blocks and contexts. */
void ForgetContexts();

/** The math mode of a handle of cuBLAS, if known. */
bool MathMode(const void *handle, int *mode);
/** A mode set, or read, on a handle. It is remembered as accepted by that handle. */
void RememberMathMode(const void *handle, int mode);
/** The handle accepted this mode once: setting it again cannot fail, and needs no answer. */
bool AcceptedMathMode(const void *handle, int mode);
/** The handle is destroyed: its address may be given to another. */
void ForgetHandle(const void *handle);
}  // namespace gvirtus::frontend::caches
