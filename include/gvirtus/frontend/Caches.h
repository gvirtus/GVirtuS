#pragma once

/**
 * Answers that the client keeps, because frameworks ask for them around every call and they change only through
 * functions that the client sees. Each would otherwise cost a round trip: PyTorch asks for the state of the
 * primary context about three times for each kernel it launches, and sets the math mode of cuBLAS around each
 * product. The state is in the frontend library, shared by the clients of all the CUDA libraries.
 */
namespace gvirtus::frontend::caches {
/**
 * The flags of the primary context of a device, as cuDevicePrimaryCtxGetState gives them, if that context is
 * known to be active. An inactive one is never remembered: any call of the runtime may activate it.
 */
bool ActivePrimaryContext(int device, unsigned *flags);
void RememberActivePrimaryContext(int device, unsigned flags);
/** After a call that may deactivate a primary context or change its flags. */
void ForgetPrimaryContexts();

/** The math mode of a handle of cuBLAS, if known. */
bool MathMode(const void *handle, int *mode);
/** A mode set, or read, on a handle. It is remembered as accepted by that handle. */
void RememberMathMode(const void *handle, int mode);
/** The handle accepted this mode once: setting it again cannot fail, and needs no answer. */
bool AcceptedMathMode(const void *handle, int mode);
/** The handle is destroyed: its address may be given to another. */
void ForgetHandle(const void *handle);
}  // namespace gvirtus::frontend::caches
