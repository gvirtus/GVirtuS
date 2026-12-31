/** Transforms on several devices, see the client side. */
#include <cufftXt.h>
#include <gvirtus/backend/Arguments.h>

using gvirtus::backend::Arguments;
using gvirtus::backend::TableHandler;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Result;

#define ROUTINE(name) std::shared_ptr<Result> name(Buffer &input)

namespace {
/** A descriptor of this process and its copy in the client, updated in both directions. */
struct Descriptor {
    cudaLibXtDesc *original;
    int *format;
    cudaXtDesc *copy;

    explicit Descriptor(Arguments &a)
        : original(reinterpret_cast<cudaLibXtDesc *>(a.Value<std::uint64_t>())), format(a.Pointer<int *>()),
          copy(a.Pointer<cudaXtDesc *>()) {
        original->subFormat = *format;
        // The program may exchange the parts of two descriptors; the state is of the library.
        void *state = original->descriptor->cudaXtState;
        *original->descriptor = *copy;
        original->descriptor->cudaXtState = state;
    }
    void Update() const {
        *format = original->subFormat;
        *copy = *original->descriptor;
    }
};

ROUTINE(gvirtusXtAllocate) {
    Arguments a(input);
    const auto plan = a.Value<cufftHandle>();
    const auto format = static_cast<cufftXtSubFormat>(a.Value<int>());
    auto *address = a.Pointer<std::uint64_t *>();
    auto *library = a.Pointer<cudaLibXtDesc *>();
    auto *data = a.Pointer<cudaXtDesc *>();
    cudaLibXtDesc *descriptor = nullptr;
    const cufftResult result = cufftXtMalloc(plan, &descriptor, format);
    if (result == CUFFT_SUCCESS) {
        *address = reinterpret_cast<std::uint64_t>(descriptor);
        *library = *descriptor;
        *data = *descriptor->descriptor;
    }
    return a.Finish(result);
}

ROUTINE(gvirtusXtFree) {
    Arguments a(input);
    return a.Finish(cufftXtFree(reinterpret_cast<cudaLibXtDesc *>(a.Value<std::uint64_t>())));
}

ROUTINE(gvirtusXtCopy) {
    Arguments a(input);
    const auto plan = a.Value<cufftHandle>();
    const auto type = static_cast<cufftXtCopyType>(a.Value<int>());
    const Descriptor first(a);
    cufftResult result;
    if (type == CUFFT_COPY_DEVICE_TO_DEVICE) {
        const Descriptor second(a);
        result = cufftXtMemcpy(plan, first.original, second.original, type);
        second.Update();
    } else {
        void *host = a.Pointer<void *>();
        result = type == CUFFT_COPY_HOST_TO_DEVICE ? cufftXtMemcpy(plan, first.original, host, type)
                                                   : cufftXtMemcpy(plan, host, first.original, type);
    }
    first.Update();
    return a.Finish(result);
}

ROUTINE(gvirtusXtExecute) {
    Arguments a(input);
    const int kind = a.Value<int>();
    const auto plan = a.Value<cufftHandle>();
    const int direction = a.Value<int>();
    const Descriptor source(a), target(a);
    cudaLibXtDesc *in = source.original, *out = target.original;
    cufftResult result;
    switch (kind) {
        case 0: result = cufftXtExecDescriptorC2C(plan, in, out, direction); break;
        case 1: result = cufftXtExecDescriptorR2C(plan, in, out); break;
        case 2: result = cufftXtExecDescriptorC2R(plan, in, out); break;
        case 3: result = cufftXtExecDescriptorZ2Z(plan, in, out, direction); break;
        case 4: result = cufftXtExecDescriptorD2Z(plan, in, out); break;
        case 5: result = cufftXtExecDescriptorZ2D(plan, in, out); break;
        default: result = cufftXtExecDescriptor(plan, in, out, direction);
    }
    source.Update();
    target.Update();
    return a.Finish(result);
}
}  // namespace

void gvirtus_register_overrides(TableHandler::Table &table) {
    table["gvirtusXtAllocate"] = gvirtusXtAllocate;
    table["gvirtusXtFree"] = gvirtusXtFree;
    table["gvirtusXtCopy"] = gvirtusXtCopy;
    table["gvirtusXtExecute"] = gvirtusXtExecute;
}
