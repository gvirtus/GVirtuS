/**
 * Questions that programs repeat, of which the client remembers the answers: attributes of devices and of addresses,
 * the stack of contexts and their flags. Each is asked several times, and again after what may change the answer.
 * The output has no addresses, and must be the native one. Build: g++ remembered_answers.cpp -lcuda
 */
#include <cuda.h>

#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static void show(const char *what, CUresult error, long value = 0) { printf("%s: %d %ld\n", what, error, value); }

static void attributes(const char *what, CUdeviceptr p, CUdeviceptr base, CUcontext own) {
    for (int round = 0; round < 2; round++) {
        unsigned type = 0xffffffff, managed = 0xffffffff;
        int device = -7;
        CUcontext context = nullptr;
        size_t size = 0;
        CUdeviceptr start = 0;
        printf("%s, round %d\n", what, round);
        CUresult e = cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p);
        show(" type", e, type);
        e = cuPointerGetAttribute(&managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, p);
        show(" managed, all the bytes", e, managed);
        e = cuPointerGetAttribute(&device, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, p);
        show(" device", e, device);
        e = cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, p);
        show(" own context", e, context == own);
        e = cuPointerGetAttribute(&size, CU_POINTER_ATTRIBUTE_RANGE_SIZE, p);
        show(" size", e, static_cast<long>(size));
        e = cuPointerGetAttribute(&start, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, p);
        show(" start", e, start == base);
        CUdeviceptr self = 0;
        e = cuPointerGetAttribute(&self, CU_POINTER_ATTRIBUTE_DEVICE_POINTER, p);
        show(" itself", e, self == p);
        type = 0xffffffff, managed = 0xffffffff, context = nullptr;
        CUpointer_attribute names[] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_IS_MANAGED,
                                       CU_POINTER_ATTRIBUTE_CONTEXT};
        void *values[] = {&type, &managed, &context};
        e = cuPointerGetAttributes(3, names, values, p);
        show(" together: type", e, type);
        show(" together: managed", e, managed & 0xff);
        show(" together: context", e, context == own);
        start = 0, size = 0;
        e = cuMemGetAddressRange(&start, &size, p);
        show(" range", e, e == CUDA_SUCCESS && start == base ? static_cast<long>(size) : -1);
        size = 0;
        e = cuMemGetAddressRange(nullptr, &size, p);
        show(" size alone", e, static_cast<long>(size));
        CUmemGenericAllocationHandle handle = 0;
        show(" handle", cuMemRetainAllocationHandle(&handle, reinterpret_cast<void *>(p)));
    }
}

static void stack(const char *what, CUcontext a, CUcontext b) {
    const auto name = [&](CUcontext c) { return c == nullptr ? 0L : c == a ? 1L : c == b ? 2L : 3L; };
    const auto current = [&] {
        CUcontext c = nullptr;
        const CUresult e = cuCtxGetCurrent(&c);
        show(" current", e, name(c));
    };
    const auto pop = [&] {
        CUcontext c = nullptr;
        const CUresult e = cuCtxPopCurrent(&c);
        show(" pop", e, name(c));
    };
    puts(what);
    for (int round = 0; round < 3; round++) {
        show(" push a", cuCtxPushCurrent(a)), current();
        show(" push b", cuCtxPushCurrent(b)), current();
        show(" push b", cuCtxPushCurrent(b)), pop(), current();
        show(" set a", cuCtxSetCurrent(a)), current();
        pop(), current(), pop(), current();
    }
    for (int i = 0; i < 12; i++) cuCtxPushCurrent(i % 3 == 0 ? a : b);  // more than the client follows
    for (int i = 0; i < 12; i++) pop();
    current();
    show(" push none", cuCtxPushCurrent(nullptr)), current();
    show(" pop without a place for it", cuCtxPopCurrent(nullptr)), current();
}

int main() {
    CUdevice device;
    CUcontext first, second;
    show("init", cuInit(0));
    show("device", cuDeviceGet(&device, 0));
    for (const auto attribute : {CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE,
                                 CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, static_cast<CUdevice_attribute>(99999)})
        for (int round = 0; round < 3; round++) {
            int value = -5;
            const CUresult e = cuDeviceGetAttribute(&value, attribute, device);
            show("attribute", e, value);
        }
    int value = -5;
    const CUresult missing = cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 77);
    show("attribute of no device", missing, value);
    show("create", cuCtxCreate(&first, 0, device));
    show("create", cuCtxCreate(&second, 0, device));
    cuCtxSetCurrent(nullptr);
    stack("the stack", first, second);
    std::thread(stack, "the stack of another thread", first, second).join();

    cuCtxSetCurrent(first);
    for (const unsigned flags : {CU_CTX_SCHED_YIELD, CU_CTX_SCHED_YIELD, CU_CTX_SCHED_SPIN, CU_CTX_SCHED_SPIN}) {
        show("set flags", cuCtxSetFlags(flags));
        unsigned now = 0;
        const CUresult e = cuCtxGetFlags(&now);
        show("flags", e, now & CU_CTX_SCHED_MASK);
    }

    // The driver gives the same address again, to blocks of another size.
    for (const size_t size : {size_t{3} << 20, size_t{2} << 20, size_t{5000}}) {
        CUdeviceptr p = 0;
        show("allocate", cuMemAlloc(&p, size), static_cast<long>(size));
        attributes("block", p + 100, p, first);
        show("free", cuMemFree(p));
        unsigned type = 0;
        show("type after free", cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p), type);
    }
    // A block that goes with its context.
    CUdeviceptr p = 0;
    cuCtxSetCurrent(second);
    show("allocate", cuMemAlloc(&p, 4 << 20));
    attributes("block of the second", p, p, second);
    show("destroy", cuCtxDestroy(second));
    unsigned type = 0;
    show("type after the context", cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p), type);
    size_t size = 0;
    const CUresult gone = cuMemGetAddressRange(nullptr, &size, p);
    show("range after the context", gone);

    // The primary context, released and retained again.
    for (int round = 0; round < 2; round++) {
        CUcontext primary = nullptr;
        show("retain", cuDevicePrimaryCtxRetain(&primary, device));
        show("push", cuCtxPushCurrent(primary));
        show("allocate", cuMemAlloc(&p, 1 << 20));
        attributes("block of the primary", p + 1, p, primary);
        show("pop", cuCtxPopCurrent(nullptr));
        show("release", cuDevicePrimaryCtxRelease(device));
        type = 0;
        show("type after the release", cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p), type);
    }
    puts("end");
}
