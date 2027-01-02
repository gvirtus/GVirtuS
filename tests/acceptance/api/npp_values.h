/** Values for the parameters of NPP. */
#pragma once
#include <npp.h>

#include "runtime.h"

namespace api {
template <>
struct Fillers<Npp8uc, false> {
    static Npp8uc make(size_t i, Fill f) {
        return {Fillers<Npp8u>::make(2 * i, f), Fillers<Npp8u>::make(2 * i + 1, f)};
    }
};
#define COMPLEX(C, R)                                                                                            \
    template <>                                                                                                  \
    struct Fillers<C, false> {                                                                                   \
        static C make(size_t i, Fill f) { return {Fillers<R>::make(2 * i, f), Fillers<R>::make(2 * i + 1, f)}; } \
    }
COMPLEX(Npp16uc, Npp16u);
COMPLEX(Npp16sc, Npp16s);
COMPLEX(Npp32uc, Npp32u);
COMPLEX(Npp32sc, Npp32s);
COMPLEX(Npp32fc, Npp32f);
COMPLEX(Npp64sc, Npp64s);
COMPLEX(Npp64fc, Npp64f);
#undef COMPLEX
template <>
struct Fillers<Npp16f, false> {
    static Npp16f make(size_t i, Fill) {
        Npp16f h;
        const short v = static_cast<short>((i % 3 ? 0 : 0x8000) + 0x3c00 + i * 37 % 0x1400);
        memcpy(&h, &v, 2);
        return h;
    }
};

// Numbers, complex numbers, and points made of two coordinates.
template <class T>
auto complex(T& t, double v, int) -> decltype(t.re, void()) {
    t.re = static_cast<decltype(t.re)>(v), t.im = static_cast<decltype(t.im)>(1);
}
template <class T>
void complex(T& t, double v, long) {
    const float f[2] = {static_cast<float>(v), 0.5f};
    const double d[2] = {v, 0.5};
    memcpy(&t, sizeof(T) == sizeof(d) ? static_cast<const void*>(d) : f,
           sizeof(T) == sizeof(d)  ? sizeof(d)
           : sizeof(T) < sizeof(f) ? sizeof(T)
                                   : sizeof(f));
}
template <class T, bool = std::is_arithmetic<T>::value>
struct Scalar {
    static T make(double v) {
        T t{};
        complex(t, v, 0);
        return t;
    }
};
template <class T>
struct Scalar<T, true> {
    static T make(double v) { return static_cast<T>(v); }
};

inline NppStreamContext context() {
    static const NppStreamContext value = [] {
        NppStreamContext c{};
        c.hStream = nullptr;
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, device);
        c.nCudaDeviceId = device, c.nMultiProcessorCount = p.multiProcessorCount;
        c.nMaxThreadsPerMultiProcessor = p.maxThreadsPerMultiProcessor, c.nSharedMemPerBlock = p.sharedMemPerBlock;
        c.nCudaDevAttrComputeCapabilityMajor = p.major, c.nCudaDevAttrComputeCapabilityMinor = p.minor;
        return c;
    }();
    return value;
}

// Lists of images in device memory: two images each.
inline NppiImageDescriptor* list(Memory& m, NppiImageDescriptor*) {
    std::vector<NppiImageDescriptor> v(2);
    for (auto& d : v) d.pData = m.Mine(m.Device<Npp8u>()), d.nStep = kStep, d.oSize = {32, 32};
    return m.Device(v, false);
}
inline NppiBufferDescriptor* list(Memory& m, NppiBufferDescriptor*) {
    std::vector<NppiBufferDescriptor> v(2);
    for (int i = 0; i < 2; i++) v[i].pData = m.Mine(static_cast<char*>(m.Scratch()) + (i << 24)), v[i].nBufferSize = 1 << 24;
    return m.Device(v, false);
}
template <class T>
void images(Memory& m, T& d) {
    d.pSrc = m.Mine(m.Device<Npp8u>()), d.nSrcStep = kStep, d.pDst = m.Mine(m.Device<Npp8u>()), d.nDstStep = kStep;
}
inline NppiResizeBatchCXR* list(Memory& m, NppiResizeBatchCXR*) {
    std::vector<NppiResizeBatchCXR> v(2);
    for (auto& d : v) images(m, d);
    return m.Device(v, false);
}
inline NppiMirrorBatchCXR* list(Memory& m, NppiMirrorBatchCXR*) {
    std::vector<NppiMirrorBatchCXR> v(2);
    for (auto& d : v) images(m, d);
    return m.Device(v, false);
}
inline NppiColorTwistBatchCXR* list(Memory& m, NppiColorTwistBatchCXR*) {
    std::vector<NppiColorTwistBatchCXR> v(2);
    for (auto& d : v) {
        images(m, d);
        d.pTwist = m.Mine(m.Device(std::vector<Npp32f>{.5f, .1f, .1f, 1, .1f, .5f, .1f, 1, .1f, .1f, .5f, 1, 0, 0, 0, 1, 2, 3, 4, 5}));
    }
    return m.Device(v, false);
}
inline NppiWarpAffineBatchCXR* list(Memory& m, NppiWarpAffineBatchCXR*) {
    std::vector<NppiWarpAffineBatchCXR> v(2);
    for (auto& d : v) images(m, d), d.pCoeffs = m.Mine(m.Device(std::vector<Npp64f>{1, .1, 1, .05, 1, 2}));
    NppiWarpAffineBatchCXR* batch = m.Mine(m.Device(v, false));
    using Init = NppStatus (*)(NppiWarpAffineBatchCXR*, unsigned int, NppStreamContext);
    static const auto init = reinterpret_cast<Init>(dlsym(RTLD_DEFAULT, "nppiWarpAffineBatchInit_Ctx"));
    if (init != nullptr) init(batch, 2, context());
    return batch;
}
inline NppiWarpPerspectiveBatchCXR* list(Memory& m, NppiWarpPerspectiveBatchCXR*) {
    std::vector<NppiWarpPerspectiveBatchCXR> v(2);
    for (auto& d : v) images(m, d), d.pCoeffs = m.Mine(m.Device(std::vector<Npp64f>{1, .1, 1, .05, 1, 2, .001, .001, 1}));
    NppiWarpPerspectiveBatchCXR* batch = m.Mine(m.Device(v, false));
    using Init = NppStatus (*)(NppiWarpPerspectiveBatchCXR*, unsigned int, NppStreamContext);
    static const auto init = reinterpret_cast<Init>(dlsym(RTLD_DEFAULT, "nppiWarpPerspectiveBatchInit_Ctx"));
    if (init != nullptr) init(batch, 2, context());
    return batch;
}
inline NppiResizeBatchROI_Advanced* list(Memory& m, NppiResizeBatchROI_Advanced*) {
    std::vector<NppiResizeBatchROI_Advanced> v(2);
    for (auto& d : v) d.oSrcRectROI = {0, 0, 32, 32}, d.oDstRectROI = {0, 0, 24, 24};
    return m.Device(v);
}
inline NppiHOGConfig hog() {
    NppiHOGConfig c{};
    c.cellSize = 8, c.histogramBlockSize = 16, c.nHistogramBins = 9, c.detectionWindowSize = {32, 32};
    return c;
}
}  // namespace api
