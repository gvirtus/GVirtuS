#pragma once
#include <cusolverDn.h>
#include <cusolverMg.h>
#include <cusolverRf.h>
#include <cusolverSp.h>
#include <cusolverSp_LOWLEVEL_PREVIEW.h>

#include "sequence.h"
namespace api {
template <class T>
void make(Env&, cusolverDnHandle_t* h, const std::string&) {
    static const cusolverDnHandle_t shared = [] {
        cusolverDnHandle_t s;
        cusolverDnCreate(&s);
        return s;
    }();
    *h = shared;
}
template <class T>
void make(Env&, cusolverSpHandle_t* h, const std::string&) {
    static const cusolverSpHandle_t shared = [] {
        cusolverSpHandle_t s;
        cusolverSpCreate(&s);
        return s;
    }();
    *h = shared;
}
MAKE(cusolverRfHandle_t, cusolverRfCreate)
MAKE(cusolverMgHandle_t, cusolverMgCreate)
MAKE(cusolverDnParams_t, cusolverDnCreateParams)
MAKE(cusolverDnIRSParams_t, cusolverDnIRSParamsCreate)
MAKE(cusolverDnIRSInfos_t, cusolverDnIRSInfosCreate)
MAKE(syevjInfo_t, cusolverDnCreateSyevjInfo)
MAKE(gesvdjInfo_t, cusolverDnCreateGesvdjInfo)
MAKE(csrqrInfo_t, cusolverSpCreateCsrqrInfo)
MAKE(csrqrInfoHost_t, cusolverSpCreateCsrqrInfoHost)
MAKE(csrluInfoHost_t, cusolverSpCreateCsrluInfoHost)
MAKE(csrcholInfo_t, cusolverSpCreateCsrcholInfo)
MAKE(csrcholInfoHost_t, cusolverSpCreateCsrcholInfoHost)
template <class T>
void make(Env&, void** g, const std::string&) {
    *g = nullptr;
}  // grids and descriptors of cusolverMg
}  // namespace api
