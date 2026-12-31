#pragma once
#include "sequence.h"
namespace api {
#if CUSPARSE_VERSION < 13000
MAKE(csric02Info_t, cusparseCreateCsric02Info)
MAKE(bsric02Info_t, cusparseCreateBsric02Info)
MAKE(csrilu02Info_t, cusparseCreateCsrilu02Info)
MAKE(bsrilu02Info_t, cusparseCreateBsrilu02Info)
MAKE(bsrsv2Info_t, cusparseCreateBsrsv2Info)
MAKE(bsrsm2Info_t, cusparseCreateBsrsm2Info)
MAKE(csru2csrInfo_t, cusparseCreateCsru2csrInfo)
MAKE(cusparseColorInfo_t, cusparseCreateColorInfo)
MAKE(pruneInfo_t, cusparseCreatePruneInfo)
#endif
MAKE(cusparseSpSVDescr_t, cusparseSpSV_createDescr)
MAKE(cusparseSpSMDescr_t, cusparseSpSM_createDescr)
MAKE(cusparseSpGEMMDescr_t, cusparseSpGEMM_createDescr)
#if CUSPARSE_VERSION >= 12900
MAKE(cusparseSpGEAMDescr_t, cusparseSpGEAM_createDescr)
#endif
}  // namespace api
