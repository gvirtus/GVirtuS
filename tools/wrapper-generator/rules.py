"""Knowledge that C declarations do not carry: the extent of host arrays.

RULES maps a library to (function regex, parameter regex, action). The action is a
call on gvirtus::frontend::Call; {p} is the parameter. The first match wins; the
entries under '*' apply to every library.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extents  # noqa: E402

CHUNKS = 8  # translation units per library and side; unused ones are empty

STATUS_TYPES = {'cudaError_t', 'CUresult', 'cublasStatus_t', 'cufftResult', 'curandStatus_t', 'cusolverStatus_t',
                'cusparseStatus_t', 'cudnnStatus_t', 'nvjpegStatus_t', 'NppStatus', 'nvJitLinkResult', 'nvrtcResult',
                'nvmlReturn_t'}

# library: (not supported, backend unavailable, internal error)
ERRORS = {
    '*': (801, 999, 999),
    'cudart': (801, 999, 999), 'cuda': (801, 999, 999),
    'cublas': (10, 14, 14), 'cublasLt': (10, 14, 14),
    'cufft': (16, 5, 5), 'curand': (999, 999, 999),
    'cusolver': (8, 7, 7), 'cusolverMg': (8, 7, 7), 'cusparse': (9, 7, 7),
    'cudnn': (3000, 4000, 4000), 'nvjpeg': (9, 8, 8), 'npp': (-9999, -2, -2),
    'nvrtc': (11, 11, 11), 'nvJitLink': (6, 6, 6), 'nvml': (3, 9, 999),
}

# Structures that are numbers.
NUMBERS = r'cu(Float|Double)?Complex|__half|__nv_bfloat16|float2|double2'

# What the clients of a library need besides Call.h.
CLIENT_HEADERS = {'cusparse': ['<gvirtus/frontend/SparseObjects.h>'], 'cudnn': ['"cudnn_client.h"'],
                  'cuda': ['<gvirtus/frontend/Caches.h>'], 'cudart': ['<gvirtus/frontend/Caches.h>'],
                  'cublas': ['<gvirtus/frontend/Caches.h>']}

# Libraries whose non-const pointers usually are arrays.
ARRAY_LIBRARIES = {'cublas', 'cublasLt', 'cufft', 'curand', 'cusolver', 'cusolverMg', 'cusparse', 'nvjpeg', 'npp'}

# Host scalars passed by address.
SCALAR_INPUTS = r'alpha|beta|a|b|c|s|d1|d2|x1|y1|tol|threshold|percentage|h|boost|val'
SCALAR_OUTPUTS = (r'alpha|beta|result|lwork\w*|L?[wW]ork\w*InBytes\w*|\w*BufferSize\w*|bufferSize\w*|\w*[bB]ytes|'
                  r'size\w*|\w*version|count|n[nN][zZ]\w*|\w*Size|\w*Dev(ice)?HostPtr|position|structural_zero|'
                  r'numerical_zero|value|mode|n?[rR]ows|n?[cC]ols|niters?|base\w*|singularity|h_\w+|rank')


# Calls that only submit work or change an object: their status can be reported by
# a later call, so the client does not wait. Results, if any, still are awaited.
ONE_WAY = {
    'cudart': r'cudaMem(set|cpy)\w*|cudaEventRecord\w*|cudaStreamWaitEvent\w*|cudaGraphLaunch\w*|cudaFreeAsync\w*|'
              r'cudaMemPrefetchAsync\w*|cudaMemAdvise\w*',
    'cuda': r'cuMemcpy\w*|cuMemset\w*|cuEventRecord\w*|cuStreamWaitEvent\w*|cuGraphLaunch\w*|cuMemFreeAsync\w*|'
            r'cuMemPrefetchAsync\w*',
    # Products of mixed precision fail at once on the devices that lack them, and programs try them.
    'cublas': r'cublas(?!(HS|TS)|Create|Destroy|Get|Set(Math|Atomics|Logger)|Logger|Xt)\w+',
    'cublasLt': r'cublasLtMatmul|cublasLtMatrixTransform',
    'cudnn': r'cudnn(Set\w+|Destroy\w+|BackendSetAttribute|BackendExecute|\w*Convolution(Forward|BackwardData|BackwardFilter)|'
             r'BatchNormalization\w+|Pooling(Forward|Backward)|Activation(Forward|Backward)|Softmax(Forward|Backward)|'
             r'RNN(Forward|Backward\w+)|AddTensor|OpTensor|ScaleTensor|LRNCrossChannel\w+)',
    'cufft': r'cufft(Xt)?Exec\w*',
    'cusparse': r'cusparse(SpMV|SpMM|SpVV|Axpby|Gather|Scatter|Destroy\w+)',
}


def one_way(library, name):
    return re.fullmatch(ONE_WAY.get(library, r'(?!)'), name) is not None


# Programs that look for the fastest algorithm try them all, and skip those that
# are refused: with an explicit choice they need the answer at once. The defaults are
# not a choice; PyTorch gives CUBLAS_GEMM_DEFAULT_TENSOR_OP to each product in half precision.
def one_way_condition(parameters):
    return 'algo == CUBLAS_GEMM_DEFAULT || algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP' if 'algo' in parameters else None


# The stream of a function is the one of its handle: see Call::On().
STREAMS = {
    'cublasHandle_t': 'streams::Blas',
    'cusparseHandle_t': 'streams::Sparse',
    'cusolverDnHandle_t': 'streams::SolverDense',
    'cusolverSpHandle_t': 'streams::SolverSparse',
    'cudnnHandle_t': 'dnn::StreamOf',
}

# Numbers that are for the kernels, and not for the function, if the pointer mode of the handle says so.
POINTED_NUMBERS = {
    'cublas': (r'cublas(?!Get|Set|Create|Destroy|Xt)\w+',
               r'alpha|beta|result|s?param|s|c|s[abcs]|c[as]|a|b|s?[xy]1|s?d[12]'),
    'cusparse': (r'cusparse(?!Get|Set|Create|Destroy|\w+Set|\w+Get)\w+',
                 r'alpha|beta|result|threshold|[sc]_coeff|nnzTotalDevHostPtr|position'),
}


def number(library, function, parameter, plan):
    """`plan`, for a number that the function or the kernel uses."""
    functions, parameters = POINTED_NUMBERS.get(library, (r'(?!)', ''))
    if not re.fullmatch(functions, function) or not re.fullmatch(parameters, parameter):
        return plan
    m = re.fullmatch(r'call\.(Scalar|ScalarInOut|In|InOut)\((\w+)(, .*)?\);', plan)
    if m is None or 'MatrixSize' in plan or 'StridedSize' in plan:
        return plan
    return 'call.Number(%s%s);' % (m.group(2), m.group(3) or (', NumberSize(%s)' % m.group(2)))


# Opaque but trivially copyable structures: they live in client memory and travel
# with each call, as the documentation of cuBLASLt allows.
LT_DESCRIPTORS = r'cublasLt(MatrixLayout|MatmulDesc|MatrixTransformDesc|MatmulPreference|EmulationDesc)_t'



# Extents used by the actions: {rows}, {nnz} and {count} are replaced by the first
# parameter of the function with one of these names, {channels} by the number of
# channels in the name of an NPP function.
PLACEHOLDERS = {
    'filter': ['wDesc', 'filterDesc', 'dwDesc'],
    'work': ['workSpaceSizeInBytes', 'workspaceSizeInBytes', 'workSpaceSize'],
    'reserve': ['reserveSpaceSizeInBytes', 'reserveSpaceSize'],
    'rows': ['m', 'n', 'rows', 'mb', 'rowsA'],
    'cols': ['n', 'm'],
    'nnz': ['nnz', 'nnzA', 'nnzb'],
    'num': ['n', 'num'],
    'labels': ['nMaxMarkerLabelID', 'nCompressedLabelCount'],
    'block': ['blockDim', 'blockSize'],
    'lwork': ['lwork', 'Lwork'],
    'count': ['count', 'numDependencies', 'numExtSems', 'nGPUs', 'nGPU', 'len', 'size'],
}

ARRAY = 'In({p}, static_cast<size_t>(%s) * sizeof(*{p}))'
RESULTS = 'InOut({p}, static_cast<size_t>(%s) * sizeof(*{p}))'
COUNTED = 'OutCounted({p}, static_cast<size_t>(%s), %s, sizeof(*{p}))'  # room, and address of the number of results
KERNEL_RESULTS = 'Result({p}, static_cast<size_t>(%s) * sizeof(*{p}))'
ONE = 'InOut({p}, sizeof(*{p}))'
GRAPH_EDGES = [
    (r'cud?a?Graph(Add|Remove)Dependencies(_v2)?', r'from|to|edgeData', ARRAY % 'numDependencies'),
    (r'.*', r'pDependencies|dependencies|dependencyData|pDependencyData',
     ARRAY % 'numDependencies'),
]
K = 'static_cast<int>(kind)'
COPIES = [
    (r'cudaMemcpy(Async)?', r'src', 'CopySource({p}, count, %s)' % K),
    (r'cudaMemcpy(Async)?', r'dst', 'CopyTarget({p}, count, count, 1, %s)' % K),
    (r'cudaMemcpy2D(Async)?', r'src', 'CopySource({p}, height ? spitch * (height - 1) + width : 0, %s)' % K),
    (r'cudaMemcpy2D(Async)?', r'dst', 'CopyTarget({p}, dpitch, width, height, %s)' % K),
    (r'cudaMemcpyToArray(Async)?|cudaMemcpyToSymbol(Async)?', r'src', 'CopySource({p}, count, %s)' % K),
    (r'cudaMemcpyFromArray(Async)?|cudaMemcpyFromSymbol(Async)?', r'dst', 'CopyTarget({p}, count, count, 1, %s)' % K),
    (r'cudaMemcpy2DToArray(Async)?', r'src', 'CopySource({p}, height ? spitch * (height - 1) + width : 0, %s)' % K),
    (r'cudaMemcpy2DFromArray(Async)?', r'dst', 'CopyTarget({p}, dpitch, width, height, %s)' % K),
    (r'cudaGraph\w*Memcpy\w*', r'src|dst', 'GraphHost({p}, %s)' % K),
    (r'cudaGraphNodeGet\w*|cudaGraphGet\w*', r'.*symbol', None),
    (r'cuda\w+', r'symbol|symbolPtr|entryFuncAddr', 'Symbol({p})'),
    (r'cudaFunc\w+|cudaOccupancy\w+', r'func', 'Symbol({p})'),
    (r'cuMemcpyHtoD(Async)?(_v2)?(_pt[sd][sz])?', r'srcHost', 'In({p}, ByteCount)'),
    (r'cuMemcpyDtoH(Async)?(_v2)?(_pt[sd][sz])?', r'dstHost', 'Out({p}, ByteCount)'),
    (r'cuMemcpyHtoA(Async)?(_v2)?(_pt[sd][sz])?', r'srcHost', 'In({p}, ByteCount)'),
    (r'cuMemcpyAtoH(Async)?(_v2)?(_pt[sd][sz])?', r'dstHost', 'Out({p}, ByteCount)'),
    (r'cuMemcpy[23]D\w*', r'pCopy|op|opList', 'Refuse("superseded or multi-context copy")'),
]
RUNTIME = COPIES + [
    (r'cuDeviceGetName', r'name', 'Out({p}, len)'),  # the driver fills the rest with zeros
    (r'cu(da)?DeviceGetPCIBusId', r'pciBusId|name', 'OutText({p}, len)'),
    (r'cuTexRef[GS]etBorderColor', r'pBorderColor', RESULTS % '4'),
    (r'cuDeviceGetLuid', r'luid', 'Out({p}, 8)'),
    (r'cu(da)?(Func|Kernel)GetName|cuGetError(Name|String)', r'name|pStr', 'OutString({p})'),
    (r'cu(da)?Mem(Prefetch|Discard\w*)BatchAsync(_pt[sd]\w)?', r'dptrs|sizes', ARRAY % 'count'),
    (r'cu(da)?Mem(Prefetch|Discard\w*)BatchAsync(_pt[sd]\w)?', r'prefetchLocs|prefetchLocIdxs', ARRAY % 'numPrefetchLocs'),
    (r'.*GetExportTable', r'ppExportTable', 'Refuse("driver private tables")'),
    (r'cu(da)?LibraryGetUnifiedFunction', r'fptr', ONE),
    # Files and addresses of a process have no meaning in another one.
    (r'cu(da)?ImportExternal(Memory|Semaphore)', r'memHandleDesc|semHandleDesc|memHandleDesc|semHandleDesc', 'Refuse("memory of another programming interface")'),
    (r'cuMemGetHandleForAddressRange', r'handle', 'Refuse("DMA-BUF descriptors")'),
    # Descriptions of parts of a device: only the driver of the backend looks inside.
    (r'cu(da)?DevResourceGenerateDesc', r'resources', RESULTS % 'nbResources'),
    (r'cu(da)?DevSmResourceSplit', r'result|groupParams', RESULTS % 'nbGroups'),
    (r'cu(da)?DevSmResourceSplitByCount', r'result', RESULTS % 'nbGroups ? *nbGroups : 0'),
    (r'cu(da)?DevSmResourceSplit(ByCount)?', r'input', 'In({p}, sizeof(*{p}))'),
    (r'cu(da)?DevSmResourceSplit(ByCount)?', r'remainder|remaining|nbGroups', ONE),
    (r'cu(da)?(Device|Ctx|ExecutionCtx|GreenCtx|Stream)GetDevResource(_pt[sd]\w)?', r'resource', ONE),
    (r'cudaGraphMemFreeNodeGetParams', r'dptr_out', 'InOut({p}, sizeof(void *))'),
    (r'cuMemSetAccess', r'desc', ARRAY % 'count'),
    (r'cuMemMapArrayAsync(_ptsz)?', r'mapInfoList', ARRAY % 'count'),
    (r'.*AtomicCapabilities', r'operations', ARRAY % 'count'),
    (r'.*AtomicCapabilities', r'capabilities', RESULTS % 'count'),
    (r'.*ExternalSemaphoresAsync(_v2)?(_ptsz)?', r'extSemArray|paramsArray', ARRAY % 'numExtSems'),
    # No client can have an external semaphore, but a node without any is valid.
    (r'cu(da)?Graph\w*ExternalSemaphores\w+', r'nodeParams',
     'WithoutLists({p}, sizeof(*{p}), {p} == nullptr || {p}->numExtSems == 0, "an external semaphore")'),
    (r'cu(da)?Graph\w*ExternalSemaphores\w+', r'params_out', 'InOut({p}, sizeof(*{p}))'),
    (r'cuStreamBeginCaptureToCig(_ptsz)?', r'streamCigCaptureParams',
     'WithoutLists({p}, sizeof(*{p}), {p} == nullptr || {p}->streamCigParams == nullptr, "a command list of Direct3D")'),
    (r'cuGraphInstantiate(_v2)?', r'logBuffer', 'Out({p}, bufferSize)'),
    (r'cu(da)?LogsDumpToMemory', r'buffer', 'Out({p}, size ? *size : 0)'),
    (r'cudaSetValidDevices', r'device_arr', ARRAY % 'len'),
    (r'cu(da)?MemPoolSetAccess', r'descList|map', ARRAY % 'count'),
    (r'cu(da)?MemPool(Get|Set)Attribute', r'value', 'InOut({p}, 8)'),
    (r'cu(da)?Device(Get|Set)GraphMemAttribute', r'value', 'InOut({p}, 8)'),
    (r'cu(da)?MemRangeGetAttribute', r'data', 'Out({p}, dataSize)'),
    (r'cu(da)?MemPool(ExportToShareableHandle)', r'shareableHandle|handle_out', 'InOut({p}, 4)'),
    (r'cu(da)?GraphKernelNode(Get|Set)Attribute|cuKernel(Get|Set)Attribute', r'value(_out)?', ONE),
    (r'cu(da)?Graph(Get(Nodes|RootNodes)|NodeGet(Dependencies|DependentNodes)|GetEdges)(_v2)?',
     r'nodes|from|to|edgeData|pDependencies|pDependentNodes|pRootNodes|dependencies|dependentNodes|rootNodes',
     'InOut({p}, {p} == nullptr ? 0 : *{size} * sizeof(*{p}))'),
    (r'cu(da)?StreamUpdateCaptureDependencies(_v2)?', r'dependencies|dependencyData', ARRAY % 'numDependencies'),
    (r'cu(da)?StreamGetCaptureInfo(_v2|_v3)?', r'dependencies_out|edgeData_out', 'Refuse("graph capture dependencies")'),
    (r'cu(da)?Graphics(Un)?[mM]apResources', r'resources?', ARRAY % 'count'),
    (r'cu(da)?LibraryEnumerateKernels', r'kernels', RESULTS % 'numKernels'),
    (r'cuModuleEnumerateFunctions', r'functions', RESULTS % 'numFunctions'),
    (r'cuTensorMapEncode\w+', r'globalDim', ARRAY % 'tensorRank'),
    (r'cuTensorMapEncode\w+', r'globalStrides', ARRAY % '(tensorRank - 1)'),
    (r'cuTensorMapEncode\w+', r'boxDim|elementStrides', ARRAY % 'tensorRank'),
    (r'cuTensorMapEncode\w+', r'pixelBox\w+', ARRAY % '(tensorRank - 2)'),
    (r'cuCtxCreate_v3', r'paramsArray', ARRAY % 'numParams'),
    (r'cuPointerGetAttribute', r'data', 'InOut({p}, 8)'),
    (r'cuPointerSetAttribute', r'value', 'In({p}, 4)'),
    (r'cuParamSetv', r'ptr', 'In({p}, numbytes)'),
    (r'cu(da)?MemGetLocationInfo', r'location_out',
     'Out({p}, summaryGranularity ? (size / summaryGranularity + (size % summaryGranularity != 0)) * sizeof(*{p}) : 0)'),
    (r'cuDeviceGetCliqueInfo', r'cliqueInfo', 'InOut({p}, count ? *count * sizeof(*{p}) : 0)'),
    (r'cuLogicalEndpointExport', r'handle',
     'Out({p}, handleType == CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC ? sizeof(CUlogicalEndpointFabricHandle) : 0)'),
    (r'cuLogicalEndpointImport', r'handle',
     'In({p}, handleType == CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC ? sizeof(CUlogicalEndpointFabricHandle) : 0)'),
    (r'cuCoredumpGetAttribute(Global)?', r'value', 'InOut({p}, size ? *size : 0)'),
    (r'cuCoredumpSetAttribute(Global)?', r'value', 'In({p}, size ? *size : 0)'),
] + GRAPH_EDGES

def matrix(action, rows, cols, ld):
    return '%s({p}, MatrixSize(%s, %s, %s, sizeof(*{p})))' % (action, rows, cols, ld)


# cublasXt accepts matrices in host memory.
_SQUARE = 'side == CUBLAS_SIDE_LEFT ? m : n'
XT = [
    (r'cublasXt(DeviceSelect|GetNumBoards)', r'deviceId', ARRAY % 'nbDevices'),
    (r'cublasXt\w+', r'blockDim|nbGpuBoards|nbBoards', ONE),
    (r'cublasXt.gemm', r'A', matrix('In', 'transa == CUBLAS_OP_N ? m : k', 'transa == CUBLAS_OP_N ? k : m', 'lda')),
    (r'cublasXt.gemm', r'B', matrix('In', 'transb == CUBLAS_OP_N ? k : n', 'transb == CUBLAS_OP_N ? n : k', 'ldb')),
    (r'cublasXt.(gemm|symm|hemm|spmm|trmm)', r'C', matrix('InOut', 'm', 'n', 'ldc')),
    (r'cublasXt.(symm|hemm|trsm|trmm)', r'A', matrix('In', _SQUARE, _SQUARE, 'lda')),
    (r'cublasXt.(symm|hemm|spmm|trmm)', r'B', matrix('In', 'm', 'n', 'ldb')),
    (r'cublasXt.trsm', r'B', matrix('InOut', 'm', 'n', 'ldb')),
    (r'cublasXt.spmm', r'AP', 'In({p}, (%s) * ((%s) + 1) / 2 * sizeof(*{p}))' % (_SQUARE, _SQUARE)),
    (r'cublasXt.(syr|her)\w+', r'A', matrix('In', 'trans == CUBLAS_OP_N ? n : k', 'trans == CUBLAS_OP_N ? k : n', 'lda')),
    (r'cublasXt.(syr|her)\w+', r'B', matrix('In', 'trans == CUBLAS_OP_N ? n : k', 'trans == CUBLAS_OP_N ? k : n', 'ldb')),
    (r'cublasXt.(syr|her)\w+', r'C', matrix('InOut', 'n', 'n', 'ldc')),
]

# Functions of the driver that return the failures of earlier one-way requests.
REPORTS_EARLIER_FAILURES = r'Synchronize|Launch|Memcpy|Memset|StreamQuery|EventQuery|EventRecord|Mem\w*Alloc'

RULES = {
    'cudart': RUNTIME,
    'cuda': RUNTIME,
    'cublas': XT + extents.CUBLAS + [
        (r'cublasSetVector(Async)?(_64)?', r'x|host\w*', 'In({p}, StridedSize(n, incx, elemSize))'),
        (r'cublasGetVector(Async)?(_64)?', r'y|host\w*', 'OutStrided({p}, n, incy, elemSize)'),
        (r'cublasSetMatrix(Async)?(_64)?', r'A', 'In({p}, MatrixSize(rows, cols, lda, elemSize))'),
        (r'cublasGetMatrix(Async)?(_64)?', r'B', 'OutRows({p}, ldb * elemSize, rows * elemSize, cols)'),
        (r'cublasIam\w+', r'result', ONE),
        (r'cublas(Dot|Nrm2|Asum)\w*Ex(_64)?', r'result', 'InOut({p}, DataTypeSize(resultType))'),
        (r'.*(Batched|64)', r'info', ONE),
        (r'cublasRotmgEx(_64)?', r'd1|d2|x1', 'InOut({p}, DataTypeSize({p}Type))'),
        (r'cublasRotmgEx(_64)?', r'y1', 'In({p}, DataTypeSize(y1Type))'),
        (r'cublasRotmgEx(_64)?', r'param', 'InOut({p}, 5 * DataTypeSize(paramType))'),
        (r'cublasRotmEx(_64)?', r'param', 'In({p}, 5 * DataTypeSize(paramType))'),
        (r'cublasRotgEx(_64)?', r'a|b', 'InOut({p}, DataTypeSize(abType))'),
        (r'cublasRotgEx(_64)?', r'c|s', 'InOut({p}, DataTypeSize(csType))'),
        (r'cublasGemmGroupedBatchedEx(_64)?', r'alpha_array|beta_array',
         'In({p}, static_cast<size_t>(group_count) * DataTypeSize(Ctype))'),
        (r'cublas\w*GroupedBatched\w*', r'(trans[ab]|[mnk]|ld[abc])_array|group_size', ARRAY % 'group_count'),
        (r'cublas[SDCZ]gemmGroupedBatched(_64)?', r'alpha_array|beta_array', ARRAY % 'group_count'),
        # The first interface puts the type in the name: sa, dparam.
        (r'.*rotmg(_v2)?', r'[sd]?param', 'InOut({p}, 5 * sizeof(*{p}))'),
        (r'.*rotm(_v2)?(_64)?', r'[sd]?param', ARRAY % '5'),
        (r'.*rotmg(_v2)?', r'[sd]?y1', 'Scalar({p})'),
        (r'.*', r'[sdcz]?[abcs]|[sd]?(d1|d2|x1)|\w*Bit\w*|smCountTarget', 'ScalarInOut({p})'),
        (r'.*', r'alpha|beta|c|s', 'Scalar({p})'),
    ],
    'cublasLt': [
        (r'.*SetAttribute', r'value|buf', 'In({p}, sizeInBytes)'),
        (r'.*GetAttribute', r'value|buf', 'Out({p}, sizeInBytes)'),
        (r'cublasLtGroupedMatrixLayout\w+', r'(rows|cols|ld)_array', 'Unbounded({p}, "host memory in a layout")'),
        (r'.*', r'alpha|beta', 'Scalar({p})'),
        (r'.*GetHeuristic(ForStream)?', r'heuristicResultsArray', COUNTED % ('requestedAlgoCount', 'returnAlgoCount')),
        (r'.*GetIds', r'algoIdsArray', COUNTED % ('requestedAlgoCount', 'returnAlgoCount')),
        (r'.*', r'returnAlgoCount|capacity', ONE),
    ],
    'cufft': [
        (r'.*', r'n|inembed|onembed', ARRAY % 'rank'),
        (r'cufft(Xt)?Exec\w*', r'input|output|idata|odata', 'Opaque({p})'),
        (r'cufftXtSetGPUs', r'whichGPUs', ARRAY % 'nGPUs'),
        (r'cufftXtQueryPlan', r'queryStruct', 'Out({p}, sizeof(cufftXt1dFactors))'),
        # One size, and one work area, for each device of the plan.
        (r'cufftGetSize([123]d|Many)?', r'workSize|workArea', 'InOut({p}, gvirtus_fft_devices(handle) * sizeof(*{p}))'),
        (r'cufft(GetSizeMany64|MakePlan\w+|Xt(GetSize|MakePlan)Many|XtSetWorkAreaPolicy)', r'workSize',
         'InOut({p}, gvirtus_fft_devices(plan) * sizeof(*{p}))'),
        (r'cufftXtSetWorkArea', r'workArea', 'In({p}, gvirtus_fft_devices(plan) * sizeof(*{p}))'),
        (r'.*', r'handle|plan|workSize|returnPtrValue', ONE),
    ],
    'curand': [
        (r'curandGenerate\w*', r'outputPtr', 'Out({p}, {num} * sizeof(*{p}))'),
        (r'.*', r'version', ONE),
    ],
    'cusolver': [
        (r'cusolver(Dn|Sp|Rf)\w*', r'bufferOnHost', 'InOut({p}, workspaceInBytesOnHost)'),
        (r'cusolverSp\w*Host', r'pBuffer', 'Scratch({p}, Call::HostWorkspace())'),
        (r'cusolverSp\w*csrluExtractHost', r'P|Q', 'Out({p}, Call::FactorsOf(info).rows * sizeof(*{p}))'),
        (r'cusolverSp\w*csrluExtractHost', r'csrRowPtr.', 'Out({p}, (Call::FactorsOf(info).rows + 1) * sizeof(*{p}))'),
        (r'cusolverSp\w*csrluExtractHost', r'csr(Val|ColInd)L', 'Out({p}, Call::FactorsOf(info).lower * sizeof(*{p}))'),
        (r'cusolverSp\w*csrluExtractHost', r'csr(Val|ColInd)U', 'Out({p}, Call::FactorsOf(info).upper * sizeof(*{p}))'),
        (r'cusolverSp\w*Host', r'csrEndPtr\w*|x0', 'In({p}, static_cast<size_t>({rows}) * sizeof(*{p}))'),
        (r'cusolverSp\w*(qr|perm)\w*Host', r'x|q', 'InOut({p}, static_cast<size_t>({cols}) * sizeof(*{p}))'),
        (r'cusolverSp\w*csrlsqvqrHost', r'p', 'InOut({p}, static_cast<size_t>(n) * sizeof(*{p}))'),
        (r'cusolverSp\w*metisnd\w*', r'options', 'In({p}, 40 * sizeof(*{p}))'),
        (r'cusolverDn\w*gesvdaStridedBatched', r'h_R_nrmF', RESULTS % 'batchSize'),
        (r'cusolverRfBatchSetupHost', r'h_csrValA_array', 'Arrays({p}, nnzA, batchSize)'),
        (r'cusolverRfBatchResetValues', r'csrValA_array', ARRAY % 'batchSize'),
        (r'cusolverRfBatchSolve', r'XF_array', 'In({p}, Call::FactorsOf(handle).count * sizeof(*{p}))'),
        (r'cusolverRfBatchZeroPivot', r'position', 'InOut({p}, Call::FactorsOf(handle).count * sizeof(*{p}))'),
        (r'cusolverRf(Batch)?SetupHost', r'h_csrRowPtr.', 'In({p}, static_cast<size_t>(n + 1) * sizeof(*{p}))'),
        (r'cusolverRf(Batch)?SetupHost', r'h_csr(ColInd|Val)A', 'In({p}, static_cast<size_t>(nnzA) * sizeof(*{p}))'),
        (r'cusolverRf(Batch)?SetupHost', r'h_csr(ColInd|Val)L', 'In({p}, static_cast<size_t>(nnzL) * sizeof(*{p}))'),
        (r'cusolverRf(Batch)?SetupHost', r'h_csr(ColInd|Val)U', 'In({p}, static_cast<size_t>(nnzU) * sizeof(*{p}))'),
        (r'cusolverRf(Batch)?SetupHost', r'h_[PQ]', 'In({p}, static_cast<size_t>(n) * sizeof(*{p}))'),
        (r'cusolverSp\w*(Host|HostSetup)', r'csrVal\w*', 'InOut({p}, static_cast<size_t>({nnz}) * sizeof(*{p}))'),
        (r'cusolverSp\w*(Host|HostSetup)', r'csrColInd\w*|map', 'InOut({p}, static_cast<size_t>({nnz}) * sizeof(*{p}))'),
        (r'cusolverSp\w*(Host|HostSetup)', r'csrRowPtr\w*', 'InOut({p}, static_cast<size_t>({rows} + 1) * sizeof(*{p}))'),
        (r'cusolverSp\w*(Host|HostSetup)', r'b|x|p|q|Q|P', 'InOut({p}, static_cast<size_t>({rows}) * sizeof(*{p}))'),
        (r'cusolver\w*', r'vl|vu', 'Scalar({p})'),
        *extents.CUSOLVER,
        (r'cusolver\w*', r'(d_|dev|h_)?[iI]nfo|iter|meig(64)?|rankA|min_norm|numnz|mu|issym|zero|boost|maxiters|residual|'
                         r'executed_sweeps|outer_niters|[lL]work|num_eigs|\w*Bit\w*', ONE),
    ],
    # Several GPUs driven by one thread: arrays with an address for each device.
    'cusolverMg': [
        (r'cusolverMgDeviceSelect', r'deviceId', ARRAY % 'nbDevices'),
        (r'cusolverMgCreateDeviceGrid', r'deviceId', ARRAY % 'numRowDevices * numColDevices'),
        (r'cusolverMg\w*', r'array_d_\w+', 'In({p}, Call::FactorsOf(handle).count * sizeof(*{p}))'),
        (r'cusolverMg\w*', r'W', 'InOut({p}, static_cast<size_t>(N) * DataTypeSize(dataTypeW))'),
        (r'cusolverMg\w*', r'(h_)?info|lwork', ONE),
    ],
    'cusparse': [
        (r'cusparse(SpVV|DotEx)', r'result', 'InOut({p}, DataTypeSize(computeType))'),
        (r'.*', r'alpha|beta|[cs]_coeff', 'Scalar({p})'),
        (r'.*GetAttribute|cusparseSpMVDescrGetParam', r'data', 'Out({p}, dataSize)'),
        (r'.*SetAttribute', r'data', 'In({p}, dataSize)'),
        (r'cusparseSpMVOp_createPlan', r'code', 'In({p}, codeSize)'),
        (r'cusparseSpMVOp_setGlobalUserData', r'input_data', 'In({p}, data_size)'),
        (r'cusparse(Const)?(Sp|Dn|Blocked)\w*Get\w*', r'.*', ONE),
        *extents.CUSPARSE,
        (r'.*', r'tol|threshold|boost_val|fractionToColor|ncolors|batchCount|batchStride|ld|num_prods|percentage|'
                r'nnz\w*Host\w*|C_num_\w+', 'ScalarInOut({p})'),
    ],
    'cudnn': extents.CUDNN + [
        # cuDNN writes the whole array, whatever number it returns.
        (r'cudnn\w*Convolution\w*Algorithm\w*', r'perfResults', RESULTS % 'requestedAlgoCount'),
        # One window for each step of the queries, whose number the description of the attention gives.
        (r'cudnnMultiHeadAttn\w+', r'(lo|hi)WinIdx', ARRAY % 'Call::FactorsOf(attnDesc).count'),
        (r'cudnnGetSeqDataDescriptor', r'paddingFill', 'InOut({p}, 4)'),
        (r'.*', r'(alpha|beta)(1|2|DataDiff|ParamDiff|Dgrid)?|valuePtr|paddingFill', 'Scalar({p})'),
        (r'cudnnGetLastErrorString', r'message', 'Out({p}, max_size)'),
        (r'cudnnBackendSetAttribute', r'arrayOfElements', 'In({p}, elementCount * CudnnTypeSize(attributeType))'),
        (r'cudnnBackendGetAttribute', r'arrayOfElements',
         'OutCounted({p}, static_cast<size_t>(requestedElementCount), elementCount, CudnnTypeSize(attributeType), '
         'attributeType == CUDNN_TYPE_BACKEND_DESCRIPTOR)'),
        (r'cudnnSetRNNDataDescriptor', r'seqLengthArray', ARRAY % 'batchSize'),
        (r'cudnnSetSeqDataDescriptor', r'seqLengthArray', ARRAY % 'seqLengthArraySize'),
        (r'cudnnSetSeqDataDescriptor', r'axes', ARRAY % 'nbDims'),
        (r'cudnnGetRNNDataDescriptor', r'seqLengthArray', RESULTS % 'arrayLengthRequested'),
        (r'cudnnGetSeqDataDescriptor', r'seqLengthArray', RESULTS % 'seqLengthSizeRequested'),
        (r'cudnnGetSeqDataDescriptor', r'axes', RESULTS % 'nbDimsRequested'),
        (r'cudnnGet\w*', r'\w*[dD]imA|\w*[sS]trideA|pad\w*A|dilationA|foldA', 'InOut({p}, {dims} * sizeof(*{p}))'),
        (r'cudnn\w*', r'\w*[dD]imA|\w*[sS]trideA|pad\w*A|dilationA|foldA', 'In({p}, {dims} * sizeof(*{p}))'),
    ],
    'nvjpeg': [
        (r'nvjpegEncodeRetrieveBitstream', r'data', 'Out({p}, length ? *length : 0)'),
        (r'nvjpegEncodeRetrieveBitstreamDevice', r'data', 'Opaque({p})'),
        (r'nvjpeg\w*', r'nComponents|subsampling|length|max_stream_length|is_supported|padding|width|height|components_num|'
                         r'precision|num_\w+', ONE),
        (r'nvjpegGetImageInfo', r'widths|heights', 'InOut({p}, 4 * sizeof(*{p}))'),
        (r'nvjpegDecodeBatchedParseJpegTables', r'data', 'In({p}, length)'),
        (r'nvjpegDecodeBatched\w*', r'data|lengths|destinations|\w*array\w*', 'Unbounded({p}, "batched decoding")'),
        (r'nvjpegDecode\w*|nvjpegEncode\w*', r'destination|source', 'InOut(const_cast<nvjpegImage_t *>({p}), sizeof(*{p}))'),
        (r'nvjpegDecodeBatchedPreAllocate', r'.*', None),
        (r'nvjpeg\w*', r'data|header', 'In({p}, length)'),
    ],
    'npp': [
        (r'nppiLUT_Trilinear\w*', r'pLevels', 'Arrays({p}, aLevels, 3)'),
        (r'nppiEvenLevelsHost\w*', r'hpLevels', RESULTS % 'nLevels'),
        *extents.NPP,
        (r'nppsZeroCrossing\w*', r'pValZC', KERNEL_RESULTS % '1'),
        (r'.*', r'hpLocations', ARRAY % 'nLocations'),
        (r'nppi?Get\w*', r'p\w+', ONE),
        (r'nppiCompressedMarkerLabelsUF(Info|GetContours)\w*', r'pContoursPixelCountsListHost',
         RESULTS % '{labels}'),
        # Results, although declared as arrays: a kernel writes them after the call returned.
        (r'nppi(?!FloodFill|Get)\w*', r'a(Min|Max|Sum|Mean|Norm\w*|Dp|Counts|Index[XY])', KERNEL_RESULTS % '{channels}'),
        (r'nppi\w*Batch\w*', r'p(MSE|PSNR|SSIM|W?MSSSIM)', KERNEL_RESULTS % 'nBatchSize * {channels}'),
        (r'nppi\w*', r'p(MSE|PSNR|SSIM|W?MSSSIM)', KERNEL_RESULTS % '{channels}'),
        (r'npp\w*', r'p(Sum|Mean|StdDev|Norm\w*|Error|Dp|Counts|(Min|Max)(Value|Index|Indx|Abs)?|Ind(ex[XY]|x))',
         KERNEL_RESULTS % '1'),
        # These are read by the processor, whatever the reference says: with device memory the native call crashes.
        (r'nppiMulDeviceCScale_8u_C4IR\w*', r'pConstants', 'In({p}, 4)'),
        (r'nppiFusedAbsDiff_Threshold_GTVal\w*', r'pThreshold|pvalue',
         'In({p}, NppChannels(eSrcDstChannels) * NppTypeSize(eSrcDstType))'),
        (r'npp\w*DeviceC\w*', r'pConstants?', 'Opaque({p})'),
        (r'.*', r'pConstants?|aConstants?|aValues?|nConstants?|aThreshold\w*|aTwist\w*', ARRAY % '{channels}'),
        (r'.*', r'p?StepBytes|pStep|pNewNumber|\w*BufferSize|pBufferSize|hp\w+', ONE),
    ],
    'nvml': [
        (r'nvmlDeviceGetGspFirmwareVersion', r'version', 'Out({p}, 80)'),
        (r'nvmlDeviceGetPgpuMetadataString', r'pgpuMetadata', 'Out({p}, bufferSize ? *bufferSize : 0)'),
        (r'nvmlDeviceGetVgpuMetadata', r'pgpuMetadata', 'InOut({p}, bufferSize ? *bufferSize : 0)'),
        (r'nvmlVgpuInstanceGetMetadata', r'vgpuMetadata', 'InOut({p}, bufferSize ? *bufferSize : 0)'),
        (r'nvmlVgpuTypeGetLicense', r'vgpuTypeLicenseString', 'Out({p}, size)'),
        (r'nvmlVgpuTypeGetName', r'vgpuTypeName', 'Out({p}, size ? *size : 0)'),
        (r'nvmlVgpuTypeGetClass', r'vgpuTypeClass', 'Out({p}, size ? *size : 0)'),
        (r'nvmlVgpuInstanceGet\w*|nvmlDeviceGet\w*|nvmlSystemGet\w*|nvmlUnitGet\w*',
         r'version|name|serial|uuid|mdevUuid|partNumber|vmId|vgpuPciId|\w*[uU]uid', 'Out({p}, {length})'),
        # As many elements as the caller has room for, which the counter says.
        (r'nvml\w*', r'hwbcEntries|deviceArray|devices|infos|sessionInfos?|clocksMHz|pids|vgpuTypeIds|vgpuInstances|'
                     r'gpuInstances|computeInstances|placements|addresses|timestamps|utilizationSamples|samples',
         'InOut({p}, {counter} ? *{counter} * sizeof(*{p}) : 0)'),
        (r'nvmlDeviceGetProcessUtilization', r'utilization',
         'InOut({p}, processSamplesCount ? *processSamplesCount * sizeof(*{p}) : 0)'),
        (r'nvmlDeviceGetVgpu(Process)?Utilization', r'utilizationSamples',
         'InOut({p}, {counter} ? *{counter} * sizeof(*{p}) : 0)'),
        (r'nvmlDevice(Get|Clear)FieldValues', r'values', 'InOut({p}, valuesCount * sizeof(*{p}))'),
        (r'nvmlDeviceGetSupportedPerformanceStates', r'pstates', 'InOut({p}, size)'),
        (r'nvmlDeviceGetMemoryAffinity', r'nodeSet', 'InOut({p}, nodeSetSize * sizeof(*{p}))'),
        (r'nvmlDeviceGetCpuAffinity\w*', r'cpuSet', 'InOut({p}, cpuSetSize * sizeof(*{p}))'),
    ],
    'nvrtc': [
        (r'nvrtcGetErrorString', r'.*', None),
        (r'nvrtcCreateProgram', r'headers|includeNames', 'Strings({p}, numHeaders)'),
        (r'nvrtcCompileProgram', r'options', 'Strings({p}, numOptions)'),
    ],
    '*': [],
}

# Functions that return, or are given, device memory: (function, address, bytes).
ALLOCATORS = {
    'npp': [(r'nppiMalloc_\w+', '{result}', 'static_cast<size_t>(*{step}) * {height}'),
            (r'nppsMalloc_\w+', '{result}', 'static_cast<size_t>({size}) * sizeof(*{result})')],
}
RELEASERS = {'npp': [(r'npp[is]Free', '{0}')]}

# Client-side bookkeeping after a successful call; {0} is the first parameter.
DEVICE = 'AddressSpace::Add(reinterpret_cast<void *>(%s), %s, AddressSpace::Kind::Device)'
UNIFIED = (r'cu(da)?LibraryGetUnifiedFunction',
           'Frontend::Warn("a function of a library can be given to kernels, but not called by this process")')
# Functions that release memory of the device: the argument is its address.
FREES = {
    'cudart': r'cudaFree(Async)?|cudaIpcCloseMemHandle',
    'cuda': r'cuMemUnmap|cuMemFree(_v2|Async)|cuIpcCloseMemHandle',
}
# ---------------------------------------------------------------------------
# Devices of more than one server, see include/gvirtus/frontend/Servers.h
# ---------------------------------------------------------------------------
DEVICE_NUMBERS = r'device|dev|deviceId|peerDevice|peerDev|srcDevice|dstDevice|ordinal'
BY_INDEX = r'nvmlDeviceGetHandleByIndex(_v2)?'
DEVICE_LISTS = r'device_arr|whichGPUs|deviceId'
# Handles that are numbers.
OBJECTS = {'cudaTextureObject_t', 'cudaSurfaceObject_t', 'CUtexObject', 'CUsurfObject', 'CUtexObject_v1', 'CUsurfObject_v1',
           'CUmemGenericAllocationHandle'}
PLACES = {'cudaMemLocation', 'CUmemLocation', 'CUmemLocation_v1', 'CUmemLocation_st'}
WITH_PLACE = {'cudaMemPoolProps', 'cudaMemAccessDesc', 'CUmemPoolProps', 'CUmemAccessDesc', 'CUmemAllocationProp'}


def _relay(source, rows, wait=''):
    """A copy between GPUs of two servers, after the work of the stream or, without one, of both GPUs."""
    copy = 'static_cast<cudaError_t>(Call::LastRuntimeError() = servers::Copy({0}, %s, {{%s}}, %s))' % (
        source, rows, 'false' if wait else 'true')
    if wait:
        return ('if (servers::Between({0}, %s)) {{ const auto e = cudaStreamSynchronize{pt}(%s); return e != cudaSuccess ? e : %s; }}'
                % (source, wait, copy))
    return 'if (servers::Between({0}, %s)) return %s;' % (source, copy)


# Before the call is made: cases that no server could handle alone.
BEFORE = {
    'cudart': [
        (r'cudaDeviceCanAccessPeer', 'if ({0} && servers::DifferentServers({1}, {2})) return *{0} = 0, cudaSuccess;'),
        (r'cudaDeviceEnablePeerAccess',
         'if (servers::Elsewhere({0})) return static_cast<cudaError_t>(Call::LastRuntimeError() = cudaErrorPeerAccessUnsupported);'),
        (r'cudaDeviceDisablePeerAccess',
         'if (servers::Elsewhere({0})) return static_cast<cudaError_t>(Call::LastRuntimeError() = cudaErrorPeerAccessNotEnabled);'),
        (r'cudaDeviceGetP2PAttribute', 'if ({0} && {1} != cudaDevP2PAttrPerformanceRank && '
         'servers::DifferentServers({2}, {3})) return *{0} = 0, cudaSuccess;'),
        # The host waits, instead of the stream: later, but after the same work.
        (r'cudaStreamWaitEvent', 'if (servers::ApartFromStream({0}, {1})) return cudaEventSynchronize({1});'),
        (r'cudaMemcpyPeer', _relay('{2}', '{4}, 1, 0, 0')),
        (r'cudaMemcpyPeerAsync', _relay('{2}', '{4}, 1, 0, 0', '{5}')),
        (r'cudaMemcpy2D', _relay('{2}', '{4}, {5}, {1}, {3}')),
        (r'cudaMemcpy3DPeer', 'if ({0} && !{0}->srcArray && !{0}->dstArray && servers::Between({0}->dstPtr.ptr, {0}->srcPtr.ptr)) '
         '{{ cudaMemcpy3DParms q{{}}; q.srcPos = {0}->srcPos, q.srcPtr = {0}->srcPtr, q.dstPos = {0}->dstPos, q.dstPtr = {0}->dstPtr, '
         'q.extent = {0}->extent, q.kind = cudaMemcpyDeviceToDevice; return cudaMemcpy3D(&q); }}'),
        (r'cudaMemcpy3DPeerAsync', 'if ({0} && !{0}->srcArray && !{0}->dstArray && servers::Between({0}->dstPtr.ptr, {0}->srcPtr.ptr)) '
         '{{ cudaMemcpy3DParms q{{}}; q.srcPos = {0}->srcPos, q.srcPtr = {0}->srcPtr, q.dstPos = {0}->dstPos, q.dstPtr = {0}->dstPtr, '
         'q.extent = {0}->extent, q.kind = cudaMemcpyDeviceToDevice; return cudaMemcpy3DAsync{pt}(&q, {1}); }}'),
    ],
    'cuda': [
        (r'cuDeviceCanAccessPeer', 'if ({0} && servers::DifferentServers({1}, {2})) return *{0} = 0, CUDA_SUCCESS;'),
        (r'cuCtxEnablePeerAccess', 'if (servers::Elsewhere({0})) return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;'),
        (r'cuCtxDisablePeerAccess', 'if (servers::Elsewhere({0})) return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;'),
        (r'cuDeviceGetP2PAttribute', 'if ({0} && {1} != CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK && '
         'servers::DifferentServers({2}, {3})) return *{0} = 0, CUDA_SUCCESS;'),
        (r'cuCtxDestroy(_v2)?', 'CUcontext current = nullptr; if (servers::Several()) cuCtxGetCurrent(&current);'),
        (r'cuStreamWaitEvent', 'if (servers::ApartFromStream({0}, {1})) return cuEventSynchronize({1});'),
        (r'cuMemcpyDtoD_v2', 'if (servers::Between((void *){0}, (const void *){1})) return static_cast<CUresult>('
         'servers::Copy((void *){0}, (const void *){1}, {{{2}, 1, 0, 0}}, true));'),
        (r'cuMemcpyPeer', 'if (servers::Between((void *){0}, (const void *){2})) return static_cast<CUresult>('
         'servers::Copy((void *){0}, (const void *){2}, {{{4}, 1, 0, 0}}, true));'),
        (r'cuMemcpyDtoDAsync_v2', 'if (servers::Between((void *){0}, (const void *){1})) {{ const auto e = cuStreamSynchronize{pt}({3}); '
         'return e != CUDA_SUCCESS ? e : static_cast<CUresult>(servers::Copy((void *){0}, (const void *){1}, {{{2}, 1, 0, 0}}, false)); }}'),
        (r'cuMemcpyPeerAsync', 'if (servers::Between((void *){0}, (const void *){2})) {{ const auto e = cuStreamSynchronize{pt}({5}); '
         'return e != CUDA_SUCCESS ? e : static_cast<CUresult>(servers::Copy((void *){0}, (const void *){2}, {{{4}, 1, 0, 0}}, false)); }}'),
    ],
}
# After it succeeded, and after AFTER.
LOCATED = {
    'cudart': [
        (r'cudaGetDeviceCount', 'servers::Total({0})'),
        (r'cudaMemRangeGetAttribute', 'servers::GlobalAttribute({0}, {1}, static_cast<int>({2}))'),
    ],
    'cuda': [
        (r'cuDeviceGetCount', 'servers::Total({0})'),
        (r'cuMemRangeGetAttribute', 'servers::GlobalAttribute({0}, {1}, static_cast<int>({2}))'),
        (r'cuMemGetAllocationPropertiesFromHandle', 'servers::GlobalPlace(&{0}->location)'),
        (r'cuCtxPushCurrent(_v2)?|cuCtxCreate(_v2|_v3)?', 'servers::Pushed()'),
        (r'cuCtxPopCurrent(_v2)?', 'servers::Popped()'),
        (r'cuCtxDestroy(_v2)?', 'if (current != nullptr && current == {0}) servers::Popped()'),
    ],
    'nvml': [
        (r'nvmlDeviceGetCount(_v2)?', 'servers::Total({0})'),
        (r'nvmlDeviceGetIndex', 'servers::GlobalHere({1})'),
    ],
    'npp': [(r'nppGetStreamContext', 'servers::GlobalHere(&{0}->nCudaDeviceId)')],
}
ON_SERVERS = {
    'cudart': {'Search': r'cudaDeviceGetByPCIBusId'},
    'cuda': {'Search': r'cuDeviceGetByPCIBusId'},
    'nvml': {'Search': r'nvmlDeviceGetHandleBy(UUID|UUIDV|Serial|PciBusId(_v2)?)',
             'Everywhere': r'nvmlInit(_v2|WithFlags)?|nvmlShutdown'},
}

AFTER = {
    'cublas': [
        (r'cublasSetPointerMode(_v2)?', 'PointerMode({0}, {1} == CUBLAS_POINTER_MODE_DEVICE)'),
        (r'cublasCreate(_v2)?', 'PointerMode(*{0}, false)'),
        (r'cublasDestroy(_v2)?', 'gvirtus::frontend::caches::ForgetHandle({0})'),
    ],
    'cusparse': [
        (r'cusparseSetPointerMode', 'PointerMode({0}, {1} == CUSPARSE_POINTER_MODE_DEVICE)'),
        (r'cusparseCreate', 'PointerMode(*{0}, false)'),
    ],
    'cudnn': [
        (r'cudnnSetAttnDescriptor', 'Call::FactorsOf({0}).count = {16}'),
        (r'cudnnSetRNNDataDescriptor', 'Call::FactorsOf({0}).count = {4} > 0 ? {4} : 0'),
        (r'cudnnSetSeqDataDescriptor', 'Call::FactorsOf({0}).count = {5}'),
        (r'cudnnSetSpatialTransformerNdDescriptor', 'dnn::Transformer({0}, {2}, {3}, {4})'),
    ],
    'cufft': [
        (r'cufftCreate', 'gvirtus_fft_devices(*{0}, 1)'),
        (r'cufftXtSetGPUs', 'gvirtus_fft_devices({0}, {1})'),
        (r'cufftDestroy', 'gvirtus_fft_devices({0}, 1)'),
        (r'cufftPlan1d', 'gvirtus_fft_extents(*{0}, {2}, {3}, {1}, 0, 0)'),
        (r'cufftPlan2d', 'gvirtus_fft_extents(*{0}, {3}, 1, {1}, {2}, 0)'),
        (r'cufftPlan3d', 'gvirtus_fft_extents(*{0}, {4}, 1, {1}, {2}, {3})'),
        (r'cufftPlanMany', 'gvirtus_fft_plan(*{0}, {9}, {10}, {1}, {2}, {3} ? {5} : 0, {6} ? {8} : 0)'),
        (r'cufftMakePlan1d', 'gvirtus_fft_extents({0}, {2}, {3}, {1}, 0, 0)'),
        (r'cufftMakePlan2d', 'gvirtus_fft_extents({0}, {3}, 1, {1}, {2}, 0)'),
        (r'cufftMakePlan3d', 'gvirtus_fft_extents({0}, {4}, 1, {1}, {2}, {3})'),
        (r'cufftMakePlanMany(64)?', 'gvirtus_fft_plan({0}, {9}, {10}, {1}, {2}, {3} ? {5} : 0, {6} ? {8} : 0)'),
    ],
    'cusolver': [
        (r'cusolverSp\w*csrperm_bufferSizeHost', 'Call::NeedHostWorkspace(*{9})'),
        (r'cusolverSp\w*csr(lu|chol)BufferInfoHost', 'Call::NeedHostWorkspace(*{9})'),
        (r'cusolverSp\w*csrqrBufferInfoHost', 'Call::NeedHostWorkspace(*{10})'),
        (r'cusolverRfSetup(Host|Device)', 'Call::FactorsOf({15}).rows = {0}'),
        (r'cusolverRfBatchSetupHost', 'Call::FactorsOf({16}).rows = {1}, Call::FactorsOf({16}).count = {0}'),
        (r'cusolverSpXcsrcholAnalysis', 'Call::FactorsOf({6}).rows = {1}'),
        (r'cusolverSpXcsrluAnalysisHost', 'Call::FactorsOf({6}).rows = {1}'),
        (r'cusolverSpXcsrluNnzHost', 'Call::FactorsOf({3}).lower = *{1}, Call::FactorsOf({3}).upper = *{2}'),
    ],
    'cusolverMg': [(r'cusolverMgDeviceSelect', 'Call::FactorsOf({0}).count = {1}')],
    'cudart': [
        UNIFIED,
        (r'cudaMalloc(Async|FromPoolAsync)?', DEVICE % ('*{0}', '{1}')),
        (r'cudaMallocPitch', DEVICE % ('*{0}', '*{1} * {3}')),
        (r'cudaMalloc3D', DEVICE % ('{0}->ptr', '{0}->pitch * {1}.height * {1}.depth')),
        (r'cudaExternalMemoryGetMappedBuffer', DEVICE % ('*{0}', '{2}->size')),
        (r'cudaGraphicsResourceGetMappedPointer', DEVICE % ('*{0}', '*{1}')),
        (r'cudaIpcOpenMemHandle|cudaMemPoolImportPointer|cudaGetSymbolAddress', 'AdoptDeviceMemory(*{0})'),
        (r'cudaLibraryGetGlobal', 'if ({0} != nullptr) ' + DEVICE % ('*{0}', '{1} ? *{1} : 1')),
        (r'cudaLibraryGetManaged', 'if ({0} && {1}) AdoptManagedMemory(*{0}, *{1})'),
        (r'cudaGetDeviceProperties(_v2)?', 'HideSharedMemory({0})'),
        (r'cudaDeviceGetAttribute', 'HideSharedMemory({0}, static_cast<int>({1}))'),
        (r'cudaDeviceReset|cudaThreadExit',
         'Frontend::ForgetCurrent(), gvirtus::frontend::caches::ForgetPrimaryContexts(), '
         'gvirtus::frontend::caches::ForgetContexts()'),
        (r'cudaSetDeviceFlags|cudaInitDevice', 'gvirtus::frontend::caches::ForgetPrimaryContexts()'),
    ],
    'cuda': [
        UNIFIED,
        (r'cuMemAlloc(_v2|Async|FromPoolAsync)', DEVICE % ('*{0}', '{1}')),
        (r'cuMemAllocPitch_v2', DEVICE % ('*{0}', '*{1} * {3}')),
        (r'cuMemMap', DEVICE % ('{0}', '{1}')),
        (r'cuLibraryGetGlobal', 'if ({0} != nullptr) ' + DEVICE % ('*{0}', '{1} ? *{1} : 1')),
        (r'cuLibraryGetManaged', 'if ({0} && {1}) AdoptManagedMemory(reinterpret_cast<void *>(*{0}), *{1})'),
        (r'cuDevicePrimaryCtx(Release|Reset)\w*',
         'Frontend::ForgetCurrent(), gvirtus::frontend::caches::ForgetPrimaryContexts(), '
         'gvirtus::frontend::caches::ForgetContexts()'),
        (r'cuCtx(Destroy\w*|Detach)', 'Frontend::ForgetCurrent(), gvirtus::frontend::caches::ForgetContexts()'),
        (r'cuDevicePrimaryCtxRe\w+', 'Frontend::ForgetCurrent(), gvirtus::frontend::caches::ForgetPrimaryContexts()'),
        (r'cuDevicePrimaryCtxSetFlags\w*', 'gvirtus::frontend::caches::ForgetPrimaryContexts()'),
        (r'cuCtx\w*(Current\w*|Create\w*|Destroy\w*)', 'Frontend::ForgetCurrent()'),
        (r'cuIpcOpenMemHandle\w*|cuMemPoolImportPointer', 'AdoptDeviceMemory(reinterpret_cast<void *>(*{0}))'),
    ],
}
