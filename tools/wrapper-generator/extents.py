"""Extents of the arrays that kernels read and write, for the programs that keep them in host memory.

The sizes come from the references of the libraries. {p} is the parameter and {e} the size of its elements, that of
a cudaDataType if the pointer has no type. Line, Vector, Grid and the others are in gvirtus/frontend/Call.h. Every
entry of ARRAYS is (function regex, parameter regex, action), as in rules.py, and the first match wins.

What is not here stays restricted: in particular areas whose size only the caller knows.
"""

import re


def array(extent):
    return 'Array({p}, %s)' % extent


def arrays(count, extent):
    return 'ArrayList({p}, %s, [&](std::int64_t) { return %s; })' % (count, extent)


def line(n):
    return 'Line(%s, {e})' % n


def vector(n, increment):
    return 'Vector(%s, %s, {e})' % (n, increment)


def grid(rows, columns, ld):
    return 'Grid(%s, %s, %s, {e})' % (rows, columns, ld)


def choice(condition, yes, no):
    return '%s ? %s : %s' % (condition, yes, no)


def least(a, b):
    return 'Least(%s, %s)' % (a, b)


def product(*factors):
    return ' * '.join(['Long(%s)' % factors[0]] + list(factors[1:]))


# ---------------------------------------------------------------------------------------------------------------------
# cuBLAS
# ---------------------------------------------------------------------------------------------------------------------
def blas(operation, form=''):
    return (r'(?i:cublas(?!Xt)[a-z0-9]{0,5}?(%s)(3m)?%s)(Ex|WithAlgo|Bias|_v2|_64)*' % (operation, form))


_N, _SIDE = 'Normal(%s)', choice('Left(side)', 'm', 'n')
_FULL = grid('n', 'n', 'lda')
_OPERAND = {p: grid(choice(_N % t, r, c), choice(_N % t, c, r), 'ld' + p.lower())
            for p, t, r, c in (('A', 'transa', 'm', 'k'), ('B', 'transb', 'k', 'n'))}
_RANK = {p: grid(choice(_N % 'trans', 'n', 'k'), choice(_N % 'trans', 'k', 'n'), 'ld' + p.lower()) for p in 'AB'}
_IN, _OUT = choice(_N % 'trans', 'n', 'm'), choice(_N % 'trans', 'm', 'n')
_RESULT = grid('m', 'n', 'ldc')
BLAS = [  # operations, and the extent of each of their arrays
    (r'asum|nrm2|amax|amin|axpy|copy|dot[uc]?|rotm?|scal|swap', {'x': vector('n', 'incx'), 'y': vector('n', 'incy')}),
    (r'gemv', {'A': grid('m', 'n', 'lda'), 'x': vector(_IN, 'incx'), 'y': vector(_OUT, 'incy')}),
    (r'gbmv', {'A': grid('Long(kl) + ku + 1', 'n', 'lda'), 'x': vector(_IN, 'incx'), 'y': vector(_OUT, 'incy')}),
    (r'ger[uc]?', {'A': grid('m', 'n', 'lda'), 'x': vector('m', 'incx'), 'y': vector('n', 'incy')}),
    (r'symv|hemv|syr2?|her2?|trmv|trsv', {'A': _FULL, 'x': vector('n', 'incx'), 'y': vector('n', 'incy')}),
    (r'spmv|hpmv|spr2?|hpr2?|tpmv|tpsv', {'AP': 'Packed(n, {e})', 'x': vector('n', 'incx'), 'y': vector('n', 'incy')}),
    (r'sbmv|hbmv|tbmv|tbsv', {'A': grid('Long(k) + 1', 'n', 'lda'), 'x': vector('n', 'incx'),
                              'y': vector('n', 'incy')}),
    (r'dgmm', {'A': grid('m', 'n', 'lda'), 'C': _RESULT, 'x': vector(choice('Left(mode)', 'm', 'n'), 'incx')}),
    (r'geam', {'A': grid(choice(_N % 'transa', 'm', 'n'), choice(_N % 'transa', 'n', 'm'), 'lda'),
               'B': grid(choice(_N % 'transb', 'm', 'n'), choice(_N % 'transb', 'n', 'm'), 'ldb'), 'C': _RESULT}),
    (r'gemm', {**_OPERAND, 'C': _RESULT}),
    (r'symm|hemm|trmm|trsm', {'A': grid(_SIDE, _SIDE, 'lda'), 'B': grid('m', 'n', 'ldb'), 'C': _RESULT}),
    (r'syrkx?|herkx?|syr2k|her2k', {**_RANK, 'C': grid('n', 'n', 'ldc')}),
    (r'tpttr|trttp', {'A': _FULL, 'AP': 'Packed(n, {e})'}),
]
_GROUP = ('ArrayList({p}, Sum(group_size, group_count), [&](std::int64_t i) { const auto g = GroupOf(group_size, i); '
          'return Grid(%s, %s, ld%s_array[g], {e}); })')
CUBLAS = [
    (blas('gemm', 'GroupedBatched'), 'Aarray', _GROUP % (
        'Normal(transa_array[g]) ? m_array[g] : k_array[g]', 'Normal(transa_array[g]) ? k_array[g] : m_array[g]', 'a')),
    (blas('gemm', 'GroupedBatched'), 'Barray', _GROUP % (
        'Normal(transb_array[g]) ? k_array[g] : n_array[g]', 'Normal(transb_array[g]) ? n_array[g] : k_array[g]', 'b')),
    (blas('gemm', 'GroupedBatched'), 'Carray', _GROUP % ('m_array[g]', 'n_array[g]', 'c')),
    # LAPACK for many small matrices. The pivots and the codes are arrays in device memory, unless there is one code.
    (r'cublas.getr[fsi]Batched', r'P|devIpiv', array(line(product('n', 'batchSize')))),
    (r'cublas.(getrf|getri|matinv)Batched', r'info', array(line('batchSize'))),
    (r'cublas.gelsBatched', r'devInfoArray', array(line('batchSize'))),
    (r'cublas.(getr[fsi]|matinv)Batched', r'A|Aarray', arrays('batchSize', _FULL)),
    (r'cublas.getriBatched', r'C', arrays('batchSize', grid('n', 'n', 'ldc'))),
    (r'cublas.matinvBatched', r'Ainv', arrays('batchSize', grid('n', 'n', 'lda_inv'))),
    (r'cublas.getrsBatched', r'Barray', arrays('batchSize', grid('n', 'nrhs', 'ldb'))),
    (r'cublas.ge(qrf|ls)Batched', r'Aarray', arrays('batchSize', grid('m', 'n', 'lda'))),
    (r'cublas.geqrfBatched', r'TauArray', arrays('batchSize', line(least('m', 'n')))),
    (r'cublas.gelsBatched', r'Carray', arrays('batchSize', grid('Most(m, n)', 'nrhs', 'ldc'))),
]
for _operation, _parameters in BLAS:
    for _p, _extent in _parameters.items():
        CUBLAS += [
            (blas(_operation), '[sdcz]?' + _p, array(_extent)),
            (blas(_operation, 'StridedBatched'), _p, array('Repeated(%s, stride%s, batchCount, {e})' % (_extent, _p))),
            (blas(_operation, 'Batched'), _p + '(array)?', arrays('batchCount', _extent)),
        ]

# ---------------------------------------------------------------------------------------------------------------------
# cuSOLVER
# ---------------------------------------------------------------------------------------------------------------------
_MIN = least('m', 'n')
_A = grid('m', 'n', 'lda')


def dense(routines, parameters):
    """Routines of the dense solver, with a prefix for the type; X, or a capital as in Getrf, is for all of them."""
    return [(r'cusolverDn([SDCZ]{1,2}|X)?(?i:%s)' % routines, p, array(e)) for p, e in parameters.items()]


def batch(extent, stride):
    return 'Repeated(%s, %s, batchSize, {e})' % (extent, stride)


_VECTORS = 'jobz == CUSOLVER_EIG_MODE_NOVECTOR ? 0 : '
_JOB = "job%s == 'A' ? %s : job%s == 'S' ? Least(m, n) : 0"
_LEFT = choice('side == CUBLAS_SIDE_LEFT', 'm', 'n')
_PIVOTS = line('n')
_IRS = {'dA': grid('n', 'n', 'ldda'), 'dipiv': _PIVOTS, 'dB': grid('n', 'nrhs', 'lddb'), 'dX': grid('n', 'nrhs', 'lddx')}
CUSOLVER = [
    # They look at the sizes only. The arrays may not exist yet, and nothing may follow their address.
    (r'cusolverDn\w*[bB]ufferSize\w*', r'(d_?)?([ABCDEHSUVWXdeh]|VT|tau|TAU[QP]?|[iI]piv|Workspace)|devIpiv', 'Opaque({p})'),
    (r'cusolverDn\w*Batched', r'info|infoArray|(d_)?info', array(line('batchSize'))),
    (r'cusolverDn\w*', r'(d_|dev)?[iI]nfo', array(line('1'))),
    (r'cusolverDn[SDCZ]getrf', r'Workspace', 'WorkArea([&] { int n_ = 0; return %s_bufferSize(handle, m, n, A, lda, &n_) == '
                                             'CUSOLVER_STATUS_SUCCESS ? %s : -1; }())' % ('{f}', product('n_', '{e}'))),
    (r'cusolverDn\w*', r'(d_)?[wW]ork|Workspace', 'WorkArea(%s)' % product('{lwork}', '{e}')),
    (r'cusolverDn\w*', r'dWorkspace', 'WorkArea(lwork_bytes)'),
    (r'cusolverDnX\w*', r'bufferOnDevice', 'WorkArea(workspaceInBytesOnDevice)'),
    (r'cusolverDn[SDCZHBKEXY]{2}gels', r'dA', array(grid('m', 'n', 'ldda'))),
    (r'cusolverDn[SDCZHBKEXY]{2}gels', r'dB', array(grid('m', 'nrhs', 'lddb'))),
    (r'cusolverDn[SDCZHBKEXY]{2}gels', r'dX', array(grid('n', 'nrhs', 'lddx'))),
] + [(r'cusolverDn[SDCZHBKEXY]{2}gesv', p, array(e)) for p, e in _IRS.items()] + \
    dense('getrf|geqrf|gebrd', {'A': _A, 'ipiv|devIpiv|TAU[QP]?|tau|D': line(_MIN), 'E': line(_MIN + ' - 1')}) + \
    dense('getrs|potrs|sytrs|hetrs', {'A': grid('n', 'n', 'lda'), 'ipiv|devIpiv': _PIVOTS, 'B': grid('n', 'nrhs', 'ldb')}) + \
    dense('potrf|potri|lauum|trtri|sytrf|sytri|hetrf', {'A': grid('n', 'n', 'lda'), 'ipiv': _PIVOTS}) + \
    dense('gesvd', {'A': _A, 'S': line(_MIN), 'U': grid('m', _JOB % ('u', 'm', 'u'), 'ldu'), 'rwork': line(_MIN + ' - 1'),
                    'VT': grid(_JOB % ('vt', 'n', 'vt'), 'n', 'ldvt')}) + \
    dense('gesvdj', {'A': _A, 'S': line(_MIN), 'U': grid('m', _VECTORS + '(econ ? %s : m)' % _MIN, 'ldu'),
                     'V': grid('n', _VECTORS + '(econ ? %s : n)' % _MIN, 'ldv')}) + \
    dense('gesvdjBatched', {
        'A': batch(_A, 'Long(lda) * n'), 'S': line(product(_MIN, 'batchSize')),
        'U': batch(grid('m', _VECTORS + 'm', 'ldu'), 'Long(ldu) * m'),
        'V': batch(grid('n', _VECTORS + 'n', 'ldv'), 'Long(ldv) * n')}) + \
    dense('gesvdaStridedBatched', {
        'd_A': batch(_A, 'strideA'), 'd_S': batch(line('rank'), 'strideS'),
        'd_U': batch(grid('m', _VECTORS + 'rank', 'ldu'), 'strideU'),
        'd_V': batch(grid('n', _VECTORS + 'rank', 'ldv'), 'strideV')}) + \
    dense('(sy|he)(ev[dj]|evdx|gv[dj]|gvdx)', {'A': grid('n', 'n', 'lda'), 'B': grid('n', 'n', 'ldb'), 'W': line('n')}) + \
    dense('(sy|he)evjBatched', {'A': batch(grid('n', 'n', 'lda'), 'Long(lda) * n'), 'W': line(product('n', 'batchSize'))}) + \
    dense('(sy|he)trd', {'A': grid('n', 'n', 'lda'), 'd': line('n'), 'e|tau': line('Long(n) - 1')}) + \
    dense('(or|un)gbr', {'A': _A, 'tau': line('side == CUBLAS_SIDE_LEFT ? Least(m, k) : Least(n, k)')}) + \
    dense('(or|un)gqr', {'A': _A, 'tau': line('k')}) + \
    dense('(or|un)gtr', {'A': grid('n', 'n', 'lda'), 'tau': line('Long(n) - 1')}) + \
    dense('(or|un)mqr', {'A': grid(_LEFT, 'k', 'lda'), 'tau': line('k'), 'C': grid('m', 'n', 'ldc')}) + \
    dense('(or|un)mtr', {'A': grid(_LEFT, _LEFT, 'lda'), 'tau': line('Long(%s) - 1' % _LEFT), 'C': grid('m', 'n', 'ldc')}) + \
    dense('polar', {'A': grid('M', 'N', 'lda'), 'H': grid('N', 'N', 'ldh'), 'd_res_nrm|d_A_nrmF|d_rcond': line('1')}) + [
    # The rows of the matrix that are exchanged are only known from the pivots.
    (r'cusolverDn.laswp', r'devIpiv', array(vector('k2', 'incx'))),
    (r'cusolverDn.potrfBatched', r'Aarray', arrays('batchSize', grid('n', 'n', 'lda'))),
    (r'cusolverDn.potrsBatched', r'A', arrays('batchSize', grid('n', 'n', 'lda'))),
    (r'cusolverDn.potrsBatched', r'B', arrays('batchSize', grid('n', 'nrhs', 'ldb'))),

    (r'cusolverSp(?!\w*Host)\w*Batched', r'csrVal\w*', array(line(product('{nnz}', 'batchSize')))),
    (r'cusolverSp(?!\w*Host)\w*Batched', r'b', array(line(product('m', 'batchSize')))),
    (r'cusolverSp(?!\w*Host)\w*Batched', r'x', array(line(product('n', 'batchSize')))),
    (r'cusolverSp(?!\w*Host)\w*', r'csr(Val|ColInd)\w*', array(line('{nnz}'))),
    (r'cusolverSp(?!\w*Host)\w*', r'csrRowPtr\w*', array(line('Long({rows}) + 1'))),
    (r'cusolverSp(?!\w*Host)\w*', r'b|x0', array(line('{rows}'))),
    (r'cusolverSp(?!\w*Host)\w*csrqr\w*', r'x', array(line('n'))),
    (r'cusolverSp(?!\w*Host)\w*', r'x', array(line('{rows}'))),
    (r'cusolverSp(?!\w*Host)\w*csreigvsi', r'mu', array(line('1'))),
    (r'cusolverSp(?!\w*Host)\w*csrcholDiag', r'diag', array(line('Call::FactorsOf(info).rows ? Call::FactorsOf(info).rows : kUnknown'))),

    (r'cusolverRf(SetupDevice|ResetValues|BatchResetValues)', r'csrRowPtr.', array(line('Long(n) + 1'))),
    (r'cusolverRf(SetupDevice|ResetValues|BatchResetValues)', r'csr(ColInd|Val)A', array(line('nnzA'))),
    (r'cusolverRfSetupDevice', r'csr(ColInd|Val)L', array(line('nnzL'))),
    (r'cusolverRfSetupDevice', r'csr(ColInd|Val)U', array(line('nnzU'))),
    (r'cusolverRf(SetupDevice|ResetValues|BatchResetValues)', r'[PQ]', array(line('n'))),
    (r'cusolverRfSolve', r'[PQ]', array(line('Call::FactorsOf(handle).rows ? Call::FactorsOf(handle).rows : kUnknown'))),
    (r'cusolverRfSolve', r'Temp', array(grid('ldt', 'nrhs', 'ldt'))),
    (r'cusolverRfSolve', r'XF', array(grid('Call::FactorsOf(handle).rows ? Call::FactorsOf(handle).rows : kUnknown', 'nrhs', 'ldxf'))),
]

# ---------------------------------------------------------------------------------------------------------------------
# cuSPARSE
# ---------------------------------------------------------------------------------------------------------------------
_COUNTED = r'(?:csric02|csrilu02|csru2csr|csr2csru|csrcolor|csrgeam2|pruneCsr2csr|csrsort|csr2csc|csr2csr_compress|csrgeam2Nnz)'


def sparse(functions, parameters):
    return [(r'cusparse[SDCZHX]?(%s)' % functions, p, array(e)) for p, e in parameters.items()]


def compressed(m, n, nnz, row, column, letter='A', start=r'(csr|bsr)(Sorted)?', block=''):
    """The three arrays of a matrix of m rows, or blocks of them."""
    return {start + 'RowPtr' + letter: line('Long(%s) + 1' % m), start + 'ColInd' + letter: line(nnz),
            start + 'Val' + letter + '(_valM)?': line(product(nnz, row, column) if row != '1' else nnz)}


def blocks(n, size):
    return '((Long(%s) + %s - 1) / %s)' % (n, size, size)


_BLOCKS = r'bsric02|bsrilu02|bsrsv2|bsrsm2|bsrmv|bsrmm|bsrxmv'
_STEPS = r'(_analysis|_solve|_bufferSize(Ext)?)?'
_ROWS_B, _ROWS_2 = product('mb', '{block}'), product('nb', 'blockDim')
_CSR_ENTRIES = 'Entries(csrSortedRowPtrA, m)'
_BSR_ENTRIES = 'Entries(bsrSortedRowPtrA, mb)'
CUSPARSE = [
    # The third matrix is an argument of these only to have the same signature: it does not exist yet.
    (r'cusparse\w*_bufferSize(Ext)?', r'(csr|bsr)Sorted\w+C|csc\w+', 'Opaque({p})'),
] + sparse('csr2csr_compress', {
    'nnzPerRow': line('m'), 'csrSorted(Val|ColInd)C': line('Total(nnzPerRow, m)'), 'csrSortedRowPtrC': line('Long(m) + 1')}) + \
    sparse('nnz_compress', {'nnzPerRow': line('m')}) + \
    sparse('nnz', {'A': grid('m', 'n', 'lda'), 'nnzPerRowCol': line('dirA == CUSPARSE_DIRECTION_ROW ? m : n')}) + \
    sparse('prune(Csr|Dense)2csr(Nnz)?(ByPercentage)?(_bufferSizeExt)?', {
        'A': grid('m', 'n', 'lda'), 'csr(Sorted)?RowPtrC': line('Long(m) + 1'),
        'csrSorted(Val|ColInd)C': line('Entries(csrSortedRowPtrC, m)')}) + \
    sparse('csrgeam2(Nnz)?(_bufferSizeExt)?', {
        **compressed('m', 'n', 'nnzB', '1', '1', 'B'), 'csrSortedRowPtrC': line('Long(m) + 1'),
        'csrSorted(Val|ColInd)C': line('Entries(csrSortedRowPtrC, m)')}) + \
    sparse('csr2bsr(Nnz)?|csr2gebsr(Nnz|_bufferSize(Ext)?)?|nnz_compress', compressed('m', 'n', _CSR_ENTRIES, '1', '1', 'A')) + \
    sparse('csr2bsr(Nnz)?', compressed(blocks('m', 'blockDim'), '', 'Entries(bsrSortedRowPtrC, %s)' % blocks('m', 'blockDim'),
                                       'blockDim', 'blockDim', 'C')) + \
    sparse('csr2gebsr(Nnz)?', compressed(blocks('m', 'rowBlockDim'), '', 'Entries(bsrSortedRowPtrC, %s)' % blocks('m', 'rowBlockDim'),
                                         'rowBlockDim', 'colBlockDim', 'C')) + \
    sparse('bsr2csr', {**compressed('mb', '', _BSR_ENTRIES, 'blockDim', 'blockDim'),
                       'csrSortedRowPtrC': line(product('mb', 'blockDim') + ' + 1'),
                       'csrSorted(Val|ColInd)C': line(product(_BSR_ENTRIES, 'blockDim', 'blockDim'))}) + \
    sparse('gebsr2csr', {**compressed('mb', '', _BSR_ENTRIES, 'rowBlockDim', 'colBlockDim'),
                         'csrSortedRowPtrC': line(product('mb', 'rowBlockDim') + ' + 1'),
                         'csrSorted(Val|ColInd)C': line(product(_BSR_ENTRIES, 'rowBlockDim', 'colBlockDim'))}) + \
    sparse('gebsr2gebsc(_bufferSize(Ext)?)?', {
        **compressed('mb', '', 'nnzb', 'rowBlockDim', 'colBlockDim', ''), 'bscVal': line(product('nnzb', 'rowBlockDim', 'colBlockDim')),
        'bscRowInd': line('nnzb'), 'bscColPtr': line('Long(nb) + 1')}) + \
    sparse('gebsr2gebsr(Nnz|_bufferSize(Ext)?)?', {
        **compressed('mb', '', 'nnzb', 'rowBlockDimA', 'colBlockDimA'),
        **compressed(blocks(product('mb', 'rowBlockDimA'), 'rowBlockDimC'),
                     '', 'Entries(bsrSortedRowPtrC, %s)' % blocks(product('mb', 'rowBlockDimA'), 'rowBlockDimC'),
                     'rowBlockDimC', 'colBlockDimC', 'C')}) + \
    sparse('(%s)%s' % (_BLOCKS, _STEPS), {
        'bsrSortedMaskPtrA': line('sizeOfMask'), 'bsrSortedEndPtrA': line('mb'),
        **{k.replace('RowPtrA', 'RowPtrA?').replace('ColIndA', 'ColIndA?').replace('ValA', 'ValA?'): v.replace('blockDim', '{block}')
           for k, v in compressed('mb', '', 'nnzb', 'blockDim', 'blockDim').items()}}) + \
    sparse('bsrx?mv', {'x': line(choice(_N % 'transA', product('nb', 'blockDim'), product('mb', 'blockDim'))),
                       'y': line(choice(_N % 'transA', product('mb', 'blockDim'), product('nb', 'blockDim')))}) + \
    sparse('bsrsv2_solve', {'f|x': line(_ROWS_B)}) + \
    sparse('bsrsm2_solve', {
        'B': grid(choice(_N % 'transXY', _ROWS_B, 'n'), choice(_N % 'transXY', 'n', _ROWS_B), 'ldb'),
        'X': grid(choice(_N % 'transXY', _ROWS_B, 'n'), choice(_N % 'transXY', 'n', _ROWS_B), 'ldx')}) + \
    sparse('bsrmm', {
        'B': grid(choice(_N % 'transB', product('kb', '{block}'), 'n'), choice(_N % 'transB', 'n', product('kb', '{block}')), 'ldb'),
        'C': grid(_ROWS_B, 'n', 'ldc')}) + \
    sparse('csrcolor', {'coloring|reordering': line('m')}) + \
    sparse('gemvi', {'A': grid('m', 'n', 'lda'), 'xVal|xInd': line('nnz'), 'y': line(choice(_N % 'transA', 'm', 'n'))}) + \
    sparse('g[tp]svInterleavedBatch(_bufferSizeExt)?', {'d[slwu]?|x': line(product('m', 'batchCount'))}) + \
    sparse('gtsv2StridedBatch(_bufferSizeExt)?', {'d[lu]?|x': 'Repeated(%s, batchStride, batchCount, {e})' % line('m')}) + \
    sparse('gtsv2(_nopivot)?(_bufferSizeExt)?', {'d[lu]?': line('m'), 'B': grid('m', 'n', 'ldb')}) + \
    sparse('CreateIdentityPermutation', {'p': line('n')}) + \
    sparse('coo2csr|csr2coo', {'cooRowInd': line('nnz'), 'csrSortedRowPtr': line('Long(m) + 1')}) + [
    (r'cusparseXc(oo|sc|sr)sort\w*', r'P|coo\w+|cscRowInd\w*|csrColInd\w*', array(line('nnz'))),
    (r'cusparseXcscsort\w*', r'cscColPtr\w*', array(line('Long(n) + 1'))),
    (r'cusparseCsr2cscEx2', r'csrVal|cscVal', array('Line(nnz, DataTypeSize(valType))')),
    (r'cusparseCsr2cscEx2', r'cscColPtr', array(line('Long(n) + 1'))),
    (r'cusparseCsr2cscEx2', r'cscRowInd', array(line('nnz'))),
    (r'(?i:cusparse[SDCZHX]?%s)\w*' % _COUNTED, r'csr(Sorted)?(Val|ColInd)A?(_valM)?', array(line('{nnz}'))),
    (r'(?i:cusparse[SDCZHX]?%s)\w*' % _COUNTED, r'csr(Sorted)?RowPtrA?', array(line('Long(m) + 1'))),
]

# ---------------------------------------------------------------------------------------------------------------------
# cuDNN: the descriptors tell how long the tensors are, see cudnn_client.h
# ---------------------------------------------------------------------------------------------------------------------
_MINIBATCH = ('[&] { cudnnDataType_t type; int found = 0, sizes[8] = {}, strides[8] = {}; return cudnnGetTensorNdDescriptor('
              'probsDesc, 8, &type, &found, sizes, strides) == CUDNN_STATUS_SUCCESS ? Long(sizes[1]) : kUnknown; }()')


def declared(descriptor):
    return array(line('Call::FactorsOf(%s).count ? Call::FactorsOf(%s).count : kUnknown' % (descriptor, descriptor)))


def tensor(descriptor):
    return array('dnn::Tensor(%s)' % descriptor)


def sequences(descriptor):
    return array('dnn::Sequences(%s)' % descriptor)


def _tensors(functions, **descriptors):
    """{descriptor: names of the arrays}, and with the suffix "Data" that some functions use."""
    return [(functions, '(%s)(Data)?' % names, tensor(d)) for d, names in descriptors.items()]


def _causal(functions, arrays):
    return [(functions, names, array('dnn::Numbers(%s, %s)' % (n, t))) for names, n, t in arrays]


_IMAGE = 'Long(batch) * dim * seqLen'
_RNN, _ATTENTION = r'cudnnRNN(Forward|Backward\w+)', r'cudnnMultiHeadAttn(Forward|Backward\w+)'

CUDNN = [
    # What the library prepares for the other direction goes back to the program; the work areas do not.
    (r'cudnn\w+', r'work[sS]pace', 'WorkArea({work})'),
    (r'cudnn\w+', r'reserveSpace', array('Line({reserve}, 1)')),
    (r'cudnnGetRNNWeightParams', r'weightSpace', 'Remote(reinterpret_cast<std::uintptr_t>({p}))'),  # only to add to it
    (r'cudnnGetMultiHeadAttnWeights', r'weights', 'Remote(reinterpret_cast<std::uintptr_t>({p}))'),
    # Recurrent networks and attention.
    (_RNN, r'd?x', sequences('xDesc')),
    (_RNN, r'd?y', sequences('yDesc')),
    (_RNN, r'd?h[xy]', tensor('hDesc')),
    (_RNN, r'd?c[xy]', tensor('cDesc')),
    (_RNN, r'd?weightSpace', array('Line(weightSpaceSize, 1)')),
    (_ATTENTION, r'd?weights', array('Line(weightSizeInBytes, 1)')),
    (r'cudnnMultiHeadAttnForward', r'queries|residuals', sequences('qDesc')),
    (r'cudnnMultiHeadAttnForward', r'keys', sequences('kDesc')),
    (r'cudnnMultiHeadAttnForward', r'values', sequences('vDesc')),
    (r'cudnnMultiHeadAttnForward', r'out', sequences('oDesc')),
    (r'cudnnMultiHeadAttnBackwardData', r'dout', sequences('doDesc')),
    (r'cudnnMultiHeadAttnBackwardData', r'd?queries', sequences('dqDesc')),
    (r'cudnnMultiHeadAttnBackwardData', r'd?keys', sequences('dkDesc')),
    (r'cudnnMultiHeadAttnBackwardData', r'd?values', sequences('dvDesc')),
    (r'cudnnMultiHeadAttnBackwardWeights', r'dout', sequences('doDesc')),
    (r'cudnnMultiHeadAttnBackwardWeights', r'queries', sequences('qDesc')),
    (r'cudnnMultiHeadAttnBackwardWeights', r'keys', sequences('kDesc')),
    (r'cudnnMultiHeadAttnBackwardWeights', r'values', sequences('vDesc')),
    (r'cudnnCTCLoss_v8', r'probs', tensor('probsDesc')),
    (r'cudnnCTCLoss_v8', r'gradients', tensor('gradientsDesc')),
    (r'cudnnCTCLoss_v8', r'costs', array('dnn::Costs(probsDesc)')),
    # Convolutions.
    (r'cudnnTransformFilter', r'srcData', array('dnn::Filter(srcDesc)')),
    (r'cudnnTransformFilter', r'destData', array('dnn::Filter(destDesc)')),
    (r'cudnnReorderFilterAndBias', r'(reorderedF|f)ilterData', array('dnn::Filter(filterDesc)')),
    (r'cudnnReorderFilterAndBias', r'(reorderedB|b)iasData', array('dnn::Bias(filterDesc)')),
    (r'cudnnIm2Col', r'colBuffer', array('dnn::Columns(xDesc, wDesc, convDesc)')),
    (r'cudnn(?!Get)\w+', r'w', array('dnn::Filter({filter})')),
    (r'cudnn(?!Get)\w+', r'dw', array('dnn::Filter({filter})')),
    (r'cudnnFindConvolutionBackwardFilterAlgorithmEx', r'y', tensor('dyDesc')),
    # Normalizations.
    *_tensors(r'cudnnBatchNormalizationBackward\w*', dBnScaleBiasDesc=r'd?[bB]n(Scale|Bias)(Result)?|saved\w+'),
    *_tensors(r'cudnnBatchNormalization\w+', bnScaleBiasMeanVarDesc=r'bn(Scale|Bias)|estimated\w+|result\w+'),
    *_tensors(r'cudnnNormalizationBackward', dNormScaleBiasDesc=r'(n|dN)orm(Scale|Bias)', normMeanVarDesc=r'saved\w+'),
    *_tensors(r'cudnnNormalization\w+', normScaleBiasDesc=r'norm(Scale|Bias)',
              normMeanVarDesc=r'estimated\w+|running\w+|result\w+'),
    *_tensors(r'cudnnDivisiveNormalizationForward', xDesc='x|means|temp2?', yDesc='y'),
    *_tensors(r'cudnnDivisiveNormalizationBackward', xDesc='x|means|temp2?|dy', dXdMeansDesc='dx|dMeans'),
    # Spatial transformations.
    (r'cudnnSpatialTf\w+', r'd?theta', array('dnn::Theta(stDesc)')),
    (r'cudnnSpatialTf\w+', r'd?grid', array('dnn::Coordinates(stDesc)')),
    (r'cudnnReduceTensor', r'indices', array('Line(indicesSizeInBytes, 1)')),
    *_tensors(r'cudnnDropoutForward', xdesc='x', ydesc='y'),
    *_tensors(r'cudnnDropoutBackward', dydesc='dy', dxdesc='dx'),
    # Convolutions of sequences.
    *_causal(r'cudnnB2BCausalConv1d\w+', [(r'd?x', _IMAGE + ' * 3', 'dataType'), (r'y|yGated|dy', _IMAGE, 'dataType'),
                                          (r'weightsProj', 'Long(dim) * 3 * kernelSizeProj', 'dataType'),
                                          (r'weightsMixer', 'Long(dim) * kernelSizeMixer', 'dataType'),
                                          (r'skipBias', 'dim', 'dataType'),
                                          (r'dweightsProj', 'Long(dim) * 3 * kernelSizeProj', 'dwDataType'),
                                          (r'dweightsMixer', 'Long(dim) * kernelSizeMixer', 'dwDataType'),
                                          (r'dskipBias', 'dim', 'dwDataType')]),
    *_causal(r'cudnn\w*CausalConv1d\w+', [(r'd?[xy]', _IMAGE, 'dataType'), (r'weight', 'Long(dim) * kernelSize', 'dataType'),
                                          (r'bias', 'dim', 'dataType')]),
    *_causal(r'cudnn\w*FFTCausalConv1d\w+', [(r'dweight', 'Long(dim) * kernelSize', 'dataType')]),
    *_causal(r'cudnn\w*CausalConv1d\w+', [(r'dweight', 'Long(dim) * kernelSize', 'dwDataType'), (r'dbias', 'dim', 'dwDataType')]),
    # In the others the descriptor has the name of the tensor: "x" or "xData", and "xDesc".
    (r'cudnn\w+', r'(A|B|C|x|y|z|bias|db|dx|dy|dz|srcData|destData)(Data)?', '{tensor}'),
    (r'cudnnRNN\w+', r'devSeqLengths', declared('xDesc')),
    (r'cudnnMultiHeadAttnForward', r'devSeqLengthsQO', declared('qDesc')),
    (r'cudnnMultiHeadAttnForward', r'devSeqLengthsKV', declared('kDesc')),
    (r'cudnnMultiHeadAttnBackwardData', r'devSeqLengthsDQDO', declared('doDesc')),
    (r'cudnnMultiHeadAttnBackwardData', r'devSeqLengthsDKDV', declared('dkDesc')),
    (r'cudnnCTCLoss_v8', r'labelLengths|inputLengths', array(line(_MINIBATCH))),
    (r'cudnnCTCLoss_v8', r'labels', array(line('Total(labelLengths, %s)' % _MINIBATCH))),
]

# ---------------------------------------------------------------------------------------------------------------------
# NPP
# ---------------------------------------------------------------------------------------------------------------------
_ENTRIES = '(nBitSize > 0 && nBitSize <= 16 ? 1 << nBitSize : 0)'
NPP = [
    (r'nppiLUT_Trilinear\w*', r'pValues', array(line(product('aLevels[0]', 'aLevels[1]', 'aLevels[2]')))),
    (r'nppiLUT_\w*_A?C[34]\w*', r'pValues|pLevels', 'HostList({p}, {channels}, [&](std::int64_t i) { return Line(nLevels[i], {e}); })'),
    (r'nppiLUT_\w*', r'pValues|pLevels', array(line('nLevels'))),
    (r'nppiLUTPalette_\w*24u\w*', r'pTable', array(line('3 * ' + _ENTRIES))),
    (r'nppiLUTPalette\w*', r'pTable', array(line(_ENTRIES))),
    (r'nppiLUTPalette\w*', r'pTables', 'HostList({p}, {dimension}, [&](std::int64_t) { return %s; })' % line(_ENTRIES)),
    (r'nppiHistogram(Even|Range)_\w*_A?C[34]\w*', r'pHist',
     'HostList({p}, {channels}, [&](std::int64_t i) { return Line(nLevels[i] - 1, {e}); })'),
    (r'nppiHistogramRange_\w*_A?C[34]\w*', r'pLevels', 'HostList({p}, {channels}, [&](std::int64_t i) { return Line(nLevels[i], {e}); })'),
    (r'nppiHistogram(Even|Range)_\w*', r'pHist', array(line('nLevels - 1'))),
    (r'nppiHistogramRange_\w*', r'pLevels', array(line('nLevels'))),
    (r'nppiRemap_\w*', r'pXMap', array('Image(nXMapStep, oDstSizeROI.width, oDstSizeROI.height, {e})')),
    (r'nppiRemap_\w*', r'pYMap', array('Image(nYMapStep, oDstSizeROI.width, oDstSizeROI.height, {e})')),
    (r'nppiSqrIntegral\w*', r'pSqr', array('Image(nSqrStep, oSrcROI.width + 1, oSrcROI.height + 1, {e})')),
    (r'nppiRectStdDev\w*', r'pSqr', array('Image(nSqrStep, oSizeROI.width + oRect.x + oRect.width, '
                                          'oSizeROI.height + oRect.y + oRect.height, {e})')),
    (r'nppiSegmentWatershed\w*', r'pMarkerLabels', array('Image(nMarkerLabelsStep, oSizeROI.width, oSizeROI.height, {e})')),
    (r'nppi\w*Batch\w*', r'pNewMaxLabelIDList', array(line('nBatchSize'))),
    (r'nppiHistogramOfGradientsBorder_\w*', r'pDstWindowDescriptorBuffer', array(
        'Line([&] { int size = 0; return nppiHistogramOfGradientsBorderGetDescriptorsSize(oHOGConfig, nLocations, &size) >= 0 ? '
        'Long(size) : kUnknown; }(), 1)')),
    (r'nppiQualityIndex\w*_AC4\w*', r'pDst', array(line('3'))),
    (r'nppiQualityIndex\w*', r'pDst', array(line('{channels}'))),
    (r'npp[is]Free', r'pData|pValues', 'Opaque({p})'),
    (r'nppsCauchyDD2\w*', r'pD2FVal', array(line('nLength'))),
]

# Functions that tell the size of the work area of others: (function regex, name of the other).
# Those with the same name and GetBufferSize, or GetBufferHostSize, before the types are found without help.
WORK_AREAS = [
    (r'nppiMean_StdDev_(\w+)', r'nppiMeanStdDevGetBufferHostSize_\1'),
    (r'nppiWMSSSIM_(\w+)', r'nppiWMSSSIMGetBufferHostSize_\1'),
    (r'nppi(Norm|NormDiff|NormRel)_(Inf|L1|L2)_(\w+)', r'nppi\1\2GetBufferHostSize_\3'),
    (r'npps(Norm|NormDiff)_(Inf|L1|L2|L2Sqr)_(\w+)', r'npps\1\2GetBufferSize_\3'),
    (r'nppiFilterUnsharpBorder_(\w+)', r'nppiFilterUnsharpGetBufferSize_\1'),
    (r'nppiFilter(CannyBorder|HarrisCornersBorder|HoughLine)(Region)?_\w+', r'nppiFilter\1GetBufferSize'),
    (r'nppiSegmentWatershed_(8u|16u)_C1IR(\w*)', r'nppiSegmentWatershedGetBufferSize_\1_C1R\2'),
    (r'nppiMorph\w+Border_(\w+)', r'nppiMorphGetBufferSize_\1'),
    (r'nppiFilterBoxBorderAdvanced_64f\w*', 'nppiFilterBoxBorderAdvancedGetDeviceBufferSize_64'),
    (r'nppiFilterBoxBorderAdvanced_\w*', 'nppiFilterBoxBorderAdvancedGetDeviceBufferSize'),
    (r'nppiFloodFill\w*', 'nppiFloodFillGetBufferSize'),
    (r'nppiLabelMarkersUF_\w*', 'nppiLabelMarkersUFGetBufferSize_32u_C1R'),
    (r'nppiCompressMarkerLabelsUF_\w*', 'nppiCompressMarkerLabelsGetBufferSize_32u_C1R'),
    (r'nppiDistanceTransform(Abs)?PBA_\w*', 'nppiDistanceTransformPBAGetAntialiasingBufferSize'),
    (r'nppiSignedDistanceTransform(Abs)?PBA_\w*', 'nppiSignedDistanceTransformPBAGetAntialiasingBufferSize'),
    (r'nppiHistogramOfGradientsBorder_\w*', 'nppiHistogramOfGradientsBorderGetBufferSize'),
    (r'nppiCrossCorr(Full|Same|Valid)_NormLevelAdvanced_\w*', r'nppiCrossCorr\1_NormLevel_GetAdvancedScratchBufferSize'),
    (r'nppiResizeSqrPixel_8u_C1R_Advanced\w*', 'nppiResizeAdvancedGetBufferHostSize_8u_C1R'),
]
WORK_PARAMETERS = r'pBuffer(64)?|pScratchBuffer|pAdvancedScratchBuffer|pAntialiasingDeviceBuffer|pDevice(Memory)?Buffer'
# The same for areas that do not keep their name: (function regex, parameter, name of the other).
OTHER_AREAS = [
    (r'nppiDistanceTransform(Abs)?PBA_\w*', 'pDeviceBuffer', 'nppiDistanceTransformPBAGetBufferSize'),
    (r'nppiSignedDistanceTransform(Abs)?PBA_32f_\w*', 'pDeviceBuffer', 'nppiSignedDistanceTransformPBAGetBufferSize'),
    (r'nppiSignedDistanceTransform(Abs)?PBA_\w*', 'pDeviceBuffer', 'nppiSignedDistanceTransformPBAGet64fBufferSize'),
    (r'nppiCrossCorr(Full|Same|Valid)_NormLevel(?:Advanced)?_(\w+)', 'pDeviceBuffer', r'nppi\1NormLevelGetBufferHostSize_\2'),
]
# Lists of images in device memory, which a program may have in its own.
DESCRIPTORS = r'Nppi(ImageDescriptor|BufferDescriptor|\w+BatchCXR|ResizeBatchROI_Advanced)'

# ---------------------------------------------------------------------------------------------------------------------
# NPP: the images. Their geometry follows from the names and types of the parameters, and the channels from the suffix.
# ---------------------------------------------------------------------------------------------------------------------
_SUFFIX = re.compile(r'_I?((?:(?:AC|AP|C|P)\d|A0)+)(?![a-z0-9])([A-Z]*)')
# The samples of chroma planes for each of luma: (columns, rows) that share one.
_SHARED = {'420': (2, 2), '422': (2, 1), '411': (4, 1)}
# Filters with a mask of 3 x 3 pixels in their definition; those of Roberts are not symmetric.
_FIXED_MASKS = r'nppi(Dilate3x3|Erode3x3|Filter(Prewitt|Scharr)(Horiz|Vert)|FilterSobel(Horiz|Vert)|FilterSharpen)_.*'
_SIZES = ('oSizeROI', 'oROI', 'oRoiSize', 'oDstSizeROI', 'oSrcROI')


def _step(name, parameters, index):
    """The step of an image, that may be one for each plane."""
    stem = name[1:]
    found = {q.name.lower(): q for q in parameters if q.name.endswith('Step')}
    for prefix in 'nra':
        q = found.get(prefix + stem.lower() + 'step')
        if q is not None:
            return q.name + ('[%s]' % index if q.dims else '')
    q = found.get(stem.lower() + 'step')
    return q.name if q else 'nSrcDstStep' if 'nsrcdststep' in found and name == 'pSrc' else None


def _source(f, types):
    """Columns and rows before the address of the source, then its size."""
    size = next((n for n in _SIZES if types.get(n) == 'NppiSize'), None)
    roi = ('%s.width' % size, '%s.height' % size)
    window = None  # what the filter reads around each pixel: before and after it
    if 'oSrcRoiSize' in types:
        return '0', '0', 'oSrcRoiSize.width', 'oSrcRoiSize.height'
    if 'oSrcSize' in types and 'oSrcOffset' in types:
        return '-Long(oSrcOffset.x)', '-Long(oSrcOffset.y)', 'oSrcSize.width', 'oSrcSize.height'
    if 'oSrcSize' in types:
        return '0', '0', 'oSrcSize.width', 'oSrcSize.height'
    if 'oSrcSizeROI' in types:
        return '0', '0', 'oSrcSizeROI.width', 'oSrcSizeROI.height'
    if 'oSrcOffset' in types:  # the image has the size of the region
        return '-Long(oSrcOffset.x)', '-Long(oSrcOffset.y)', 'Long(%s) + oSrcOffset.x' % roi[0], 'Long(%s) + oSrcOffset.y' % roi[1]
    if re.match(r'nppiRectStdDev', f.name):
        return '0', '0', 'Long(%s) + oRect.x + oRect.width' % roi[0], 'Long(%s) + oRect.y + oRect.height' % roi[1]
    mask = 'oMaskSize' if 'oMaskSize' in types else 'oKernelSize' if 'oKernelSize' in types else None
    convolution = re.match(r'nppiFilter(Row|Column)?(32f)?_', f.name) is not None  # the coefficients are reversed
    if mask and 'oAnchor' in types:
        before = ['oAnchor.x', 'oAnchor.y']
        after = ['Long(%s.width) - 1 - oAnchor.x' % mask, 'Long(%s.height) - 1 - oAnchor.y' % mask]
        window = (after, before) if convolution else (before, after)
    elif 'nMaskSize' in types and 'nAnchor' in types:
        before, after = 'Long(nAnchor)', 'Long(nMaskSize) - 1 - nAnchor'
        if convolution:
            before, after = after, before
        window = ([before, '0'], [after, '0']) if 'Row' in f.name else (['0', before], ['0', after])
    elif 'eMaskSize' in types:
        window = (['MaskRadius(eMaskSize)'] * 2,) * 2
    elif 'nFilterTaps' in types:
        window = (['Long(nFilterTaps / 2)'] * 2,) * 2
    elif re.match(_FIXED_MASKS, f.name):
        window = (['1', '1'],) * 2
    elif re.match(r'nppiFilterRoberts(Down|Up)_', f.name):
        window = (['1', '1'], ['0', '0']) if 'Down' in f.name else (['0', '1'], ['1', '0'])
    if window is None:
        return ('0', '0') + roi
    (left, top), (right, bottom) = window
    return '-Most(%s, 0)' % left, '-Most(%s, 0)' % top, \
        'Long(%s) + Most(%s, 0) + Most(%s, 0)' % (roi[0], left, right), 'Long(%s) + Most(%s, 0) + Most(%s, 0)' % (roi[1], top, bottom)


def _destination(f, types):
    size = next((n for n in ('oDstSizeROI',) + _SIZES if types.get(n) == 'NppiSize'), None)
    if 'oSrcRoiSize' in types:
        kind = re.match(r'nppi\w+?(Full|Same|Valid)_', f.name).group(1)
        form = {'Full': 'Long(oSrcRoiSize.{0}) + oTplRoiSize.{0} - 1', 'Same': 'oSrcRoiSize.{0}',
                'Valid': 'Long(oSrcRoiSize.{0}) - oTplRoiSize.{0} + 1'}[kind]
        return '0', '0', form.format('width'), form.format('height')
    rectangle = next((n for n in ('oDstROI', 'oDstRectROI') if types.get(n) == 'NppiRect'), None)
    if rectangle:
        return tuple('%s.%s' % (rectangle, x) for x in ('x', 'y', 'width', 'height'))
    if size is None and types.get('oSrcROI') == 'NppiRect':
        return '0', '0', 'oSrcROI.width', 'oSrcROI.height'
    if re.match(r'nppiTranspose', f.name):
        return '0', '0', size + '.height', size + '.width'
    if re.match(r'nppi(Sqr)?Integral', f.name):
        return '0', '0', 'Long(%s.width) + 1' % size, 'Long(%s.height) + 1' % size
    return '0', '0', size + '.width', size + '.height'


def image(f, p, base, depth):
    """Region('...') for a parameter that is an image, or a list of planes ({plane} is the index); None otherwise."""
    if depth != (2 if p.dims else 1) or not re.fullmatch(
            r'[pa](Src|Dst)\w*|pTpl|pMask|pConstants?|pKernel|pThreshold|pvalue|pDeviceLine\w+', p.name):
        return None
    element = 'sizeof(**%s)' % p.name if p.dims else 'sizeof(*%s)' % p.name
    types = {q.name: q.tokens[-1] if '*' not in q.tokens else None for q in f.params}
    if f.name.startswith('npps'):
        return 'Line(nLength, %s)' % element if 'nLength' in types else None
    if p.name == 'pDeviceLines':
        return 'Line(nMaxLineCount, %s)' % element
    if p.name in ('pDeviceLineCount', 'pConstant'):
        return 'Line(1, %s)' % element
    if p.name == 'pKernel' or p.name == 'pMask' and 'nMaskStep' not in types:
        size = next((n for n in ('oMaskSize', 'oKernelSize') if n in types), None)
        return 'Line(%s, %s)' % ('Long(%s.width) * %s.height' % (size, size) if size else
                                 'nMaskSize' if 'nMaskSize' in types else 'nFilterTaps', element)
    if f.name.startswith('nppiFusedAbsDiff'):
        number = ('NppChannels(eSrcDstChannels)', 'NppTypeSize(eSrcDstType)')
        if p.name in ('pThreshold', 'pvalue'):
            return None  # read by the function, not by the kernel: see rules.py
        return 'Region(%s, 0, 0, oSizeROI.width, oSizeROI.height, %s, %s)' % ((_step(p.name, f.params, '{plane}'),) + number)
    suffix = list(_SUFFIX.finditer(f.name))
    if not suffix:
        return None
    layouts, tail = re.findall(r'(AC|AP|C|P)(\d)', suffix[-1].group(1)), suffix[-1].group(2)
    if p.name == 'pConstants' and re.match(r'nppiMulDeviceCScale_8u_C4IR', f.name):
        return None  # read by the function, whatever the documentation says: see rules.py
    if p.name == 'pConstants':
        return 'Line(%s, %s)' % ('3' if layouts[0] == ('AC', '4') else layouts[0][1], element)
    step = _step(p.name, f.params, '{plane}')
    if step is None:
        return None
    destination = re.match(r'[pa]Dst', p.name) is not None
    layout, channels = layouts[-1 if destination else 0]
    channels = '1' if layout in ('P', 'AP') or p.name == 'pMask' else '2' if layout + channels == 'AC1' else channels
    if destination and re.search(r'LUTPalette_\d+u24u_|ToCbYCr422Gamma_8u_C3C2R', f.name):
        channels = '3'  # bytes of a pixel; the second one writes as many, unlike what its name says
    if not destination and re.match(r'nppi(NV12To(RGB|BGR)(_8u_P2C4R|_BT2020)|P01[06]To)', f.name):
        return 'Line(kUnknown, 1)'  # new in CUDA 13.5: it reads beyond the region, and rows that the image does not have
    x, y, width, height = _destination(f, types) if destination else _source(f, types)
    if p.name == 'pTpl':
        x, y, width, height = '0', '0', 'oTplRoiSize.width', 'oTplRoiSize.height'
    if p.name in ('pMask', 'pSrcDst', 'pSrc1', 'pSrc2') and not x.startswith('-'):
        x, y = '0', '0'
    if re.match(r'nppiCopy\w+Border_\w*I', f.name):  # the border is around the address, in the same image
        x, y, width, height = '-Long(nLeftBorderWidth)', '-Long(nTopBorderHeight)', 'oDstSizeROI.width', 'oDstSizeROI.height'
    if re.match(r'pDstVoronoi', p.name):
        channels = '2'  # coordinates
    # One channel of a packed image, whose first element is the one addressed.
    alone = re.match(r'nppi(Copy|Set)_', f.name) and layout != 'P' and channels != '1' and 'nCOI' not in types and \
        (tail.startswith('C') or len(layouts) == 2 and ('C', '1') in layouts)
    formats = re.match(r'nppi([A-Za-z0-9]+?)(?:To([A-Za-z0-9]+?))?(?:Batch|Gamma)?(?:_|$)', f.name)
    name = formats.group(2) or formats.group(1) if destination else formats.group(1)
    shared = next((v for k, v in _SHARED.items() if k in name), _SHARED['420'] if re.match('NV(12|21)', name) else None)
    if re.search(r'_ToUYVP_10u', f.name) and destination or re.match(r'nppiUYVP_10u', f.name) and not destination:
        return 'Region(%s, 0, 0, (Long(%s) + 1) / 2, %s, 5, 1)' % (step, width, height)  # two pixels in 40 bits
    if shared and layout in ('C', 'AC') and channels == '2':
        width = '(Long(%s) + 1) / 2 * 2' % width
    elif shared and (layout == 'P' or p.name.endswith('CbCr')):
        columns, rows = shared
        both = layout == 'P' and layouts[-1 if destination else 0][1] == '2'  # Cb and Cr in the same plane
        small = '(Long(%s) + %d) / %d' % (width, columns - 1, columns) + (' * 2' if both else '')
        low = '(Long(%s) + %d) / %d' % (height, rows - 1, rows)
        if p.dims:
            width, height = '{plane} ? %s : %s' % (small, width), '{plane} ? %s : %s' % (low, height)
        elif p.name.endswith('CbCr'):
            width, height = small, low
    return 'Region(%s, %s, %s, %s, %s, %s, %s%s)' % (step, x, y, width, height, channels, element, ', true' if alone else '')


def batch(f, p, base):
    """What to do with the addresses of each structure of a list, which is `item`, the i-th; images in planes have `plane`."""
    if base == 'NppiBufferDescriptor':
        return ['RelocateWork(item.pData, item.nBufferSize)']
    if base == 'NppiResizeBatchROI_Advanced':
        return []
    types = {q.name: q.tokens[-1] for q in f.params}
    if f.name.startswith(('nppiWarpAffineBatchInit', 'nppiWarpPerspectiveBatchInit')):
        return ['Relocate(item.pCoeffs, Line(%d, sizeof(*item.pCoeffs)))' % (6 if 'Affine' in f.name else 9)]
    numbers = re.search(r'_(\d+)[usf](?:(\d+)[usf])?C?_', f.name)
    source, target = int(numbers.group(1)) // 8, int(numbers.group(2) or numbers.group(1)) // 8
    layouts, tail = re.findall(r'(AC|P|C)(\d)', list(_SUFFIX.finditer(f.name))[-1].group(1)), 'I' if re.search(r'C\dI', f.name) else ''
    form = 'Region(%s, %s, %s, %s, %s, %s, %d)'
    if base == 'NppiImageDescriptor':
        destination = 'Dst' in p.name and 'SrcDst' not in p.name
        size = 'oSizeROI' if 'oSizeROI' in types else \
            'call.Item(pDstBatchList, i).oSize' if 'pDstBatchList' in types else 'item.oSize'
        width, height = size + '.width', size + '.height'
        layout, channels = layouts[-1 if destination else 0]
        shared = next((v for k, v in _SHARED.items() if k in f.name), None)
        if layout == 'P' and not destination:
            channels = '1'
            if shared:
                width = 'plane ? (Long(%s) + %d) / %d : %s' % (width, shared[0] - 1, shared[0], width)
                height = 'plane ? (Long(%s) + %d) / %d : %s' % (height, shared[1] - 1, shared[1], height)
        if destination and 'LabelMarkersUF' in f.name:  # written without gaps between the rows, whatever the step
            return ['Relocate(item.pData, Line(Long(%s) * %s, %d))' % (width, height, target)]
        return ['Relocate(item.pData, %s)' % (form % ('item.nStep', '0', '0', width, height, channels, target if destination else source))]
    region = ('0', '0', 'oSizeROI.width', 'oSizeROI.height') if 'oSizeROI' in types else None
    actions = []
    if not tail or 'ColorTwist' in base:  # the others ignore it when they work in place
        actions.append('Relocate(item.pSrc, %s)' % (form % (('item.nSrcStep',) + (
            region or ('0', '0', 'oSmallestSrcSize.width', 'oSmallestSrcSize.height')) + (layouts[0][1], source))))
    actions.append('Relocate(item.pDst, %s)' % (form % (('item.nDstStep',) + (
        region or tuple('oDstRectROI.' + x for x in ('x', 'y', 'width', 'height'))) + (layouts[-1][1], target))))
    if 'ColorTwist' in base:
        actions.append('Relocate(item.pTwist, Line(%d, sizeof(*item.pTwist)))' % (
            20 if '32fC' in f.name else 16 if layouts[0] == ('C', '4') else 12))
    if 'Warp' in base:
        actions.append('Relocate(item.pCoeffs, Line(%d, sizeof(*item.pCoeffs)))' % (6 if 'Affine' in base else 9))
    return actions
