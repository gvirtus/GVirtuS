"""Extents of the arrays that kernels read and write, for the programs that keep them in host memory.

The sizes come from the references of the libraries. {p} is the parameter and {e} the size of its elements, that of
a cudaDataType if the pointer has no type. Line, Vector, Grid and the others are in gvirtus/frontend/Call.h. Every
entry of ARRAYS is (function regex, parameter regex, action), as in rules.py, and the first match wins.

What is not here stays restricted: in particular areas whose size only the caller knows.
"""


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
# cuDNN: the lengths of the sequences, one for each of those that the descriptor of the data declares
# ---------------------------------------------------------------------------------------------------------------------
_MINIBATCH = ('[&] { cudnnDataType_t type; int found = 0, sizes[8] = {}, strides[8] = {}; return cudnnGetTensorNdDescriptor('
              'probsDesc, 8, &type, &found, sizes, strides) == CUDNN_STATUS_SUCCESS ? Long(sizes[1]) : kUnknown; }()')


def declared(descriptor):
    return array(line('Call::FactorsOf(%s).count ? Call::FactorsOf(%s).count : kUnknown' % (descriptor, descriptor)))


CUDNN = [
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
    (r'nppsCauchyDD2\w*', r'pD2FVal', array(line('nLength'))),
]

# Functions that tell the size of the work area of others: (function regex, name of the other).
# Those with the same name and GetBufferSize, or GetBufferHostSize, before the types are found without help.
WORK_AREAS = [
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
WORK_PARAMETERS = r'pBuffer(64)?|pScratchBuffer|pAdvancedScratchBuffer|pAntialiasingDeviceBuffer'
# Lists of images in device memory, which a program may have in its own.
DESCRIPTORS = r'Nppi(ImageDescriptor|BufferDescriptor|\w+BatchCXR|ResizeBatchROI_Advanced)'
