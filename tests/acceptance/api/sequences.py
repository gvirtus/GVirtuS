"""Sequences of calls for the libraries with objects and work areas; see functions.py.

A flow is a name and the functions to call in order, as regular expressions; {t} is
S, D, C and Z in turn. `function@name=expression` changes an argument of that call.
Functions that no flow names are called alone. Arguments come from the first entry
that matches the function and the parameter: in the flow, then in the class.
"""
import re

TYPES = {'S': 'float', 'D': 'double', 'C': 'cuComplex', 'Z': 'cuDoubleComplex', 'H': '__half'}


class Sequences:
    good = 'status == 0'
    support = None
    HOST = r'(?!)'          # parameters in host memory
    HOST_FUNCTIONS = r'(?!)'  # functions that only know host memory
    ALIAS, ENUMS = {}, {}

    def placed(self, f, p):
        return 'Host' if re.fullmatch(self.HOST, p.name) or re.fullmatch(self.HOST_FUNCTIONS, f.name) else 'Device'

    def argument(self, header, f, p, i, T, flow):
        base, depth, const = header.resolve(p.tokens)
        name = self.ALIAS.get((base, p.name), self.ALIAS.get(p.name, p.name))
        type_ = ' '.join(p.tokens)
        for fn, pn, text in list(flow) + self.ARGUMENTS:
            if re.fullmatch(fn, f.name) and re.fullmatch(pn, p.name):
                return '(%s%s)(%s)' % (type_, ' *' if p.dims else '', text.replace('{t}', base if base != 'void' else T).replace('{T}', T))
        if p.callback or header.is_callback(base):
            return 'nullptr'
        made = base.replace('cusparseConst', 'cusparse')
        if made in ('cusparseDnVecDescr_t', 'cusparseDnMatDescr_t') and name[:3] in ('vec', 'mat'):
            name += made[8:13]  # the same name is a sparse object in other calls
        if re.fullmatch(self.OBJECTS, made):
            if depth == 1:
                return '(%s)&e.Object<%s>("%s")' % (type_, made, name)
            return '(%s)e.Object<%s>("%s", api::make<%s>)' % (type_, made, name, T)
        if depth == 0 and not p.dims:
            if base == 'cudaDataType':
                return 'api::data_type<%s>()' % T
            if base in self.ENUMS:
                return self.ENUMS[base]
            if header.kind(base) == 'handle':
                return 'nullptr'
            value = next((v for fn, pn, v in self.NUMBERS if re.fullmatch(pn, p.name) and re.fullmatch(fn, f.name)), '0')
            if base in ('cuComplex', 'cuDoubleComplex', '__half', 'cuFloatComplex'):
                return 'api::To<%s>::from({%s, 0})' % (base, value)
            return '(%s)(%s)' % (base, value)
        t = base if base != 'void' else T
        if p.dims:  # array of addresses
            kind = self.kind(f, name)
            return '(%s *)e.Batch<%s>("%s", api::%s, %d, %s, %s)' % (type_, t, name, kind, 0 if kind == 'Values' else 64, *[
                'false' if x else 'true' for x in (self.placed(f, p) == 'Host', name.startswith('h_'))])
        if depth == 2:
            return '(%s)&e.Object<void *>("&%s")' % (type_, p.name)
        if header.kind(base) in ('opaque', 'struct') and base not in ('cuComplex', 'cuDoubleComplex', '__half', 'cuFloatComplex') and base != 'void':
            return 'nullptr'
        return '(%s)e.%s<%s>("%s", api::%s)' % (type_, self.placed(f, p), t if header.kind(base) != 'char' else 'char', name, self.kind(f, name))

    def kind(self, f, name):
        return next((k for fn, pn, k in self.KINDS if re.fullmatch(fn, f.name) and re.fullmatch(pn, name)), 'Junk')

    def call(self, header, f, T, flow):
        arguments = [self.argument(header, f, p, i, T, flow) for i, p in enumerate(f.params)]
        outputs = [p.name for p in f.params if p.tokens.count('*') == 2 and not p.dims and
                   not re.fullmatch(self.OBJECTS, header.resolve(p.tokens)[0])]
        call = 'function(%s)' % ', '.join(arguments)
        ret, depth, _ = header.resolve(f.ret)
        if ret == 'char':
            text = 'e.Text(%s)' % call
        elif ret == 'void':
            text = call
        elif ret.endswith('Status_t'):
            text = 'status = (int)%s' % call
        else:
            text = 'e.Note((std::uint64_t)%s)' % call
        for p in f.params if re.fullmatch(r'cusolverRfExtract\w*', f.name) else []:
            if p.tokens.count('*') == 2:
                n = '9' if re.search('Mp|RowPtr', p.name) else '*e.Host<int>("%s", api::Junk)' % ('nnz1' if 'M' in p.name else 'h_nnz' + p.name[-1])
                text += '; e.Contents<%s>(e.Object<void *>("&%s"), %s)' % (header.resolve(p.tokens)[0], p.name, n)
        return 'CALL(%s, %s%s)' % (f.name, text, ''.join('; e.Address(e.Object<void *>("&%s"))' % n for n in outputs))

    def flows(self, header, exported=None):
        functions = {n: f for n, f in header.functions.items() if re.fullmatch(self.prefix, n)}
        covered, result = set(), []
        for entry in self.FLOWS:
            name, text = entry[:2]
            arguments = [(r'\w*',) + a for a in entry[2]] if len(entry) > 2 else []
            for t in ('SDCZ' if '{t}' in text else [entry[3] if len(entry) > 3 else 'S']):
                steps = []
                for step in text.replace('{t}', t).split():
                    pattern, *changes = step.split('@')
                    own = [(r'\w*', c.split('=', 1)[0], c.split('=', 1)[1].replace('~', ' ')) for c in changes]
                    for n in sorted(functions):
                        if re.fullmatch(self.short + pattern, n):
                            steps.append(self.call(header, functions[n], TYPES[t], own + arguments))
                            covered.add(n)
                if steps:
                    result.append((name + ('-' + t if '{t}' in text else ''), steps))
        for n in sorted(set(functions) - covered):
            m = re.match(self.short + r'(?:Dn|Sp|Rf|Mg)?([SDCZH])(?:[SDCZHBXKEY])?[a-z]', n)
            result.append(('alone-' + n, [self.call(header, functions[n], TYPES[m.group(1)] if m else 'float', [])]))
        return result


BSR = [('brows|bcols', 'api::kBlocks'), ('bnnz', 'api::kBlockNonZeros'), ('(row|col)BlockSize', '2'), ('batchCount', '2'),
       ('offsetsBatchStride', '5'), ('columnsBatchStride', '10'), ('ValuesBatchStride', '40')]
SELL = [('sellValuesSize', '24'), ('sliceSize', '2')]


class Cusparse(Sequences):
    headers, prefix, short, support = ['cusparse.h'], r'cusparse\w+', 'cusparse', 'cusparse_values.h'
    link = ['cusparse']
    OBJECTS = (r'cusparse(Handle|MatDescr|SpMatDescr|SpVecDescr|DnVecDescr|DnMatDescr|SpSVDescr|SpSMDescr|SpGEMMDescr|SpGEAMDescr|ColorInfo)_t|'
               r'(csric02|bsric02|csrilu02|bsrilu02|bsrsv2|bsrsm2|csru2csr|prune)Info_t')
    HOST = (r'alpha|beta|[cs]_coeff|threshold|tol|boost_val|fractionToColor|ncolors|nnzTotal\w*|nnzC|p?[bB]ufferSize\w*|position|result|'
            r'num_prods|version|value|mode|rows|cols|nnz|size|idxBase|idxType|valueType|type|order|ld|format|batchCount|batchStride|data|'
            r'\w*(Offsets|Ind|Idx)Type|ell(BlockSize|Cols)|\w*Ptr\b(?<=DevHostPtr)|alg|streamId')
    ALIAS = {('cusparseSpGEAMDescr_t', 'spgeamDescr'): 'descr', ('cusparseSpSVDescr_t', 'spsvDescr'): 'descr', ('cusparseSpSMDescr_t', 'spsmDescr'): 'descr',
             ('cusparseSpGEMMDescr_t', 'spgemmDescr'): 'descr'}
    ENUMS = {'cusparseAction_t': 'CUSPARSE_ACTION_NUMERIC', 'cusparseCsr2CscAlg_t': 'CUSPARSE_CSR2CSC_ALG1',
             'cusparseIndexType_t': 'CUSPARSE_INDEX_32I', 'cusparseOrder_t': 'CUSPARSE_ORDER_COL'}
    ARGUMENTS = [
        (r'\w*', r'pBuffer|pInputBuffer|workspace|buffer|externalBuffer\d?', 'e.Work()'),
        (r'\w*prune\w*', r'csrSortedRowPtrC', 'e.Device<int>("csrRowPtrC", api::Junk)'),
        (r'\w*', r'logFile', '"/dev/null"'), (r'cusparseGetErrorString|cusparseGetErrorName', 'status', '3'),
        (r'cusparse(Create|Destroy)', 'handle', '&e.Object<cusparseHandle_t>("own")'),
    ]
    NUMBERS = [
        (r'\w*gemvi\w*', r'nnz', '4'), (r'\w*SpVec', r'nnz', '4'), (r'\w*bsrs[mv]2\w*|\w*bsrmm', r'n', '2'), (r'\w*bsrxmv', r'sizeOfMask', '2'),
        (r'\w*', r'm[bB]|nb|kb', 'api::kBlocks'), (r'\w*', r'nnzb', 'api::kBlockNonZeros'), (r'\w*', r'nnz[AB]?', 'api::kNonZeros'),
        (r'\w*', r'm|n|k|ld\w?|rows|cols|size|batchStride', 'api::kRows'), (r'\w*', r'block(Dim|Size)|(row|col)BlockDim\w*|ell\w+|batchCount', '2'),
        (r'\w*', r'percentage', '40'), (r'\w*', r'tol', '1.5'), (r'\w*', r'chunk_fraction', '0.5'), (r'\w*', r'dataSize', '4')]
    KINDS = [
        (r'\w*', r'bsrSortedMaskPtrA', 'Iota'), (r'\w*', r'bsrSortedEndPtrA', 'BlockRowEnd'), (r'\w*', r'xInd|indices', 'Even'),
        (r'\w*', r'xVal|x|y|f|B|X|C', 'Vector'), (r'\w*prune\w*', r'A', 'Values'), (r'\w*', r'A', 'Dense'),
        (r'\w*', r'values', 'Vector'), (r'\w*bsr2csr|\w*csr2csr\w*|\w*geam2\w*|\w*csr2ge?bsr\w*|\w*prune\w*|\w*bsr2ge\w*', r'\w*C', 'Junk'),
        (r'\w*', r'csrRowOffsets|(csr|csrSorted)RowPtr[AB]?|cscColPtrA|cscColOffsets', 'RowPtr'),
        (r'\w*', r'(csr|csrSorted)ColInd[AB]?|cscRowInd(A)?|cooCols?(A|Ind|sA)?|cooColumns', 'ColInd'),
        (r'\w*', r'cooRow(Ind|sA|s)', 'RowInd'), (r'\w*', r'(csr|csrSorted|coo|csc)Val(ues)?[AB]?(_valM)?', 'Values'),
        (r'\w*', r'bsrSortedRowPtrA?', 'BlockRowPtr'), (r'\w*', r'bsrSortedColIndA?', 'BlockColInd'), (r'\w*', r'bsrSortedValA?(_valM)?', 'BlockValues'),
        (r'\w*', r'd', 'Diagonal'), (r'\w*', r'ds|dl|du|dw', 'Constant'), (r'\w*', r'P|p', 'Iota'), (r'\w*', r'nnzPerRow', 'Constant'),
        (r'\w*', r'ellColInd', 'Parity'), (r'\w*', r'ellValue', 'Vector')]
    HV = 'e.Host<{t}>("%s", api::Constant, %s)'
    ARGUMENTS += [(r'\w*', r'alpha', HV % ('alpha', '2')), (r'\w*', r'beta', HV % ('beta', '3')), (r'\w*', r'c_coeff', HV % ('c', '0.5')),
                  (r'\w*', r's_coeff', HV % ('s', '0.25')), (r'\w*', r'threshold', HV % ('threshold', '1.5')),
                  (r'\w*Boost', r'tol', 'e.Host<{t}>("tol", api::Constant, 0.5)'), (r'\w*', r'boost_val', HV % ('boost', '1')),
                  (r'\w*', r'fractionToColor', HV % ('fraction', '1')), (r'\w*SetAttribute', r'data', 'e.Host<int>("data", api::Constant)')]
    SET = ('SpMatGetSize@spMatDescr=e.Object<cusparseSpMatDescr_t>("matC",~api::make<{T}>) '
           'CsrSetPointers@spMatDescr=e.Object<cusparseSpMatDescr_t>("matC",~api::make<{T}>)@csrRowOffsets=e.Device<int>("outRowPtr",~api::Junk)'
           '@csrColInd=e.Device<int>("outColInd",~api::Junk)@csrValues=e.Device<{T}>("outVal",~api::Junk) ')
    EMPTY = '@externalBuffer1=nullptr@externalBuffer2=nullptr@externalBuffer3=nullptr@externalBuffer4=nullptr@externalBuffer5=nullptr '
    B2 = '@externalBuffer1=e.Work()@externalBuffer2=(char*)e.Work()+(8<<20)@externalBuffer3=(char*)e.Work()+(16<<20)@externalBuffer4=(char*)e.Work()+(20<<20)@externalBuffer5=(char*)e.Work()+(24<<20) '
    SPARSE = [('matB', 'e.Object<cusparseSpMatDescr_t>("matC", api::make<{T}>)'),
              ('matA', 'e.Object<cusparseDnMatDescr_t>("sparse", api::make<{T}>)')]
    FLOWS = [
        ('library', 'Create Destroy@handle=e.Object<cusparseHandle_t>("own")', [('handle', '&e.Object<cusparseHandle_t>("own")')]),
        ('descriptor', 'CreateMatDescr SetMatType SetMatFillMode SetMatDiagType SetMatIndexBase GetMatType GetMatFillMode GetMatDiagType '
         'GetMatIndexBase DestroyMatDescr', [('type', 'CUSPARSE_MATRIX_TYPE_GENERAL'), ('fillMode', 'CUSPARSE_FILL_MODE_UPPER'),
                                             ('diagType', 'CUSPARSE_DIAG_TYPE_UNIT'), ('base', 'CUSPARSE_INDEX_BASE_ONE')]),
        ('gemvi', '{t}gemvi_bufferSize {t}gemvi'), ('bsrmv', '{t}bsrmv'), ('bsrxmv', '{t}bsrxmv'), ('bsrmm', '{t}bsrmm'),
        ('bsrsv2', 'CreateBsrsv2Info {t}bsrsv2_bufferSize {t}bsrsv2_bufferSizeExt {t}bsrsv2_analysis Xbsrsv2_zeroPivot {t}bsrsv2_solve DestroyBsrsv2Info'),
        ('bsrsm2', 'CreateBsrsm2Info {t}bsrsm2_bufferSize {t}bsrsm2_bufferSizeExt {t}bsrsm2_analysis Xbsrsm2_zeroPivot {t}bsrsm2_solve DestroyBsrsm2Info'),
        ('csrilu02', 'CreateCsrilu02Info {t}csrilu02_numericBoost {t}csrilu02_bufferSize {t}csrilu02_bufferSizeExt {t}csrilu02_analysis '
         '{t}csrilu02 Xcsrilu02_zeroPivot DestroyCsrilu02Info'),
        ('bsrilu02', 'CreateBsrilu02Info {t}bsrilu02_numericBoost {t}bsrilu02_bufferSize {t}bsrilu02_bufferSizeExt {t}bsrilu02_analysis '
         '{t}bsrilu02 Xbsrilu02_zeroPivot DestroyBsrilu02Info'),
        ('csric02', 'CreateCsric02Info {t}csric02_bufferSize {t}csric02_bufferSizeExt {t}csric02_analysis {t}csric02 Xcsric02_zeroPivot DestroyCsric02Info'),
        ('bsric02', 'CreateBsric02Info {t}bsric02_bufferSize {t}bsric02_bufferSizeExt {t}bsric02_analysis {t}bsric02 Xbsric02_zeroPivot DestroyBsric02Info'),
        ('gtsv2', '{t}gtsv2_bufferSizeExt {t}gtsv2', [('n', '2')]), ('gtsv2_nopivot', '{t}gtsv2_nopivot_bufferSizeExt {t}gtsv2_nopivot', [('n', '2')]),
        ('gtsv2Strided', '{t}gtsv2StridedBatch_bufferSizeExt {t}gtsv2StridedBatch'),
        ('gtsvInterleaved', '{t}gtsvInterleavedBatch_bufferSizeExt {t}gtsvInterleavedBatch'),
        ('gpsvInterleaved', '{t}gpsvInterleavedBatch_bufferSizeExt {t}gpsvInterleavedBatch'),
        ('csrgeam2', '{t}csrgeam2_bufferSizeExt Xcsrgeam2Nnz {t}csrgeam2'),
        ('csrcolor', 'CreateColorInfo SetColorAlgs GetColorAlgs {t}csrcolor DestroyColorInfo'),
        ('compress', '{t}nnz_compress {t}csr2csr_compress'),
        ('csr2bsr', 'Xcsr2bsrNnz {t}csr2bsr'),
        ('gebsr2gebsc', '{t}gebsr2gebsc_bufferSize {t}gebsr2gebsc_bufferSizeExt {t}gebsr2gebsc'),
        ('csr2gebsr', '{t}csr2gebsr_bufferSize {t}csr2gebsr_bufferSizeExt Xcsr2gebsrNnz {t}csr2gebsr'),
        ('gebsr2gebsr', '{t}gebsr2gebsr_bufferSize {t}gebsr2gebsr_bufferSizeExt Xgebsr2gebsrNnz {t}gebsr2gebsr', [('colBlockDimC', '4')]),
        ('coosort', 'CreateIdentityPermutation@p=e.Device<int>("P",~api::Junk) Xcoosort_bufferSizeExt XcoosortByColumn XcoosortByRow'),
        ('csrsort', 'Xcsrsort_bufferSizeExt Xcsrsort'), ('cscsort', 'Xcscsort_bufferSizeExt Xcscsort'),
        ('csru2csr', 'CreateCsru2csrInfo {t}csru2csr_bufferSizeExt {t}csru2csr {t}csr2csru DestroyCsru2csrInfo'),
        ('csr2csc', 'Csr2cscEx2_bufferSize Csr2cscEx2'),
        ('spvec', 'CreateSpVec SpVecGet ConstSpVecGet SpVecGetIndexBase SpVecGetValues ConstSpVecGetValues SpVecSetValues DestroySpVec'),
        ('constspvec', 'CreateConstSpVec ConstSpVecGet ConstSpVecGetValues DestroySpVec'),
        ('dnvec', 'CreateDnVec DnVecGet ConstDnVecGet DnVecGetValues ConstDnVecGetValues DnVecSetValues DestroyDnVec'),
        ('constdnvec', 'CreateConstDnVec ConstDnVecGet ConstDnVecGetValues DestroyDnVec'),
        ('dnmat', 'CreateDnMat DnMatGet ConstDnMatGet DnMatGetValues ConstDnMatGetValues DnMatSetValues DnMatSetStridedBatch@batchStride=64 DnMatGetStridedBatch DestroyDnMat'),
        ('constdnmat', 'CreateConstDnMat ConstDnMatGet ConstDnMatGetValues DestroyDnMat'),
        ('csr', 'CreateCsr CsrGet ConstCsrGet SpMatGetFormat SpMatGetIndexBase SpMatGetSize SpMatGetValues ConstSpMatGetValues SpMatSetValues '
         'CsrSetPointers SpMatSetAttribute SpMatGetAttribute CsrSetStridedBatch@offsetsBatchStride=9@columnsValuesBatchStride=22 SpMatGetStridedBatch DestroySpMat'),
        ('constcsr', 'CreateConstCsr ConstCsrGet ConstSpMatGetValues DestroySpMat'), ('csc', 'CreateCsc CscGet ConstCscGet CscSetPointers DestroySpMat'),
        ('constcsc', 'CreateConstCsc ConstCscGet DestroySpMat'), ('coo', 'CreateCoo CooGet ConstCooGet CooSetPointers CooSetStridedBatch@batchStride=22 DestroySpMat'),
        ('constcoo', 'CreateConstCoo ConstCooGet DestroySpMat'), ('ell', 'CreateBlockedEll BlockedEllGet ConstBlockedEllGet DestroySpMat'),
        ('constell', 'CreateConstBlockedEll ConstBlockedEllGet DestroySpMat'),
        ('bsr', 'CreateBsr SpMatGetSize BsrSetStridedBatch SpMatGetStridedBatch DestroySpMat', BSR), ('constbsr', 'CreateConstBsr SpMatGetSize DestroySpMat', BSR),
        ('sell', 'CreateSlicedEll SpMatGetSize DestroySpMat', SELL), ('constsell', 'CreateConstSlicedEll SpMatGetSize DestroySpMat', SELL),
        ('vectors', 'Axpby Gather Scatter Rot SpVV_bufferSize SpVV'),
        ('todense', 'SparseToDense_bufferSize SparseToDense'),
        ('tosparse', 'DenseToSparse_bufferSize DenseToSparse_analysis ' + SET + 'DenseToSparse_convert', SPARSE),
        ('SpMV', 'SpMV_bufferSize SpMV_preprocess SpMV'), ('SpMM', 'SpMM_bufferSize SpMM_preprocess SpMM', [('matC', 'e.Object<cusparseDnMatDescr_t>("out", api::make<{T}>)')]),
        ('SpSV', 'SpSV_createDescr SpSV_bufferSize SpSV_analysis SpSV_solve SpSV_updateMatrix SpSV_destroyDescr', [('newValues', 'e.Device<{T}>("csrVal", api::Values)')]),
        ('SpSM', 'SpSM_createDescr SpSM_bufferSize SpSM_analysis SpSM_solve SpSM_updateMatrix SpSM_destroyDescr',
         [('matC', 'e.Object<cusparseDnMatDescr_t>("out", api::make<{T}>)'), ('newValues', 'e.Device<{T}>("csrVal", api::Values)')]),
        ('SpGEMM', 'SpGEMM_createDescr SpGEMM_workEstimation' + EMPTY + 'SpGEMM_workEstimation' + B2 + 'SpGEMM_getNumProducts SpGEMM_estimateMemory' + B2 +
         'SpGEMM_compute' + EMPTY.replace('@externalBuffer1=nullptr', '') + 'SpGEMM_compute' + B2 + SET + 'SpGEMM_copy SpGEMM_destroyDescr',
         [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)')]),
        ('SpGEMM3', 'SpGEMM_createDescr SpGEMM_workEstimation' + EMPTY + 'SpGEMM_workEstimation' + B2 + 'SpGEMM_getNumProducts SpGEMM_estimateMemory' + B2,
         [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)'), ('alg', 'CUSPARSE_SPGEMM_ALG3')]),
        ('SpGEAM', 'SpGEAM_createDescr SpGEAM_bufferSize SpGEAM_nnz ' + SET + 'SpGEAM SpGEAM_destroyDescr', [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)')]),
        ('devicemode', 'SetPointerMode@mode=CUSPARSE_POINTER_MODE_DEVICE SpMV SpVV Axpby Rot SetPointerMode@mode=CUSPARSE_POINTER_MODE_HOST',
         [(n, 'e.Device<{T}>("%s", api::Constant, 0.5)' % n) for n in ('alpha', 'beta', 'c_coeff', 's_coeff', 'result')]),
        ('SpGEMMreuse', 'SpGEMM_createDescr SpGEMMreuse_workEstimation' + EMPTY + 'SpGEMMreuse_workEstimation' + B2 + 'SpGEMMreuse_nnz' + EMPTY + 'SpGEMMreuse_nnz' + B2 + SET +
         'SpGEMMreuse_copy' + EMPTY + 'SpGEMMreuse_copy' + B2 + 'SpGEMMreuse_compute SpGEMM_destroyDescr', [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)')]),
        ('SDDMM', 'SDDMM_bufferSize SDDMM_preprocess SDDMM', [('mat[AB]', 'e.Object<cusparseDnMatDescr_t>("dense", api::make<{T}>)'),
                                                            ('matC', 'e.Object<cusparseSpMatDescr_t>("sampled", api::make<{T}>)')]),
        ('blocks', '{t}bsr2csr'), ('gebsr2csr', 'Xgebsr2csr {t}gebsr2csr'),
    ] + [('prune' + n, '%sprune%s_bufferSizeExt %sprune%sNnz%s %sprune%s%s' % (t, n, t, n, q, t, n, q), [('A', 'e.Device<{t}>("A", api::Dense)')], t)
         for n in ('Dense2csr', 'Csr2csr') for q in ('',) for t in 'HSD'] + [
        ('prune%sByPercentage' % n, 'CreatePruneInfo {0}prune{1}ByPercentage_bufferSizeExt {0}prune{1}NnzByPercentage {0}prune{1}ByPercentage DestroyPruneInfo'.format(t, n),
         [('A', 'e.Device<{t}>("A", api::Dense)')], t) for n in ('Dense2csr', 'Csr2csr') for t in 'HSD']


# cuSOLVER -----------------------------------------------------------------------

LU = [(r'csrRowPtrL|h_csrRowPtrL', 'LowerRowPtr'), (r'csrColIndL|h_csrColIndL', 'LowerColInd'), (r'csrValL|h_csrValL', 'LowerValues'),
      (r'csrRowPtrU|h_csrRowPtrU', 'UpperRowPtr'), (r'csrColIndU|h_csrColIndU', 'UpperColInd'), (r'csrValU|h_csrValU', 'UpperValues')]


MG = 'MgCreate MgDeviceSelect MgCreateDeviceGrid MgCreateMatrixDesc '
MGN = [('numCols|N|NRHS|M', '8')]


class Cusolver(Sequences):
    headers = ['cusolverDn.h', 'cusolverSp.h', 'cusolverRf.h', 'cusolverSp_LOWLEVEL_PREVIEW.h', 'cusolverMg.h']
    prefix, short, support = r'cusolver\w+', 'cusolver', 'cusolver_values.h'
    link = ['cusolver', 'cusparse', 'cusolverMg']
    OBJECTS = (r'cusolver(Dn|Sp|Rf|Mg)Handle_t|cusolverDn(Params|IRSParams|IRSInfos)_t|(syevj|gesvdj)Info_t|csr(qr|chol)Info_t|csr(lu|qr|chol)InfoHost_t|'
               r'cusparseMatDescr_t|cudaLibMg(Grid|MatrixDesc)_t')
    HOST_FUNCTIONS = r'cusolverSp\w*(Host|HostSetup)|cusolverRf\w*Host|cusolverRfGet\w*|cusolverDnGet(Det|Emu|Fixed|Math)\w*'
    HOST = (r'[lL]work\w*|workspaceInBytes\w*|meig(64)?|h_\w+|iter|niters|outer_niters|maxiters|residual|executed_sweeps|singularity|position|'
            r'array_d_\w+|\w+_array|numnz|streamId|num_eigs|rankA|min_norm|issym|value|version|internalDataInBytes|bufferSizeInBytes|nnz\w*Ref|nnzM|vl|vu')
    ALIAS = {'TAU': 'tau', 'devIpiv': 'ipiv', 'dipiv': 'ipiv', ('syevjInfo_t', 'params'): 'info', ('gesvdjInfo_t', 'params'): 'info',
             'Aarray': 'A', 'infoArray': 'd_info', 'D': 'd', 'E': 'e', 'gesv_irs_params': 'params', 'gels_irs_params': 'params',
             'gesv_irs_infos': 'infos', 'gels_irs_infos': 'infos', 'params_ptr': 'params', 'infos_ptr': 'infos', 'csrVal': 'csrValA',
             'csrRowPtr': 'csrRowPtrA', 'csrColInd': 'csrColIndA'}
    ENUMS = {'cusolverEigMode_t': 'CUSOLVER_EIG_MODE_VECTOR', 'cusolverEigRange_t': 'CUSOLVER_EIG_RANGE_I', 'cusolverEigType_t': 'CUSOLVER_EIG_TYPE_1',
             'cublasFillMode_t': 'CUBLAS_FILL_MODE_LOWER', 'cublasSideMode_t': 'CUBLAS_SIDE_LEFT', 'cublasDiagType_t': 'CUBLAS_DIAG_NON_UNIT',
             'cublasOperation_t': 'CUBLAS_OP_N', 'cusolverEigComp_t': 'CUSOLVER_EIG_COMP_I', 'cusolverDeterministicMode_t': 'CUSOLVER_DETERMINISTIC_RESULTS',
             'cusolverMathMode_t': 'CUSOLVER_DEFAULT_MATH', 'cudaEmulationStrategy_t': 'static_cast<cudaEmulationStrategy_t>(1)', 'cusolverRfTriangularSolve_t': 'CUSOLVERRF_TRIANGULAR_SOLVE_ALG1', 'cusolverPrecType_t': 'CUSOLVER_R_64F', 'cusolverIRSRefinement_t': 'CUSOLVER_IRS_REFINE_CLASSICAL'}
    ARGUMENTS = [
        (r'cusolverSp\w*Host', r'pBuffer', 'e.HostWork()'), (r'\w*', r'bufferOnHost', 'e.HostWork()'),
        (r'\w*', r'pBuffer|bufferOnDevice|dWorkspace|Workspace|[wW]ork|d_work|rwork', 'e.Work()'),
        (r'cusolverMg\w*', r'deviceId', 'e.Host<int>("deviceId", api::Iota)'), (r'cusolverMg\w*', r'array_d_work', 'e.WorkList()'),
        (r'cusolverMg\w*', r'W', 'e.Host<{T}>("W", api::Junk)'), (r'cusolverMg\w*', r'(h_)?info', 'e.Host<int>("info", api::Junk)'), (r'cusolverMg\w*', r'descr[AB]', 'e.Object<cudaLibMgMatrixDesc_t>("desc")'),
        (r'cusolverMg\w*', r'array_d_IPIV', 'e.Batch<int>("ipiv", api::IotaOne, 8, false)'), (r'\w*', r'logFile', '"/dev/null"'),
        (r'\w*metisnd\w*', r'options', 'nullptr'), (r'\w*potrsBatched', r'B', 'e.Batch<{t}>("B", api::Vector, 16)'),
        (r'\w*', r'csrEndPtrA', 'e.Host<int>("csrEndPtrA", api::RowEnd)'),
        (r'cusolverDnXgesvdr\w*', r'jobu|jobv', "'S'"), (r'\w*', r'jobu|jobvt', "'A'"),
        (r'cusolverSp\w*eigvsi', r'x0', 'e.Device<{t}>("x0", api::Constant, 1)'), (r'cusolverSp\w*eigvsiHost', r'x0', 'e.Host<{t}>("x0", api::Constant, 1)'),
        (r'\w*Xsy(ev|ge)\w*|cusolverDnSyevdx\w*', r'v[lu]', 'e.Host<{T}>("bounds", api::Constant, 1)')]
    NUMBERS = [
        (r'cusolverDnXgesvdr\w*', r'k', '3'), (r'\w*Batched\w*', r'batchSize', '2'), (r'\w*', r'nnz[LU]', '15'), (r'\w*', r'nnz\w*', 'api::kNonZeros'),
        (r'\w*', r'nrhs|NRHS|il|econ_|niters|p', '2'), (r'\w*', r'iu', '4'), (r'\w*', r'rank', '4'), (r'\w*', r'k1|incx|I[AB]|J[AB]|nbDevices|num\w+Devices', '1'),
        (r'\w*', r'strideS', '8'), (r'\w*', r'stride[AUV]', '64'), (r'\w*', r'lwork_bytes|workspaceInBytes\w*', '1 << 22'), (r'\w*', r'[lL]work', '1 << 20'),
        (r'\w*', r'max\w*', '100'), (r'\w*', r'econ|reorder|zero|level|mask', '0'), (r'\w*', r'sort_\w+', '1'),
        (r'\w*', r'num(Rows|Cols)|(row|col)BlockSize', '8'), (r'\w*', r'tol|tolerance|val|eps', '1e-6'), (r'\w*', r'mu0?', '4'), (r'\w*sv\w*Setup\w*|\w*Setup\w*', r'mu', '0'),
        (r'\w*', r'left_bottom_corner|vl', '0'), (r'\w*', r'right_upper_corner|vu', '100'), (r'\w*', r'boost|pivot_threshold', '1'),
        (r'\w*', r'm|n|k|k2|M|N|ld\w*', 'api::kRows')]
    NUMBERS.insert(0, (r'\w*(qr|chol)Setup\w*', r'mu', '0'))
    KINDS = [(r'cusolverRf\w*', n, k) for n, k in LU] + [
        (r'\w*', r'(h_)?csrRowPtrA', 'RowPtr'), (r'\w*', r'(h_)?csrColIndA', 'ColInd'), (r'\w*', r'(h_)?csrValA\w*', 'Values'),
        (r'\w*(perm|Rf)\w*', r'(h_)?[pqPQ]|map', 'Iota'), (r'\w*', r'A|dA|d_A|array_d_A', 'Dense'), (r'\w*', r'b|B|dB|C|XF|array_d_B|XF_array', 'Vector'),
        (r'\w*(sytrs|laswp|sytri|getrs|Getrs)\w*', r'ipiv', 'IotaOne'), (r'\w*', r'dX|X', 'Junk')]
    FLOWS = [
        ('dn', 'DnCreate DnDestroy@handle=e.Object<cusolverDnHandle_t>("own")', [('handle', '&e.Object<cusolverDnHandle_t>("own")')]),
        ('sp', 'SpCreate SpDestroy@handle=e.Object<cusolverSpHandle_t>("own")', [('handle', '&e.Object<cusolverSpHandle_t>("own")')]),
        ('params', 'DnCreateParams DnSetAdvOptions DnDestroyParams'),
        ('potrf', 'Dn{t}potrf_bufferSize Dn{t}potrf Dn{t}potrs'), ('potri', 'Dn{t}potrf Dn{t}potri_bufferSize Dn{t}potri'),
        ('potrfBatched', 'Dn{t}potrfBatched Dn{t}potrsBatched', [('nrhs', '1')]), ('lauum', 'Dn{t}lauum_bufferSize Dn{t}lauum'),
        ('trtri', 'DnXtrtri_bufferSize DnXtrtri', [], 'D'), ('getrf', 'Dn{t}getrf_bufferSize Dn{t}getrf Dn{t}getrs Dn{t}laswp', [('A', 'e.Device<{t}>("A", api::General)')]),
        ('geqrf', 'Dn{t}geqrf_bufferSize Dn{t}geqrf Dn{t}(orm|unm)qr_bufferSize Dn{t}(orm|unm)qr Dn{t}(org|ung)qr_bufferSize Dn{t}(org|ung)qr'),
        ('sytrf', 'Dn{t}sytrf_bufferSize Dn{t}sytrf Dn{t}sytri_bufferSize Dn{t}sytri'), ('sytrs', 'DnXsytrs_bufferSize DnXsytrs', [], 'D'),
        ('gebrd', 'Dn{t}gebrd_bufferSize Dn{t}gebrd Dn{t}(org|ung)br_bufferSize Dn{t}(org|ung)br', [('tau', 'e.Device<{t}>("TAUQ", api::Junk)')]),
        ('sytrd', 'Dn{t}(sy|he)trd_bufferSize Dn{t}(sy|he)trd Dn{t}(orm|unm)tr_bufferSize Dn{t}(orm|unm)tr Dn{t}(org|ung)tr_bufferSize Dn{t}(org|ung)tr'),
        ('gesvd', 'Dn{t}gesvd_bufferSize Dn{t}gesvd'), ('syevd', 'Dn{t}(sy|he)evd_bufferSize Dn{t}(sy|he)evd'),
        ('syevdx', 'Dn{t}(sy|he)evdx_bufferSize Dn{t}(sy|he)evdx'),
        ('sygvd', 'Dn{t}(sy|he)gvd_bufferSize Dn{t}(sy|he)gvd', [('B', 'e.Device<{t}>("BB", api::Dense)')]),
        ('sygvdx', 'Dn{t}(sy|he)gvdx_bufferSize Dn{t}(sy|he)gvdx', [('B', 'e.Device<{t}>("BB", api::Dense)')]),
        ('syevj', 'DnCreateSyevjInfo DnXsyevjSetTolerance DnXsyevjSetMaxSweeps DnXsyevjSetSortEig Dn{t}(sy|he)evj_bufferSize Dn{t}(sy|he)evj '
         'DnXsyevjGetResidual DnXsyevjGetSweeps DnDestroySyevjInfo'),
        ('syevjBatched', 'Dn{t}(sy|he)evjBatched_bufferSize Dn{t}(sy|he)evjBatched'),
        ('sygvj', 'Dn{t}(sy|he)gvj_bufferSize Dn{t}(sy|he)gvj', [('B', 'e.Device<{t}>("BB", api::Dense)')]),
        ('gesvdj', 'DnCreateGesvdjInfo DnXgesvdjSetTolerance DnXgesvdjSetMaxSweeps DnXgesvdjSetSortEig Dn{t}gesvdj_bufferSize Dn{t}gesvdj '
         'DnXgesvdjGetResidual DnXgesvdjGetSweeps DnDestroyGesvdjInfo'),
        ('gesvdjBatched', 'Dn{t}gesvdjBatched_bufferSize Dn{t}gesvdjBatched'), ('gesvda', 'Dn{t}gesvdaStridedBatched_bufferSize Dn{t}gesvdaStridedBatched'),
        ('Potrf', 'DnPotrf_bufferSize DnPotrf DnPotrs', [], 'D'), ('Geqrf', 'DnGeqrf_bufferSize DnGeqrf', [], 'D'), ('Getrf', 'DnGetrf_bufferSize DnGetrf DnGetrs', [], 'D'),
        ('Syevd', 'DnSyevd_bufferSize DnSyevd', [], 'D'), ('Syevdx', 'DnSyevdx_bufferSize DnSyevdx', [], 'D'), ('Gesvd', 'DnGesvd_bufferSize DnGesvd', [], 'D'),
        ('Xpotrf', 'DnXpotrf_bufferSize DnXpotrf DnXpotrs', [], 'D'), ('Xgeqrf', 'DnXgeqrf_bufferSize DnXgeqrf', [], 'D'),
        ('Xgetrf', 'DnXgetrf_bufferSize DnXgetrf DnXgetrs', [], 'D'), ('Xsyevd', 'DnXsyevd_bufferSize DnXsyevd', [], 'D'),
        ('Xsyevdx', 'DnXsyevdx_bufferSize DnXsyevdx', [], 'D'), ('XsyevBatched', 'DnXsyevBatched_bufferSize DnXsyevBatched', [], 'D'),
        ('Xgeev', 'DnXgeev_bufferSize DnXgeev', [('jobvl', 'CUSOLVER_EIG_MODE_NOVECTOR'), ('W', 'e.Device<{T}>("W", api::Junk)'), ('dataTypeW', 'CUDA_C_64F')], 'D'),
        ('Xstedc', 'DnXstedc_bufferSize DnXstedc', [('D', 'e.Device<double>("d", api::Diagonal)'), ('E', 'e.Device<double>("e", api::Constant, 1)')], 'D'),
        ('modes', 'DnSetMathMode DnGetMathMode DnSetEmulationStrategy DnGetEmulationStrategy DnGetEmulationSpecialValuesSupport '
         'DnGetFixedPointEmulation\\w+ DnSetDeterministicMode DnGetDeterministicMode', [], 'D'),
        ('Xhetrf', 'DnXhetrf_bufferSize DnXhetrf DnXhetrs_bufferSize DnXhetrs', [('dataType[AB]|computeType', 'CUDA_C_64F'), ('A', 'e.Device<cuDoubleComplex>("A", api::Dense)'),
                                                                                     ('B', 'e.Device<cuDoubleComplex>("B", api::Vector)')], 'Z'),
        ('XsygvBatched', 'DnXsygvStridedBatched_bufferSize DnXsygvStridedBatched', [('B', 'e.Device<double>("BB", api::Dense)'), ('stride[AB]', '64'), ('strideW', '8')], 'D'),
        ('Xpolar', 'DnXpolar_bufferSize DnXpolar', [('uplo', 'CUBLAS_FILL_MODE_FULL')], 'D'),
        ('Xsygvd', 'DnXsygvd_bufferSize DnXsygvd', [('d_B', 'e.Device<double>("BB", api::Dense)')], 'D'),
        ('Xsygvdx', 'DnXsygvdx_bufferSize DnXsygvdx', [('d_B', 'e.Device<double>("BB", api::Dense)')], 'D'),
        ('Xlarft', 'DnXlarft_bufferSize DnXlarft', [], 'D'),
        ('Xgesvd', 'DnXgesvd_bufferSize DnXgesvd', [], 'D'), ('Xgesvdp', 'DnXgesvdp_bufferSize DnXgesvdp', [], 'D'), ('Xgesvdr', 'DnXgesvdr_bufferSize DnXgesvdr', [], 'D'),
        ('irs', 'DnIRSParamsCreate DnIRSParamsSetRefinementSolver DnIRSParamsSetSolverMainPrecision DnIRSParamsSetSolverLowestPrecision '
         'DnIRSParamsSetSolverPrecisions DnIRSParamsSetTol DnIRSParamsSetTolInner DnIRSParamsSetMaxIters DnIRSParamsSetMaxItersInner DnIRSParamsGetMaxIters '
         'DnIRSParamsEnableFallback DnIRSParamsDisableFallback DnIRSInfosCreate DnIRSInfosRequestResidual DnIRSXgesv_bufferSize DnIRSXgesv DnIRSInfosGetNiters '
         'DnIRSInfosGetOuterNiters DnIRSInfosGetMaxIters DnIRSInfosGetResidualHistory DnIRSInfosDestroy DnIRSParamsDestroy',
         [('solver_lowest_precision', 'CUSOLVER_R_32F')], 'D'),
        ('irsgels', 'DnIRSParamsCreate DnIRSParamsSetRefinementSolver DnIRSParamsSetSolverPrecisions DnIRSInfosCreate DnIRSXgels_bufferSize DnIRSXgels',
         [('solver_lowest_precision', 'CUSOLVER_R_32F')], 'D'),
        ('csrlsv', 'Sp{t}csrlsvluHost Sp{t}csrlsvqrHost Sp{t}csrlsvcholHost Sp{t}csrlsqvqrHost'), ('csrlsvdev', 'Sp{t}csrlsvqr Sp{t}csrlsvchol'),
        ('csreig', 'Sp{t}csreigvsiHost Sp{t}csreigsHost'), ('csreigdev', 'Sp{t}csreigvsi', [('mu', 'e.Device<{t}>("mu", api::Junk)')]),
        ('zfd', 'Sp{t}csrzfdHost', [('P', 'e.Host<int>("P", api::Junk)')]),
        ('orderings', 'SpXcsrissymHost SpXcsrsymrcmHost SpXcsrsymmdqHost SpXcsrsymamdHost SpXcsrmetisndHost SpXcsrperm_bufferSizeHost SpXcsrpermHost'),
        ('csrqrBatched', 'SpCreateCsrqrInfo SpXcsrqrAnalysisBatched Sp{t}csrqrBufferInfoBatched Sp{t}csrqrsvBatched SpDestroyCsrqrInfo', [('batchSize', '1')]),
        ('csrluHost', 'SpCreateCsrluInfoHost SpXcsrluAnalysisHost Sp{t}csrluBufferInfoHost Sp{t}csrluFactorHost Sp{t}csrluZeroPivotHost Sp{t}csrluSolveHost '
         'SpXcsrluNnzHost Sp{t}csrluExtractHost SpDestroyCsrluInfoHost'),
        ('csrqrHost', 'SpCreateCsrqrInfoHost SpXcsrqrAnalysisHost Sp{t}csrqrBufferInfoHost Sp{t}csrqrSetupHost Sp{t}csrqrFactorHost@[bx]=nullptr Sp{t}csrqrZeroPivotHost '
         'Sp{t}csrqrSolveHost SpDestroyCsrqrInfoHost'),
        ('csrqr', 'SpCreateCsrqrInfo SpXcsrqrAnalysis Sp{t}csrqrBufferInfo Sp{t}csrqrSetup Sp{t}csrqrFactor@[bx]=nullptr Sp{t}csrqrZeroPivot Sp{t}csrqrSolve'),
        ('csrcholHost', 'SpCreateCsrcholInfoHost SpXcsrcholAnalysisHost Sp{t}csrcholBufferInfoHost Sp{t}csrcholFactorHost Sp{t}csrcholZeroPivotHost '
         'Sp{t}csrcholSolveHost SpDestroyCsrcholInfoHost'),
        ('csrchol', 'SpCreateCsrcholInfo SpXcsrcholAnalysis Sp{t}csrcholBufferInfo Sp{t}csrcholFactor Sp{t}csrcholZeroPivot Sp{t}csrcholSolve Sp{t}csrcholDiag '
         'SpDestroyCsrcholInfo'),
        ('rf', 'RfCreate RfSetMatrixFormat RfGetMatrixFormat RfSetNumericProperties RfGetNumericProperties RfSetAlgs RfGetAlgs RfSetResetValuesFastMode '
         'RfGetResetValuesFastMode RfSetupHost RfAnalyze RfResetValues RfRefactor RfGetNumericBoostReport RfAccessBundledFactorsDevice RfSolve@nrhs=1 '
         'RfExtractBundledFactorsHost@h_nnzM=e.Host<int>("nnz1",~api::Junk) RfExtractSplitFactorsHost RfDestroy',
         [], 'D'),
        ('mgpotrf', MG + 'MgPotrf_bufferSize MgPotrf MgPotrs_bufferSize MgPotrs MgDestroyMatrixDesc MgDestroyGrid MgDestroy', MGN, 'D'),
        ('mgpotri', MG + 'MgPotrf MgPotri_bufferSize MgPotri', MGN, 'D'), ('mgsyevd', MG + 'MgSyevd_bufferSize MgSyevd', MGN, 'D'),
        ('mggetrf', MG + 'MgGetrf_bufferSize MgGetrs_bufferSize MgGetrf MgGetrs', MGN, 'D'),
        ('rfdevice', 'RfSetupDevice RfAnalyze RfRefactor RfSolve@nrhs=1 RfDestroy', [], 'D'),
        ('rfbatch', 'RfBatchSetupHost RfBatchAnalyze RfBatchResetValues RfBatchRefactor RfBatchSolve@nrhs=1 RfBatchZeroPivot', [('batchSize', '2')], 'D'),
    ] + [('gesv' + p, 'Dn%sgesv_bufferSize Dn%sgesv' % (p, p)) for p in 'SS SH SB SX DD DS DH DB DX CC CK CE CY ZZ ZC ZK ZE ZY'.split()] \
      + [('gels' + p, 'Dn%sgels_bufferSize Dn%sgels' % (p, p)) for p in 'SS SH SB SX DD DS DH DB DX CC CK CE CY ZZ ZC ZK ZE ZY'.split()]
