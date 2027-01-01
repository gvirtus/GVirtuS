"""Sequences of calls for the libraries with objects and work areas; see functions.py.

A flow is a name and the functions to call in order, as regular expressions; {t} is
S, D, C and Z in turn. `function@name=expression` changes an argument of that call.
Functions that no flow names are called alone. Arguments come from the first entry
that matches the function and the parameter: in the flow, then in the class.
"""
import os
import re

import generate as G

TYPES = {'S': 'float', 'D': 'double', 'C': 'cuComplex', 'Z': 'cuDoubleComplex', 'H': '__half'}


FOR_KERNELS = r'\.(Placed|ArrayList|Structures)\('  # how the generator sends the arrays that kernels use


class Sequences:
    good = 'status == 0'
    support = None
    HOST = r'(?!)'          # parameters in host memory
    HOST_FUNCTIONS = r'(?!)'  # functions that only know host memory
    ALIAS, ENUMS, KINDS = {}, {}, []
    OVERLOADED = r'(?!)'    # the headers add C++ versions with the same name
    includes = []           # directories of this project with headers the test needs

    def placed(self, f, p):
        return 'Host' if re.fullmatch(self.HOST, p.name) or re.fullmatch(self.HOST_FUNCTIONS, f.name) else 'Device'

    def element(self, p, base):
        """The type pointed to: `long long`, not only its last word."""
        words = [t for t in p.tokens if t not in ('const', '*', 'struct', 'enum')]
        return ' '.join(words) if len(words) > 1 and base in ('int', 'long', 'short', 'char') else base

    def argument(self, header, f, p, i, T, flow):
        base, depth, const = header.resolve(p.tokens)
        name = self.ALIAS.get((base, p.name), self.ALIAS.get(p.name, p.name))
        type_ = ' '.join(p.tokens)
        for fn, pn, text in list(flow) + self.ARGUMENTS:
            if re.fullmatch(fn, f.name) and re.fullmatch(pn, p.name):
                return '(%s%s)(%s)' % (type_, ' *' if p.dims else '', text.replace('{t}', self.element(p, base) if base != 'void' else T).replace('{T}', T))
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
            if base in ('cuComplex', 'cuDoubleComplex', '__half', '__nv_bfloat16', 'cuFloatComplex'):
                return 'api::To<%s>::from({%s, 0})' % (base, value)
            return '(%s)(%s)' % (base, value)
        t = base if base != 'void' else T
        if p.dims:  # array of addresses
            kind = self.kind(f, name)
            return '(%s *)e.Batch<%s>("%s", api::%s, %d, %s, %s)' % (type_, t, name, kind, 0 if kind == 'Values' else 64, *[
                'false' if x else 'true' for x in (self.placed(f, p) == 'Host', name.startswith('h_'))])
        if depth == 2:
            return '(%s)&e.Object<void *>("&%s")' % (type_, p.name)
        if header.kind(base) in ('opaque', 'struct') and base not in ('cuComplex', 'cuDoubleComplex', '__half', '__nv_bfloat16', 'cuFloatComplex') and base != 'void':
            return 'nullptr'
        return '(%s)e.%s<%s>("%s", api::%s)' % (type_, self.placed(f, p), t if header.kind(base) != 'char' else 'char', name, self.kind(f, name))

    def kind(self, f, name):
        return next((k for fn, pn, k in self.KINDS if re.fullmatch(fn, f.name) and re.fullmatch(pn, name)), 'Junk')

    def call(self, header, f, T, flow):
        arguments = [self.argument(header, f, p, i, T, flow) for i, p in enumerate(f.params)]
        # The arrays for the kernels, see API_MEMORY in runtime.h: the generator knows which ones they are.
        plan = G.Generator(self.short, header, []).plan
        # Those of cuSPARSE that it does not copy for one call only belong to an object, or are work areas. Some
        # functions are written by hand.
        def mine(a, p):
            by_hand = any(re.fullmatch(fn, f.name) and re.fullmatch(pn, p.name) for fn, pn in self.BY_HAND)
            way = 'Mine' if by_hand or re.search(FOR_KERNELS, plan(f, p)) else \
                'Hold' if self.short == 'cusparse' and plan(f, p).startswith('call.Unbounded(%s' % p.name) else None
            return a if a == 'nullptr' or not way else 'e.%s((%s%s)%s)' % (way, ' '.join(p.tokens), ' *' if p.dims else '', a)
        arguments = [mine(a, p) for a, p in zip(arguments, f.params)]
        outputs = [p.name for p in f.params if p.tokens.count('*') == 2 and not p.dims and
                   not re.fullmatch(self.OBJECTS, header.resolve(p.tokens)[0])]
        call = 'function(%s)' % ', '.join(arguments)
        ret, depth, _ = header.resolve(f.ret)
        if ret == 'char':
            text = 'e.Text(%s)' % call
        elif ret == 'void':
            text = call
        elif ret.endswith('Status_t') or ret in ('cufftResult', 'nvmlReturn_t', 'cudaError_t', 'CUresult'):
            text = 'status = (int)%s' % call
        else:
            text = 'e.Value(%s)' % call
        for p in f.params if re.fullmatch(r'cusolverRfExtract\w*', f.name) else []:
            if p.tokens.count('*') == 2:
                n = '9' if re.search('Mp|RowPtr', p.name) else '*e.Host<int>("%s", api::Junk)' % ('nnz1' if 'M' in p.name else 'h_nnz' + p.name[-1])
                text += '; e.Contents<%s>(e.Object<void *>("&%s"), %s)' % (header.resolve(p.tokens)[0], p.name, n)
        if re.fullmatch(self.OVERLOADED, f.name):
            text = '%s, %s (*)(%s), %s' % (f.name, ' '.join(f.ret), ', '.join(' '.join(p.tokens) + (' *' if p.dims else '') for p in f.params), text)
            return 'CALL_AS(%s)' % text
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
    link, define = ['cusparse'], ['CUSPARSE_ENABLE_EXPERIMENTAL_API']
    OBJECTS = (r'cusparse(Handle|MatDescr|SpMatDescr|SpVecDescr|DnVecDescr|DnMatDescr|SpSVDescr|SpSMDescr|SpGEMMDescr|SpGEAMDescr|SpMVDescr|SpMatConvertDescr|ColorInfo)_t|'
               r'(csric02|bsric02|csrilu02|bsrilu02|bsrsv2|bsrsm2|csru2csr|prune)Info_t')
    HOST = (r'alpha|beta|[cs]_coeff|threshold|tol|boost_val|fractionToColor|ncolors|nnzTotal\w*|nnzC|p?[bB]ufferSize\w*|position|result|'
            r'num_prods|version|value|mode|rows|cols|nnz|size|idxBase|idxType|valueType|type|order|ld|format|batchCount|batchStride|data|'
            r'\w*(Offsets|Ind|Idx)Type|ell(BlockSize|Cols)|\w*Ptr\b(?<=DevHostPtr)|alg|streamId')
    ALIAS = {('cusparseSpMatConvertDescr_t', 'convertDescr'): 'descr', ('cusparseSpGEAMDescr_t', 'spgeamDescr'): 'descr', ('cusparseSpSVDescr_t', 'spsvDescr'): 'descr', ('cusparseSpSMDescr_t', 'spsmDescr'): 'descr',
             ('cusparseSpGEMMDescr_t', 'spgemmDescr'): 'descr'}
    ENUMS = {'cusparseAction_t': 'CUSPARSE_ACTION_NUMERIC', 'cusparseCsr2CscAlg_t': 'CUSPARSE_CSR2CSC_ALG1',
             'cusparseIndexType_t': 'CUSPARSE_INDEX_32I', 'cusparseOrder_t': 'CUSPARSE_ORDER_COL'}
    ARGUMENTS = [
        (r'\w*', r'pBuffer|pInputBuffer|workspace|buffer|externalBuffer\d?', 'e.Work()'),
        (r'\w*prune\w*', r'csrSortedRowPtrC', 'e.Device<int>("csrRowPtrC", api::Junk)'),
        (r'\w*', r'logFile', '"/dev/null"'), (r'\w*', r'global_data_name', '"name"'), (r'cusparseGetErrorString|cusparseGetErrorName', 'status', '3'),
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
    B2 = '@externalBuffer1=e.Work()@externalBuffer2=(void*)((char*)e.Work()+(8<<20))@externalBuffer3=(void*)((char*)e.Work()+(16<<20))@externalBuffer4=(void*)((char*)e.Work()+(20<<20))@externalBuffer5=(void*)((char*)e.Work()+(24<<20)) '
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
        ('SpSV', 'SpSV_createDescr SpSV_bufferSize SpSV_analysis SpSV_solve SpSV_updateMatrix SpSV_solve '
         'SpSV_updateMatrix@updatePart=CUSPARSE_SPSV_UPDATE_DIAGONAL SpSV_solve SpSV_destroyDescr', [('newValues', 'e.Device<{T}>("newVal", api::Vector)')]),
        ('SpSM', 'SpSM_createDescr SpSM_bufferSize SpSM_analysis SpSM_solve SpSM_updateMatrix SpSM_solve SpSM_destroyDescr',
         [('matC', 'e.Object<cusparseDnMatDescr_t>("out", api::make<{T}>)'), ('newValues', 'e.Device<{T}>("newVal", api::Vector)')]),
        ('SpMMbatch', 'DnMatSetStridedBatch@dnMatDescr=%s@batchStride=64 DnMatSetStridedBatch@dnMatDescr=%s@batchStride=64 '
         'CsrSetStridedBatch@spMatDescr=%s@batchCount=2@offsetsBatchStride=0@columnsValuesBatchStride=0 SpMM_bufferSize SpMM'
         % ('e.Object<cusparseDnMatDescr_t>("matBDnMat",~api::make<{T}>)', 'e.Object<cusparseDnMatDescr_t>("out",~api::make<{T}>)',
            'e.Object<cusparseSpMatDescr_t>("matA",~api::make<{T}>)'), [('matC', 'e.Object<cusparseDnMatDescr_t>("out", api::make<{T}>)')]),
        ('SpMVGeneric', 'SpMV_createDescr SpMVGeneric_bufferSize SpMVDescrSetParam SpMVGeneric_preprocess SpMVGeneric SpMV_destroyDescr',
         [('param', 'CUSPARSE_PARAM_BUFFER'), ('data', 'api::work_area(e)'), ('dataSize', 'sizeof(void *)'),
          ('vecZ', 'e.Object<cusparseDnVecDescr_t>("vecZ", api::make<{T}>)')]),
        ('convert', 'SpMatConvertDescrCreate SpMatConvert_bufferSize SpMatConvert_analysis ' + SET + 'SpMatConvert SpMatConvertDescrDestroy',
         [('sourceDescr', 'e.Object<cusparseSpMatDescr_t>("matA", api::make<{T}>)'), ('targetDescr', 'e.Object<cusparseSpMatDescr_t>("matC", api::make<{T}>)')]),
        ('pointers', 'CreateCsr SpMatGetSizes SpMatGetPointers SpMatSetPointers SpMV_bufferSize SpMV DestroySpMat',
         [('csrRowOffsets', 'e.Device<int>("rows", api::RowPtr)'), ('csrColInd', 'e.Device<int>("columns", api::ColInd)'), ('pointers', 'api::pointers(e)'), ('matA', 'e.Object<cusparseSpMatDescr_t>("spMatDescr")'), ('sizes', 'api::sizes(e)')]),
        ('SpGEMM', 'SpGEMM_createDescr SpGEMM_workEstimation' + EMPTY + 'SpGEMM_workEstimation' + B2 + 'SpGEMM_getNumProducts SpGEMM_estimateMemory' + EMPTY + 'SpGEMM_estimateMemory' + B2 +
         'SpGEMM_compute' + EMPTY.replace('@externalBuffer1=nullptr', '') + 'SpGEMM_compute' + B2 + SET + 'SpGEMM_copy SpGEMM_destroyDescr',
         [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)')]),
        ('SpGEMM3', 'SpGEMM_createDescr SpGEMM_workEstimation' + EMPTY + 'SpGEMM_workEstimation' + B2 + 'SpGEMM_getNumProducts SpGEMM_estimateMemory' + EMPTY + 'SpGEMM_estimateMemory' + B2,
         [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)'), ('alg', 'CUSPARSE_SPGEMM_ALG3')]),
        ('SpGEAM', 'SpGEAM_createDescr SpGEAM_bufferSize SpGEAM_nnz ' + SET + 'SpGEAM SpGEAM_destroyDescr', [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)')]),
        ('devicemode', 'SetPointerMode@mode=CUSPARSE_POINTER_MODE_DEVICE SpMV SpVV Axpby Rot SetPointerMode@mode=CUSPARSE_POINTER_MODE_HOST',
         [(n, 'e.Device<{T}>("%s", api::Constant, 0.5)' % n) for n in ('alpha', 'beta', 'c_coeff', 's_coeff', 'result')]),
        ('SpGEMMreuse', 'SpGEMM_createDescr SpGEMMreuse_workEstimation' + EMPTY + 'SpGEMMreuse_workEstimation' + B2 + 'SpGEMMreuse_nnz' + EMPTY + 'SpGEMMreuse_nnz' + B2 + SET +
         'SpGEMMreuse_copy' + EMPTY + 'SpGEMMreuse_copy' + B2 + 'SpGEMMreuse_compute SpGEMM_destroyDescr', [('matB', 'e.Object<cusparseSpMatDescr_t>("matB", api::make<{T}>)')]),
        ('SDDMM', 'SDDMM_bufferSize SDDMM_preprocess SDDMM', [('mat[AB]', 'e.Object<cusparseDnMatDescr_t>("dense", api::make<{T}>)'),
                                                            ('matC', 'e.Object<cusparseSpMatDescr_t>("sampled", api::make<{T}>)')]),
        ('blocks', '{t}bsr2csr'), ('gebsr2csr', 'Xgebsr2csr {t}gebsr2csr'),
    ] + [('prune' + n + '-' + t, '%sprune%s_bufferSizeExt %sprune%sNnz%s %sprune%s%s' % (t, n, t, n, q, t, n, q), [('A', 'e.Device<{t}>("A", api::Dense)')], t)
         for n in ('Dense2csr', 'Csr2csr') for q in ('',) for t in 'HSD'] + [
        ('prune%sByPercentage-%s' % (n, t), 'CreatePruneInfo {0}prune{1}ByPercentage_bufferSizeExt {0}prune{1}NnzByPercentage {0}prune{1}ByPercentage DestroyPruneInfo'.format(t, n),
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
        # cuSOLVER 12.8 and 13.2 crash in RfBatchAnalyze, whatever the matrix and the algorithm, and then in some of the
        # functions that need it: each one is called without it, apart.
        *[('rfbatch' + n, 'RfBatchSetupHost RfBatch' + n, [('batchSize', '2'), ('nrhs', '1')], 'D')
          for n in ('ResetValues', 'Refactor', 'Solve', 'ZeroPivot')],
    ] + [('gesv' + p, 'Dn%sgesv_bufferSize Dn%sgesv' % (p, p)) for p in 'SS SH SB SX DD DS DH DB DX CC CK CE CY ZZ ZC ZK ZE ZY'.split()] \
      + [('gels' + p, 'Dn%sgels_bufferSize Dn%sgels' % (p, p)) for p in 'SS SH SB SX DD DS DH DB DX CC CK CE CY ZZ ZC ZK ZE ZY'.split()]


# cuBLAS -------------------------------------------------------------------------

OVERRIDES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'plugins', 'generated', 'overrides')


class Cublas(Sequences):
    """Functions stand alone here, but scalars may be in host or in device memory: both are tried."""
    headers, prefix, short, support = ['cublas_api.h', 'cublas.h', 'gvirtus_cublasXt.h'], r'cublas(?!Lt)\w+', 'cublas', 'cublas_values.h'
    link, includes, define = ['cublas'], [OVERRIDES], ['CUBLASAPI=']
    OVERLOADED = r'cublas(Gemm\w*Ex|[GS]etEmulationStrategy)'
    OBJECTS = r'cublas(Xt)?Handle_t'
    SCALARS = r'alpha|beta|result|[abcs]|[csdz][abcs]|[sd]?d[12]|[sd]?[xy]1|[sd]?param'
    HOST = SCALARS + r'|\w*[mM]ode|\w*[vV]ersion|value|streamId|smCountTarget|mask|emulationStrategy|mantissa\w+|maxMantissa\w+|nbBoards|nbGpuBoards|blockDim'
    ALIAS = {'Aarray': 'A', 'Barray': 'B', 'Carray': 'C', 'xarray': 'x', 'yarray': 'y', 'TauArray': 'tau', 'devIpiv': 'P', 'Ainv': 'C'}
    ENUMS = {'cublasFillMode_t': 'CUBLAS_FILL_MODE_LOWER', 'cublasSideMode_t': 'CUBLAS_SIDE_LEFT', 'cublasDiagType_t': 'CUBLAS_DIAG_NON_UNIT',
             'cublasOperation_t': 'CUBLAS_OP_N', 'cublasComputeType_t': 'CUBLAS_COMPUTE_32F', 'cublasGemmAlgo_t': 'CUBLAS_GEMM_DEFAULT',
             'cublasPointerMode_t': 'CUBLAS_POINTER_MODE_HOST', 'cublasAtomicsMode_t': 'CUBLAS_ATOMICS_ALLOWED'}
    ARGUMENTS = [
        (r'cublasXt\w*|cublasXtGetNumBoards', r'deviceId', 'e.Host<int>("deviceId", api::Iota)'),
        (r'cublasXt[SDCZ]\w+', r'A|B|C|AP', None),  # replaced below: host memory
        (r'\w*', r'trans[abc]?_array', 'e.Host<int>("operations", api::Constant, 0)'), (r'\w*', r'group_size', 'e.Host<{t}>("one", api::Constant, 1)'),
        (r'\w*', r'(alpha|beta)_array', 'e.Host<{t}>("scalars", api::Constant, 2)'), (r'\w*', r'(\w|ld\w)_array', 'e.Host<{t}>("eight", api::Constant, 8)'),
        (r'cublasSet(Vector|Matrix)\w*', r'x|A|hostPtr', 'e.Host<{T}>("source", api::Dense)'), (r'cublasGetVector\w*', r'y|hostPtr', 'e.Host<{T}>("target", api::Junk)'),
        (r'cublasGetMatrix\w*', r'B', 'e.Host<{T}>("target", api::Junk)'), (r'cublasFree', 'devicePtr', 'e.Object<void *>("&devicePtr")'),
        (r'\w*(gels|geqrf|getrs)Batched', r'info', 'e.Host<int>("status", api::Junk)'), (r'cublasSetWorkspace\w*', r'workspace', 'e.Work()'),
        (r'cublasXerbla', r'srName', '"test"'), (r'cublasLogger\w+', r'\w*[nN]ame', '"/dev/null"'),
        (r'cublasGetLoggerCallback', r'\w+', 'e.Host<void *>("callback", api::Junk)')]
    NUMBERS = [
        (r'\w*[sth]bs?m?v\w*|\w*gbmv\w*', r'k', '2'), (r'\w*', r'k[lu]|inc\w|nrhs|nbDevices|\w+_(bias|mult|shift)', '1'), (r'\w*', r'[A-Z]_\w+', '1'),
        (r'\w*', r'stride[ABCa]', '64'), (r'\w*', r'stride[xy]', '8'), (r'\w*', r'batch\w+|group_count', '2'), (r'\w*', r'elemSize', '4'),
        (r'\w*', r'workspaceSizeInBytes', '16 << 20'), (r'\w*', r'blockDim', '1024'), (r'\w*', r'smCountTarget', '4'), (r'\w*', r'transa?|transb', "'N'"),
        (r'\w*', r'uplo|side', "'L'"), (r'\w*', r'diag', "'N'"), (r'\w*', r'alpha|beta', '2'), (r'\w*', r'[cs]|cb', '0.5'),
        (r'\w*', r'm|n|k|ld\w+|rows|cols', '8')]
    KINDS = [(r'\w*', r'P', 'IotaOne'), (r'\w*', r'A|AP', 'Dense'), (r'\w*', r'B|C', 'General'), (r'\w*', r'x|y', 'Vector'), (r'\w*', r'tau|info|\w*Array', 'Junk')]
    FLOWS = [
        ('handle', 'Create_v2 SetPointerMode_v2 GetPointerMode_v2 SetAtomicsMode GetAtomicsMode SetStream_v2 GetStream_v2 GetVersion_v2 SetSmCountTarget GetSmCountTarget '
         'SetMathMode GetMathMode SetEmulation\\w+ GetEmulation\\w+ (Set|Get)FixedPoint\\w+ SetWorkspace_v2 Destroy_v2',
         [('handle', '{h}e.Object<cublasHandle_t>("own")')]),
        ('xt', 'XtCreate XtDeviceSelect XtSetBlockDim XtGetBlockDim XtSetPinningMemMode XtGetPinningMemMode XtSetCpuRatio XtDestroy',
         [('handle', '{h}e.Object<cublasXtHandle_t>("own")')]),
        ('memory', 'Alloc Free'), ('getrf', '{t}getrfBatched {t}getriBatched'), ('getrs', '{t}getrfBatched {t}getrsBatched'),
    ]

    def argument(self, header, f, p, i, T, flow):
        if re.match(r'cublasXt[SDCZ]', f.name) and re.fullmatch('A|B|C|AP', p.name):
            return '(%s)e.Host<%s>("%s", api::%s)' % (' '.join(p.tokens), header.resolve(p.tokens)[0], p.name, self.kind(f, p.name))
        flow = [(a, b, c.replace('{h}', '&' if re.search('Create', f.name) else '')) for a, b, c in flow]
        if self.device and re.fullmatch(self.SCALARS, p.name) and '*' in p.tokens or re.fullmatch(self.SCALARS, p.name) and '*' in p.tokens:
            base = header.resolve(p.tokens)[0]
            value = {'param': '-1', 'sparam': '-1', 'dparam': '-1', 'c': '0.5', 's': '0.25', 'cs': '0.25', 'result': '-7'}.get(p.name, '2')
            return '(%s)e.%s<%s>("%s", api::Constant, %s)' % (' '.join(p.tokens), 'Device' if self.device else 'Host', T if base == 'void' else base, p.name, value)
        return super().argument(header, f, p, i, T, flow)

    def flows(self, header):
        functions = {n: f for n, f in header.functions.items() if re.fullmatch(self.prefix, n)}
        self.device = False
        self.ARGUMENTS = [a for a in self.ARGUMENTS if a[2]]
        for name, steps in super().flows(header):
            if not name.startswith('alone-'):
                yield name, steps
                continue
            f = functions[name[6:]]
            letter = re.match(r'cublas(?:Xt)?I?([SDCZ])(?:[sdcz])?[a-z0-9]', f.name)
            T = TYPES[letter.group(1)] if letter and not re.match(r'cublas(Set|Get|Create|Destroy|Shutdown|Scal|Swap|Dot|Copy|Xt(Create|Destroy|Device))', f.name) else 'float'
            own = [('\\w*', 'computeType', 'CUBLAS_COMPUTE_32F')]
            yield 'host-' + f.name, [self.call(header, f, T, own)] + (
                [self.call(header, functions['cublasGetError'], T, [])] if not any(p.name == 'handle' for p in f.params) and 'Error' not in f.name else [])
            if any(p.name == 'handle' and 'cublasHandle_t' in p.tokens for p in f.params) and any(
                    re.fullmatch(self.SCALARS, p.name) and '*' in p.tokens for p in f.params):
                mode = functions['cublasSetPointerMode_v2']
                self.device = True
                call = self.call(header, f, T, own)
                self.device = False
                yield 'device-' + f.name, [self.call(header, mode, T, [('\\w*', 'mode', 'CUBLAS_POINTER_MODE_DEVICE')]), call,
                                           self.call(header, mode, T, [])]


# cuDNN --------------------------------------------------------------------------

class Named(Sequences):
    """In the texts, {p} is the name of the parameter and {h} takes the address of an object if the function wants it."""
    BY_HAND = []  # (functions, arrays for the kernels) that the generator does not know

    def argument(self, header, f, p, i, T, flow):
        own = {'{h}': '&' if '*' in p.tokens else '', '{p}': p.name,
               '{f}': '(void *)&e.Object<void *>("&%s")' % p.name if f.name.startswith('cudnnGet') else 'nullptr'}

        def fill(text):
            for k, v in own.items():
                text = text.replace(k, v)
            return text
        saved, numbers = self.ARGUMENTS, self.NUMBERS
        self.NUMBERS = [(a, b, fill(c)) for a, b, c in numbers]
        self.ARGUMENTS = [(a, b, fill(c)) for a, b, c in saved]
        try:
            return super().argument(header, f, p, i, T, [(a, b, fill(c)) for a, b, c in flow])
        finally:
            self.ARGUMENTS, self.NUMBERS = saved, numbers


class Cudnn(Named):
    """Objects are described in cudnn_values.h: images of 2x4x4x4 numbers, filters of 3x3, sequences of 4 steps."""
    headers, prefix, short, support, link = ['cudnn.h'], r'cudnn\w+', 'cudnn', 'cudnn_values.h', ['cudnn']
    BY_HAND = [(r'cudnnCTCLoss', r'probs|costs|gradients|workspace'), (r'cudnn(Set|Restore)DropoutDescriptor', r'states'),
               (r'cudnnGnn\w+', r'\w*Features|output|outPositions|gradOutput')]
    OBJECTS = r'cudnn(\w*Descriptor|Handle|FusedOps\w+Pack|FusedOpsPlan)_t|cudaGraph_t'
    ENUMS = {'cudnnBatchNormMode_t': 'CUDNN_BATCHNORM_SPATIAL', 'cudnnNormMode_t': 'CUDNN_NORM_PER_CHANNEL', 'cudnnNormAlgo_t': 'CUDNN_NORM_ALGO_PERSIST',
             'cudnnSoftmaxMode_t': 'CUDNN_SOFTMAX_MODE_CHANNEL', 'cudnnFusedOps_t': 'api::kFused', 'cudnnRNNMode_t': 'CUDNN_LSTM',
             'cudnnRNNBiasMode_t': 'CUDNN_RNN_DOUBLE_BIAS', 'cudnnForwardMode_t': 'CUDNN_FWD_MODE_TRAINING', 'cudnnWgradMode_t': 'CUDNN_WGRAD_MODE_ADD',
             'cudnnBackendDescriptorType_t': 'CUDNN_BACKEND_TENSOR_DESCRIPTOR', 'cudnnActivationMode_t': 'CUDNN_ACTIVATION_RELU',
             'cudnnGnnAggOp_t': 'CUDNN_GNN_AGG_MAX'}
    TENSOR = 'e.Object<cudnnTensorDescriptor_t>("%s", api::make<{T}>)'
    ONE = 'e.Host<float>("%s", api::Constant, %s)'
    ARGUMENTS = [
        (r'cudnnGnnAgg\w+', r'graph', 'api::graph(e)'),
        (r'cudnn(Create|Destroy)', r'handle', '{h}e.Object<cudnnHandle_t>("own")'),
        (r'cudnnGetStream', r'streamId', '&e.Object<cudaStream_t>("&stream")'),
        # tensors that are not images
        (r'cudnn\w*(Batch)?Normalization\w*', r'(bn|dBn)ScaleBias\w*Desc', TENSOR % 'channel'),
        (r'cudnn\w*Normalization\w*', r'd?[nN]ormScaleBiasDesc', TENSOR % 'groupScale'), (r'cudnn\w*Normalization\w*', r'normMeanVarDesc', TENSOR % 'groupMean'),
        (r'cudnnConvolution\w+', r'biasDesc|dbDesc', TENSOR % 'channel'), (r'cudnn(Get)?Reduc\w+', r'cDesc', TENSOR % 'channel'),
        (r'cudnn\w*CTC\w*', r'(probs|gradients)Desc', TENSOR % 'probabilities'), (r'cudnnRNN\w+', r'[hc]Desc', TENSOR % 'state'),
        (r'cudnnDerive\w+', r'derived\w+', TENSOR % '{p}'), (r'cudnnGetMultiHeadAttnWeights|cudnnGetRNNWeightParams', r'[wmb]Desc', TENSOR % '{p}'),
        (r'cudnnConvolutionBias\w+|cudnn\w*Normalization\w*', r'activationDesc', 'e.Object<cudnnActivationDescriptor_t>("identity", api::make<{T}>)'),
        # arrays of numbers
        (r'cudnnGet\w+', r'\w*[dD]imA|\w*[sS]trideA|pad\w*A|dilationA|foldA|axes|seqLengthArray', 'e.Host<{t}>("{p}", api::Junk)'),
        (r'cudnnSetFilterNd\w+', r'filterDimA', 'e.Given<int>("dims", {4, 4, 3, 3})'), (r'cudnnSetSeqData\w+', 'dimA', 'e.Given<int>("dims", {4, 2, 1, 8})'),
        (r'cudnnSet\w+', r'dimA', 'e.Given<int>("dims", {2, 4, 4, 4})'), (r'cudnnSetTensorNd\w+', r'strideA', 'e.Given<int>("strides", {64, 16, 4, 1})'),
        (r'cudnnSetTensorTransform\w+', r'pad\w+A', 'e.Host<int32_t>("none", api::Constant, 0)'),
        (r'cudnnSet\w+', r'windowDimA', 'e.Given<int>("window", {3, 3})'), (r'cudnnSet\w+', r'pad\w*A|\w*[sS]trideA|dilationA|foldA', 'e.Host<{t}>("ones", api::Constant, 1)'),
        (r'cudnnSetSeqData\w+', r'axes', 'e.Given<cudnnSeqDataAxis_t>("axes", {CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BEAM_DIM, CUDNN_SEQDATA_VECT_DIM})'),
        (r'cudnnSet\w+', r'seqLengthArray', 'e.Given<int>("lengths", {4, 4})'), (r'cudnnSetSeqData\w+', r'paddingFill', 'nullptr'),
        (r'cudnnCTCLoss_v8', r'labels', 'e.Given<int>("labels", {1, 2, 3, 1}, true)'), (r'cudnnCTCLoss_v8', r'labelLengths', 'e.Given<int>("labelLengths", {2, 2}, true)'),
        (r'cudnnCTCLoss_v8', r'inputLengths', 'e.Given<int>("inputLengths", {8, 8}, true)'), (r'cudnn\w*CTC\w+', r'labels|hostLabels', 'e.Given<int>("labels", {1, 2, 3, 1})'),
        (r'cudnn\w*CTC\w+', r'labelLengths|hostLabelLengths', 'e.Given<int>("labelLengths", {2, 2})'), (r'cudnn\w*CTC\w+', r'inputLengths|hostInputLengths', 'e.Given<int>("inputLengths", {8, 8})'),
        (r'cudnnMultiHead\w+', r'loWinIdx', 'e.Host<int>("low", api::Constant, 0)'), (r'cudnnMultiHead\w+', r'hiWinIdx', 'e.Host<int>("high", api::Constant, 4)'),
        (r'cudnnMultiHead\w+', r'devSeq\w+', 'e.Device<int>("lengths", api::Constant, 4)'), (r'cudnnMultiHead\w+', 'residuals', 'nullptr'),
        (r'cudnnRNN\w+', r'devSeqLengths', 'nullptr'), (r'\w*', r'perfResults', 'e.Host<{t}>("performance", api::Junk)'), (r'\w*', r'arrayOfElements', 'e.Host<int64_t>("elements", api::Constant, 5)'),
        # work areas are large, and what they hold is not a result
        (r'\w*', r'work[sS]pace', 'e.Work()'), (r'\w*', r'reserveSpace', '(char *)e.Work() + (32 << 20)'), (r'cudnn(Set|Restore)Dropout\w+', r'states', '(char *)e.Work() + api::kStates'),
        (r'cudnnAddTensor|cudnnOpTensor|cudnnScaleTensor|cudnnTransform\w+', r'alpha\d?', ONE % ('alpha', '2')), (r'cudnnAddTensor|cudnnOpTensor|cudnnTransform\w+', r'beta', ONE % ('beta', '3')),
        (r'cudnnConvolutionBias\w+', r'alpha2', ONE % ('alpha2', '0.5')), (r'\w*', r'alpha\w*', ONE % ('one', '1')), (r'\w*', r'beta\w*', ONE % ('zero', '0')),
        (r'\w*', r'valuePtr', ONE % ('value', '1.5')), (r'cudnnSet\w+', r'paddingFill', ONE % ('zero', '0')), (r'cudnnGet\w+', r'paddingFill', ONE % ('fill', '9')),
        (r'cudnn[SG]etCallback', r'udata|fptr', '{f}'), (r'cudnnSetRNNDescriptor\w*|cudnnSetAttn\w+', r'\w*dropoutDesc|\w+DropoutDesc', 'nullptr'),
    ]
    NUMBERS = [
        (r'cudnnGnn\w+', 'nodeFeatDim', '4'), (r'cudnnGnn\w+', 'edgeFeatDim', '2'), (r'cudnnGnn\w+', 'concatFeatDim', '1'),
        (r'cudnnLongFFT\w+', 'batch|dim', '1'), (r'cudnnLongFFT\w+', 'seqLen|kernelSize', '4096'), (r'cudnnFFT\w+', 'kernelSize', '128'),
        (r'cudnn\w*Conv1d\w*', 'batch', '2'), (r'cudnn\w*Conv1d\w*', 'dim', '4'), (r'cudnn\w*Conv1d\w*', 'seqLen', '128'),
        (r'cudnn\w*Conv1d\w*', 'kernelSize(Proj)?', '3'), (r'cudnn\w*Conv1d\w*', 'kernelSizeMixer', '8'),
        (r'cudnnMultiHead\w+', r'(weight|workSpace|reserveSpace)SizeInBytes', '*e.Host<size_t>("{p}", api::Junk)'),
        (r'\w*', r'[wW]orkspaceSizeInBytes|workSpaceSizeInBytes|workSpaceSize', '32 << 20'), (r'\w*', r'reserveSpaceSize(InBytes)?', '8 << 20'), (r'\w*', r'weight\w*Size(InBytes)?|max_size', '16384'),
        (r'\w*Dropout\w+', 'stateSizeInBytes', 'api::kStatesSize'), (r'\w*', 'indicesSizeInBytes', '16384'), (r'\w*', r'dropout', '0.5'), (r'\w*', r'seed', '11'),
        (r'cudnn\w*Norm\w+', 'groupCnt', '1'), (r'\w*', r'epsilon', '1e-3'), (r'\w*', r'exponentialAverageFactor', '0.25'), (r'\w*', r'requestedAlgoCount', '4'),
        (r'cudnnSetFilter4d\w+', r'h|w', '3'), (r'cudnnSetTensor4dDescriptor\w*', r'n', '2'), (r'cudnnSet(Filter|Tensor)4d\w+', r'[kchw]|hStride', '4'),
        (r'\w*', 'nStride', '64'), (r'\w*', 'cStride', '16'), (r'\w*', 'wStride', '1'), (r'cudnnSetConvolution2d\w+', r'\w+', '1'), (r'\w*', r'window\w+', '3'),
        (r'\w*', r'(vertical|horizontal)\w+|groupCount', '1'), (r'cudnn\w*(ConvolutionNd|PoolingNd)Descriptor', r'nbDims\w*|arrayLength\w*', '2'),
        (r'cudnnGetRNNData\w+', r'arrayLengthRequested', '2'), (r'\w*', r'nbDims\w*', '4'), (r'\w*', r'seqLength(ArraySize|SizeRequested)|batchSize|miniBatch|maxBatchSize|nHeads|maxLabelLength', '2'),
        (r'\w*', r'(max|\w+Max)SeqLength|vectorSize|inputSize|hiddenSize|projSize|[qkv]ProjSize', '4'), (r'\w*', r'[qkv]Size|oProjSize', '8'), (r'\w*', r'numLayers|maxBeamSize', '1'),
        (r'\w*', 'smScaler', '0.5'), (r'\w*', 'currIdx', '-1'), (r'\w*', 'lrnN', '3'), (r'\w*', r'lrn\w+|coef|swish_beta', '0.75'), (r'\w*', 'lclip', '-0.5'), (r'\w*', 'rclip', '0.5'),
        (r'\w*', r'requestedElementCount|elementCount', '1'), (r'\w*', 'mask', '0')]
    KINDS = [(r'\w*', r'x|xData|A|dy|dyData|srcData|probs|theta|hx|cx|queries|keys|values|dout|z|zData|savedMean|estimatedMean|normBias|bnBias\w*|normBiasData|bias|biasData', 'Vector'),
             (r'\w*', r'w|B|C|filterData|weightSpace|weights|y|yData|grid|dgrid', 'General'), (r'\w*', r'(bn|norm)Scale\w*|\w*Variance|result\w+', 'Constant'), (r'\w*', r'means', 'Diagonal'),
             (r'\w*', r'weight|weightsProj|weightsMixer|(node|edge|concat)Features', 'General'), (r'\w*', r'skipBias|gradOutput', 'Vector'),
             (r'cudnn\w*Conv1d\w*|cudnnGnn\w+', r'd(weight\w*|bias|skipBias)|grad\w+', 'Constant')]  # accumulated
    CONV = 'GetConvolution%sWorkspaceSize Convolution%s'
    BACKEND = 'e.Object<cudnnBackendDescriptor_t>("own")'
    X = 'e.Object<cudnnTensorDescriptor_t>("%s", api::make<{T}>)'
    FLOWS = [
        ('handle', 'Create SetStream GetStream QueryRuntimeError Destroy', [('handle', '{h}e.Object<cudnnHandle_t>("own")')]),
        ('tensor', 'CreateTensorDescriptor SetTensor4dDescriptor GetTensor4dDescriptor SetTensor4dDescriptorEx GetTensorNdDescriptor SetTensorNdDescriptor GetTensorSizeInBytes '
         'SetTensorNdDescriptorEx GetTensorNdDescriptor DestroyTensorDescriptor'),
        ('filter', 'CreateFilterDescriptor SetFilter4dDescriptor GetFilter4dDescriptor SetFilterNdDescriptor GetFilterNdDescriptor GetFilterSizeInBytes DestroyFilterDescriptor'),
        ('convolution', 'CreateConvolutionDescriptor SetConvolution2dDescriptor GetConvolution2dDescriptor GetConvolution2dForwardOutputDim SetConvolutionNdDescriptor '
         'GetConvolutionNdDescriptor GetConvolutionNdForwardOutputDim SetConvolutionGroupCount GetConvolutionGroupCount SetConvolutionMathType GetConvolutionMathType '
         'SetConvolutionReorderType GetConvolutionReorderType DestroyConvolutionDescriptor'),
        ('pooling', 'CreatePoolingDescriptor SetPooling2dDescriptor GetPooling2dDescriptor GetPooling2dForwardOutputDim SetPoolingNdDescriptor GetPoolingNdDescriptor '
         'GetPoolingNdForwardOutputDim DestroyPoolingDescriptor'),
        ('activation', 'CreateActivationDescriptor SetActivationDescriptor SetActivationDescriptorSwishBeta GetActivationDescriptorSwishBeta GetActivationDescriptor DestroyActivationDescriptor'),
        ('lrn', 'CreateLRNDescriptor SetLRNDescriptor GetLRNDescriptor DestroyLRNDescriptor', [('lrnDesc', 'e.Object<cudnnLRNDescriptor_t>("normDesc")')]),
        ('opTensor', 'CreateOpTensorDescriptor SetOpTensorDescriptor GetOpTensorDescriptor DestroyOpTensorDescriptor'),
        ('reduction', 'CreateReduceTensorDescriptor SetReduceTensorDescriptor GetReduceTensorDescriptor DestroyReduceTensorDescriptor'),
        ('maximum', 'GetReductionIndicesSize GetReductionWorkspaceSize ReduceTensor', [('reduceTensorDesc', 'e.Object<cudnnReduceTensorDescriptor_t>("maximum", api::make<{T}>)')]),
        ('transform', 'CreateTensorTransformDescriptor SetTensorTransformDescriptor GetTensorTransformDescriptor DestroyTensorTransformDescriptor'),
        ('transformed', 'InitTransformDest TransformTensorEx', [('transDesc', 'e.Object<cudnnTensorTransformDescriptor_t>("transformDesc", api::make<{T}>)')]),
        ('spatial', 'CreateSpatialTransformerDescriptor SetSpatialTransformerNdDescriptor DestroySpatialTransformerDescriptor'),
        ('sampler', 'SpatialTfGridGeneratorForward SpatialTfSamplerForward SpatialTfSamplerBackward SpatialTfGridGeneratorBackward'),
        ('dropout', 'CreateDropoutDescriptor DropoutGetStatesSize SetDropoutDescriptor GetDropoutDescriptor RestoreDropoutDescriptor DestroyDropoutDescriptor'),
        ('dropping', 'DropoutGetReserveSpaceSize DropoutForward DropoutBackward'),
        ('ctc', 'CreateCTCLossDescriptor SetCTCLossDescriptor GetCTCLossDescriptor SetCTCLossDescriptorEx GetCTCLossDescriptorEx SetCTCLossDescriptor_v8 GetCTCLossDescriptor_v8 '
         'SetCTCLossDescriptor_v9 GetCTCLossDescriptor_v9 DestroyCTCLossDescriptor'),
        ('ctcLoss', 'GetCTCLossWorkspaceSize CTCLoss'), ('ctcLoss_v8', 'GetCTCLossWorkspaceSize_v8 CTCLoss_v8'),
        ('rnnData', 'CreateRNNDataDescriptor SetRNNDataDescriptor GetRNNDataDescriptor DestroyRNNDataDescriptor'),
        ('rnn', 'CreateRNNDescriptor SetRNNDescriptor_v8 GetRNNDescriptor_v8 RNNSetClip_v8 RNNGetClip_v8 RNNSetClip_v9 RNNGetClip_v9 DestroyRNNDescriptor'),
        ('lstm', 'GetRNNWeightSpaceSize GetRNNTempSpaceSizes GetRNNWeightParams BuildRNNDynamic RNNForward RNNBackwardData_v8 RNNBackwardWeights_v8'),
        ('lstm-padded', 'GetRNNTempSpaceSizes RNNForward RNNBackwardData_v8 RNNBackwardWeights_v8',
         [('rnnDesc', 'e.Object<cudnnRNNDescriptor_t>("padded", api::make<{T}>)'), ('devSeqLengths', 'e.Given<int32_t>("lengths", {4, 3}, true)'),
          ('xDesc|yDesc', 'e.Object<cudnnRNNDataDescriptor_t>("paddedData", api::make<{T}>)')]),
        ('lstm-packed', 'GetRNNTempSpaceSizes RNNForward RNNBackwardData_v8 RNNBackwardWeights_v8',
         [('xDesc|yDesc', 'e.Object<cudnnRNNDataDescriptor_t>("packedData", api::make<{T}>)')]),
        ('lstm-dropout', 'GetRNNTempSpaceSizes RNNForward RNNBackwardData_v8 RNNBackwardWeights_v8',
         [('rnnDesc', 'e.Object<cudnnRNNDescriptor_t>("dropping", api::make<{T}>)'), ('[hc]Desc', TENSOR % 'states')]),
        ('spread', 'ScaleTensor ActivationForward ActivationBackward AddTensor', [(r'\w*Desc(?<!activationDesc)', TENSOR % 'spread')]),
        ('scaled', 'BackendExecute', [('executionPlan', 'e.Object<cudnnBackendDescriptor_t>("scaledPlan", api::make<{T}>)'),
                                      ('variantPack', 'e.Object<cudnnBackendDescriptor_t>("scaledPack", api::make<{T}>)')]),
        ('residual', 'GetMultiHeadAttnBuffers MultiHeadAttnForward', [('residuals', 'e.Device<float>("residuals", api::Vector)')]),
        ('sequences', 'CreateSeqDataDescriptor SetSeqDataDescriptor GetSeqDataDescriptor DestroySeqDataDescriptor'),
        ('attention', 'CreateAttnDescriptor SetAttnDescriptor GetAttnDescriptor DestroyAttnDescriptor'),
        ('attending', 'GetMultiHeadAttnBuffers GetMultiHeadAttnWeights MultiHeadAttnForward MultiHeadAttnBackwardData MultiHeadAttnBackwardWeights'),
        ('normalization', 'GetBatchNormalizationForwardTrainingExWorkspaceSize GetBatchNormalizationTrainingExReserveSpaceSize BatchNormalizationForwardTrainingEx '
         'GetBatchNormalizationBackwardExWorkspaceSize BatchNormalizationBackwardEx'),
        ('groups', 'GetNormalizationForwardTrainingWorkspaceSize GetNormalizationTrainingReserveSpaceSize NormalizationForwardTraining '
         'GetNormalizationBackwardWorkspaceSize NormalizationBackward'),
        ('forward', CONV % ('Forward', 'Forward')), ('backwardData', CONV % ('BackwardData', 'BackwardData')), ('backwardFilter', CONV % ('BackwardFilter', 'BackwardFilter')),
        ('fusedPlan', 'CreateFusedOpsPlan MakeFusedOpsPlan FusedOpsExecute DestroyFusedOpsPlan'),
        ('fusedConstants', 'CreateFusedOpsConstParamPack SetFusedOpsConstParamPackAttribute GetFusedOpsConstParamPackAttribute DestroyFusedOpsConstParamPack',
         [('paramLabel', 'CUDNN_PARAM_BN_MODE'), ('param', 'e.Host<int>("param", api::Constant, 1)')]),
        ('fusedVariants', 'CreateFusedOpsVariantParamPack SetFusedOpsVariantParamPackAttribute@ptr=e.Pinned(e.Device<float>("ptr",~api::Vector)) '
         'GetFusedOpsVariantParamPackAttribute@ptr=&e.Object<void~*>("&ptr") DestroyFusedOpsVariantParamPack',
         [('paramLabel', 'CUDNN_PTR_BN_SCALE')]),
        ('backend', 'BackendCreateDescriptor BackendSetAttribute '
         'BackendSetAttribute@attributeName=CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT@arrayOfElements=e.Given<int64_t>("alignment",~{4}) '
         'BackendSetAttribute@attributeName=CUDNN_ATTR_TENSOR_DIMENSIONS@elementCount=2@arrayOfElements=e.Given<int64_t>("dims",~{8,~8}) '
         'BackendSetAttribute@attributeName=CUDNN_ATTR_TENSOR_STRIDES@elementCount=2@arrayOfElements=e.Given<int64_t>("strides",~{8,~1}) '
         'BackendSetAttribute@attributeName=CUDNN_ATTR_TENSOR_DATA_TYPE@attributeType=CUDNN_TYPE_DATA_TYPE@arrayOfElements=e.Host<int>("float",~api::Constant,~0) '
         'BackendFinalize BackendGetAttribute@attributeName=CUDNN_ATTR_TENSOR_DIMENSIONS@requestedElementCount=4 '
         'BackendGetAttribute@attributeName=CUDNN_ATTR_TENSOR_DIMENSIONS@requestedElementCount=8@arrayOfElements=api::edge<int64_t>(2) BackendDestroyDescriptor',
         [('attributeName', 'CUDNN_ATTR_TENSOR_UNIQUE_ID'), ('attributeType', 'CUDNN_TYPE_INT64')]),
        ('plan', 'GetExecutionPlanWorkspaceSize BackendExecute'),
        ('aggregation', 'GnnAggSimpleForward GnnAggSimpleBackward'), ('fused1d', 'B2BCausalConv1dForward B2BCausalConv1dBackward'),
        ('long1d', 'LongFFTCausalConv1dGetBufferSizes LongFFTCausalConv1dForward LongFFTCausalConv1dBackward'),
        ('graph', 'BackendExecute BackendPopulateCudaGraph BackendUpdateCudaGraph', [('executionPlan', 'e.Object<cudnnBackendDescriptor_t>("graphPlan", api::make<{T}>)')]),
    ]

    def placed(self, f, p):
        return 'Device' if 'void' in p.tokens else 'Host'


# nvJPEG -------------------------------------------------------------------------

class Nvjpeg(Named):
    """Two images of 48x48 pixels are decoded in every way, and one is encoded."""
    headers, prefix, short, support, link = ['nvjpeg.h'], r'nvjpeg\w+', 'nvjpeg', 'nvjpeg_values.h', ['nvjpeg']
    OBJECTS = r'nvjpeg(Handle|Jpeg(State|Decoder|Stream)|Buffer(Pinned|Device)|DecodeParams|Encoder(State|Params))_t'
    ALIAS = {'nvjpeg_handle': 'handle', 'decoder_handle': 'decoder', 'jpeg_bitstream': 'jpeg_stream', 'encode_params': 'encoder_params',
             ('nvjpegBufferDevice_t', 'buffer'): 'device_buffer', ('nvjpegBufferPinned_t', 'buffer'): 'pinned_buffer'}
    ENUMS = {'nvjpegOutputFormat_t': 'NVJPEG_OUTPUT_RGB', 'nvjpegInputFormat_t': 'NVJPEG_INPUT_RGB', 'nvjpegJpegEncoding_t': 'NVJPEG_ENCODING_BASELINE_DCT',
             'nvjpegExifOrientation_t': 'NVJPEG_ORIENTATION_NORMAL'}
    ARGUMENTS = [
        (r'nvjpegDecodeBatched(Ex)?', r'data', 'api::jpegs()'), (r'nvjpegDecodeBatched(Ex)?', r'lengths', 'api::sizes()'),
        (r'\w*', r'destinations', 'api::images(e, "decoded", false, 2)'), (r'nvjpegDecodeBatchedEx', r'decode_params', 'api::parameters<{T}>(e)'),
        (r'\w*', r'destination', 'api::images(e, "decoded")'), (r'\w*', r'source', 'api::images(e, "source", true)'),
        (r'nvjpegEncodeRetrieveBitstreamDevice', r'data', 'e.Device<unsigned char>("bitstream", api::Junk)'),
        (r'nvjpegEncodeRetrieveBitstream', r'data', 'e.Host<unsigned char>("bitstream", api::Junk)'),
        (r'nvjpegEncodeRetrieve\w+', r'length', 'e.Host<size_t>("length", api::Constant, 16384)'),
        (r'\w*', r'data', 'api::kImage0'), (r'nvjpegDecoderCreate', r'implementation', 'NVJPEG_BACKEND_HYBRID')]
    NUMBERS = [(r'nvjpegDecodeParamsSetROI', r'offset_\w', '8'), (r'\w*', r'roi_\w+', '32'), (r'\w*', r'(image_)?(width|height)', 'api::kPixels'),
               (r'\w*', r'length', 'sizeof(api::kImage0)'), (r'\w*', r'batch_size', '2'), (r'\w*', r'max_cpu_threads|save_\w+|component|optimized|allow_cmyk', '1'),
               (r'\w*', r'quality', '90'), (r'\w*', r'restart_interval', '4'), (r'\w*', r'size', '65536'), (r'\w*', r'padding', '1024')]
    OWN = [('handle', '{h}e.Object<nvjpegHandle_t>("own")')]
    BITS = 'EncodeRetrieveBitstream@data=nullptr EncodeRetrieveBitstream EncodeRetrieveBitstreamDevice@data=nullptr EncodeRetrieveBitstreamDevice'
    FLOWS = [
        ('simple', 'CreateSimple SetDeviceMemoryPadding GetDeviceMemoryPadding SetPinnedMemoryPadding GetPinnedMemoryPadding Destroy', OWN),
        ('create', 'Create Destroy', OWN), ('createEx', 'CreateEx Destroy', OWN), ('createExV2', 'CreateExV2 Destroy', OWN),
        ('decode', 'JpegStateCreate Decode JpegStateDestroy'),
        ('batch', 'JpegStateCreate DecodeBatchedInitialize DecodeBatchedPreAllocate DecodeBatched DecodeBatchedEx DecodeBatchedParseJpegTables JpegStateDestroy'),
        ('stream', 'JpegStreamCreate JpegStreamParseHeader JpegStreamGet\\w+ JpegStreamParse JpegStreamGet\\w+ JpegStreamParseTables JpegStreamDestroy'),
        ('deviceBuffer', 'BufferDeviceCreate BufferDeviceResize BufferDeviceRetrieve BufferDeviceDestroy'), ('deviceBufferV2', 'BufferDeviceCreateV2 BufferDeviceDestroy'),
        ('pinnedBuffer', 'BufferPinnedCreate BufferPinnedResize BufferPinnedDestroy'), ('pinnedContent', 'BufferPinnedRetrieve'), ('pinnedBufferV2', 'BufferPinnedCreateV2 BufferPinnedDestroy'),
        ('decodeParams', 'DecodeParamsCreate DecodeParamsSetOutputFormat DecodeParamsSetAllowCMYK DecodeParamsSetExifOrientation DecodeParamsSetScaleFactor DecodeParamsSetROI DecodeJpeg DecodeParamsDestroy'),
        ('stages', 'DecoderCreate DecoderJpegSupported DecoderStateCreate StateAttachPinnedBuffer StateAttachDeviceBuffer DecodeJpegHost DecodeJpegTransferToDevice DecodeJpegDevice '
         'JpegStateDestroy@jpeg_handle=e.Object<nvjpegJpegState_t>("decoder_state") DecoderDestroy'),
        ('decodeJpeg', 'DecodeJpeg'),
        ('encoder', 'EncoderStateCreate EncoderParamsCreate EncoderParamsSetEncoding EncoderParamsSetQuality EncoderParamsSetOptimizedHuffman EncoderParamsSetRestartInterval '
         'EncoderParamsSetSamplingFactors EncodeGetBufferSize EncodeImage ' + BITS + ' EncoderParamsDestroy EncoderStateDestroy'),
        ('encoderBackend', 'EncoderStateCreateWithBackend EncodeImage EncodeRetrieveBitstream@data=nullptr EncodeRetrieveBitstream EncoderStateDestroy'),
        ('yuv', 'EncodeYUV ' + BITS), ('encode', 'Encode ' + BITS),
        ('metadata', 'EncoderParamsCopyMetadata EncoderParamsCopyQuantizationTables EncodeImage ' + BITS),
    ]

    def placed(self, f, p):
        return 'Host'


# cuBLASLt -----------------------------------------------------------------------

class CublasLt(Named):
    """Descriptors are kept by the client, and travel with every call that uses them."""
    headers, prefix, short, support, link = ['cublasLt.h'], r'cublasLt\w+', 'cublasLt', 'cublasLt_values.h', ['cublasLt']
    BY_HAND = [(r'cublasLt(Matmul|MatrixTransform)', r'[ABCD]|alpha|beta|workspace')]
    OBJECTS = r'cublasLt(Handle|MatrixLayout|MatmulDesc|MatrixTransformDesc|MatmulPreference|EmulationDesc)_t'
    ALIAS = {'operationDesc': 'matmulDesc', 'computeDesc': 'matmulDesc'}
    ENUMS = {'cublasComputeType_t': 'CUBLAS_COMPUTE_32F', 'cublasLtMatrixLayoutAttribute_t': 'CUBLASLT_MATRIX_LAYOUT_LD',
             'cublasLtMatmulDescAttributes_t': 'CUBLASLT_MATMUL_DESC_TRANSA', 'cublasLtMatmulPreferenceAttributes_t': 'CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES',
             'cublasLtMatrixTransformDescAttributes_t': 'CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA', 'cublasLtMatmulAlgoConfigAttributes_t': 'CUBLASLT_ALGO_CONFIG_TILE_ID',
             'cublasLtMatmulAlgoCapAttributes_t': 'CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT', 'cublasLtEmulationDescAttributes_t': 'CUBLASLT_EMULATION_DESC_STRATEGY'}
    LONG = r'cublasLt(MatrixLayout|MatmulPreference)[GS]etAttribute'
    ARGUMENTS = [
        (r'\w*Init_internal', r'matLayout|matmulDesc|pref|transformDesc|emulationDesc', '({t})e.Host<char>("memory", api::Constant)'),
        (r'cublasLtMatrixLayoutSetAttribute', 'buf', 'e.Given<int64_t>("buf", {8})'), (r'cublasLtMatmulPreferenceSetAttribute', 'buf', 'e.Given<uint64_t>("buf", {1 << 20})'),
        (r'\w*SetAttribute', 'buf', 'e.Given<int>("buf", {0})'), (r'\w*GetAttribute', 'buf', 'e.Host<char>("value", api::Junk)'),
        (r'\w*', r'alpha', 'e.Host<{T}>("alpha", api::Constant, 2)'), (r'\w*', r'beta', 'e.Host<{T}>("beta", api::Constant, 3)'),
        (r'\w*', r'D', 'e.Device<{T}>("C", api::General)'), (r'\w*', r'Ddesc', 'e.Object<cublasLtMatrixLayout_t>("Cdesc", api::make<{T}>)'),
        (r'cublasLtMatmul', r'algo', 'nullptr'), (r'\w*', r'algo', 'e.Host<{t}>("algo", api::Junk)'), (r'\w*', r'heuristicResultsArray|result|algoIdsArray', 'e.Host<{t}>("{p}", api::Junk)'),
        (r'\w*', r'workspace', 'e.Work()'), (r'\w*', r'(rows|cols|ld)_array', 'e.Device<int64_t>("eight", api::Constant, 8)'), (r'\w*', r'logFile', '"/dev/null"'), (r'\w*', r'global_data_name', '"name"'), (r'\w*', 'file', 'nullptr')]
    NUMBERS = [(LONG, r'sizeInBytes', '8'), (r'\w*Attribute', r'sizeInBytes', '4'), (r'\w*MatrixLayoutInit_internal', 'size', 'sizeof(cublasLtMatrixLayoutOpaque_t)'),
               (r'\w*MatmulDescInit_internal', 'size', 'sizeof(cublasLtMatmulDescOpaque_t)'), (r'\w*PreferenceInit_internal', 'size', 'sizeof(cublasLtMatmulPreferenceOpaque_t)'),
               (r'\w*TransformDescInit_internal', 'size', 'sizeof(cublasLtMatrixTransformDescOpaque_t)'), (r'\w*Emulation\w+', 'size', 'sizeof(cublasLtEmulationDescOpaque_t)'),
               (r'\w*', r'rows|cols|ld', '8'), (r'\w*', r'requestedAlgoCount|groupCount', '2'), (r'\w*', 'capacity', '50'), (r'\w*', 'workspaceSizeInBytes', '16 << 20')]
    KINDS = [(r'\w*', 'A', 'Dense'), (r'\w*', 'B|C', 'General')]
    PRODUCT = 'e.Object<cublasLtMatmulDesc_t>("%s", api::make<{T}>)'
    LAYOUT = 'e.Object<cublasLtMatrixLayout_t>("%s", api::make<{T}>)'
    FLOWS = [
        ('handle', 'Create Destroy', [('lightHandle', '{h}e.Object<cublasLtHandle_t>("own")')]),
        ('layout', 'MatrixLayoutCreate MatrixLayoutSetAttribute MatrixLayoutGetAttribute MatrixLayoutDestroy'), ('grouped', 'GroupedMatrixLayoutCreate MatrixLayoutDestroy'),
        ('product', 'MatmulDescCreate MatmulDescSetAttribute MatmulDescGetAttribute MatmulDescDestroy'),
        ('preference', 'MatmulPreferenceCreate MatmulPreferenceSetAttribute MatmulPreferenceGetAttribute MatmulPreferenceDestroy', [('pref', '{h}e.Object<cublasLtMatmulPreference_t>("preference")')]),
        ('transformation', 'MatrixTransformDescCreate MatrixTransformDescSetAttribute MatrixTransformDescGetAttribute MatrixTransformDescDestroy'),
        ('emulation', 'EmulationDescCreate EmulationDescSetAttribute EmulationDescGetAttribute EmulationDescDestroy'), ('cache', 'HeuristicsCacheSetCapacity HeuristicsCacheGetCapacity'),
        ('matmul', 'Matmul'), ('chosen', 'MatmulAlgoGetHeuristic MatmulAlgoCheck MatmulAlgoCapGetAttribute MatmulAlgoConfigGetAttribute MatmulAlgoConfigSetAttribute Matmul', [('algo', 'api::proposed(e)')]),
        ('listed', 'MatmulAlgoGetIds MatmulAlgoInit@algoId=*e.Host<int>("algoIdsArray",~api::Junk) MatmulAlgoCheck'),
        # What the description of a product points to, and more matrices.
        ('biased', 'Matmul', [('computeDesc', PRODUCT % 'biased')]), ('gelu', 'Matmul', [('computeDesc', PRODUCT % 'gelu')]),
        ('gradient', 'Matmul', [('computeDesc', PRODUCT % 'gradient')]), ('reluGradient', 'Matmul', [('computeDesc', PRODUCT % 'reluGradient')]),
        ('byColumns', 'Matmul', [('computeDesc', PRODUCT % 'byColumns')]),
        ('onDevice', 'Matmul', [('computeDesc', PRODUCT % 'onDevice'), ('alpha|beta', 'e.Device<{T}>("{p}", api::Vector)')]),
        ('forEachRow', 'Matmul', [('computeDesc', PRODUCT % 'forEachRow'), ('[ABCD]desc', LAYOUT % 'bytes'), ('alpha', 'e.Device<{T}>("{p}", api::Vector)')]),
        ('batch', 'Matmul', [('[ABCD]desc', LAYOUT % 'two')]),
        ('batchBiased', 'Matmul', [('computeDesc', PRODUCT % 'twoBiased'), ('[ABCD]desc', LAYOUT % 'two')]),
        ('tiles', 'MatrixTransform', [('B', 'nullptr'), ('beta', 'e.Host<{T}>("zero", api::Constant, 0)'),
                  ('Bdesc', 'nullptr'), ('Adesc', LAYOUT % 'bytes'), ('Cdesc', LAYOUT % 'tiles')]),
        ('fromTiles', 'MatrixTransform', [('B', 'nullptr'), ('beta', 'e.Host<{T}>("zero", api::Constant, 0)'),
                  ('Bdesc', 'nullptr'), ('Adesc', LAYOUT % 'tiles'), ('Cdesc', LAYOUT % 'bytes')]),
        ('transformOnDevice', 'MatrixTransform', [('transformDesc', 'e.Object<cublasLtMatrixTransformDesc_t>("onDevice", api::make<{T}>)'),
                                                  ('alpha|beta', 'e.Device<{T}>("{p}", api::Vector)')]),
        ('transform', 'MatrixTransform', [('Bdesc', 'e.Object<cublasLtMatrixLayout_t>("rows", api::make<{T}>)')]),
    ]

    def placed(self, f, p):
        return 'Device' if p.name in 'ABCD' else 'Host'
