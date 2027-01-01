"""The arrays that the objects of cuSPARSE refer to, and the work areas: see SparseObjects.h.

For each function gives what the client does before the call, how it sends some parameters, and what it does after.
The sizes are those of the reference of cusparseCreate<format>.
"""

import re

_N = 'sparse::IndexSize(%s)'
_T = 'DataTypeSize(valueType)'


def _offsets(rows, kind):
    return 'Line(Long(%s) + 1, %s)' % (rows, _N % kind), _N % kind, False


def _entries(n, size, varies=True):
    return 'Line(%s, %s)' % (n, size), size, varies


def _compressed(row, n, entry):
    return {'%s' % row: _offsets(n, '%sType' % row), '%s' % entry: _entries('nnz', _N % ('%sType' % entry))}


# Format: (rows, non-zeros, function that changes all the addresses, {parameter: (extent, element, one for each non-zero)}).
OBJECTS = {
    'SpVec': ('size', 'nnz', None, {'indices': _entries('nnz', _N % 'idxType', False), 'values': _entries('nnz', _T, False)}),
    'DnVec': ('size', '0', 'cusparseDnVecSetValues', {'values': _entries('size', _T, False)}),
    'DnMat': ('rows', '0', 'cusparseDnMatSetValues', {'values': (
        'order == CUSPARSE_ORDER_COL ? Grid(rows, cols, ld, {0}) : Grid(cols, rows, ld, {0})'.format(_T), _T, False)}),
    'Csr': ('rows', 'nnz', 'cusparseCsrSetPointers',
            {**_compressed('csrRowOffsets', 'rows', 'csrColInd'), 'csrValues': _entries('nnz', _T)}),
    'Csc': ('rows', 'nnz', 'cusparseCscSetPointers',
            {**_compressed('cscColOffsets', 'cols', 'cscRowInd'), 'cscValues': _entries('nnz', _T)}),
    'Coo': ('rows', 'nnz', 'cusparseCooSetPointers',
            {'cooRowInd': _entries('nnz', _N % 'cooIdxType'), 'cooColInd': _entries('nnz', _N % 'cooIdxType'),
             'cooValues': _entries('nnz', _T)}),
    'Bsr': ('brows', 'bnnz', None,
            {'bsrRowOffsets': _offsets('brows', 'bsrRowOffsetsType'),
             'bsrColInd': _entries('bnnz', _N % 'bsrColIndType', False),
             'bsrValues': _entries('Long(bnnz) * {row} * {column}', _T, False)}),
    'BlockedEll': ('rows', '0', None,
                   {'ellColInd': _entries('sparse::Parts(rows, ellBlockSize) * sparse::Parts(ellCols, ellBlockSize)',
                                          _N % 'ellIdxType', False),
                    'ellValue': _entries('Long(rows) * ellCols', _T, False)}),
    'SlicedEll': ('rows', 'nnz', None,
                  {'sellSliceOffsets': _offsets('sparse::Parts(rows, sliceSize)', 'sellSliceOffsetsType'),
                   'sellColInd': _entries('sellValuesSize', _N % 'sellColIndType', False),
                   'sellValues': _entries('sellValuesSize', _T, False)}),
}
_OBJECT = r'cusparse(Const)?(Sp|Dn)(Vec|Mat)Descr_t'
_WORK = r'pBuffer|pInputBuffer|workspace|buffer|externalBuffer\d?'
_SIZE = r'p?[bB]ufferSize(InBytes)?\d?|SpMMWorkspaceSize'
# What an analysis prepares, and the solution uses.
_STATE = (r'(csric02|bsric02|csrilu02|bsrilu02|bsrsv2|bsrsm2|csru2csr|prune)Info_t',
          r'cusparse(SpSV|SpSM|SpGEMM|SpGEAM|SpMV|SpMVOp|SpMatConvert)Descr_t', r'cusparseSpMMOpPlan_t', r'cusparse(Const)?SpMatDescr_t')
# Functions that use what the area contains, after those that prepare it.
_LATER = (r'cusparse([SDCZ](bsrsv2_solve|bsrsm2_solve|(csr|bsr)(ic|ilu)02)|SpMV|SpMM|SDDMM|SpGEAM|SpMMOp|'
          r'DenseToSparse_convert|SpMatConvert)')
_COMPUTES_ENTRIES = r'cusparse(DenseToSparse_analysis|SpGEMM(reuse)?_(compute|nnz|workEstimation)|SpGEAM_nnz|SpMatConvert_analysis)'


def family(name):
    """Functions that share a work area; the program asks its size once for all of them."""
    name = re.sub(r'^cusparse([SDCZHX](?=csr|bsr|coo|csc|ge|gt|gp|prune))?', '', name)
    name = re.sub(r'_(bufferSize(Ext)?|analysis|solve|preprocess|convert|workEstimation|estimateMemory|compute|nnz|copy|'
                  r'createDescr|createPlan)$', '', name)
    name = re.sub(r'(?<=[a-z\d])Nnz(?=ByPercentage|$)', '', name)
    return {'csr2csru': 'csru2csr', 'coosortByRow': 'coosort', 'coosortByColumn': 'coosort'}.get(name, name)


def _kinds(f):
    return {q.name: q.tokens[0 if q.tokens[0] != 'const' else 1] for q in f.params if len(q.tokens) - q.tokens.count('const') == 1}


class Steps:
    """Lines before and after the call, parameters with a rule of their own, and when the call waits."""
    def __init__(self):
        self.before, self.plans, self.after, self.waits = [], {}, [], None


def steps(f):
    s = Steps()
    names, kinds = [q.name for q in f.params], _kinds(f)
    name = f.name
    m = re.fullmatch(r'cusparseCreate(Const)?(\w+)', name)
    if m and m.group(2) in OBJECTS:
        rows, entries, setter, arrays = OBJECTS[m.group(2)]
        s.before.append('sparse::New object(%s, %s, %s);' % (rows, entries, '"%s"' % setter if setter else 'nullptr'))
        for array, (extent, element, varies) in arrays.items():
            extent = extent.replace('{row}', 'rowBlockSize' if 'rowBlockSize' in names else 'rowBlockDim').replace(
                '{column}', 'colBlockSize' if 'colBlockSize' in names else 'colBlockDim')
            s.before.append('%s = object.Add(%s, %s, %s, %s);' % (array, array, extent, element, str(varies).lower()))
            s.plans[array] = 'call.Unbounded(%s, "host memory of %s");' % (array, array)
        s.after.append('object.Bind(%s);' % names[0])
        return s
    objects = [(q, '*' not in q.tokens and re.fullmatch(_OBJECT, kinds.get(q.name, '')) is not None) for q in f.params]
    objects = [q.name for q, yes in objects if yes]
    written = lambda n: str('Const' not in kinds[n]).lower()

    m = re.fullmatch(r'cusparse\w+Set(Pointers|Values)', name)
    if m and objects:
        s.before.append('sparse::Change change(%s);' % objects[0])
        arrays = [q for q in f.params if '*' in q.tokens]
        if 'cusparseSpMatPointers_t' in arrays[0].tokens:  # the format, and a list of addresses
            p = arrays[0].name
            s.before += ['cusparseSpMatPointers_t addresses{};',
                         'if (%s) {' % p, '  addresses = *%s;' % p,
                         '  const int n = addresses.format == CUSPARSE_FORMAT_BSR || addresses.format == CUSPARSE_FORMAT_CSR || '
                         'addresses.format == CUSPARSE_FORMAT_CSC || addresses.format == CUSPARSE_FORMAT_COO || '
                         'addresses.format == CUSPARSE_FORMAT_SLICED_ELLPACK ? 3 : 2;',
                         '  for (int i = 0; i < n; i++) addresses.data._reserved.reserved[i] = '
                         'change.Set(i, addresses.data._reserved.reserved[i]);', '}']
            s.before += ['bool known = true;', 'for (void *&address : addresses.data._reserved.reserved) {',
                         '  known = known && (!address || AddressSpace::Find(address));', '  sparse::Translate(address);', '}']
            s.plans[p] = ('if (!known) call.Refuse("host memory of unknown size"); '
                          'else call.In(%s ? &addresses : nullptr, sizeof(addresses));') % p
        else:
            for i, q in enumerate(arrays):
                s.before.append('%s = change.Set(%d, %s);' % (q.name, i if m.group(1) == 'Pointers' else -1, q.name))
                s.plans[q.name] = 'call.Unbounded(%s, "host memory of %s");' % (q.name, q.name)
        s.after.append('change.Commit();')
        return s
    if re.fullmatch(r'cusparse\w+SetStridedBatch', name):
        strides = [q.name for q in f.params if q.name.endswith('atchStride')]
        if len(strides) == 2:
            strides.append(strides[1])
        s.plans[objects[0]] = ('call.Value({0}); if (!sparse::CanBatch({0})) call.Refuse("a batch of matrices of this format in '
                               'host memory");').format(objects[0])
        s.after.append('sparse::Batch(%s, batchCount, {%s});' % (objects[0], ', '.join(strides)))
        return s
    if re.fullmatch(r'cusparse(Const)?\w+Get\w*', name) and objects:
        for q in f.params:
            if q.tokens.count('*') == 2:
                s.after.append('sparse::Original(%s, %s, sizeof(*%s));' % (objects[0], q.name, q.name))
            elif 'cusparseSpMatPointers_t' in q.tokens:
                s.after.append('sparse::Original(%s, %s, sizeof(*%s));' % (objects[0], q.name, q.name))
            elif q.name == 'nnz' and 'SpMat' in kinds[objects[0]]:
                s.after.append('sparse::Counted(%s, %s);' % (objects[0], q.name))
        return s
    if name == 'cusparseDestroy':
        s.after.append('sparse::ForgetWork(handle);')
        return s
    m = re.fullmatch(r'cusparse(Destroy\w+|\w+_destroy(Descr|Plan)|SpMatConvertDescrDestroy)', name)
    if m and not re.fullmatch(r'cusparseDestroy(MatDescr|ColorInfo)', name):
        s.after.append('sparse::Destroy(%s);' % names[0 if names[0] != 'handle' else 1])
        return s

    # Operations.
    plan = next((n for n, k in kinds.items() if re.fullmatch(r'cusparseSpM[MV]OpPlan_t', k)), None)
    used = objects + ([plan] if plan and name in ('cusparseSpMMOp', 'cusparseSpMVOp') else [])
    sizes = re.search(r'_bufferSize(Ext)?$', name) is not None
    if used and not sizes:
        s.before.append('sparse::Use use{%s};' % ', '.join(
            '{%s, %s}' % (n, written(n) if n in objects else 'false') for n in used))
        s.waits = 'use.Waits()'
        s.after.append('use.Fetch();')
    created = next((q.name for q in f.params if re.search(r'_create(Descr|Plan)$', name) and len(f.params) > 1 and
                    re.fullmatch(r'cusparseSpM[MV]Op(Descr|Plan)_t', q.tokens[0]) and '*' in q.tokens), None)
    if created:
        links = [n for n in objects if not name.startswith('cusparseSpMVOp') or n == 'matA'] + \
                [n for n, k in kinds.items() if k == 'cusparseSpMVOpDescr_t']
        s.after.append('sparse::Link(*%s, {%s});' % (created, ', '.join(
            '{%s, %s}' % (n, written(n) if n in objects else 'false') for n in links)))
    state = None if created else next((n for pattern in _STATE for n, k in kinds.items() if re.fullmatch(pattern, k)), None)
    if re.fullmatch(r'cusparseSpS[VM]_analysis', name):
        s.after.append('sparse::Link(%s, {{matA, false}});' % state)
    if re.fullmatch(_COMPUTES_ENTRIES, name):
        s.after.append('sparse::Uncounted(%s);' % next(n for n in reversed(objects) if 'SpMat' in kinds[n]))
    for q in f.params:
        number = re.search(r'\d?$', q.name).group(0)
        if re.fullmatch(_SIZE, q.name) and '*' in q.tokens:
            s.after.append('if (%s) sparse::NeedWork("%s", *%s);' % (q.name, family(name) + number, q.name))
        if re.fullmatch(_WORK, q.name) and q.tokens[-1] == '*':
            first = str(re.fullmatch(_LATER, name) is None).lower()
            s.before.append('%s = sparse::Work(%s, "%s", %s, %s, %s);' % (
                q.name, q.name, family(name) + number, 'handle' if 'handle' in names else 'nullptr', state or 'nullptr', first))
            s.plans[q.name] = 'call.Unbounded(%s, "a work area, whose size was not asked, in host memory as %s");' % (q.name, q.name)
            if first == 'true' and (state or created):
                s.after.append('sparse::Prepared(%s, %s);' % (q.name, state if state else '*' + created))
        m = re.fullmatch(r'(\w+)(Ltoir|Nvvm)Buffer', q.name)
        if m:
            s.plans[q.name] = 'call.In(%s, %sBufferSize);' % (q.name, m.group(1))
        if q.name == 'newValues':
            s.plans[q.name] = 'if (!call.Placed(%s)) call.Array(const_cast<const void *>(%s), sparse::Factor(%s, updatePart == 1));' % (
                q.name, q.name, state)
    if name == 'cusparseSpMVDescrSetParam':  # the work area is given here
        s.before += ['void *area = nullptr;', 'const bool work = param == CUSPARSE_PARAM_BUFFER && data && dataSize == sizeof(area);',
                     'if (work) area = sparse::Work(*static_cast<void **>(data), "SpMVGeneric", nullptr, descr, true);']
        s.before += ['const bool known = !area || AddressSpace::Find(area);', 'sparse::Translate(area);']
        s.plans['data'] = ('if (!known) call.Refuse("a work area in host memory"); '
                           'else call.In(work ? static_cast<void *>(&area) : data, dataSize);')
        s.after.append('if (work) sparse::Prepared(area, descr);')
    if name == 'cusparseSpMVDescrGetParam':
        s.after.append('if (param == CUSPARSE_PARAM_BUFFER) sparse::OriginalWork(data, dataSize);')
    return s


def dropout(f):
    """The states of the generator of cuDNN belong to an object too, and every operation changes them."""
    s = Steps()
    names = [q.name for q in f.params]
    kinds = _kinds(f)
    if re.fullmatch(r'cudnn(Set|Restore)DropoutDescriptor', f.name):
        s.before += ['sparse::New object(0, 0, nullptr);', 'states = object.Add(states, Line(stateSizeInBytes, 1), 1);',
                     'object.Bind(&dropoutDesc);', 'sparse::Use use{{dropoutDesc, true}};']
        s.plans['states'] = 'call.Unbounded(states, "host memory of states");'
    elif f.name == 'cudnnGetDropoutDescriptor':
        s.after.append('sparse::Original(dropoutDesc, states, sizeof(*states));')
        return s
    elif re.fullmatch(r'cudnnDestroy(Dropout|RNN|Attn)Descriptor', f.name):
        s.after.append('sparse::Destroy(%s);' % names[0])
        return s
    elif re.fullmatch(r'cudnnSet(RNN|Attn)Descriptor\w*', f.name):
        s.after.append('sparse::Link(%s, {%s});' % (names[0], ', '.join(
            '{%s, true}' % n for n, k in kinds.items() if k == 'cudnnDropoutDescriptor_t')))
        return s
    elif re.fullmatch(r'cudnn(DropoutForward|RNNForward|RNNBackward\w+|MultiHeadAttn\w+)', f.name):
        owner = next(n for n, k in kinds.items() if re.fullmatch(r'cudnn(Dropout|RNN|Attn)Descriptor_t', k))
        s.before.append('sparse::Use use{{%s, true}};' % owner)
    else:
        return s
    s.waits = 'use.Waits()'
    s.after.append('use.Fetch();')
    return s
