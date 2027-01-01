#!/usr/bin/env python3
"""Calls every function of a CUDA library natively and through GVirtuS.

The declarations in the headers are read with the parser of the wrapper generator,
and a C++ program that calls each function with plausible arguments is written:

    functions.py build LIBRARY --include DIR --libs DIR --out DIR
    functions.py run   LIBRARY --out DIR --native LD_PATH [--client LD_PATH] --report FILE
    functions.py summary REPORT...

GVIRTUS_CONFIG and GVIRTUS_HOME tell the client where the server is, as usual. Except
for NPP the calls are made in sequences (sequences.py, core_sequences.py, *.flows),
since they need the objects and the work areas of previous ones.

Both sides must see the same GPUs: set CUDA_VISIBLE_DEVICES to the devices of the
server for the native execution too, and leave it unset on both sides for NVML.

Both executions start from the same memory; status, host results and all the device
memory a function could write must then be equal. The native execution is repeated,
to recognize functions that are not deterministic. The report tells

    same        succeeded and wrote the same results
    refused     GVirtuS said that it does not support the call, with a warning
    not deterministic  the native execution, repeated, gives different results too
    status only  measurements, or addresses in a library: the call succeeded, and
                they were not compared
    same error  refused natively and through GVirtuS with the same status: the
                arguments were not good enough, so this proves little
    absent      declared in the headers, not exported by the library
    crashes natively   with these arguments
    DIFFERS     anything else
"""
import argparse
import collections
import concurrent.futures
import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', '..', 'tools', 'wrapper-generator')]
import generate as G  # noqa: E402
import core_sequences  # noqa: E402
import sequences  # noqa: E402


def headers(names, include, compiler='g++', define=()):
    return G.Header(G.preprocess(types.SimpleNamespace(compiler=compiler, include=include, define=list(define)), names))


class Npp:
    headers, prefix, support = ['npp.h'], r'npp\w+', 'npp_values.h'
    link = ['nppc', 'nppial', 'nppicc', 'nppidei', 'nppif', 'nppig', 'nppim', 'nppist', 'nppisu', 'nppitc', 'npps']
    good = 'status >= 0'
    LISTS = ('NppiImageDescriptor', 'NppiBufferDescriptor', 'NppiResizeBatchCXR', 'NppiMirrorBatchCXR', 'NppiColorTwistBatchCXR',
             'NppiWarpAffineBatchCXR', 'NppiWarpPerspectiveBatchCXR', 'NppiResizeBatchROI_Advanced')
    CHOICES = {
        'NppiMaskSize': ['NPP_MASK_SIZE_3_X_3', 'NPP_MASK_SIZE_5_X_5', 'NPP_MASK_SIZE_1_X_3', 'NPP_MASK_SIZE_1_X_5'],
        'NppiBorderType': ['NPP_BORDER_REPLICATE'],
        'NppiAxis': ['NPP_HORIZONTAL_AXIS', 'NPP_VERTICAL_AXIS', 'NPP_BOTH_AXIS'],
        'NppCmpOp': ['NPP_CMP_LESS', 'NPP_CMP_GREATER', 'NPP_CMP_EQ'],
        'NppRoundMode': ['NPP_RND_NEAR', 'NPP_RND_ZERO'],
        'NppiAlphaOp': ['NPPI_OP_ALPHA_OVER', 'NPPI_OP_ALPHA_OVER_PREMUL'],
        'NppHintAlgorithm': ['NPP_ALG_HINT_ACCURATE', 'NPP_ALG_HINT_FAST'],
        'NppiNorm': ['nppiNormL1', 'nppiNormInf', 'nppiNormL2'],
    }
    SCALARS = [  # parameter name, values to try
        (r'\w*Step|\w*StepBytes', ['api::kStep']), (r'nScaleFactor', ['1']), (r'nLength|nSize', ['1024']),
        (r'eInterpolation', ['1', '2', '4', '8', '16']), (r'nMaskSize', ['5', '3']), (r'nFilterTaps', ['3', '5']), (r'nAnchor|nCOI|nRadius', ['1']),
        (r'nLevels', ['17']), (r'nBitSize', ['8', '4', '2']), (r'nBatchSize|nLocations', ['2']), (r'nDivisor', ['30']),
        (r'nMaxWidth|nMaxHeight|nWidth\w*|nHeight\w*', ['64']), (r'nMin|nLowerLevel|nMinSiteValue', ['0']),
        (r'nMax|nUpperLevel|nAval', ['255', '127', '1']), (r'nConstants', ['3', '2']), (r'nMaxSiteValue', ['40']), (r'nXFactor|nYFactor', ['0.5']),
        (r'nAngle', ['10']), (r'nThresholdLT|nThreshold', ['50']), (r'nThresholdGT', ['100']), (r'nTopBorderHeight|nLeftBorderWidth', ['4']),
        (r'nD[xy]|nWeight|nRate|nEpsilon', ['0.5', '1.5', '2']), (r'nSigma', ['1.5']), (r'.*', ['2', '1', '4', '16'])]
    SPECIAL = [  # function, parameter, argument
        (r'\w*(?<!Device)C(EqualEps\w*)?_\w*', r'pConstants', 'm.Host<{t}>(4, {api::Scalar<{t}>::make(50), api::Scalar<{t}>::make(60), '
         'api::Scalar<{t}>::make(70), api::Scalar<{t}>::make(80)}, false)'),
        (r'nppiCompareEqualEpsC\w*', r'pConstants', 'm.Host<{t}>(4, {50, 60, 70, 80}, false)'),
        (r'nppiEvenLevelsHost\w*', r'hpLevels', 'm.Host<{t}>(17)'),
        (r'nppi(?!FloodFill|Get)\w*', r'a(Min|Max|Sum|Mean|Norm\w*|Dp|Counts|Index[XY])', 'm.Device<{t}>()'),
        (r'nppiHistogramOfGradients\w*', r'oSizeROI|oSrcSize', 'NppiSize{64, 64}'),
        (r'nppiHistogramOfGradients\w*', r'oSrcOffset', 'NppiPoint{0, 0}'),
        (r'nppiSignedDistance\w*', r'nSubPixel\w*', '0.25'),
        (r'nppiSignedDistance\w*', r'nCutoffValue', '0.5'),
        (r'nppiFilterBoxBorderAdvanced\w*', r'oMaskSize', 'NppiSize{5, 5}'),
        (r'nppsThreshold\w*', r'nLevel\w*', 'api::Scalar<{t}>::make(50)'),
        (r'\w*', r'hpLocations', 'm.Host<NppiPoint>(2, {{0, 0}, {8, 8}}, false)'),
        (r'nppiLUT_Trilinear\w*', r'pLevels', 'm.Host<{t} *>(3, {m.Host<{t}>(4, {0, 80, 160, 255}, false), m.Host<{t}>(4, {0, 70, 150, 255}, '
         'false), m.Host<{t}>(4, {0, 90, 170, 255}, false)}, false)'),
        (r'nppiLUT_Trilinear\w*', r'aLevels', 'm.Host<int>(3, {4, 4, 4}, false)'),
        (r'nppiCompressedMarkerLabelsUFInfo\w*', r'pContours\w*', 'nullptr'),
        (r'nppiCompressedMarkerLabelsUFInfo\w*', r'pMarkerLabelsInfoList', 'm.Device<{t}>(api::Random, false)'),
        (r'nppiCompressedMarkerLabelsUFInfo\w*', r'pCompressedMarkerLabels', 'm.Device<{t}>(api::Small, false)'),
        (r'nppiCompressedMarkerLabelsUFInfo\w*', r'nCompressedMarkerLabelsStep', '128'),
        (r'nppiCompressedMarkerLabelsUFInfo\w*', r'nMaxMarkerLabelID', '3'),
        (r'nppiCompressedMarkerLabelsUFGetContours\w*', r'pContoursPixelCountsListHost', 'm.Host<{t}>(4, {10, 20, 30, 40}, false)'),
        (r'nppiCompressedMarkerLabelsUFGetContours\w*', r'nTotalImagePixelContourCount', '100'),
        (r'nppiCompressedMarkerLabelsUFGetContours\w*', r'nCompressedLabelCount', '4'),
        (r'nppiCompressedMarkerLabelsUFGetContours\w*', r'nFirstContourGeometryListID', '0'),
        (r'nppiCompressedMarkerLabelsUFGetContours\w*', r'nLastContourGeometryListID', '3'),
        (r'nppi(Signed)?DistanceTransform\w*', r'oSizeROI', 'NppiSize{64, 64}'),
        (r'nppi\w*SSIM\w*', r'oSizeROI', 'NppiSize{192, 192}'),
        (r'nppiMulC\w*|npps(Mul|Div)C\w*', r'nConstant|nValue', 'api::Scalar<{t}>::make(3)'),
        (r'nppiFilterHarris\w*', r'eFilterType', 'NPP_FILTER_SOBEL'),
        (r'nppiFilterHarris\w*', r'nK', '0.04f'),
    ]
    SIZES = [(r'o(Mask|Kernel)Size', '{5, 3}'), (r'oTpl\w*Size\w*', '{8, 8}'), (r'oTplRoiSize', '{8, 8}'), (r'oSrcSize\w*|oSmallestSrcSize', '{64, 64}'),
             (r'oDstSizeROI', '{40, 40}'), (r'oWindowSize', '{8, 8}'), (r'.*', '{32, 32}')]
    ARRAYS = {('2', '3'): '{{1, .1, 1}, {.05, 1, 2}}', ('3', '3'): '{{1, .1, 1}, {.05, 1, 2}, {.001, .001, 1}}',
              ('4', '2'): '{{2, 2}, {30, 3}, {29, 30}, {3, 28}}',
              ('3', '4'): '{{.5f, .1f, .1f, 1}, {.1f, .5f, .1f, 1}, {.1f, .1f, .5f, 1}}',
              ('4', '4'): '{{.5f, .1f, .1f, 1}, {.1f, .5f, .1f, 1}, {.1f, .1f, .5f, 1}, {0, 0, 0, 1}}', ('2', '2'): '{{0, 0}, {0, 0}}'}

    def fill(self, name):
        if re.search(r'[lL]evel|Table', name):
            return 'api::Ascending, false'
        if 'Kernel' in name:
            return 'api::Weights, false'
        if re.search(r'Mask|Values', name):
            return 'api::Small, false'
        return 'api::Coordinates' if 'Map' in name else 'api::Random'

    def argument(self, header, f, p, i, choose):
        """(statements, expression) for a parameter; None if there is no way."""
        base, depth, const = header.resolve(p.tokens)
        n, v = p.name, 'a%d' % i
        if p.callback:
            return None
        special = next((a for fn, pn, a in self.SPECIAL if re.fullmatch(fn, f.name) and re.fullmatch(pn, n)), None)
        if special:
            return '', special.replace('{t}', base)
        if p.dims:
            count = int(p.dims[0])
            cast = '(%s *)' % ' '.join(p.tokens)
            if depth:
                fills = ', '.join('m.Device<%s>(%s)' % (base, self.fill(n)) for _ in range(count))
                if base in self.LISTS:
                    fills = ', '.join('api::list(m, static_cast<%s *>(nullptr))' % base for _ in range(count))
                if f.name.startswith('nppiYCCKToCMYK_JPEG_601'):  # writes the fourth plane to the fifth element
                    return '%s *%s[%d] = {%s}; %s[%d] = %s[%d];' % (base, v, count + 1, fills, v, count, v, count - 1), cast + v
                return '%s *%s[] = {%s};' % (base, v, fills), cast + v
            output = 'false' if 'const' in p.tokens else 'true'
            if len(p.dims) == 2:
                body = re.sub(r'[{}]', '', self.ARRAYS.get(tuple(p.dims), ''))
                return '%s *%s = m.Host<%s>(%s * %s, {%s}, %s);' % (base, v, base, p.dims[0], p.dims[1], body, output), \
                    '(%s (*)[%s])%s' % (' '.join(p.tokens), p.dims[1], v)
            if re.fullmatch(r'\w*Order', n):
                values, count = ['2', '1', '0', '3'], 4  # some functions read four, whatever they declare
            elif base in ('NppiPoint', 'NppiSize'):
                values = ['%s{1, 1}' % base] * count
            else:
                values = ['api::Scalar<%s>::make(%s)' % (base, choose(i, self.values(re.sub(r'^[ar]', 'n', n))))] * count
            return '%s *%s = m.Host<%s>(%d, {%s}, %s);' % (base, v, base, count, ', '.join(values), output), v
        if depth == 0:
            if base == 'NppStreamContext':
                return '', 'api::context()'
            if base == 'NppiSize':
                return 'const NppiSize %s = %s;' % (v, next(b for a, b in self.SIZES if re.fullmatch(a, n))), v
            if base == 'NppiPoint':
                return 'const NppiPoint %s = {1, 1};' % v, v
            if base == 'NppiRect':
                return 'const NppiRect %s = {0, 0, %s};' % (v, '64, 64' if 'Src' in n else '32, 32'), v
            if base == 'NppiHOGConfig':
                return '', 'api::hog()'
            if base in self.CHOICES:
                return '', choose(i, self.CHOICES[base])
            if header.kind(base) == 'enum':
                return '', 'static_cast<%s>(%s)' % (base, choose(i, ['0', '1', '2', '3']))
            if header.kind(base) == 'handle' or base == 'cudaStream_t':
                return '', 'nullptr'
            return '', 'api::Scalar<%s>::make(%s)' % (base, choose(i, self.values(n)))
        if depth == 1:
            if base in self.LISTS:
                return '', 'api::list(m, static_cast<%s *>(nullptr))' % base
            if base == 'NppStreamContext' or base == 'NppiConnectedRegion' or re.fullmatch(
                    r'hp\w*|\w*BufferSize|p?StepBytes|pStep|pNewNumber', n) or re.fullmatch(r'nppiGet\w+|nppGet\w+', f.name):
                return '%s *%s = m.Host<%s>(4);' % (base, v, base), v
            if re.search(r'Buffer|Scratch', n):
                return '', 'static_cast<%s *>(m.Scratch())' % base
            if base == 'void':
                base = 'Npp8u'
            return '', 'm.Device<%s>(%s)' % (base, self.fill(n))
        return None

    def values(self, name):
        return next(b for a, b in self.SCALARS if re.fullmatch(a, name))

    def tests(self, header):
        planner = G.Generator('npp', header, [])
        for f in sorted((f for f in header.functions.values() if re.fullmatch(self.prefix, f.name)), key=lambda f: f.name):
            special = {'nppiFree': 'int s; function(nppiMalloc_8u_C1(64, 64, &s));', 'nppsFree': 'function(nppsMalloc_8u(1024));'}.get(f.name)
            if special:
                yield f.name, ['%s m.Note(1); return 0;' % special], 1
                continue
            longest = [1]

            def choose(i, options):
                if len(options) == 1:
                    return options[0]
                longest[0] = max(longest[0], len(options))
                table = ', '.join(options)
                return '(std::initializer_list<decltype(+(%s))>{%s}.begin()[(variant / %s) %% %d])' % (options[0], table, 1, len(options)) \
                    if not re.search(r'\.', table) else '(std::initializer_list<double>{%s}.begin()[variant %% %d])' % (table, len(options))
            made = [self.argument(header, f, p, i, choose) for i, p in enumerate(f.params)]
            if None in made:
                yield f.name, None, 0
                continue
            for i, p in enumerate(f.params):  # the arrays for the kernels, see API_MEMORY in runtime.h
                plan = planner.plan(f, p)
                if re.search(sequences.FOR_KERNELS, plan):
                    made[i] = made[i][0], 'm.Mine(%s)' % made[i][1]
                elif 'HostList(' in plan or 'StructuresList(' in plan:
                    made[i] = made[i][0], 'm.MineList(%s, %d)' % (
                        made[i][1], int(p.dims[0]) + f.name.startswith('nppiYCCKToCMYK_JPEG_601'))
            lines = [a for a, _ in made if a]
            call = 'function(%s)' % ', '.join(b for _, b in made)
            parts = iter(range(4))  # two work areas must not overlap
            call = re.sub(r'm\.Scratch\(\)', lambda m: 'm.Scratch(%d)' % next(parts), call)
            ret, depth, _ = header.resolve(f.ret)
            if ret == 'void' and depth == 0:
                lines.append(call + '; m.Note(1); return 0;')
            elif depth and ret == 'char':
                lines.append('const char *r = %s; m.Note(api::hash(r, strlen(r))); return 0;' % call)
            elif depth and 'Malloc' in f.name:
                lines.append('auto *r = %s; m.Note(r != nullptr); npp%sFree(r); return 0;' % (call, f.name[3]))
            elif depth:
                lines.append('auto *r = %s; m.Note(api::hash(r, sizeof(*r))); return 0;' % call)
            elif ret != 'NppStatus':
                lines.append('const auto r = %s; m.Note(api::hash(&r, sizeof(r))); return 0;' % call)
            else:
                lines.append('return %s;' % call)
            yield f.name, lines, longest[0]


LIBRARIES = {'npp': Npp, 'cusparse': sequences.Cusparse, 'cusolver': sequences.Cusolver, 'cublas': sequences.Cublas,
             'cublasLt': sequences.CublasLt, 'cudnn': sequences.Cudnn, 'nvjpeg': sequences.Nvjpeg,
             'cufft': core_sequences.Cufft, 'curand': core_sequences.Curand, 'nvml': core_sequences.Nvml,
             'cudart': core_sequences.Runtime, 'cuda': core_sequences.Driver}


def device_code(args, kernels):
    """Compiles with the nvcc in PATH: into the test, or into an array of it. Returns the sources of the arrays."""
    args.objects, sources = [], []
    if not kernels:
        return sources
    version = subprocess.check_output(['nvcc', '--version'], universal_newlines=True)
    arch = '75' if int(re.search(r'release (\d+)', version).group(1)) >= 13 else '70'
    for name, file, flags in kernels:
        target = os.path.join(args.out, name + ('.o' if flags is None else '.bin'))
        code = 'lto_' if flags and 'fatbin' in flags else 'compute_'  # for any later device
        subprocess.check_call(['nvcc', '-w', '-gencode', 'arch=compute_%s,code=%s%s' % (arch, code, arch), '-o', target,
                               os.path.join(HERE, file)] + (['-c'] if flags is None else flags.split()))
        if flags is None:
            args.objects.append(target)
            continue
        content = open(target, 'rb').read()
        path = os.path.join(args.out, name + '.cpp')
        with open(path, 'w') as f:
            f.write('#include <cstddef>\nextern "C" const unsigned char %s[];\nalignas(16) const unsigned char %s[] = {%s, 0};\nextern "C" const size_t %s_size = %d;\n' % (
                name, name, ','.join(map(str, content)), name, len(content)))
        sources.append(path)
    return sources


def toolkit_version(directories):
    for directory in directories:
        path = os.path.join(directory, 'cuda.h')
        if os.path.exists(path):
            found = re.search(r'^#define CUDA_VERSION (\d+)', open(path, errors='replace').read(), re.M)
            if found:
                return int(found.group(1))
    sys.exit('no cuda.h in ' + ' '.join(directories))


def build(args):
    library = LIBRARIES[args.library]()
    args.include += getattr(library, 'includes', [])
    header = headers(library.headers, args.include, define=getattr(library, 'define', ()))
    header.version = toolkit_version(args.include)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, 'test')):
        os.remove(os.path.join(args.out, 'test'))  # if this build fails, nobody must run the previous one
    tests, skipped = [], []
    flows = isinstance(library, sequences.Sequences)
    for name, lines, variants in [(n, s, 1) for n, s in library.flows(header)] if flows else library.tests(header):
        (tests if lines else skipped).append((name, lines, variants))
    sources = []
    CHUNK, test = (60, 'Flow') if flows else (400, 'Test')
    for k in range(0, len(tests), CHUNK):
        path = os.path.join(args.out, 'part%03d.cpp' % (k // CHUNK))
        body = ['#include "%s"' % library.support]
        for i, (name, lines, variants) in enumerate(tests[k:k + CHUNK]):
            if flows:
                body.append('static void f_%d(api::Env &e) {\n    %s\n}' % (i, '\n    '.join(lines)))
                continue
            body.append('static int t_%s(api::Memory &m, int variant) {\n    FIND(%s);\n    %s\n}' % (name, name, '\n    '.join(lines)))
        table = ['{"%s", f_%d}' % (t[0], i) if flows else '{"%s", t_%s, %d}' % (t[0], t[0], t[2]) for i, t in enumerate(tests[k:k + CHUNK])]
        body.append('extern const std::vector<api::%s> part%d;\nconst std::vector<api::%s> part%d = {%s};' % (
            test, k // CHUNK, test, k // CHUNK, ',\n'.join(table)))
        text = '\n'.join(body) + '\n'
        if not os.path.exists(path) or open(path).read() != text:
            with open(path, 'w') as f:
                f.write(text)
        sources.append(path)
    for name in os.listdir(args.out):  # results of the previous tests
        if re.fullmatch(r'native(-\w+)?\.json', name):
            os.remove(os.path.join(args.out, name))
    with open(os.path.join(args.out, 'names.json'), 'w') as f:
        json.dump([t[0] for t in tests], f)
    with open(os.path.join(args.out, 'calls.json'), 'w') as f:
        calls = {n for t in tests for line in t[1] for n in re.findall(r'\bCALL\w*\((\w+)', line)} if flows else {t[0] for t in tests}
        json.dump(sorted(calls), f)
    parts = range(len(sources))
    main = os.path.join(args.out, 'main.cpp')
    with open(main, 'w') as f:
        f.write('#include "%s"\n%s\nint main(int argc, char **argv) {\n    std::vector<api::%s> all;\n%s\n'
                '    return api::run(all, argc, argv, [](int status) { return %s; });\n}\n' % (
                    library.support,
                    '\n'.join('extern const std::vector<api::Test> part%d;' % p for p in parts).replace('api::Test', 'api::' + test), test,
                    '\n'.join('    all.insert(all.end(), part%d.begin(), part%d.end());' % (p, p) for p in parts), library.good))

    def compile(path):
        target = path[:-4] + '.o'
        support = max(os.path.getmtime(os.path.join(HERE, h)) for h in ('runtime.h', 'sequence.h', library.support))
        if os.path.exists(target) and os.path.getmtime(target) > max(os.path.getmtime(path), support):
            return ''
        r = subprocess.run(['g++', '-std=c++17', '-O0', '-w', '-fpermissive', '-c', path, '-o', target, '-I' + HERE] + ['-I' + i for i in args.include],
                           stderr=subprocess.PIPE, universal_newlines=True)
        return r.stderr if r.returncode else ''
    sources += device_code(args, getattr(library, 'kernels', []))
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        errors = [e for e in pool.map(compile, sources + [main]) if e]
    if errors:
        sys.exit('\n'.join('\n'.join(l for l in e.split('\n') if 'error' in l)[:3000] for e in errors[:4]))
    subprocess.check_call(['g++', '-rdynamic', '-o', os.path.join(args.out, 'test')] + [s[:-4] + '.o' for s in sources + [main]] + args.objects +
                          ['-L' + d for d in args.libs.split(':')] + ['-Wl,--no-as-needed'] + ['-l' + l for l in library.link + ['cudart']] + ['-ldl', '-Wl,-rpath-link,' + args.libs])
    print('%d %s, %d without a test: %s' % (len(tests), 'sequences' if flows else 'functions', len(skipped), ' '.join(s[0] for s in skipped[:40])))


def execute(program, path, environment, first, last, silence):
    """Results by name. Restarts after a function that crashes, or does not end."""
    env = dict(os.environ, LD_LIBRARY_PATH=path, **environment)
    results, log = {}, tempfile.TemporaryFile()
    attempts = 5  # the memory of the process before this one may not be free yet
    while first < last:
        p = subprocess.Popen([program, str(first), str(last)], stdout=subprocess.PIPE, stderr=log, env=env)
        current, pending, ended, reason = None, b'', False, None
        while True:
            ready, _, _ = select.select([p.stdout], [], [], silence)
            data = os.read(p.stdout.fileno(), 1 << 16) if ready else None
            if data is None:
                p.kill()
                reason = 'no answer'
                break
            if not data:
                break
            pending += data
            *lines, pending = pending.split(b'\n')
            for line in (l.decode(errors='replace') for l in lines):
                if line.startswith('> '):
                    _, index, current = line.split()
                    index = int(index)
                elif line.startswith('= '):
                    _, name, variant, status, changed, digest = line.split()
                    if name in results:  # called again in the same sequence
                        name += '#%d' % (2 + sum(k.startswith(name + '#') for k in results))
                    results[name] = [int(variant), int(status), int(changed), digest]
                    current = None
                elif line.startswith('FATAL'):
                    reason = line
                elif line == 'END':
                    ended = True
        p.wait()
        if ended:
            break
        if current is None:
            if not results and reason and attempts > 0:
                attempts -= 1
                time.sleep(2)
                continue
            if not results:
                raise SystemExit('cannot run %s: %s' % (program, reason))
            index, current = index + 1, None
            first = index
            continue
        results[current] = [0, 'crash', 0, reason or 'exit %d' % p.returncode]
        first = index + 1
    log.seek(0)
    results[''] = re.findall(r'GVirtuS warning: (\w+): (.*)', log.read().decode(errors='replace'))
    return results


def run_all(args, path, environment, count):
    size = (count + args.jobs * 4 - 1) // (args.jobs * 4)
    results, warnings = {}, {}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for r in pool.map(lambda k: execute(os.path.join(args.out, 'test'), path, environment, k, min(count, k + size), args.silence),
                          range(0, count, size)):
            warnings.update(r.pop(''))
            results.update(r)
    results[''] = warnings
    return results


def run(args):
    names = json.load(open(os.path.join(args.out, 'names.json')))
    count = len(names)
    environment = {} if args.memory == 'device' else {'API_MEMORY': args.memory}
    cache = os.path.join(args.out, 'native.json' if args.memory == 'device' else 'native-%s.json' % args.memory)
    if not os.path.exists(cache) or args.again:
        start = time.time()
        native = [run_all(args, args.native, environment, count) for _ in range(2)]
        json.dump(native, open(cache, 'w'))
        print('native: %.0f s' % (time.time() - start))
    native = json.load(open(cache))
    remote = run_all(args, args.client + ':' + args.native, environment, count) if args.client else native[1]
    refused = remote.pop('', {})
    good, report, totals = LIBRARIES[args.library].good, {}, collections.Counter()

    runs = collections.defaultdict(list)  # repetitions of a sequence: all its steps look at the same ones

    def repeated(name, path, times):
        sequence = name.split('/')[0]
        i = names.index(sequence)

        def once(_):
            return execute(os.path.join(args.out, 'test'), path, environment, i, i + 1, args.silence)
        # Several at a time: some results only vary when the GPU is busy, and then once in hundreds.
        together = max(args.jobs, 8)
        with concurrent.futures.ThreadPoolExecutor(together) as pool:
            while len(runs[sequence]) < times and len({x[name][3] for x in runs[sequence] if name in x and x[name][1] != 'crash'}) < 2:
                runs[sequence] += pool.map(once, range(together))
        # A process that could not run, as when the GPU has no memory left, says nothing about the function.
        return [x[name] for x in runs[sequence] if name in x and x[name][1] != 'crash']
    native[0].pop('', None)
    for name, a in native[0].items():
        b, r = native[1].get(name), remote.get(name)
        if a[1] == -987654:
            result = 'absent'
        elif a[1] == 'crash':
            result = 'crashes natively'
        elif r != a and name.split('/')[-1].split('#')[0] in refused:
            result = 'refused'
        elif a != b:
            result = 'not deterministic' if r is not None and r[1] == a[1] and r[0] == a[0] else 'DIFFERS'
        elif r != a:
            result = 'DIFFERS'
        elif not eval(good, {'status': a[1]}):
            result = 'same error'
        elif int(a[3], 16) == 1:
            result = 'status only'
        else:
            result = 'same' if a[2] else 'same, nothing written'
        if result == 'DIFFERS' and args.client and args.rechecks:
            # Some functions give one of a few results, rarely: look again.
            again = repeated(name, args.native, args.rechecks if r is not None and r[1] != 'crash' else 1)
            if any(x[3] != a[3] for x in again) and r is not None and r[:2] in [x[:2] for x in again]:
                result = 'not deterministic'
        why = {'why': refused[name.split('/')[-1].split('#')[0]]} if result == 'refused' else {}
        report[name] = {**why, 'result': result, 'native': a, 'remote': r}
        totals[result] += 1
    json.dump(report, open(args.report, 'w'), indent=0)
    print(dict(totals))
    # A sequence ends where the native library crashes.
    lost = set(json.load(open(os.path.join(args.out, 'calls.json')))) - {n.split('/')[-1].split('#')[0] for n in report}
    print('%d never reached: %s' % (len(lost), ' '.join(sorted(lost))))
    for name in [n for n, r in report.items() if r['result'] == 'DIFFERS'][:args.show]:
        print('DIFFERS', name, report[name]['native'], report[name]['remote'])


def summary(paths):
    """One line for each report, counting functions: one called in several sequences counts once, with its worst result."""
    order = ['DIFFERS', 'refused', 'same', 'same, nothing written', 'status only', 'not deterministic', 'same error', 'crashes natively', 'absent']
    print('report,' + ','.join('"%s"' % o for o in ['functions'] + order))
    for path in paths:
        functions = {}
        for name, r in json.load(open(path)).items():
            functions.setdefault(name.split('/')[-1].split('#')[0], set()).add(r['result'])
        worst = [min(results, key=order.index) for results in functions.values()]
        print(','.join([os.path.basename(path)[:-len('.json')], str(len(worst))] + [str(worst.count(o)) for o in order]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['build', 'run', 'summary'])
    parser.add_argument('library', nargs='+', help=', '.join(LIBRARIES) + '; reports for summary')
    parser.add_argument('--include', action='append', default=[])
    parser.add_argument('--libs', default='/usr/lib/x86_64-linux-gnu', help='directories to link with, separated by colons')
    parser.add_argument('--out', default='api-test')
    parser.add_argument('--native', default='')
    parser.add_argument('--client')
    parser.add_argument('--report', default='report.json')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--silence', type=float, default=60, help='seconds after which a function is considered blocked')
    parser.add_argument('--memory', choices=['device', 'pageable', 'pinned'], default='device',
                        help='where the arrays for the kernels are; pageable only if the GPU reaches all the memory of the host')
    parser.add_argument('--again', action='store_true', help='repeat the native execution')
    parser.add_argument('--rechecks', type=int, default=600, help='native repetitions of a function that differs, at most')
    parser.add_argument('--show', type=int, default=40, help='differences to print')
    args = parser.parse_args()
    if args.action == 'summary':
        return summary(args.library)
    if len(args.library) != 1 or args.library[0] not in LIBRARIES:
        parser.error('one library of ' + ', '.join(LIBRARIES))
    args.library = args.library[0]
    build(args) if args.action == 'build' else run(args)


if __name__ == '__main__':
    main()
