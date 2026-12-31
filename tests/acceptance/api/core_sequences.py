"""Sequences of calls for cuFFT, cuRAND, NVML, the runtime and the driver; see sequences.py."""
import os
import re

from sequences import Named, Sequences


def fft_flows():
    copy = 'e.Object<cudaLibXtDesc~*>("descriptor")'
    flows = [('estimate', 'Estimate1d Estimate2d@nx=4 Estimate3d@nx=2 EstimateMany')]
    for kind, one in (('C2C', 'cufftComplex'), ('R2C', 'cufftReal'), ('C2R', 'cufftComplex'), ('Z2Z', 'cufftDoubleComplex'), ('D2Z', 'cufftDoubleReal'), ('Z2D', 'cufftDoubleComplex')):
        flows += [(m + kind, plan + ' GetSize Exec%s Destroy' % kind, [('type', 'CUFFT_' + kind)]) for m, plan in (
            ('plan1d', 'Plan1d'), ('plan2d', 'Plan2d@nx=4'), ('plan3d', 'Plan3d@nx=2'), ('planMany', 'PlanMany@inembed=nullptr@onembed=nullptr'),
            ('make1d', 'Create GetSize1d MakePlan1d'), ('make2d', 'Create GetSize2d@nx=4 MakePlan2d@nx=4'), ('make3d', 'Create GetSize3d@nx=2 MakePlan3d@nx=2'),
            ('makeMany', 'Create GetSizeMany MakePlanMany'), ('makeMany64', 'Create GetSizeMany64 MakePlanMany64'))]
        load = '@dstPointer=%s@srcPointer=e.Host<%s>("source",~api::Vector)@type=CUFFT_COPY_HOST_TO_DEVICE' % (copy, one)
        store = '@srcPointer=%s@dstPointer=e.Host<cuDoubleComplex>("target",~api::Junk)@type=CUFFT_COPY_DEVICE_TO_HOST' % copy
        for name, call in (('descriptor' + kind, 'XtExecDescriptor' + kind), ('anyDescriptor' + kind, 'XtExecDescriptor')):
            flows.append((name, 'Create XtSetGPUs MakePlan1d XtMalloc XtMemcpy%s %s XtMemcpy%s XtFree Destroy' % (load, call, store), [('type', 'CUFFT_' + kind)]))
    xt = [('inputtype', 'CUDA_C_32F'), ('outputtype', 'CUDA_C_32F'), ('executiontype', 'CUDA_C_32F'), ('input|output', 'e.Device<cufftComplex>("{p}", api::Vector)')]
    flows += [
        ('xtMany', 'Create XtGetSizeMany XtMakePlanMany XtExec Destroy', xt), ('xtHalf', 'Create XtMakePlanMany XtExec', [
            ('(input|output|execution)type', 'CUDA_C_16F'), ('input|output', 'e.Device<__half>("{p}", api::Vector)')]),
        ('xtReal', 'Create XtMakePlanMany XtExec', [('inputtype', 'CUDA_R_32F')] + xt), ('stream', 'SetStream ExecC2C', [('stream', 'nullptr')]),
        ('area', 'Create SetAutoAllocation@autoAllocate=0 XtSetWorkAreaPolicy MakePlan1d SetWorkArea ExecC2C XtSetWorkArea ExecC2C'),
        ('property', 'Create GetPlanPropertyInt64 SetPlanPropertyInt64 GetPlanPropertyInt64 ResetPlanProperty GetPlanPropertyInt64'),
        ('callback', 'Create MakePlan1d XtSetCallback XtSetCallbackSharedSize XtClearCallback'),
        ('jit', 'Create XtSetJITCallback@type=CUFFT_CB_LD_COMPLEX MakePlan1d ExecC2C', [('type', 'CUFFT_C2C')]),
    ]
    return flows


class Cufft(Named):
    """Transforms of 16 numbers, in batches of two, and of 4x4 and 2x4x4."""
    headers, prefix, short, support, link = ['cufft.h', 'cufftXt.h'], r'cufft\w+', 'cufft', 'cufft_values.h', ['cufft']
    kernels = [('api_callback', 'cufft_callback.cu', '-dc -fatbin')]  # to be linked in time
    OBJECTS = r'cufftHandle|cudaLibXtDesc'
    ALIAS = {'handle': 'plan'}
    ENUMS = {'cufftType': 'CUFFT_C2C', 'cufftXtSubFormat': 'CUFFT_XT_FORMAT_INPLACE', 'cufftXtCallbackType': 'CUFFT_CB_LD_COMPLEX',
             'libraryPropertyType': 'MAJOR_VERSION', 'cufftXtWorkAreaPolicy': 'CUFFT_WORKAREA_MINIMAL', 'cufftXtQueryType': 'CUFFT_QUERY_1D_FACTORS',
             'cufftProperty': 'NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT'}
    ARGUMENTS = [
        (r'\w*', r'descriptor', '{h}e.Object<cudaLibXtDesc *>("descriptor")'), (r'cufftXtExecDescriptor\w*', r'input|output', 'e.Object<cudaLibXtDesc *>("descriptor")'),
        (r'cufft(Get|Set)WorkArea', r'workArea', 'e.Work()'), (r'cufftXtSetWorkArea', r'workArea', 'e.WorkList()'),
        (r'\w*', r'n|inembed|onembed', 'e.Given<{t}>("{p}", {4, 4})'), (r'\w*', r'whichGPUs', 'e.Host<int>("{p}", api::Constant)'),
        (r'\w*', r'idata|input', 'e.Device<{t}>("input", api::Vector)'), (r'\w*', r'odata|output', 'e.Device<{t}>("output", api::Junk)'),
        (r'cufftXtMemcpy', r'\w*Pointer', 'nullptr'), (r'\w*', r'callback_routine', 'e.Host<void *>("routine", api::Constant)'), (r'\w*', r'caller_info', 'nullptr'),
        (r'\w*', r'lto_callback_symbol_name', '"_Z8api_loadPvyS_S_"'), (r'\w*', r'lto_callback_fatbin', '(void *)api_callback')]
    NUMBERS = [(r'\w*', r'nx', '16'), (r'\w*', r'n[yz]', '4'), (r'\w*', r'batch|rank|ny', '2'), (r'\w*', r'nGPUs', '2'), (r'\w*', r'[io]stride|autoAllocate', '1'), (r'\w*', r'[io]dist', '16'),
               (r'\w*', r'direction', 'CUFFT_FORWARD'), (r'\w*', r'lto_callback_fatbin_size', 'api_callback_size'), (r'\w*', r'inputValueInt', '1'), (r'\w*', 'sharedSize', '64')]
    FLOWS = fft_flows()

    def placed(self, f, p):
        return 'Host'

    def argument(self, header, f, p, i, T, flow):
        flow = [(a, b, c.replace('{h}', '&' if p.tokens.count('*') == 2 else '')) for a, b, c in list(flow)]
        saved = self.ARGUMENTS
        self.ARGUMENTS = [(a, b, c.replace('{h}', '&' if p.tokens.count('*') == 2 else '')) for a, b, c in saved]
        try:
            return super().argument(header, f, p, i, T, flow)
        finally:
            self.ARGUMENTS = saved


class Curand(Named):
    headers, prefix, short, support, link = ['curand.h'], r'curand\w+', 'curand', 'curand_values.h', ['curand']
    OBJECTS = r'curandGenerator_t'
    ENUMS = {'curandRngType_t': 'CURAND_RNG_PSEUDO_XORWOW', 'curandOrdering_t': 'CURAND_ORDERING_PSEUDO_BEST', 'curandMethod_t': 'CURAND_CHOOSE_BEST',
             'curandDirectionVectorSet_t': 'CURAND_DIRECTION_VECTORS_32_JOEKUO6', 'libraryPropertyType': 'MAJOR_VERSION'}
    ARGUMENTS = [(r'\w*', r'outputPtr', 'e.{place}<{t}>("numbers", api::Junk)'), (r'\w*', r'vectors|constants', '&e.Object<void *>("table")'),
                 (r'\w*', r'discrete_distribution', '{h}e.Object<curandDiscreteDistribution_t>("distribution")')]
    NUMBERS = [(r'\w*Binomial\w*', r'n', '20'), (r'\w*', r'num|n', '1000'), (r'\w*', r'p', '0.3'), (r'\w*', r'lambda', '5'), (r'\w*', r'mean', '1'), (r'\w*', r'stddev', '2'),
               (r'\w*', r'offset', '100'), (r'\w*', r'seed', '1234'), (r'\w*', r'num_dimensions', '4')]
    SOME = ('Generate@num=4096 GenerateUniform@num=4096 GenerateUniformDouble@num=2048 GenerateNormal@n=4096 GenerateNormalDouble@n=2048 GenerateLogNormal@n=4096 '
            'GenerateLogNormalDouble@n=2048 GeneratePoisson@n=4096 GeneratePoissonMethod@n=4096 GenerateBinomial@num=4096 GenerateBinomialMethod@num=4096 DestroyGenerator')
    FLOWS = [('distribution', 'CreatePoissonDistribution DestroyDistribution'), ('stream', 'SetStream Generate')]
    for place, create in (('Device', 'CreateGenerator'), ('Host', 'CreateGeneratorHost')):
        for rng in 'XORWOW MRG32K3A MTGP32 MT19937 PHILOX4_32_10'.split():
            FLOWS.append(('%s-%s' % (place, rng), create + ' SetPseudoRandomGeneratorSeed SetGeneratorOffset SetGeneratorOrdering GenerateSeeds ' + SOME,
                          [('rng_type', 'CURAND_RNG_PSEUDO_' + rng), ('place', place)]))
        for rng in 'SOBOL32 SCRAMBLED_SOBOL32'.split():
            FLOWS.append(('%s-%s' % (place, rng), create + ' SetQuasiRandomGeneratorDimensions SetGeneratorOffset SetGeneratorOrdering ' + SOME,
                          [('rng_type', 'CURAND_RNG_QUASI_' + rng), ('order', 'CURAND_ORDERING_QUASI_DEFAULT'), ('place', place)]))
        for rng in 'SOBOL64 SCRAMBLED_SOBOL64'.split():
            FLOWS.append(('%s-%s' % (place, rng), create + ' SetQuasiRandomGeneratorDimensions GenerateLongLong@num=2048 GenerateUniformDouble@num=2048 DestroyGenerator',
                          [('rng_type', 'CURAND_RNG_QUASI_' + rng), ('place', place)]))
    FLOWS += [('table32', 'GetDirectionVectors32'), ('table32b', 'GetDirectionVectors32', [('set', 'CURAND_SCRAMBLED_DIRECTION_VECTORS_32_JOEKUO6')]),
              ('table64', 'GetDirectionVectors64', [('set', 'CURAND_DIRECTION_VECTORS_64_JOEKUO6')]),
              ('table64b', 'GetDirectionVectors64', [('set', 'CURAND_SCRAMBLED_DIRECTION_VECTORS_64_JOEKUO6')])]

    def argument(self, header, f, p, i, T, flow):
        place = next((c for a, b, c in flow if b == 'place'), 'Device')
        saved = self.ARGUMENTS
        self.ARGUMENTS = [(a, b, c.replace('{place}', place)) for a, b, c in saved]
        try:
            return super().argument(header, f, p, i, T, flow)
        finally:
            self.ARGUMENTS = saved

    def call(self, header, f, T, flow):
        text = super().call(header, f, T, flow)
        table = re.fullmatch(r'curandGet(DirectionVectors|ScrambleConstants)(32|64)', f.name)
        if table:  # 20000 dimensions
            size = 20000 * int(table.group(2)) // (8 if table.group(1)[0] == 'S' else 1) * (1 if table.group(1)[0] == 'S' else int(table.group(2)) // 8)
            text = text[:-1] + '; if (status == 0) e.Contents<char>(e.Object<void *>("table"), %d))' % size
        return text

    def placed(self, f, p):
        return 'Host'


# Structures with the address and the size of an array.
NVML_ARRAYS = [
    (r'nvmlDeviceGetRunningProcessDetailList', 'procArray', 'numProcArrayEntries', 1),
    (r'nvmlDeviceGetProcessesUtilizationInfo', 'procUtilArray', 'processSamplesCount', 1),
    (r'nvmlDeviceGetVgpuInstancesUtilizationInfo', 'vgpuUtilArray', 'vgpuInstanceCount', 1),
    (r'nvmlDeviceGetVgpuProcessesUtilizationInfo', 'vgpuProcUtilArray', 'vgpuProcessCount', 1),
    (r'nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts', 'entries', 'entryCount', 1),
    (r'nvmlDeviceGetVgpuType(Supported|Creatable)Placements', 'placementIds', 'count', 2),
    (r'nvmlGpuInstanceGetActiveVgpus', 'vgpuInstances', 'vgpuCount', 1),
    (r'nvmlGpuInstanceGetCreatableVgpus', 'vgpuTypeIds', 'vgpuCount', 1),
    (r'nvmlGpuInstanceGetVgpuTypeCreatablePlacements', 'placementIds', 'count', 1),
    (r'nvmlDeviceReadPRMCounters_v1', 'counters', 'numCounters', 0),
    (r'nvmlSystemEventSetWait', 'data', 'dataSize', 1),
]


class Nvml(Named):
    """Whatever changes the state of a GPU, which others may be using, is called for a device that does not exist."""
    headers, prefix, short, support, link = ['nvml.h'], r'nvml\w+', 'nvml', 'nvml_values.h', ['nvidia-ml']
    CHANGES = (r'nvml(?!\w*Get|EventSet|GpmSample|Init|Shutdown|SystemEvent)\w*(Set|Clear|Reset|Create|Destroy|Remove|Freeze|Modify|Activate|Update|ReadWrite|ForceGsp|'
               r'Discover|Validate)\w*')
    # Without a device to spoil, not even that is safe.
    NOT_CALLED = r'nvml(SystemSet\w+|SetVgpuVersion|DeviceDiscoverGpus)'
    MEASURED = (r'nvmlDevice(Get(\w*(Usage|Utilization\w*|Memory\w*|Processes_v3|Temperature|TemperatureV|Samples|Throughput|Energy\w*|FanSpeed\w*|ClockInfo|Clock|Clocks|'
                r'Reasons|PerformanceState|PowerState|ClockFreqs|PstatesInfo|FieldValues|ViolationStatus|DetailList|Counter|ReplayCounter|Stats|Sessions|ThermalSettings)|MarginTemperature|\w*LinkGeneration|PcieSpeed))|nvmlGpmSampleGet|nvmlGpmMetricsGet|nvmlDeviceReadPRMCounters_v1|nvmlSystemEventSetWait|nvmlGpuInstanceGet(ActiveVgpus|CreatableVgpus|VgpuTypeCreatablePlacements)|nvmlDeviceGetVgpuType(Supported|Creatable)Placements|nvmlDeviceGet\w*(UtilizationInfo|EccErrorCounts)')
    OBJECTS = r'nvml(Device|EventSet|GpmSample)_t'
    ALIAS = {'device1': 'device', 'device2': 'device', 'gpuSample': 'gpmSample'}
    ENUMS = {'nvmlTemperatureSensors_t': 'NVML_TEMPERATURE_GPU', 'nvmlGpuTopologyLevel_t': 'NVML_TOPOLOGY_SYSTEM'}
    ARGUMENTS = [
        (r'\w*ByPciBusId\w*', r'pciBusId', 'api::identity(e, 2)'), (r'nvmlDeviceGetHandleBySerial', r'serial', 'api::identity(e, 1)'),
        (r'nvmlDeviceGetHandleByUUID', r'uuid', 'api::identity(e, 0)'), (r'nvmlDeviceQueryDrainState', r'pciInfo', 'api::address(e)'),
        (r'nvmlDeviceGetHandle\w*', r'device', '&e.Object<nvmlDevice_t>("found")'),
        (r'nvmlDeviceGetMigDeviceHandleByIndex', r'migDevice', '&e.Object<nvmlDevice_t>("found")'),
        (r'nvmlDeviceGetDeviceHandleFromMigDeviceHandle', r'device', '&e.Object<nvmlDevice_t>("found")'),
        (r'nvmlDeviceGetFieldValues', r'values', 'api::fields(e)'), (r'nvmlGpmQueryDeviceSupport', r'gpmSupport', 'api::plain<{t}>(e, "{p}")'),
        (r'nvmlGpmMetricsGet', r'metricsGet', 'api::metrics(e)'),
        (r'nvmlDeviceGetNvLinkTelemetrySamples_v1', r'samples', 'api::telemetry<{t}>(e)'),
        (r'nvmlSystemGetCPER_v1', r'cper', 'api::array<{t}>(e, &{t}::buffer, &{t}::bufferSize, 0)')] + [
        (function, r'\w+[iI]nfo|\w*[lL]ist|\w*[cC]ounts|request', 'api::array<{t}>(e, &{t}::%s, &{t}::%s, %d)' % (array, count, version))
        for function, array, count, version in NVML_ARRAYS]
    NUMBERS = [(r'nvmlDeviceGetSupportedPerformanceStates', r'size', '64'), (r'\w*', r'eventTypes', 'nvmlEventTypeXidCriticalError'), (r'\w*', r'length|size', '96'), (r'\w*', r'(cpu|node)SetSize', '16'), (r'\w*', r'valuesCount', '4'), (r'\w*', r'timeoutms', '10'), (r'\w*', r'pid', '1')]
    FLOWS = [('session', 'Init_v2 InitWithFlags Shutdown Shutdown Shutdown Init_v2'), ('events', 'EventSetCreate DeviceRegisterEvents@device=e.Object<nvmlDevice_t>("device",~api::make<float>) EventSetWait_v2 EventSetFree'),
             ('systemEvents', 'SystemEventSetCreate SystemRegisterEvents SystemEventSetWait SystemEventSetFree'),
             ('gpm', 'GpmSampleAlloc GpmQueryDeviceSupport GpmQueryIfStreamingEnabled GpmSampleGet GpmSampleGet@gpmSample=e.Object<nvmlGpmSample_t>("second",~api::make<float>) GpmMigSampleGet@gpuInstanceId=99 GpmMetricsGet GpmSampleFree'),
             ('clocks', 'DeviceGetSupportedMemoryClocks DeviceGetSupportedGraphicsClocks@memoryClockMHz=e.Host<unsigned>("clocksMHz",~api::Junk)[0]')]

    def flows(self, header):
        for name, steps in super().flows(header):
            if not re.fullmatch('alone-' + self.NOT_CALLED, name):
                yield name, ['api::start(e);'] + steps

    def version(self, header, base):
        """Number in the name of the structure, if it starts with its version."""
        name = base
        while name in header.typedefs:
            name = [t for t in header.typedefs[name] if t not in ('struct',)][-1]
        body = header.structs.get(name, [])
        if body[:3] != ['unsigned', 'int', 'version']:
            return 0
        number = re.search(r'_v(\d+)(_st|_t)?$', name)
        return int(number.group(1)) if number else 1

    def argument(self, header, f, p, i, T, flow):
        base, depth, const = header.resolve(p.tokens)
        type_ = ' '.join(p.tokens)
        for fn, pn, text in list(flow) + self.ARGUMENTS:
            if re.fullmatch(fn, f.name) and re.fullmatch(pn, p.name):
                return super().argument(header, f, p, i, T, flow)
        if depth == 1 and re.fullmatch(r'\w*[cC]ount|bufferSize|size|length', p.name) and header.kind(base) == 'scalar':
            return 'e.Given<%s>("%s", {64})' % (base, p.name) if 'long' not in p.tokens else '(%s)e.Host<unsigned long long>("%s", api::Constant)' % (type_, p.name)
        changes = re.fullmatch(self.CHANGES, f.name)
        if depth == 0 and header.kind(base) == 'handle':
            return super().argument(header, f, p, i, T, flow) if re.fullmatch(self.OBJECTS, base) and not changes else '(%s)nullptr' % type_
        if depth == 1 and re.fullmatch(self.OBJECTS, base) and not re.search('Array|devices', p.name):
            return '(%s)&e.Object<%s>("%s")' % (type_, base, p.name)
        if depth == 1 and header.kind(base) == 'struct':
            return '(%s)api::structure<%s>(e, "%s", %d)' % (type_, base, p.name, self.version(header, base))
        if depth == 1:
            return '(%s)e.Host<%s>("%s", api::Constant)' % (type_, base, p.name)
        return super().argument(header, f, p, i, T, flow)

    def call(self, header, f, T, flow):
        text = super().call(header, f, T, flow)
        if re.search(r'Handle|SystemEventSetCreate|DeviceGetTopologyNearestGpus|TopologyGpuSet|UnitGet', f.name):
            text = text[:-1] + '; e.Loosely())'  # addresses in the library
        elif re.fullmatch(self.MEASURED, f.name):
            text = text[:-1] + '; e.Loosely())'
        return text

    def placed(self, f, p):
        return 'Host'


def top_level(text):
    """The arguments of a call: commas in parentheses do not count."""
    depth, start, parts = 0, 0, []
    for i, c in enumerate(text):
        depth += (c in '([{') - (c in ')]}')
        if c == ',' and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return parts + [text[start:]] if text.strip() else []


class Scripted(Sequences):
    """
    Sequences written by hand, in <library>.flows: the functions of the runtime and of the driver need one another more
    than those of the mathematical libraries. Each one is repeated with the other names a function has: _v2 for a later
    version with the same number of parameters, _ptsz and _ptds for a default stream of each thread; not a line that starts
    with '=', whose structures belong to one version. A line "@ function = expression" calls the function in another way.
    A script that needs the types of some versions says it after its name, [name: CUDA_VERSION >= 12080].
    """
    ENDINGS = ('', '_ptds', '_ptsz', '_v2', '_v2_ptds', '_v2_ptsz', '_v3', '_v3_ptsz', '_v4')
    NOT_CALLED = {}

    def step(self, header, f, line, after):
        call = 'function(%s)' % line[line.index('(') + 1:-1]
        ret = ' '.join(f.ret)
        if 'char' in f.ret:
            text = 'e.Text(%s)' % call
        elif f.ret[-1] in ('cudaError_t', 'CUresult'):
            text = 'status = (int)%s' % call
        else:
            text = call if ret == 'void' else 'e.Value(%s)' % call
        # The type is written, since the headers overload some of the functions and do not declare all of them.
        type_ = '%s (*)(%s)' % (ret, ', '.join(' '.join(p.tokens) + (' *' if p.dims else '') for p in f.params))
        return 'CALL_AS(%s, %s, %s%s)' % (f.name, type_, text, '; ' + after if after else '')

    def flows(self, header):
        functions = {n: f for n, f in header.functions.items() if re.fullmatch(self.prefix, n)}
        scripts = []
        for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), self.script)):
            line = line.strip()
            if line.startswith('['):
                name, _, condition = line[1:-1].partition(': ')
                scripts.append((name, condition, []))
            elif line and not line.startswith('#'):
                scripts[-1][2].append(line)
        covered, result = set(), []
        for name, condition, lines in scripts:
            # Evaluated here, and not by the compiler: a function whose only script is left out must be reported.
            if condition and not eval(condition.replace('&&', ' and '), {self.version: header.version}):
                continue
            for ending in self.ENDINGS:
                steps, own = [], 0
                for line in lines:
                    if line.startswith('!'):
                        steps.append(line[1:].strip())
                        continue
                    if line.startswith('@'):
                        n, _, expression = line[1:].strip().partition(' = ')
                        if not ending and n in functions:
                            step = self.step(header, functions[n], n + '()', '')
                            steps.append(step.replace('function()', expression))
                            own += n not in covered
                            covered.add(n)
                        continue
                    only, line = line.startswith('= '), line[2:] if line.startswith('= ') else line
                    line, _, after = line.partition(' => ')
                    base = line[:line.index('(')]
                    count = len(top_level(line[line.index('(') + 1:-1]))
                    for n in [base] if only else dict.fromkeys([base + ending, base + ending[-5:], base]):
                        if n in functions and len(functions[n].params) == count:
                            steps.append(self.step(header, functions[n], line, after))
                            own += n not in covered
                            covered.add(n)
                            break
                if own or (not ending and any(s.startswith('CALL') for s in steps)):
                    result.append((name + ending, steps))
        for n in sorted(set(functions) - covered):
            result.append((n, []))
        return result


class Runtime(Scripted):
    headers, prefix, support, link = ['cuda_runtime_api.h'], r'cuda[A-Z]\w+', 'cudart_values.h', []
    script, version, define = 'cudart.flows', 'CUDART_VERSION', ['__CUDA_API_VERSION_INTERNAL']
    kernels = [('api_kernels', 'kernels.cu', None), ('api_ptx', 'kernels.cu', '--ptx')]


class Driver(Scripted):
    headers, prefix, support, link = ['cuda.h'], r'cu[A-Z]\w+', 'cuda_values.h', ['cuda']
    script, version, define = 'cuda.flows', 'CUDA_VERSION', ['__CUDA_API_VERSION_INTERNAL']
    kernels = [('api_ptx', 'kernels.cu', '--ptx')]
    # A number of a process: natively the one of the test, but it means nothing to the server.
    NOT_CALLED = {n: 'about another process' for n in (
        'cuCheckpointProcessCheckpoint', 'cuCheckpointProcessLock', 'cuCheckpointProcessRestore',
        'cuCheckpointProcessUnlock')}
