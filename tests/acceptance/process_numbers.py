#!/usr/bin/env python3
"""
Process numbers of NVML: a program must find itself among the users of the GPU, as
it does natively, although the process that uses it is one of the server.

    python3 process_numbers.py > native.txt               # on the machine with the GPU
    gvirtus-run python3 process_numbers.py > remote.txt   # the same text

Needs only the driver, or the libraries of the client. Two processes use the GPU at
the same time, and one of them is a copy (fork) of a process that has called NVML.
"""
import ctypes as C
import os
import sys

SUCCESS, MAX = 0, 64


class Old(C.Structure):
    _fields_ = [('pid', C.c_uint), ('memory', C.c_ulonglong)]


class Info(C.Structure):
    _fields_ = Old._fields_ + [('gpu_instance', C.c_uint), ('compute_instance', C.c_uint)]


def use_gpu():
    cuda = C.CDLL('libcuda.so.1')
    context, bus = C.c_void_p(), C.create_string_buffer(32)
    for status in (cuda.cuInit(0), cuda.cuCtxCreate_v2(C.byref(context), 0, 0), cuda.cuDeviceGetPCIBusId(bus, 32, 0)):
        if status != 0:
            sys.exit('CUDA error %d' % status)
    return context, bus


def look(nvml, bus, who):
    """What NVML says about this process, in words that do not depend on the run."""
    me, device = os.getpid(), C.c_void_p()
    print(who, 'init', nvml.nvmlInit_v2(), 'device', nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, C.byref(device)))
    others = set()
    for version, kind in (('', Old), ('_v2', Info), ('_v3', Info)):
        count, found = C.c_uint(MAX), (kind * MAX)()
        status = getattr(nvml, 'nvmlDeviceGetComputeRunningProcesses' + version)(device, C.byref(count), found)
        numbers = [p.pid for p in found[:count.value]] if status == SUCCESS else []
        mine = [p.memory > 0 for p in found[:len(numbers)] if p.pid == me]
        print(who, 'list' + version, status, 'finds itself', len(mine), 'time, with memory', all(mine),
              'no number twice', len(numbers) == len(set(numbers)))
        others = set(numbers) - {me}
        count = C.c_uint(0)
        status = getattr(nvml, 'nvmlDeviceGetComputeRunningProcesses' + version)(device, C.byref(count), None)
        print(who, 'list' + version, 'without room', status, 'counts itself', count.value > 0)
    for length in (400, 9, 1, 0):
        name = C.create_string_buffer(b'#' * 400, 401)
        print(who, 'name', length, nvml.nvmlSystemGetProcessName(me, name, length), name.raw[:40])
    print(who, 'no name', nvml.nvmlSystemGetProcessName(me, None, 9), nvml.nvmlSystemGetProcessName(1 << 30, name, 9))
    names = [nvml.nvmlSystemGetProcessName(p, name, 400) for p in others]
    print(who, 'the others have names', all(s in (0, 4) for s in names))  # 4: of another user
    print(who, 'statistics', nvml.nvmlDeviceGetAccountingStats(device, me, C.create_string_buffer(256)))
    sys.stdout.flush()


def main():
    nvml = C.CDLL('libnvidia-ml.so.1')
    nvml.nvmlInit_v2()
    nvml.nvmlSystemGetProcessName(os.getpid(), C.create_string_buffer(9), 9)
    ready, go = os.pipe(), os.pipe()
    child = os.fork()  # before CUDA is used: afterwards a copy could not use it
    if child == 0:
        bus = use_gpu()[1]
        look(nvml, bus, 'child')
        os.write(ready[1], b'x')
        os.read(go[0], 1)
        os._exit(0)
    os.read(ready[0], 1)
    bus = use_gpu()[1]
    look(nvml, bus, 'parent')
    os.write(go[1], b'x')
    return os.waitpid(child, 0)[1]


if __name__ == '__main__':
    sys.exit(main())
