# Evaluation

*The central claim of GVirtuS is that a program gives the same output wherever its GPU is. This chapter examines the
claim with samples, frameworks, applications and every function of every library, one at a time. It also records what
the experiments found wrong, because the defects say more about the difficulty of the problem than the successes. What
remote execution costs is in [Performance](performance.md); how to repeat the experiments, in the [evaluation
manual](evaluation-manual.md).*

![The same program runs natively and through GVirtuS; outputs and times are compared](figures/method.svg)

| Evidence | In short |
| --- | --- |
| [Samples of the toolkit](#samples-of-the-cuda-toolkit) | 111 to 136 equal for each configuration, at most 3 fail because of GVirtuS |
| [PyTorch and TensorFlow](#pytorch-and-tensorflow) | all the programs that work natively |
| [OpenACC](#openacc-programs) | two programs, four cases, the native files |
| [Functions, one at a time](#one-function-at-a-time) | no difference left, in the 10 180 to 16 068 functions that were called, according to GPU and version of CUDA |
| [Threads, OpenMP and MPI](#threads-openmp-and-mpi) | four programs, native output, one limit with UCX |
| [GPUs of several machines](#gpus-of-several-machines) | native output, except what is refused between two servers |

All the numbers were measured between 31 December 2026 and 1 January 2027 with the
sources of this repository; the data are in [data/](data/).

## Test bed

| System | GPU | CUDA | Role |
| --- | --- | --- | --- |
| Workstation, Ubuntu 24.04 | GeForce RTX 4080 SUPER | 12.0, 13.2 | containers, virtual machines, server of the remote ARM64 and macOS clients |
| Cluster, Rocky Linux 8.10, 2 × Xeon Gold 5218 | Tesla V100-SXM2 | 12.8 | client and server on different nodes: InfiniBand at 56 Gb/s, Ethernet at 1 Gb/s |
| Server | RTX PRO 6000 Blackwell | 12.8, 13.5 | latest architecture |

All times come from the cluster, on idle nodes. The workstation was busy with the
work of other users: it was used to check results, not to measure.

## Correctness

The evidence goes from the general to the particular: first programs that others wrote, then each function by itself,
then programs written to insist on one mechanism. The first shows that the system is useful, the second that it is
complete, the third that it does not work by chance.

### Samples of the CUDA toolkit

Each sample runs natively and through GVirtuS. It *passes* when it succeeds and
prints the same text: numbers that do not change between two native runs must be
equal to the last digit; the others, such as times, are ignored.

| Configuration | Pass | Differs | Fails natively | Fails with GVirtuS |
| --- | ---: | ---: | ---: | ---: |
| CUDA 12.0, RTX 4080, loopback | 117 | 5 | 5 | 0 |
| CUDA 12.8, V100, InfiniBand, RDMA | 132 | 6 | 7 | 2 |
| CUDA 12.8, V100, InfiniBand, UCX | 132 | 6 | 7 | 2 |
| CUDA 12.8, V100, gigabit Ethernet | 132 | 5 | 7 | 3 |
| CUDA 12.8, Blackwell, loopback | 111 | 3 | 4 | 2 |
| CUDA 13.2, RTX 4080, loopback | 136 | 4 | 7 | 1 |
| CUDA 13.5, Blackwell, loopback | 121 | 4 | 5 | 2 |

![Stacked bars: outcome of the samples for each configuration](figures/samples.svg)

*Differs* was examined case by case. The causes are the order of lines printed by concurrent threads, measured times
and bandwidths, the name of the host, messages of the compiler that depend on its cache, and algorithms that are not
deterministic natively either: `cdpSimplePrint`, for one, passes in some runs and not in others, and
`batchedLabelMarkersAndLabelCompressionNPP` counts 3731 or 3732 labels of an image about as often on both sides (15
executions each). Over Ethernet, and in some runs with CUDA 13.5, `graphMemoryFootprint` reports less memory: CUDA
reuses that of a graph that has finished, and there the first graphs finish before the last are launched.
`systemWideAtomics` reports, correctly, that the device cannot access pageable memory.

The failures with GVirtuS:

| Sample | Reason |
| --- | --- |
| `simpleCUFFT_callback` | links a static cuFFT, which cannot be replaced |
| `conjugateGradientMultiDeviceCG` | requires concurrent access to managed memory, and declines to run |
| `EGLStream_CUDA_*` | graphics interoperability |
| `UnifiedMemoryPerf` on Ethernet | exceeded the limit of 150 s: it moves managed memory back and forth, at 0.12 GB/s |

Samples that need a display, MPI, or libraries that were not installed were not
built. Programs with MPI are [tested apart](#threads-openmp-and-mpi).

### PyTorch and TensorFlow

Twelve PyTorch and seven TensorFlow programs cover linear algebra, FFT, sparse
matrices, convolutions, recurrent networks, attention with mixed precision, training,
compiled graphs, threads and error handling. Results are compared with a native run,
exactly unless the program declares a tolerance.

| Packages | Connection | PyTorch | TensorFlow |
| --- | --- | ---: | ---: |
| PyTorch 2.7.1, TensorFlow 2.18 (CUDA 12), V100 | InfiniBand | 11 of 12 | 7 of 7 |
| same | gigabit Ethernet | 11 of 12 | 7 of 7 |
| PyTorch 2.16 (CUDA 13), RTX 4080 | loopback, two instances at once | 12 and 12 of 12 | |
| TensorFlow 2.22 (CUDA 12), RTX 4080 | loopback | | 7 of 7 |

The missing program, `compiled`, fails natively on the cluster too: `torch.compile`
needs the header files of Python, which are not installed there.

### OpenACC programs

[miniWeather and POT3D](../examples/openacc/README.md), compiled with the NVIDIA HPC SDK 25.9, V100, a client without
a GPU, InfiniBand: in each of three runs of four cases the files with the solution are the native ones, those of
miniWeather byte by byte, and POT3D passes the validation of its authors. The second gives device memory to MPI.

They showed two defects:

* **A number changed into an address.** The large grid of POT3D failed in 3 of 18 runs, on two nodes: a stride was
  equal to an address of pinned memory, and the client replaced it. Such memory now has [the same address on both
  sides](data-flow.md), nothing is replaced, and none of 71 runs failed. `tests/acceptance/kernel_numbers.cu` makes
  the coincidence certain: before, the first number was wrong and the program failed; now its 111 lines are the native
  ones, for programs that are position-independent and for those that are not. `HostPlacesTest.cpp` checks without a
  GPU that the server never takes memory that it uses for something else.
* **Too many questions**: 580 000 requests in four seconds, half of them about what could not have changed. What the
  client now [remembers](data-flow.md) has two tests: `CachesTest.cpp`, without a GPU, for what must be forgotten and
  when, and `tests/acceptance/remembered_answers.cpp`, which asks again after blocks are freed, contexts destroyed and
  blocks of other sizes allocated. Its 333 lines are the native ones, on two V100.

### Clients of other kinds

| Client | Connection | Programs, all correct |
| --- | --- | --- |
| Docker, no GPU device | bridge, authenticated | five samples |
| QEMU/KVM guest, no GPU device | user network, authenticated | seven samples |
| Debian 12 on ARM64, no toolkit | SSH tunnel | `portable_client` |
| macOS on ARM64, no toolkit | SSH tunnel | `portable_client` |
| Docker, KVM and two PyTorch at the same time | one GPU | all of the above |

![Terminal on a Mac: portable_client runs on the remote GeForce RTX 4080 SUPER, all checks passed](figures/mac.svg)

## Cost

What GVirtuS costs in time, compared with native execution, is measured in
[Performance and features](performance.md). Two details are kept here.

### Overlapped copies

![Bars: bandwidth when a copy is received and then sent to the GPU, and when the two overlap](figures/overlap.svg)

Before the ring of pinned buffers described in [data flow](data-flow.md#large-copies)
the server received a copy entirely, and then moved it to the GPU. To measure the
difference, the routine of the server was replaced by one that works in that way, all
the rest being equal. With one connection and 256 MiB the overlap is worth a factor of 2.0 to 2.6 with RDMA,
1.5 to 1.8 with TCP over InfiniBand, and 2.0 to 2.1 on the same machine.

### A refused allocation

The program `memory_and_errors` of PyTorch asks for 64 TiB on purpose, and PyTorch tries twice. The driver first looks
for as many free addresses in the process, half of all those it has. In a Python process
they are not there, and the refusal is immediate; in the server they are, and the driver
works for 145 ms before it finds that the memory is missing, as it does in a small native
program. It is not a cost of remote execution: a request that exceeds the memory but not the
addresses takes the same time.

| PyTorch, allocation refused | Native | InfiniBand |
| --- | ---: | ---: |
| 64 GiB | 1.8 ms | 2.2 ms |
| 1 TiB | 3.7 ms | 4.3 ms |
| 32 TiB | 152 ms | 150 ms |
| 64 TiB | 0.3 ms | 293 ms |

## One function at a time

Programs use a small part of each library. To check the rest,
`tests/acceptance/api/functions.py` reads the headers of the toolkit, writes a call for
each function they declare, and executes it natively and through GVirtuS from the same
memory. The status, the results in host memory, and all the device memory that the
function could write must be equal, byte by byte. It covers the runtime, the driver,
NVML, cuFFT, cuRAND, NPP, cuBLAS with cuBLASLt, cuDNN, cuSOLVER, cuSPARSE and nvJPEG.

Most functions, except those of NPP, need objects and work areas made by others, so
they are called in sequences: the size of the buffer, the analysis, the solution. Those
of cuBLAS are called twice, with the scalars in host and in device memory. For the
runtime and the driver the sequences are written by hand (`cudart.flows`,
`cuda.flows`), and executed again with the variants of each name for one stream per
thread (`_ptds`, `_ptsz`) and with the older versions of the interface.

A function called twice natively may give two results: some of NPP depend on the order
in which threads finish, a few of them once in hundreds of executions. A function that
refuses the arguments of the test, both natively and remotely, was forwarded, but its
computation was not checked. The table keeps these cases apart. *Equal* includes the
functions that write nothing but their status, such as those that destroy an object.
*Status only* are measurements and addresses, such as the temperature of the GPU or the
free memory: the call succeeded on both sides, and its result cannot be compared.

One result on the V100, of `nppiFloodFillGradient_8u_C1IR_Ctx`, differed from the
native one, and repeating the native call did not explain it. The 73 flood fill
functions were then executed 480 times each on both sides: 36 vary natively, and the
same 36 remotely, about as often and with the same most common result. The value in
question is among the native ones, so the table counts it as not deterministic. Another
run on the V100 showed two others, `nppiFloodFillRangeBoundary_32u_C1IR_Ctx` and
`nppiFloodFillGradient_8u_C3IR`. Repeated 480 times on each side, the first gave 52
different results natively and 46 remotely; the second departed from its usual result
once natively and twice remotely. The most frequent result is the same on both sides,
but some of the rare ones were seen only remotely, so here the evidence is that the
function varies natively too, not that each remote result is a native one. They are
counted as not deterministic.

The RTX PRO 6000 showed three more, each in one run only. `nppiWMSSSIMBatch_8u_C3R` and
`nppiFloodFillGradient_8u_C3IR_Ctx` depart from their usual result once or twice in 480
native executions. `nppiFloodFillRangeBoundary_8u_C3IR_Ctx` varies much more, and not equally
in all the memories: 94 different results natively in the memory of the device, 19 in ordinary
memory. Through GVirtuS they are 96 and 115, because there the kernel always works in the
memory of the device. The two most frequent results are the same everywhere.

On that machine the toolkit 12.8 has no cuBLAS, cuFFT, cuRAND, cuSOLVER and cuSPARSE, which
were tested with that version on the V100.

| CUDA, GPU | Library | Functions | Equal | Status only | Different | Refused by GVirtuS | Not deterministic | Same error | Fails natively | Not exported | Not called |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.0, RTX 4080 SUPER | Runtime | 349 | 315 | 1 | 0 | 7 | 0 | 26 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | Driver | 535 | 434 | 3 | 0 | 2 | 0 | 96 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | NVML | 286 | 77 | 49 | 0 | 0 | 0 | 145 | 11 | 2 | 2 |
| 12.0, RTX 4080 SUPER | cuBLAS | 729 | 729 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuBLASLt | 44 | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuDNN | 220 | 212 | 0 | 0 | 0 | 6 | 2 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuFFT | 53 | 47 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuRAND | 29 | 26 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 0 |
| 12.0, RTX 4080 SUPER | cuSOLVER | 598 | 592 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| 12.0, RTX 4080 SUPER | cuSPARSE | 454 | 412 | 0 | 0 | 0 | 0 | 2 | 1 | 39 | 0 |
| 12.0, RTX 4080 SUPER | NPP | 12 509 | 12 408 | 0 | 0 | 0 | 51 | 7 | 4 | 39 | 0 |
| 12.0, RTX 4080 SUPER | nvJPEG | 75 | 69 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 12.8, Tesla V100 | Runtime | 392 | 358 | 1 | 0 | 7 | 0 | 26 | 0 | 0 | 0 |
| 12.8, Tesla V100 | Driver | 611 | 491 | 3 | 0 | 8 | 0 | 109 | 0 | 0 | 0 |
| 12.8, Tesla V100 | NVML | 350 | 100 | 56 | 0 | 0 | 1 | 172 | 16 | 0 | 5 |
| 12.8, Tesla V100 | cuBLAS | 735 | 735 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 12.8, Tesla V100 | cuBLASLt | 45 | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| 12.8, Tesla V100 | cuDNN | 218 | 209 | 0 | 0 | 1 | 6 | 2 | 0 | 0 | 0 |
| 12.8, Tesla V100 | cuFFT | 55 | 50 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| 12.8, Tesla V100 | cuRAND | 29 | 26 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 0 |
| 12.8, Tesla V100 | cuSOLVER | 606 | 563 | 0 | 0 | 0 | 0 | 32 | 5 | 6 | 0 |
| 12.8, Tesla V100 | cuSPARSE | 460 | 420 | 0 | 0 | 0 | 0 | 2 | 1 | 37 | 0 |
| 12.8, RTX PRO 6000 | Runtime | 392 | 357 | 1 | 0 | 7 | 0 | 27 | 0 | 0 | 0 |
| 12.8, RTX PRO 6000 | Driver | 611 | 494 | 3 | 0 | 9 | 0 | 105 | 0 | 0 | 0 |
| 12.8, RTX PRO 6000 | NVML | 350 | 108 | 58 | 0 | 0 | 0 | 163 | 16 | 0 | 5 |
| 12.8, RTX PRO 6000 | cuDNN | 235 | 227 | 0 | 0 | 0 | 6 | 2 | 0 | 0 | 0 |
| 12.8, RTX PRO 6000 | NPP | 12 547 | 12 478 | 0 | 0 | 0 | 48 | 8 | 6 | 7 | 0 |
| 12.8, RTX PRO 6000 | nvJPEG | 78 | 72 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 12.8, Tesla V100 | NPP | 12 547 | 12 483 | 0 | 0 | 0 | 44 | 7 | 6 | 7 | 0 |
| 12.8, Tesla V100 | nvJPEG | 78 | 72 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | Runtime | 408 | 365 | 12 | 0 | 2 | 0 | 29 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | Driver | 661 | 522 | 14 | 0 | 8 | 0 | 117 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | NVML | 387 | 98 | 60 | 0 | 0 | 0 | 202 | 21 | 1 | 5 |
| 13.2, RTX 4080 SUPER | cuBLAS | 747 | 747 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | cuBLASLt | 52 | 50 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 |
| 13.2, RTX 4080 SUPER | cuDNN | 220 | 212 | 0 | 0 | 0 | 6 | 2 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | cuFFT | 56 | 51 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | cuRAND | 29 | 26 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 0 |
| 13.2, RTX 4080 SUPER | cuSOLVER | 612 | 600 | 0 | 0 | 0 | 0 | 2 | 4 | 6 | 0 |
| 13.2, RTX 4080 SUPER | cuSPARSE | 467 | 420 | 0 | 0 | 0 | 0 | 5 | 5 | 37 | 0 |
| 13.2, RTX 4080 SUPER | NPP | 8 187 | 6 468 | 0 | 0 | 0 | 25 | 13 | 6 | 1 675 | 0 |
| 13.2, RTX 4080 SUPER | nvJPEG | 81 | 75 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | Runtime | 411 | 368 | 12 | 0 | 2 | 0 | 29 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | Driver | 685 | 532 | 14 | 0 | 10 | 0 | 129 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | NVML | 413 | 118 | 60 | 0 | 2 | 2 | 207 | 19 | 0 | 5 |
| 13.5, RTX PRO 6000 | cuBLAS | 747 | 747 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | cuBLASLt | 54 | 45 | 0 | 0 | 0 | 7 | 1 | 0 | 1 | 0 |
| 13.5, RTX PRO 6000 | cuDNN | 235 | 227 | 0 | 0 | 0 | 6 | 2 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | cuFFT | 56 | 51 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | cuRAND | 29 | 27 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| 13.5, RTX PRO 6000 | cuSOLVER | 620 | 614 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| 13.5, RTX PRO 6000 | cuSPARSE | 487 | 439 | 0 | 0 | 0 | 0 | 7 | 4 | 37 | 0 |
| 13.5, RTX PRO 6000 | NPP | 7 753 | 6 482 | 0 | 0 | 0 | 25 | 36 | 6 | 1 204 | 0 |
| 13.5, RTX PRO 6000 | nvJPEG | 81 | 75 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |

The numbers are in [data/functions.csv](data/functions.csv). No difference is left. The rows
of cuBLASLt, cuDNN and cuSPARSE were measured again after the last change to their rules, the
others with earlier versions. The refused call of the V100 is a graph of cuDNN with a
number in host memory for which the library has no kernel on that GPU: it fails natively too.
*Not called* are functions of NVML that would change the whole machine. How those that need objects a test cannot
have were called is explained [below](#functions-without-their-objects).
The first executions found these errors, now corrected:

* arrays of plane addresses in planar image functions were sent as if they were in
  device memory, which stopped the server;
* `nppiEvenLevelsHost`, `nppiGet*` and the lookup tables of three channels
  transferred too little host memory, or none;
* NPP statuses from -1 to -3 were taken for failures of the connection;
* `libcusolverMg` was not wrapped, so it ran on the client; the batched part of
  cusolverRf and the extraction of its factors were refused;
* results of NPP documented in device memory were lost when the program gave host
  memory; now the call is refused with a warning;
* the old functions of cuBLAS that return their result (`cublasSdot`, `cublasDnrm2`,
  `cublasIsamax` and similar) were sent without waiting for it, and returned a random
  number;
* the parameters of Givens rotations, the scalars of `cublas?gemmGroupedBatched`, the
  windows of cuDNN attention and `cublasLtMatmulAlgoGetHeuristicForStream` were
  refused; `cublasUint8gemmBias` stopped the client;
* the functions of cuDNN that measure algorithms returned only the first of them;
* `cudnnBackendGetAttribute` wrote as many elements as requested, not as many as
  exist. TensorFlow passes memory for the latter only: what followed was overwritten;
* batched decoding of nvJPEG ended the session: a library was missing from the server;
* a size near 2^64, such as that in a variable never set, passed a check of the server
  and corrupted its memory. It is refused now, and `tests/backend` checks it;
* when a call failed, the variables that it only writes were overwritten. They keep
  their value now.

Those of the runtime, the driver, NVML, cuFFT and cuRAND were tested last, and found
these:

* the copies to and from arrays for one stream per thread, and `cuParamSetv`, sent the
  address of the client instead of the content, which stopped the server;
* a `CUkernel` launched on driver 570 lost its parameters, since that version describes
  it only as a kernel, not as a function;
* graphs of the driver interface refused host functions and memory operations; its user
  objects, `cuOccupancyMaxPotentialBlockSize` and the listeners of the log, which take
  the address of a function, were refused too;
* batched prefetching, discarding and mapping transferred one element of each list, and
  plans of cuFFT for several GPUs returned the size of one work area;
* the code of a callback for cuFFT was released before the library read it, which it
  does when it makes the plan;
* pageable memory was described as on a machine whose GPU can read it, whatever the
  server;
* the functions of NVML that fill an array whose address is in a structure were refused;
* functions of CUDA 13.5 that take or return a list of cliques, memory locations, copies
  over a fabric or a handle of an endpoint transferred one element, or an address.

The functions of the runtime and of the driver that need graphics, external objects,
checkpoints or several devices were added at the end. Most of them already gave the
native result. These did not, and do now:

* the callback of `cu(da)StreamBeginRecaptureToGraph`, which decides whether a node may
  change, was refused, and so were the listeners of the memory budget and of core dumps;
* `cudaLaunchCooperativeKernelMultiDevice`, which CUDA 13 removed, was refused;
* the nodes of a graph for external semaphores were refused even without any semaphore,
  which is valid;
* the variants of the functions on external semaphores for one stream per thread
  reported a wrong reason.

The functions of the libraries that take or return the address of a function, a file or
memory of the server were the last ones refused, and none is now: loggers, the CPU
routine of cuBLASXt, allocators and pinned buffers of nvJPEG. Those of cuDNN that are not
deterministic report measured times. The runtime and the driver refuse external memory
and semaphores and checkpoints: see [coverage](cuda-coverage.md#what-does-not-work).

### Functions, files and memory of the program

A single call shows little of a logger or of an allocator: what matters is what the
library does with it later. Two programs follow it and print what happens, and their
output must be the native one.

`tests/acceptance/host_callbacks.cpp` listens to cuBLAS, cuBLASLt, cuSPARSE and cuDNN
through callbacks and files; gives cuBLASXt a CPU routine, and compares the product with
that of the GPU alone; decodes an image with each kind of nvJPEG allocator, and prints
each allocation; and asks NPP for thirteen kinds of results in pageable and pinned
memory. `tests/acceptance/graph_host_memory.cpp` launches graphs that read and write host
memory, captured or built node by node, through the runtime, the driver and both.

| CUDA, GPU | `host_callbacks` | `graph_host_memory` |
| --- | ---: | ---: |
| 12.0, RTX 4080 SUPER | 156 lines, equal | 39 lines, equal |
| 12.8, Tesla V100 | 178 lines, equal | 39 lines, equal |
| 12.8, RTX PRO 6000 | not built: no cuBLASLt | 39 lines, equal |
| 13.2, RTX 4080 SUPER | 170 lines, equal | 42 lines, equal |
| 13.5, RTX PRO 6000 | 158 lines, equal | 64 lines, equal |

The V100 cannot reach pageable memory, so there the native program only asks NPP for
results in pinned memory. cuDNN was included on the V100, and in a second execution with
CUDA 13.5: the time and the number of the process in one of its messages differ, as in
any two executions.

They found two errors that the function tests could not see. Two nodes of a graph that used
the same host memory had a copy each, so that one did not read what the other had written,
and the last of two results could be lost. And the destination of NPP results declared as
a pointer to one value, such as that of `nppiMean_8u_C1R_Ctx`, was sent as if it was a
device address: in pageable memory the kernel failed.

### Arrays for the kernels in host memory

The same tests were executed again with every array that a kernel uses, and whose size the
generator knows, in memory of the program: pinned, and ordinary where the GPU can reach it
natively, which excludes the V100. This includes the images of NPP, the descriptors of its
batches, the arrays and work areas of the generic interface of cuSPARSE, the tensors, work
areas and states of cuDNN, and the matrices of cuBLASLt with the arrays that the description
of a product points to. Sequences were added for cases that the others did not reach: tensors
with gaps, packed sequences, dropout between layers, a number in a graph, bias and auxiliary
matrices, factors on the device, batches, and matrices stored in tiles.

| CUDA, GPU | Memory | Functions | Equal | Different | Refused by GVirtuS | Not deterministic | Same error | Fails natively | Not exported |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.0, RTX 4080 SUPER | pinned | 14 554 | 14 272 | 0 | 0 | 54 | 139 | 5 | 84 |
| 12.0, RTX 4080 SUPER | ordinary | 14 554 | 14 378 | 8 | 6 | 67 | 6 | 5 | 84 |
| 12.8, Tesla V100 | pinned | 14 611 | 14 324 | 0 | 1 | 52 | 171 | 12 | 51 |
| 12.8, RTX PRO 6000 | pinned | 12 782 | 12 571 | 0 | 0 | 60 | 138 | 6 | 7 |
| 12.8, RTX PRO 6000 | ordinary | 12 782 | 12 688 | 8 | 4 | 63 | 6 | 6 | 7 |
| 13.2, RTX 4080 SUPER | pinned | 10 285 | 8 429 | 0 | 0 | 36 | 86 | 15 | 1 719 |
| 13.2, RTX 4080 SUPER | ordinary | 10 285 | 8 483 | 0 | 5 | 43 | 20 | 15 | 1 719 |
| 13.5, RTX PRO 6000 | pinned | 9 896 | 8 487 | 0 | 0 | 41 | 110 | 10 | 1 248 |
| 13.5, RTX PRO 6000 | ordinary | 9 896 | 8 532 | 6 | 17 | 42 | 41 | 10 | 1 248 |

The numbers for each library are in [data/host-memory.csv](data/host-memory.csv). The
eight different results of CUDA 12.0, and of 12.8 on the RTX PRO 6000, are of `nppiHistogramEven_8u_*`, with and without
context. The histogram is equal: NPP also increments up to three elements after its
end. Through GVirtuS these fall in the copy, and the memory of the program stays as it
was. CUDA 13 does not do it. Most of the refused calls are natively errors too: the
arguments of the test are rejected, so the size of the work area is unknown. So is the one of
the V100, already in the previous table. The others are `cusparseBsrSetStridedBatch` and ten
conversions of images new in CUDA 13.5, explained in
[coverage](cuda-coverage.md#arrays-for-the-kernels-in-host-memory).
Most of the calls with the same error in pinned memory are look-up tables of NPP, which accept
device memory only.

These executions found errors of earlier versions, now corrected:

* an array of complex or half-precision numbers in ordinary host memory was taken for one
  number, and so were the right-hand side of some sparse solvers and the `info` of batched
  routines. The results were wrong, without a warning;
* pinned memory that no call had used before was refused;
* a number that a graph of cuDNN reads on the host was forwarded as an address, which means
  nothing to the server.

They also showed that `nppiMorphCloseBorder_8u` and `nppiMorphOpenBorder_8u` read their work
area before writing it, and beyond the size that NPP asks for: the output of the native
program depends on what that memory contained. `nppiFilterHarrisCornersBorder_8u32f_C1R`
also reads what precedes it. The server supplies zeros on both sides.

The extent of an image follows from the name of the function and the region of interest.
Small programs, which change one row or column at a time and look at the output, found where
NPP does something else than its name or its reference say:

* an image `AC1` has two components for each pixel, and one of 24 bits written as `C1`
  has three;
* `nppiRGBToCbYCr422Gamma_8u_C3C2R` writes three bytes for each pixel, not two;
* `nppiLabelMarkersUFBatch` leaves no gap between the rows, whatever the step;
* the constants of `nppiMulDeviceCScale_8u_C4IR`, documented as device memory, and the
  threshold of `nppiFusedAbsDiff_Threshold_GTVal` are read by the processor: with device
  memory the native program crashes;
* `nppiSwapChannels_*_AC4R` of CUDA 12.0 also checks a fourth element of an array declared
  with three;
* for a region 32 pixels wide, `nppiNV12ToRGB_8u_P2C4R` of CUDA 13.5, and the nine functions
  added with it, read 55 pixels of each row, and the rows of the chroma plane up to the 31st
  instead of the 16th.

With its arrays in ordinary memory, the pruning by percentage of cuSPARSE
(`cusparse[SD]pruneDense2csr*ByPercentage`) gives natively a wrong result: of 64 elements, of
which 40% should go, it keeps 7 instead of 38. The same call in device memory keeps 38, and
so does GVirtuS in both cases, because the library always finds the arrays on the device. We
verified it with a small program and CUDA 12.0, 13.2 and 13.5. These functions are five of
the six different results of CUDA 13.5 in the table, with `cusparseDestroyPruneInfo`, which
only comes after them. With the other versions the native result of the test also changes
from one execution to another. The sixth is `nppiFloodFillGradient_8u_C1IR_Ctx`, which
depends on the order of the threads: the native program gives six different results from
device memory, and always the same from ordinary memory. Through GVirtuS the image always
is in device memory, and the results are some of those six.

One function at a time does not show what happens when a program changes its arrays between
two uses of the same object. `tests/acceptance/sparse_host_memory.cpp` solves a system by the
conjugate gradient method, with every array in ordinary memory and the vectors updated by the
processor, then changes the matrix, and ends with triangular solutions. The output is the
native one with CUDA 12.0, 13.2 and 13.5, in ordinary and in pinned memory, and with
CUDA 12.8 on the V100 in pinned memory.

`tests/acceptance/cudnn_host_memory.cpp` does the same for what cuDNN uses after the call that names it: fused
operations, whose pack keeps addresses; a product added to a graph of CUDA, launched with other values, and then
updated with other matrices; and a convolution followed by a normalization, an activation, a pooling, a dropout and a
fused operation on a stream that is being captured, in the relaxed and in the global mode. The output is the native
one with CUDA 12.0 and 13.2, and with 12.8 on the RTX PRO 6000, in ordinary and in pinned memory, with CUDA 13.5 in
ordinary memory, and with CUDA 12.8 on the V100 in pinned memory. It found three errors, two of which did not depend
on cuDNN:

* pinned memory used for the first time during a capture in the global mode, the default one,
  invalidated the capture, because its counterpart was allocated then;
* so did the program when it read pinned memory during such a capture, because the client waited
  for the device;
* functions that return an address of pinned memory given before, such as
  `cudnnGetFusedOpsVariantParamPackAttribute`, returned the one of the server.

`tests/acceptance/captured_host_memory.cpp` records in graphs functions of the other libraries,
with every array in ordinary memory, and changes the arrays between the launches: products of
cuBLAS, one of them of a batch; factors and results for the kernels; a product of cuBLASLt with a
bias; a step of an iterative solver, where cuSPARSE and cuBLAS work on the same vectors, and
whose objects are destroyed before the first launch; a factorization of cuSOLVER with its
solution; sums, means and a batch of resized images of NPP. Its output is the native one
with CUDA 12.0, 13.2 and 13.5 in ordinary memory, and with 13.2, 13.5, and 12.8 on the V100, in pinned
memory. With CUDA 12.0 and pinned memory there is no reference: the native program does not end.
`cusparseCsr2cscEx2` is not in the test, because the graph that contains it fails natively too.

It found an error that had nothing to do with graphs. With the pointer mode of the device, a
result of cuBLAS in ordinary memory, such as that of `cublasSdot`, was not written: the program
found there what it had before, without any warning.

To see whether an object of a library keeps the address of an array after the call, when the
copy no longer exists, the tests in ordinary memory were repeated with CUDA 13.5 and a server
that overwrote each copy before releasing it, and did not reuse it soon. No result changed.

### Registered blocks of the heap

`tests/acceptance/registered_heap.cpp` registers blocks that share their first and last page with other
blocks of the heap, allocates and frees while the device owns them, and copies into them in parts while
another thread gives work to the device. It reproduces what stopped [Ollama](../examples/ollama/README.md):
without the correction it does not end. The output is the native one with CUDA 12.8 on the V100.

### Functions without their objects

An object of Vulkan or a file descriptor of another program cannot reach the server, so
the test does not make one. What is compared is the answer to a null or invalid object:

* unmapping, destroying or waiting for a null handle gives the native error;
* importing memory or a semaphore from an invalid descriptor fails natively with
  "unknown error". GVirtuS answers "not supported" without trying, and is counted as
  refusing;
* checkpoints are requested for a process that only sleeps, so that no work is ever
  stopped. The driver refuses it, and GVirtuS refuses any process;
* the listeners of the memory budget are registered and removed. The driver calls them
  only for a budget that these machines do not have, so their delivery is untested;
* those of core dumps are only registered by the test. Their delivery was checked apart,
  with CUDA 13.5: after a failed assertion in a kernel, both listeners are called with
  the number of the client process, and the program waits for the end of the dump before
  it exits, as natively. The file is written on the server;
* `cuCtxCreate`, in its first version, crashes the driver when the process already has a
  context. A new process calls it.

Two results need an explanation. *Same error* is frequent for NVML and the driver:
many functions of NVML concern virtual GPUs, partitions or links that these GPUs do not
have, and those that would change the state of a GPU are called without a device,
natively too. On the machine with CUDA 13.2, the native cuFFT cannot link a
callback given as intermediate code: the test checks that GVirtuS returns the same
error, not that such a callback computes the right values.

Two defects belong to the libraries. `cusolverRfBatchAnalyze` crashes in CUDA 12.8 and
13.2, also in a small program without GVirtuS, with every algorithm; so do some of the
functions that follow it, and on those versions batched refactorization is not tested. It
gives the native results with 12.0 and 13.5. In CUDA 12.0 and 12.8,
`nppiYCCKToCMYK_JPEG_601_8u_P4R_Ctx` writes the fourth plane through the element after
the end of `pDst`. The server supplies that element, equal to the fourth, so that the
result is the documented one.

## Shared memory and the libraries around CUDA

`unified_memory.cu` lets the program, several of its threads, kernels, cuBLAS and cuFFT use in turn
the same managed, pinned or registered memory, with system calls, copies, graphs and thousands of
small blocks. It prints 176 lines; each has the native content with CUDA 12.0 and 13.2 (RTX 4080),
13.5 (Blackwell, on the loopback interface) and 12.8 (two V100, from another node, over InfiniBand
and over Ethernet, with authentication). Written for this purpose, it found four defects, since
corrected:

* two or more threads that read a block after a kernel could see its old content, and lose their
  changes: the page was made accessible before the content had arrived;
* threads that used small managed blocks in the same page could overwrite the results of kernels
  in the others: the whole page was sent, not the bytes that had changed;
* `readv`, `writev`, `recvmsg` and the like, and so long writes of C++ streams, failed on memory that
  the GPU owned;
* `cudaMallocManaged` of zero bytes was refused.

A review of this code found more defects of the same kind, that no program had shown: a write between
the copy of a block and its protection was lost; a failed transfer left the page accessible with old
content; `fork()` during a fault could leave a lock taken in the child; memory released after the server
had already given the same address to another thread was forgotten too late. `SharedMemoryTest.cpp`
reproduces them without a GPU, and fails if any is put back.

Receiving behind the protection has a cost: on the loopback interface the first access to a block of
512 MB takes 297 ms with another thread in the program, and 249 ms without.

`ancillary_libraries.cpp` compiles and links kernels in every way the toolkit has, and uses cuFFTW,
cuSOLVER-Mg, NVTX, cuFile and NVBLAS, on the same systems: all its results are the native ones,
NVBLAS excepted on the Blackwell system, which has no BLAS for the CPU. Before, cuFFTW made no plan
or stopped the program, and NVBLAS did not compute: the libraries of the toolkit cannot be used by a
client, and are now [replaced](cuda-coverage.md#the-libraries-around-cuda). A training of PyTorch on
two processes with `gloo` gives the native loss, to the last digit printed; with NCCL it does not start.
The profiler of PyTorch used to stop the program, and now measures the CPU.

## The protocol

The [reference of the protocol](protocol.md) was checked against the client library of version 8: a small independent
server, written in Python for this purpose, opened a session, answered calls, and returned the same content for copies
on one connection and on four lanes, over TCP and without security. It executed no CUDA.

Two later reviews of the security and of the sessions, one of them by a reader who did not know the code, found
that one lost connection could make the other threads of a program wait for ever, that strangers could hold or
exhaust the processes of the server, and that the session of a program ended with the last thread that used
CUDA. All are corrected; the attacks are now tests: see [Security](security.md#what-was-verified). The same
work uncovered a race in shared memory. When blocks of two threads share a page, and one thread launched a kernel
while the other was fetching that page, the first could read the old content of its block. On a busy machine the
unit test `shared-memory` failed in 5 runs of 20, and after the correction in none of 15.

The tests of parallel copies and of [failures](performance.md#reliability) found four defects, since corrected:

* lanes wrote into a block of the ring that the GPU was still reading for an earlier asynchronous copy, and
  1 MiB of the result was wrong, seldom and only under load;
* connections that said nothing kept a process of the server for ever;
* with UCX, memory that the GPU owned could not be sent, because the adapter cannot register a protected page;
* with UCX, two threads waited for each other: one for a transfer, and one, of UCX, for a lock that the
  first held while it waited.

The first three of the [applications](../examples/applications/README.md) in `examples`, of 2013 to 2026, found two
more, since corrected:

* the client used and exported `std::filesystem`, whose layout changed with GCC 9. A program that exports the
  functions of a later version, as those linked with `-rdynamic`, replaced ours with its own and crashed at the first
  call. The client no longer contains it, and the unit test `client-symbols` checks it;
* `cudaThreadExit`, the old name of `cudaDeviceReset`, released the blocks that the server uses for copies without
  telling it, and the next large copy ended the session. `tests/acceptance/device_reset.cpp` does both, between
  copies.

Repeating the tests of failures for this work found a third. A connection that waited to enter a session, when the
session ended, opened a new one in its place: without the key it was refused, but only after another 15 seconds. It is
now refused at once. A fourth, with UCX, made a program [wait for ever](performance.md#reliability) for a server that
was killed: now that wait ends too.

The same tests, repeated after that correction, found two more, since corrected:

* if a client died when its lanes had sent part of a copy, and the request had not left, the session stayed for ever
  with its device memory: with TCP, about 1 round in 20 of five killed clients. It now ends
  [within six seconds](data-flow.md#when-something-fails), and 80 rounds left none;
* device memory could be placed where the client had memory of its own, and a program read wrong data. The server now
  [avoids those addresses](data-flow.md#device-memory); how often it happened is in
  [Reliability](performance.md#reliability).

## Threads, OpenMP and MPI

Four programs of `tests/acceptance` check programs with several threads and processes: `posix_threads.cu`,
`openmp_threads.cu`, `mpi_openmp.cu` and `mapped_copies.cpp`. All pass natively, and passed through GVirtuS on V100s
with CUDA 12.8, over TCP, RDMA and UCX, except one part with UCX described in [coverage](cuda-coverage.md#mpi). Before
this work, none of the nine parts of the first passed.

`mpi_openmp.cu` is a stencil of integers, compared with the same computation on the processor. It ran with Open MPI
5.0.11:

| Processes, threads | Where | Borders given to MPI |
| --- | --- | --- |
| 2 × 1, 2 × 4, 4 × 4, 4 × 8, 16 × 2 | one computer, one GPU | ordinary, pinned, mapped, managed memory |
| 2 × 1, 4 × 3, 4 × 4 | two computers, one GPU | the same |
| 3 × 4; 6 × 3 on two computers | three GPUs of one server | the same |
| 4 × 1, 4 × 4 | one computer, one GPU | addresses of the device |

The errors found, since corrected:

* the library for the log started threads in the client. A child made by `fork()` then waited for them at its end, for
  ever. The client no longer contains it, and the unit test `client-libraries` checks it;
* objects of the client were destroyed before the last calls of the program, in destructors or after `exit()`: it
  crashed;
* a thread cancelled in the middle of a message stopped the others;
* a thread with all signals blocked, as the workers of many programs, died at its first page fault; and so did every
  thread after MPI or UCX had installed a handler of their own;
* when several threads gave the same pinned block to a kernel for the first time, one could launch before the content
  had arrived;
* each thread that ended left 8 MB of pinned memory on the server, until the end of the program;
* the threads for large copies were bound to the core of the thread that started them;
* `cuMemcpy` and `cuMemcpyAsync` on pinned memory that the device had already used sent an address of the client: the
  session crashed. After a synchronous copy or `cudaMemset` into registered memory the program could read the old
  content;
* a question about an address (`cuMemRetainAllocationHandle`) moved the memory to the device: MPI then sent what it
  held before.

MPI over RDMA also sent old contents of memory that it kept registered, which GVirtuS cannot see: hence the
[settings](deployment.md#mpi-and-openmp) of `gvirtus-run`.

After these corrections the samples were executed again on a V100 with CUDA 12.8, over TCP, RDMA and UCX: each time
the only one that failed for a reason of GVirtuS was `simpleCUFFT_callback`. In an earlier execution over UCX,
`simplePrintf` failed once. It then passed 300 times in a row, and the cause was not found.

## GPUs of several machines

The same programs, with a server that [exposes GPUs of others](deployment.md#gpus-of-several-machines), on nodes with
Tesla V100, CUDA 12.8 and RDMA over InfiniBand. *Far* is the hardest configuration for correctness: the first server
has no GPU of its own, and every call goes to another one. *Mixed* is one GPU of the first server and one of a second.
The reference is the native execution.

| Programs | Result |
| --- | --- |
| `functions.py`, one server, all twelve libraries, NPP, cuDNN and NVML included | no function differs from the native execution |
| `functions.py`, far: runtime, driver, cuBLAS, cuBLASLt, cuFFT, cuRAND, cuSPARSE, cuSOLVER, nvJPEG | the libraries give the native results. Runtime and driver differ in the identity of the GPU, which is another one, and in the access between GPUs |
| Samples of the toolkit, one server | 132 of 147 as natively, 6 that print times or random data differ, 7 fail natively too, 2 fail |
| The same, mixed | 120, 11, 7 and 9. The additional failures need what [is refused between two servers](cuda-coverage.md#gpus-of-several-machines): access between GPUs, memory shared by processes on two GPUs, `cublasXt` and `cufftXt`, the performance of the link |
| PyTorch, TensorFlow | 11 of 12, and 7 of 7. The program of PyTorch that fails needs headers of Python that the node does not have |
| `graph_host_memory`, `host_callbacks`, `sparse_host_memory`, `device_reset`, `registered_heap`, `captured_host_memory`, `shared_memory_io`, `concurrent_copies` | native output with one server, mixed, with three, and far |
| `posix_threads`, `openmp_threads`, `mapped_copies`, `remembered_answers`, `kernel_numbers` with and without `-no-pie` | native output with one server and mixed; with `OMP_PROC_BIND=close`, tested with one server |
| `mpi_openmp`, 6 processes on two computers, 3 threads | native output for each way to expose the GPUs, those of two machines included |
| `unified_memory`, 4 times | native output with one server. Far and mixed, only the line on devices that take turns on a managed block differs: refused, with a warning |
| The 30 features of [the example](../examples/multigpu/README.md#features), with and without MPI | as natively, except memory shared between processes that a bond placed on two machines |
| One of two servers killed during a program, over RDMA and TCP | the program ends with an error within half a second |
| `protocol_faults.py`, with `authenticate`, over TCP and RDMA | passed. Its test `vanished`, and UCX, were not run on this version |

The runs on three servers, far, and mixed for the samples are of the version before [threads and
MPI](#threads-openmp-and-mpi) were made safe and [OpenACC](#openacc-programs) was added, and so are NVML and the
server killed among two; the others were repeated after all three were joined. Two things were corrected then, which
the example now tests:

* a copy between the host and a GPU, for a stream of another server, was refused although it is possible. MPI does it
  with managed memory;
* the client remembers attributes and the stack of contexts, and pinned memory has one address on both sides: with
  several servers, both have to say which server is meant.

Programs on one server did not become slower. Without and with this work, on the same GPU and nodes, in turns, medians
of three rounds, over RDMA: a launch with its wait takes 11.8 µs in both versions, each launch of a burst 2.9 and 3.0,
and a query 12.2 and 12.6; copies of 4 KiB or more differ by 3.1% at most, in both directions, those of 256 KiB or
more by 0.3%, and ten steps of n-body by less than 0.1%. Differences of two or three per cent are those of the nodes.

Not tested across servers: cuDNN, NPP and NVML function by function, and machines with different GPUs or versions of
CUDA.

## Published evaluations

Two papers measured earlier versions of GVirtuS, on other programs. Their numbers are not
comparable with those of this chapter, and were not measured again:

* [Montella et al. (2022)](https://doi.org/10.1109/ccgrid54584.2022.00099): managed memory and
  explicit copies, with CUDA 11.4 on a Tesla V100, over Ethernet and InfiniBand;
* [Yu et al. (2026)](https://doi.org/10.1109/icc59461.2026.11587741): inference with Caffe,
  OpenCV DNN and PyTorch, with CUDA 12.6 on an RTX A5000, against the processor of the
  client and the native GPU.

One failure is not explained. While several of these tests ran together on a V100 with CUDA 12.8, the server lost the
session of a healthy program at the launch of its first kernel; the program got an error. The number of lines in the log
indicates a crash, but the test had kept only the last ones. About 1900 further runs of programs on the same machine did
not repeat it. On another machine, with CUDA 13.2, AddressSanitizer found nothing in the server during 382 programs, nor
did ThreadSanitizer during three. Since then the test keeps the whole log, and the report of a crash has the signal and
the address: see the [user manual](user-manual.md#when-something-is-wrong).

## What was not evaluated

* Other implementations of MPI than Open MPI, one-sided communication, and programs of MPI that use more than one GPU
  server.
* A physical Raspberry Pi, or other single-board computer.
* Models larger than those of the examples ([one billion parameters](../examples/llm/docs/README.md) in training,
  [Ollama](../examples/ollama/README.md) in generation), and runs of many hours. Training on several GPUs works with
  Gloo; NCCL is not supported.
* The correctness of the functions that no test calls: see
  [coverage](cuda-coverage.md). For the libraries tested one function at a time, all
  are called, except those listed there, but with one set of arguments or a few: small
  images and matrices, one layout, no error cases.
* Throughput of a GPU shared by many clients. Correctness was checked, not fairness.

## To repeat it

The scripts are listed in [CI/CD](development/ci-cd.md#checks-that-need-a-gpu). The
commands and the precautions are in the [evaluation manual](evaluation-manual.md). The
figures are drawn from the data by:

```bash
python3 docs/figures/diagrams.py && python3 docs/figures/charts.py && python3 docs/figures/captures.py
```
