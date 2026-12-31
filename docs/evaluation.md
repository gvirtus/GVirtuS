# Evaluation

Two questions: are the results of a remote GPU *correct*, and what do they *cost*?
All the numbers were measured on 31 December 2026 with the sources of this
repository; the data are in [data/](data/).

## Test bed

| System | GPU | CUDA | Role |
| --- | --- | --- | --- |
| Workstation, Ubuntu 24.04 | GeForce RTX 4080 SUPER | 12.0, 13.2 | containers, virtual machines, server of the remote ARM64 and macOS clients |
| Cluster, Rocky Linux 8.10, 2 × Xeon Gold 5218 | Tesla V100-SXM2 | 12.8 | client and server on different nodes: InfiniBand at 56 Gb/s, Ethernet at 1 Gb/s |
| Server | RTX PRO 6000 Blackwell | 12.8, 13.5 | latest architecture |

All times come from the cluster, on an idle GPU. The workstation was busy with the
work of other users: it was used to check results, not to measure.

## Correctness

### Samples of the CUDA toolkit

Each sample runs natively and through GVirtuS. It *passes* when it succeeds and
prints the same text: numbers that do not change between two native runs must be
equal to the last digit; the others, such as times, are ignored.

| Configuration | Pass | Differs | Fails natively | Fails with GVirtuS |
| --- | ---: | ---: | ---: | ---: |
| CUDA 12.0, RTX 4080, loopback | 116 | 6 | 5 | 0 |
| CUDA 12.8, V100, InfiniBand | 132 | 6 | 7 | 2 |
| CUDA 12.8, V100, gigabit Ethernet | 132 | 5 | 7 | 3 |
| CUDA 12.8, Blackwell, loopback | 111 | 3 | 4 | 2 |
| CUDA 13.2, RTX 4080, loopback | 137 | 3 | 7 | 1 |
| CUDA 13.5, Blackwell, loopback | 120 | 5 | 5 | 2 |

*Differs* was examined case by case. The causes are the order of lines printed by
concurrent threads, measured times and bandwidths, the name of the host, messages of
the compiler that depend on its cache, and algorithms that are not deterministic
natively either. `systemWideAtomics` reports, correctly, that the device cannot
access pageable memory.

The failures with GVirtuS:

| Sample | Reason |
| --- | --- |
| `simpleCUFFT_callback` | links a static cuFFT, which cannot be replaced |
| `conjugateGradientMultiDeviceCG` | requires concurrent access to managed memory, and declines to run |
| `EGLStream_CUDA_*` | graphics interoperability |
| `UnifiedMemoryPerf` on Ethernet | exceeded the limit of 150 s: it moves managed memory back and forth, at 0.12 GB/s |

Samples that need a display, MPI, or libraries that were not installed were not
built. The Ethernet run preceded the last change, which concerns file access to
shared memory; the others followed it.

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

### Latency

![Bars: a query takes 7 µs natively, 24 on the same machine, 12 on InfiniBand, 32 with TCP over InfiniBand, 124 on Ethernet](figures/latency.svg)

Calls that wait cost a round trip. RDMA between two nodes is faster than TCP inside
one, because it does not involve the kernel. Launches that do not wait cost 2.8 to
3.3 µs each, against 2.0 natively, **on any network**, since nobody waits for them.

### Bandwidth

![Lines: bandwidth of copies from 4 KiB to 256 MiB for each connection](figures/bandwidth.svg)

Large copies reach 6.5 GB/s to the device and 5.3 GB/s to the host on InfiniBand,
close to the 7 GB/s of the link and about half of the local PCIe bus. From *pageable*
memory the native copy itself does 4.9 GB/s, and the remote one is not slower. On
gigabit Ethernet the link is saturated at 0.118 GB/s.

### Overlapped copies

![Bars: bandwidth when a copy is received and then sent to the GPU, and when the two overlap](figures/overlap.svg)

Before the ring of pinned buffers described in [data flow](data-flow.md#large-copies)
the server received a copy entirely, and then moved it to the GPU.

### Security

![Bars: bandwidth with authentication and with encryption for each connection](figures/security-cost.svg)

Authentication costs nothing after the connection: on the same machine, 5.18 GB/s
against 5.29 without it, within the variation between runs. Encryption is limited by
one processor core at each end. On Ethernet it is free, because the link is slower
than the cipher.

### Programs

![Bars: seconds of each PyTorch program, native, InfiniBand, Ethernet](figures/pytorch.svg)

![Bars: seconds of each TensorFlow program, native, InfiniBand, Ethernet](figures/tensorflow.svg)

| Training | Native | InfiniBand | Ethernet |
| --- | ---: | ---: | ---: |
| PyTorch, convolutional network | 1.95 s | 2.01 s (+3%) | 4.39 s |
| TensorFlow, Keras | 2.23 s | 2.39 s (+7%) | 5.60 s |

On InfiniBand, training costs a few percent. Very short programs are penalized more,
since each first call pays for the opening of a connection and the loading of code. A
direct N-body simulation of 65 536 bodies takes 178 ms on InfiniBand and 176 ms
natively. On gigabit Ethernet programs are two to fifteen times slower, according to
how much data they move.

The programs are small and were run once for each configuration: consider
differences below 10% as noise.

## One function at a time

Programs use a small part of each library. To check the rest of NPP, cuBLAS with
cuBLASLt, cuDNN, cuSOLVER, cuSPARSE and nvJPEG, `tests/acceptance/api/functions.py`
reads the headers of the toolkit, writes a call for each function they declare, and
executes it natively and through GVirtuS from the same memory. The status, the results
in host memory, and all the device memory that the function could write must be equal,
byte by byte. Most functions, except those of NPP, need objects and work areas made by
others, so they are called in sequences: the size of the buffer, the analysis, the
solution. Those of cuBLAS are called twice, with the scalars in host and in device
memory.

A function called twice natively may give two results: some of NPP depend on the order
in which threads finish, a few of them once in hundreds of executions. A function that
refuses the arguments of the test, both natively and remotely, was forwarded, but its
computation was not checked. The table keeps these cases apart. *Equal* includes the
functions that write nothing but their status, such as those that destroy an object.

One result on the V100, of `nppiFloodFillGradient_8u_C1IR_Ctx`, differed from the
native one, and repeating the native call did not explain it. The 73 flood fill
functions were then executed 480 times each on both sides: 36 vary natively, and the
same 36 remotely, about as often and with the same most common result. The value in
question is among the native ones, so the table counts it as not deterministic.

| CUDA, GPU | Library | Functions | Equal | Different | Refused by GVirtuS | Not deterministic | Same error | Fails natively | Not exported |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.0, RTX 4080 SUPER | cuBLAS | 729 | 727 | 0 | 2 | 0 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuBLASLt | 44 | 44 | 0 | 0 | 0 | 0 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuDNN | 220 | 211 | 0 | 1 | 6 | 2 | 0 | 0 |
| 12.0, RTX 4080 SUPER | cuSOLVER | 598 | 592 | 0 | 0 | 0 | 0 | 0 | 6 |
| 12.0, RTX 4080 SUPER | cuSPARSE | 454 | 410 | 0 | 2 | 0 | 2 | 1 | 39 |
| 12.0, RTX 4080 SUPER | NPP | 12 509 | 12 412 | 0 | 0 | 34 | 5 | 19 | 39 |
| 12.0, RTX 4080 SUPER | nvJPEG | 75 | 68 | 0 | 1 | 0 | 6 | 0 | 0 |
| 12.8, RTX PRO 6000 | NPP | 12 547 | 12 487 | 0 | 0 | 41 | 6 | 6 | 7 |
| 12.8, Tesla V100 | cuBLAS | 735 | 733 | 0 | 2 | 0 | 0 | 0 | 0 |
| 12.8, Tesla V100 | cuBLASLt | 45 | 44 | 0 | 0 | 0 | 0 | 0 | 1 |
| 12.8, Tesla V100 | cuDNN | 218 | 209 | 0 | 1 | 6 | 2 | 0 | 0 |
| 12.8, Tesla V100 | cuSOLVER | 602 | 563 | 0 | 0 | 0 | 32 | 1 | 6 |
| 12.8, Tesla V100 | cuSPARSE | 460 | 418 | 0 | 2 | 0 | 2 | 1 | 37 |
| 12.8, Tesla V100 | NPP | 12 547 | 12 476 | 0 | 0 | 37 | 6 | 21 | 7 |
| 12.8, Tesla V100 | nvJPEG | 78 | 71 | 0 | 1 | 0 | 6 | 0 | 0 |
| 13.2, RTX 4080 SUPER | cuBLAS | 747 | 745 | 0 | 2 | 0 | 0 | 0 | 0 |
| 13.2, RTX 4080 SUPER | cuBLASLt | 52 | 50 | 0 | 0 | 1 | 0 | 0 | 1 |
| 13.2, RTX 4080 SUPER | cuDNN | 220 | 211 | 0 | 1 | 6 | 2 | 0 | 0 |
| 13.2, RTX 4080 SUPER | cuSOLVER | 608 | 599 | 0 | 0 | 0 | 1 | 2 | 6 |
| 13.2, RTX 4080 SUPER | cuSPARSE | 460 | 418 | 0 | 2 | 0 | 2 | 1 | 37 |
| 13.2, RTX 4080 SUPER | NPP | 8 187 | 6 454 | 0 | 0 | 26 | 12 | 20 | 1 675 |
| 13.2, RTX 4080 SUPER | nvJPEG | 81 | 74 | 0 | 1 | 0 | 6 | 0 | 0 |
| 13.5, RTX PRO 6000 | cuBLAS | 747 | 745 | 0 | 2 | 0 | 0 | 0 | 0 |
| 13.5, RTX PRO 6000 | cuBLASLt | 54 | 45 | 0 | 0 | 7 | 1 | 0 | 1 |
| 13.5, RTX PRO 6000 | cuDNN | 235 | 226 | 0 | 1 | 6 | 2 | 0 | 0 |
| 13.5, RTX PRO 6000 | cuSOLVER | 620 | 614 | 0 | 0 | 0 | 0 | 0 | 6 |
| 13.5, RTX PRO 6000 | cuSPARSE | 465 | 423 | 0 | 2 | 0 | 2 | 1 | 37 |
| 13.5, RTX PRO 6000 | NPP | 7 753 | 6 483 | 0 | 0 | 25 | 35 | 6 | 1 204 |
| 13.5, RTX PRO 6000 | nvJPEG | 81 | 74 | 0 | 1 | 0 | 6 | 0 | 0 |

The numbers are in [data/functions.csv](data/functions.csv). No difference is left. The
first executions found these errors, now corrected:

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

The functions refused take or return the address of a function or of memory of the
server: `cublasLoggerConfigure`, `cublasXtSetCpuRoutine`, `cudnnGetCallback`,
`nvjpegBufferPinnedRetrieve`, `cusparseLoggerOpenFile` and `cusparseLoggerSetFile`.
Those of cuDNN that are not deterministic report measured times.

One defect belongs to the library: in CUDA 12.0 and 12.8,
`nppiYCCKToCMYK_JPEG_601_8u_P4R_Ctx` writes the fourth plane through the element after
the end of `pDst`. The server supplies that element, equal to the fourth, so that the
result is the documented one.

## What was not evaluated

* A physical Raspberry Pi, or other single-board computer.
* Large models, training on several GPUs with NCCL, long runs.
* The correctness of the functions that no test calls: see
  [coverage](cuda-coverage.md). For the libraries tested one function at a time, all
  are called, but with one set of arguments or a few: small images and matrices, one
  layout, host or device pointers as documented, no error cases.
* Throughput of a GPU shared by many clients. Correctness was checked, not fairness.

## To repeat it

The scripts are listed in [CI/CD](development/ci-cd.md#checks-that-need-a-gpu). The
figures are drawn from the data by:

```bash
python3 docs/figures/diagrams.py && python3 docs/figures/charts.py && python3 docs/figures/captures.py
```
