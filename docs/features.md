# Features

*GVirtuS began as a way to give virtual machines a GPU. Seventeen years later the same idea, that a program and its
accelerator need not be in the same place, serves clusters, containers, boards and laptops. This chapter describes
what the system offers today, for whom, and where its limits are. How each feature works is in
[Architecture](architecture.md) and [Data flow](data-flow.md); what it costs is in [Performance](performance.md).*

## The problem it solves

Accelerators are expensive, unevenly distributed, and bound to one machine. In a cluster, the nodes with a GPU are
fewer than the jobs that want one for part of their time. In a cloud, a virtual machine sees a GPU only if the
hypervisor gives it a whole device, or if the vendor sells a virtual one. At the edge, a board of a few watts could
run a neural network if it could borrow the computation. In all these cases the program exists, the GPU exists, and
the distance between them is the only obstacle.

GVirtuS removes that distance at the level of the CUDA interface. Four properties follow, and they are the
requirements against which the project is evaluated:

| Property | Meaning |
| --- | --- |
| **Transparency** | programs are neither modified nor recompiled, if they link CUDA dynamically |
| **Fidelity** | the output is the one of the native execution |
| **Independence** | no hypervisor, no cloud, no scheduler, no network is assumed |
| **Honesty** | what cannot be done right is refused with an error and a warning, never approximated |

## Use cases

![Clients in cluster nodes, virtual machines, containers, single-board computers and workstations, sharing the GPUs of a server](figures/scenarios.svg)

| Use case | What GVirtuS contributes | Evidence |
| --- | --- | --- |
| **High-performance computing** | nodes without a GPU use those of others; one program uses the GPUs of several machines without MPI | [eight applications](../examples/applications/README.md), [several GPUs](../examples/multigpu/README.md) |
| **Artificial intelligence** | PyTorch, TensorFlow and Ollama, as they are distributed, on a remote GPU | [training and generation](../examples/llm/docs/README.md), [Ollama](../examples/ollama/README.md) |
| **Cloud and virtualization** | virtual machines and containers without passthrough, licences or privileges | [measures on one machine](performance.md#on-one-machine-containers-and-virtual-machines) |
| **Edge and Internet of Things** | ARM64 boards and small devices offload to a server | [published studies](project.md#publications), [clients of other kinds](evaluation.md#clients-of-other-kinds) |
| **Development** | a laptop, also a Mac, compiles and tests against a remote GPU | [Getting started](getting-started.md#5-move-the-client-away) |
| **Environmental science** | bathymetry, fluid dynamics and crowdsourced data of the sea, in clouds | [applications in the literature](project.md#applications-in-the-literature) |

An example makes the numbers concrete. A workstation without a GPU generates 12.8 tokens per second with a language
model of seven billion parameters. Through gigabit Ethernet, on the GPU of another workstation, it generates 121, if
the GPU also chooses the tokens.

![Bars: tokens per second of a model of 7 billion parameters on each system](../examples/ollama/figures/chat-7b.svg)

## What works, and its limits

| | What works | Limits |
| --- | --- | --- |
| **Programs** | unmodified CUDA programs, [OpenACC](../examples/openacc/README.md) compiled by the NVIDIA HPC SDK, PyTorch, TensorFlow | libraries of CUDA must be linked dynamically |
| **Parallel programs** | [pthreads, OpenMP and MPI](deployment.md#mpi-and-openmp), also together, on one or more computers | tested with Open MPI only; its large messages are slower, because they are [copied](cuda-coverage.md#mpi) |
| **CUDA versions** | tested with 12.0, 12.8, 13.2, 13.5 | client and server need the same major version |
| **Libraries** | runtime, driver, NVML, cuBLAS, cuBLASLt, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NPP, nvJPEG: [16 109 functions](#coverage-of-cuda) with CUDA 12.8; cuFFTW and NVBLAS on the client | 14 functions refuse some arguments in host memory |
| **Unified memory** | managed, pinned and registered memory, also with several threads; coherent by page faults | kernels and the program cannot use the same page at the same time |
| **Clients** | Linux on x86-64 and ARM64, macOS; no GPU, driver or toolkit needed | Windows is not supported |
| **Where** | other machines, Docker containers, KVM virtual machines | |
| **Sharing** | many clients on one GPU, each in a process of its own | no quotas, no fairness beyond that of the driver |
| **Several GPUs** | [each, all as one, or those of several machines](deployment.md#which-gpus-a-client-sees) as devices of one program | between machines, no kernel reads the memory of another GPU: [details](cuda-coverage.md#gpus-of-several-machines) |
| **Networks** | TCP; InfiniBand and RoCE with RDMA; UCX | RoCE was not tested; no GPUDirect |
| **Large copies** | overlap of network and bus, [parallel lanes](data-flow.md#parallel-copies), [packing](data-flow.md#packing) without loss between two computers | random numbers and text are not reduced |
| **Security** | [authentication, or encryption with TLS 1.3](security.md), on every network | one key for all users |
| **Failures** | [an error, in a bounded time](performance.md#reliability), and the resources of the client freed | no migration, no reconnection |
| **Not available** | graphics interoperability, NCCL, profilers of the GPU | [details](cuda-coverage.md) |

## Coverage of CUDA

The libraries of CUDA 12.8 export about 18 000 functions. Of these 16 109 are forwarded: 15 738 by code that is
generated from the headers of the installed toolkit, and 371 by code written by hand, where a declaration does not say
enough. The others are not in the headers, and exist only so that programs load.

![Stacked bars: part of the functions of each library that is generated, written by hand, or not declared](figures/coverage.svg)

Being forwarded is not being verified: what was compared with native execution is in the
[evaluation](evaluation.md#one-function-at-a-time), and every known limit is in [CUDA coverage](cuda-coverage.md).

## When not to use it

A remote GPU is the wrong tool when

* the program waits after each of many tiny operations, and the network is slow: on gigabit Ethernet a molecular
  dynamics whose atoms cross the network at each step takes [up to 14 times as
  long](performance.md#packed-copies-and-applications);
* it draws: graphics interoperability needs the display and the GPU in the same machine;
* it depends on NCCL, or on a profiler that reads the counters of the GPU;
* clients do not trust each other and must be limited in memory or time: there are no quotas.
