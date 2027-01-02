# CUDA coverage

*An interface of 18 000 functions is never supported in general, but function by function. This chapter is the precise
account: what is forwarded, what is tested, and above all what does not work and why, so that a reader can decide
before trying. [Features](features.md) is its summary.*

The goal is that every documented call of every CUDA library works from a remote
client. This chapter states how close GVirtuS is, and what does not work.

## Interface

Numbers for CUDA 12.8 with cuDNN 9, from the report the generator writes at each
build (`$GVIRTUS_HOME/share/gvirtus/*.coverage.json`). Those of CUDA 12.0, 13.2 and
13.5 are in [data/coverage.csv](data/coverage.csv).

![Stacked bars: part of the functions of each library that is generated, written by hand, or not declared](figures/coverage.svg)

| Library | Exported | Generated | By hand | Undeclared | Restricted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Runtime (`libcudart`) | 435 | 287 | 116 | 32 | 2 |
| Driver (`libcuda`) | 656 | 453 | 158 | 45 | 3 |
| cuBLAS | 742 | 731 | 4 | 7 | 0 |
| cuBLASLt | 177 | 22 | 22 | 133 | 0 |
| cuDNN 9 | 222 | 200 | 18 | 4 | 0 |
| cuFFT | 59 | 46 | 11 | 2 | 0 |
| cuRAND | 27 | 23 | 4 | 0 | 0 |
| cuSOLVER | 910 | 579 | 2 | 329 | 5 |
| cuSOLVER for several GPUs (`libcusolverMg`) | 230 | 19 | 0 | 211 | 0 |
| cuSPARSE | 423 | 420 | 3 | 0 | 0 |
| nvJPEG | 78 | 66 | 12 | 0 | 0 |
| NVML | 376 | 353 | 20 | 3 | 0 |
| NPP (11 libraries) | 13 667 | 12 539 | 1 | 1 127 | 4 |
| **Total** | 18 002 | 15 738 | 371 | 1 893 | 14 |

*Generated* and *by hand* functions are forwarded. *Undeclared* functions are
exported by the NVIDIA library but absent from the headers GVirtuS reads: private
entry points, and the interoperability with OpenGL, EGL and VDPAU. They exist in the
client library, so that programs load, and print a warning when called.

*Restricted* functions are forwarded too, and are included in the previous columns.
They have a parameter whose extent in **host** memory cannot be derived. They work
with device memory, which is their normal use; given host memory they return "not
supported" and name the parameter. What is left is:

* `cusolverDn[SDCZ]laswp`: the rows of the matrix depend on the pivots, which may be on the
  device; `cusolverRfBatchSolve`, for the size of whose work area we have no reliable source;
* four functions of NPP on the contours of labels, whose lists have a length that only
  another result tells;
* in CUDA 13, `cublasLtGroupedMatrixLayoutCreate`, whose lists of sizes the layout keeps;
* external memory and semaphores, and `cuMemGetHandleForAddressRange`, which cannot work
  across a network for another reason, explained below.

### Arrays for the kernels in host memory

A program may give a library an array of its own memory where the reference asks for
device memory. Pinned memory works on every GPU; ordinary memory only where the GPU can
reach it (heterogeneous memory management). The kernels of the server cannot reach the
client, so the array is copied to device memory for the time of the call, and back if the
kernel can write it; see [data flow](data-flow.md#arrays-for-the-kernels-in-host-memory).
The extent comes from the other arguments, as the reference gives it: leading dimensions,
increments, number of non-zeros, the size that the library itself asks for a work area.
For cuDNN and cuBLASLt it is in the descriptors of the tensors and of the matrices.

These limits remain:

* the call waits for the kernel, and the array crosses the network twice. Device memory
  is faster, as it is natively;
* the arrays of a cuSPARSE object, and the states of a dropout descriptor of cuDNN, are
  sent again before each call that uses them, because the program can have changed them;
* the content of a work area is not returned;
* a work area whose size the program never asked to the library is refused: for cuSPARSE
  the size has to come from the corresponding `_bufferSize` function. So are a batch of
  matrices in BSR format, and, in the version of CUDA 13.5, the conversions of NPP from NV12,
  P010 and P016 to RGB that it introduced: they read beyond the region of interest, and
  rows of the chroma plane that the image does not have;
* a list in *device* memory that contains addresses of ordinary memory of the program
  cannot be translated, because the client does not see it;
* cuDNN refuses ordinary memory where the size of a tensor is given for one execution only,
  or is not known. Numbers that the library reads on the host
  (`CUDNN_ATTR_TENSOR_IS_BY_VALUE`) do not have this limit;
* while a stream is being captured, cuBLAS, cuBLASLt, cuDNN, cuSOLVER, cuSPARSE and NPP accept
  ordinary memory as usual, and it is exchanged at each launch of the graph. Three cases are
  refused. The size of an array cannot come from the content of another, such as the offsets of
  a matrix in a conversion of cuSPARSE, because it could be another when the graph runs. A list
  of addresses, such as the one of a batch, must not change after the capture, or the launch
  fails. And a vector or matrix of cuSPARSE has to be created before another library uses the
  same array in that capture, or the launch fails if one of them writes it;
* cuBLASLt refuses ordinary memory for matrices described by a list of addresses or in two
  planes, for types smaller than a byte, for more than one scale factor for each matrix, for
  the auxiliary matrix of an epilogue unless the result is stored by columns, and for the
  numbers of bits that the emulation of double precision reports.

Every refusal prints a warning and returns an error.

### What is tested

**Being forwarded is not the same as being tested.** Every library is tested one function
at a time against native execution; see the [evaluation](evaluation.md#one-function-at-a-time).
Five functions of NVML are never called, because they would change the whole machine and
take no device that could be invalid: `nvmlDeviceDiscoverGpus`, `nvmlSetVgpuVersion`,
`nvmlSystemSetConfComputeGpusReadyState`, `nvmlSystemSetNvlinkBwMode` and
`nvmlSystemSetConfComputeKeyRotationThresholdInfo`. Every other declared function is. For
some the call can only fail, natively too: those of external memory and semaphores receive no object, or an invalid one;
those of checkpoints another process, which does not use CUDA; and those of NVML that
would change the state of a GPU no device. The interoperability with graphics is only
tested for its answer to invalid arguments.

### The libraries around CUDA

Not every library of the toolkit is forwarded: some do not need it, others cannot be.

| Library | With GVirtuS |
| --- | --- |
| NVRTC, nvJitLink, nvFatbin, compiler of PTX | the ones of the toolkit, on the client: they need no GPU. For clients without a toolkit, `-DGVIRTUS_REMOTE_COMPILERS=ON` forwards the first two |
| cuFFTW | replaced on the client, over cuFFT. Only the elements of a transform travel, whatever its strides. Strides in *device* memory are refused |
| NVBLAS | replaced on the client, over cuBLASXt. It reads the same configuration, with the same meaning. Small operations go to the BLAS for the CPU, as natively: the limit is about the same, not exactly. An operation that the GPU refuses is computed by the CPU |
| cuSOLVER-Mg, cuBLASXt | forwarded, as the other libraries |
| NVTX | the one of the toolkit: without a profiler it does nothing |
| cuFile (GPUDirect Storage) | the one of the toolkit, in its compatibility mode: files of the *client* are read and written, through host memory |
| CUPTI | replaced by a library that refuses: every function returns `CUPTI_ERROR_VIRTUALIZED_DEVICE_NOT_SUPPORTED`. The profiler of PyTorch then measures the CPU only |
| NCCL | **not supported**. It contains a static copy of the runtime, and stops with an error when it starts. In PyTorch use the `gloo` backend, which passes through host memory |

cuFFTW, NVBLAS and CUPTI have to be replaced because those of the toolkit look for functions
private to the driver. They are tested by `tests/acceptance/ancillary_libraries.cpp`.

## What does not work

### Not possible across a network

| Feature | Behaviour |
| --- | --- |
| OpenGL, EGL, Vulkan, VDPAU interoperability | not supported: the graphics objects are on another machine |
| External memory and semaphores, DMA-BUF | not supported: file descriptors of the local kernel. The nodes of a graph for semaphores are accepted if they are empty |
| Processes of the client in NVML | the GPU is used by a process of the server: where NVML names it, the client reads its own number, so that a program finds itself. The other processes are those of the server, also when they work for other clients |
| Checkpoints of a process (`cuCheckpointProcess*`), memory limits of a control group (NVML) | refused: the process and the group are not on the server. The latter are the only structures left that are refused because they point to other data: the name of the group |
| Direct path of GPUDirect Storage | not possible: cuFile works in its compatibility mode, through host memory |
| Concurrent access to managed memory, access to pageable memory | reported as unavailable, so that programs choose another path |
| Polling shared memory without CUDA calls while a kernel runs | the change is seen when the kernel ends |

`read`, `write`, `pread`, `pwrite`, `readv`, `writev`, `preadv`, `pwritev`, `fread`, `fwrite`,
`send`, `recv`, `sendto`, `recvfrom`, `sendmsg` and `recvmsg` work on managed and pinned memory
(on Linux), and so do the streams of C++. So do `process_vm_readv` and `process_vm_writev` for the memory of
the process that calls them. Other ways to hand such memory to the operating system or to a network
adapter, like `io_uring`, may fail with `EFAULT` while the GPU owns it: use an ordinary buffer.

### MPI

Every kind of buffer can be given to MPI: ordinary, pinned, mapped and managed memory, and addresses of the device if
the MPI accepts them natively. There are limits, because the pages that the GPU shares with the program are protected,
and only the process that owns them can look at them:

| Feature | Behaviour |
| --- | --- |
| Messages read in place by another process (XPMEM, CMA) or by a network adapter that keeps them registered | `gvirtus-run` [turns them off](deployment.md#mpi-and-openmp) for Open MPI and UCX. Without it, a program that gives pinned, mapped or managed memory to MPI can stop with a bus error, or **send an old content without an error** |
| Other implementations of MPI | not tested. Turn off the same paths with their settings, or use ordinary buffers |
| One-sided communication (`MPI_Put`, `MPI_Get`) on a window of pinned or managed memory | not tested, and the same danger: use ordinary memory |
| Addresses of the device given to an MPI that uses UCX, when GVirtuS uses UCX too | the program stops with a segmentation fault if it calls CUDA before `MPI_Init`: both share the library, which was loaded without its part for CUDA. Use the transport `ib` or `tcp`, or `--mca pml ob1` |
| With the transport `ucx`, threads that call CUDA for the first time after the first thread left with `pthread_exit` | the call fails: UCX looks into `/proc/self`, which then is empty. The other transports work |

Addresses of device memory can be given to an MPI built for CUDA. It copies them with functions of CUDA, which reach
the remote GPU. One process of [POT3D](../examples/openacc/README.md) does it with the Open MPI and UCX of HPC-X 2.24.
Several processes of an OpenACC program, and transfers straight between the adapter and the GPU, were not tested. The
MPI must be that of the version of CUDA of the program, or it takes those addresses for memory of the host and the
program crashes, natively too.

### Not possible at this level

| Feature | Behaviour |
| --- | --- |
| CUDA libraries linked statically, in the program or in another library | the client cannot replace them. Link with `-cudart shared`, and use the shared version of cuFFT, cuBLAS, cuSPARSE. Most cases are detected, with a warning |
| `cuGetExportTable`, undocumented functions | not supported. So are `cudaGetDeviceProperties` and the functions of external semaphores in the version of CUDA 11, when client and server use CUDA 12: the headers no longer describe their structures |
| `nvidia-smi` on the client | uses private NVML functions. Programs that use the public NVML interface work |
| Debuggers and profilers (cuda-gdb, Nsight, CUPTI) | run them on the server. Programs that use CUPTI go on without its measures |

### GPUs of several machines

When a server [exposes GPUs of others](deployment.md#gpus-of-several-machines), a program can use all of them as
devices of one computer: each has its memory, streams and kernels, copies go from any to any, and streams can wait for
events of each other. What follows works among the GPUs of one server, and is refused between two, with an error and a
warning.

| Not possible between two servers | Detail |
| --- | --- |
| A kernel that reads the memory of the other GPU | `cudaDeviceCanAccessPeer` answers no, so that programs choose copies. A kernel launched with such an address is not executed; if the address is inside a structure there is only a warning, and the kernel fails if it uses it |
| One library call on several GPUs | `cublasXt`, `cufftXt`, and launches of a kernel on several devices. A plan of cuFFT for one GPU works on any |
| Managed memory | usable by the GPUs of the server where it was allocated, and by the program. So are `__managed__` variables: the code that declares them runs on one server |
| Pinned memory used directly by kernels | by those of one server, the first that needs it. Copies from and to it work with all. A number of eight bytes given to a kernel of another server is refused if it is equal to an address of the block: nothing tells them apart |
| A graph with nodes on both, and memory shared between two processes | the two processes must use the same server |
| Arrays | copies of `cudaArray` from one to the other: pass through ordinary memory |
| `cudaDeviceGetP2PAttribute` for the performance of the link | there is none. The other attributes answer that the access is not supported |
| A device by its PCI address | two machines can have the same one. Use the number or the UUID |

### Supported, with limits

These functions let a library use something of the program: a function, a file, a block
of host memory. The server asks the client, or keeps a copy. What follows differs from
the native execution.

| Feature | Limit |
| --- | --- |
| Host memory in graphs, of the runtime, of the driver and of cuDNN | it is exchanged at each launch, and the program waits for the end of a graph that uses it. Parts that overlap without one containing the other, one of them written by the graph, can be refused at launch |
| Callbacks of the loggers of cuBLAS, cuBLASLt, cuSPARSE and cuDNN | they are called before the function that causes the message returns, as natively, but by another thread of the program. With a listener every call waits for its answer, so programs are slower |
| Log files of the same libraries | written by the client. The message of cuBLASLt and cuSPARSE on the opening of a file names `LoggerSetFile`, also when the program called `LoggerOpenFile` |
| CPU routine of cuBLASXt (`cublasXtSetCpuRoutine`) | only for `gemm`, the only operation the library itself accepts. It receives its part of the matrices without gaps, so the leading dimensions are smaller. Each process can register 16 of them |
| Allocators of nvJPEG written by the user | the library uses the device memory they return. Instead of the pinned memory it uses a block of the server |
| `nvjpegBufferPinnedRetrieve` | gives the content at the time of the call, in the memory of the allocator of the program, or in a copy. To see what a later decoding writes, call it again |
| Results of NPP in host memory | NPP writes them after the function returns, when the stream arrives there. Here the function waits, and they are ready when it returns |
| Decompression by the device (`cuMemBatchDecompressAsync`) from or to host memory | the call waits for the end. The size of the result, optional for the driver, is required. **Never executed**: no GPU we have decompresses, and all that could be compared is the refusal of the driver |
| `cu(da)LibraryGetUnifiedFunction` | forwarded. The address is valid on the server: kernels can use it, the client cannot call it, and a warning says so. All our systems refuse the call, natively too |

A refused call returns the "not supported" code of its library and prints one
warning. If you meet one that your program needs, usually a line in
`tools/wrapper-generator/rules.py` is enough: see [AGENTS.md](../AGENTS.md).

## Versions

| CUDA | Built and tested on |
| --- | --- |
| 12.0 | Ubuntu 24.04, GeForce RTX 4080 SUPER |
| 12.8 | Rocky Linux 8.10, Tesla V100; and RTX PRO 6000 Blackwell |
| 13.2 | Ubuntu 24.04, GeForce RTX 4080 SUPER |
| 13.5 | RTX PRO 6000 Blackwell |

Build client and server from the same sources and with the same version of the
toolkit. When a program brings newer CUDA libraries than the toolkit, as the
packages of PyTorch and TensorFlow do, see
[deployment](deployment.md#pytorch-and-tensorflow).
