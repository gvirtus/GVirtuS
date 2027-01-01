# CUDA coverage

The goal is that every documented call of every CUDA library works from a remote
client. This chapter states how close GVirtuS is, and what does not work.

## Interface

Numbers for CUDA 12.8 with cuDNN 9, from the report the generator writes at each
build (`$GVIRTUS_HOME/share/gvirtus/*.coverage.json`). Those of CUDA 12.0, 13.2 and
13.5 are in [data/coverage.csv](data/coverage.csv).

| Library | Exported | Generated | By hand | Undeclared | Restricted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Runtime (`libcudart`) | 435 | 288 | 115 | 32 | 3 |
| Driver (`libcuda`) | 656 | 469 | 142 | 45 | 4 |
| cuBLAS | 742 | 735 | 0 | 7 | 297 |
| cuBLASLt | 177 | 29 | 15 | 133 | 1 |
| cuDNN 9 | 222 | 211 | 7 | 4 | 7 |
| cuFFT | 59 | 46 | 11 | 2 | 0 |
| cuRAND | 27 | 23 | 4 | 0 | 0 |
| cuSOLVER | 910 | 579 | 2 | 329 | 284 |
| cuSOLVER for several GPUs (`libcusolverMg`) | 230 | 19 | 0 | 211 | 0 |
| cuSPARSE | 423 | 423 | 0 | 0 | 232 |
| nvJPEG | 78 | 75 | 3 | 0 | 1 |
| NVML | 376 | 353 | 20 | 3 | 0 |
| NPP (11 libraries) | 13 667 | 12 539 | 1 | 1 127 | 1 162 |
| **Total** | 18 002 | 15 789 | 320 | 1 893 | 1 991 |

*Generated* and *by hand* functions are forwarded. *Undeclared* functions are
exported by the NVIDIA library but absent from the headers GVirtuS reads: private
entry points, and the interoperability with OpenGL, EGL and VDPAU. They exist in the
client library, so that programs load, and print a warning when called.

*Restricted* functions are forwarded too, and are included in the previous columns.
They have a parameter whose extent in **host** memory cannot be derived. They work
with device memory, which is their normal use; given host memory they return "not
supported" and name the parameter.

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

NVRTC, nvJitLink, and cuFFTW run on the client, since they do not need a GPU. For
clients without a toolkit, `-DGVIRTUS_REMOTE_COMPILERS=ON` forwards the first two.

## What does not work

### Not possible across a network

| Feature | Behaviour |
| --- | --- |
| OpenGL, EGL, Vulkan, VDPAU interoperability | not supported: the graphics objects are on another machine |
| External memory and semaphores, DMA-BUF | not supported: file descriptors of the local kernel. The nodes of a graph for semaphores are accepted if they are empty |
| Processes of the client in NVML | the GPU is used by a process of the server: where NVML names it, the client reads its own number, so that a program finds itself. The other processes are those of the server, also when they work for other clients |
| Checkpoints of a process (`cuCheckpointProcess*`), memory limits of a control group (NVML) | refused: the process and the group are not on the server |
| GPUDirect Storage (`cufile`) | not provided |
| Concurrent access to managed memory, access to pageable memory | reported as unavailable, so that programs choose another path |
| Polling shared memory without CUDA calls while a kernel runs | the change is seen when the kernel ends |

`read`, `write`, `pread`, `pwrite`, `fread`, `fwrite`, `send` and `recv` work on
managed and pinned memory (on Linux). Other ways to hand such memory to the operating
system or to a network adapter, like `readv`, `recvmsg`, `io_uring` or an RDMA-capable
MPI, may fail with `EFAULT` while the GPU owns it: use an ordinary buffer.

### Not possible at this level

| Feature | Behaviour |
| --- | --- |
| CUDA libraries linked statically | the client cannot replace them. Link with `-cudart shared`, and use the shared version of cuFFT, cuBLAS, cuSPARSE. Most cases are detected, with a warning |
| `cuGetExportTable`, undocumented functions | not supported |
| `nvidia-smi` on the client | uses private NVML functions. Programs that use the public NVML interface work |
| Debuggers and profilers (cuda-gdb, Nsight, CUPTI) | run them on the server |

### Not done yet

| Feature | Behaviour |
| --- | --- |
| Pageable host memory in graphs of the *driver* interface, captured or not | refused; use pinned or device memory |
| Graph nodes for batches of copies (after CUDA 13.2), added one by one or met by the callback of `cu(da)StreamBeginRecaptureToGraph` | refused |
| `cu(da)LibraryGetUnifiedFunction` | refused |
| Decompression by the device (`cuMemBatchDecompressAsync`) from or to host memory | refused; it works with device memory |
| Callbacks for the CPU part of cuBLASXt; allocators of nvJPEG written by the user | refused |
| Log callbacks and log files of cuBLAS and cuSPARSE; `cudnnGetCallback` | refused |
| `nvjpegBufferPinnedRetrieve` | refused: the address is in the memory of the server. Images decoded to device memory are not affected |
| Results of NPP in host memory, where NPP documents device memory | refused; it works natively only on systems where the GPU can read host memory |
| Other structures that contain pointers to further host arrays | refused |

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
