# CUDA coverage

The goal is that every documented call of every CUDA library works from a remote
client. This chapter states how close GVirtuS is, and what does not work.

## Interface

Numbers for CUDA 12.8 with cuDNN 9, from the report the generator writes at each
build (`$GVIRTUS_HOME/share/gvirtus/*.coverage.json`). Those of CUDA 12.0 and 13.2
are in [data/coverage.csv](data/coverage.csv).

| Library | Exported | Generated | By hand | Undeclared | Restricted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Runtime (`libcudart`) | 435 | 301 | 102 | 32 | 18 |
| Driver (`libcuda`) | 656 | 531 | 80 | 45 | 45 |
| cuBLAS | 742 | 735 | 0 | 7 | 306 |
| cuBLASLt | 177 | 29 | 15 | 133 | 1 |
| cuDNN 9 | 222 | 211 | 7 | 4 | 6 |
| cuFFT | 59 | 46 | 10 | 3 | 0 |
| cuRAND | 27 | 23 | 4 | 0 | 0 |
| cuSOLVER | 910 | 581 | 0 | 329 | 288 |
| cuSPARSE | 423 | 423 | 0 | 0 | 232 |
| nvJPEG | 78 | 75 | 3 | 0 | 0 |
| NVML | 376 | 373 | 0 | 3 | 7 |
| NPP (11 libraries) | 13 667 | 12 539 | 1 | 1 127 | 728 |
| **Total** | 17 772 | 15 867 | 222 | 1 683 | 1 631 |

*Generated* and *by hand* functions are forwarded. *Undeclared* functions are
exported by the NVIDIA library but absent from the headers GVirtuS reads: private
entry points, and the interoperability with OpenGL, EGL and VDPAU. They exist in the
client library, so that programs load, and print a warning when called.

*Restricted* functions are forwarded too, and are included in the previous columns.
They have a parameter whose extent in **host** memory cannot be derived. They work
with device memory, which is their normal use; given host memory they return "not
supported" and name the parameter.

**Being forwarded is not the same as being tested.** The functions exercised are
those used by the CUDA samples, by PyTorch, and by TensorFlow; see the
[evaluation](evaluation.md). A large part of NPP, cuSOLVER and cuSPARSE has only been
compiled.

NVRTC, nvJitLink, and cuFFTW run on the client, since they do not need a GPU. For
clients without a toolkit, `-DGVIRTUS_REMOTE_COMPILERS=ON` forwards the first two.

## What does not work

### Not possible across a network

| Feature | Behaviour |
| --- | --- |
| OpenGL, EGL, Vulkan, VDPAU interoperability | not supported: the graphics objects are on another machine |
| External memory and semaphores, DMA-BUF | not supported: file descriptors of the local kernel |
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
| Host, external semaphore, and memory operation nodes in *driver* graphs | refused; the runtime interface supports host nodes |
| Pageable host memory in driver graphs | refused; use pinned or device memory |
| `cu(da)LibraryGetUnifiedFunction`, `cuLogsRegisterCallback` | refused |
| Callbacks for the CPU part of cuBLASXt; allocators of nvJPEG written by the user | refused |
| Extraction of factors to host memory in cuSolverRf, and its batched host setup | refused |
| Structures that contain pointers to further host arrays (some NVML functions, among others) | refused |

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
