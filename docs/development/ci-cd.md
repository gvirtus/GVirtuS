# CI/CD

*What can be verified on any computer is verified at each push; what needs a GPU is verified by hand, with programs
that compare with native execution. This chapter lists both, and keeps them distinct. How to use the second is in the
[evaluation manual](../evaluation-manual.md).*

GVirtuS uses focused GitHub Actions workflows rather than treating all build
configurations as equivalent.

## Continuous integration

`ci.yml` runs for pull requests and pushes to `master` and `development`. It configures the CPU-only, TCP-only build
with CUDA plugins and RDMA disabled, then builds and runs the tests of the TCP communicator, of its security layer
(when OpenSSL is present), of the arguments of a request, malformed ones included, of the functions that the server
asks the client to run, of the coherence of shared memory, of parallel copies, with broken and slow connections, of
their packing, of the GPUs that a server exposes, of what the client keeps for threads that end or are cancelled, of
the libraries that the client needs, and of the sessions of the server, strangers included, with GCC and Clang in
Debug and Release modes. It also rejects whitespace errors in changed lines.

`nightly.yml` runs the same hardware-independent regression under AddressSanitizer
and UndefinedBehaviorSanitizer. It can also be started manually.

`paper.yml` keeps the PDF of the [paper](../GVirtuS_Middleware_and_Applications/README.md) equal to its sources. It runs
when a push to `development` changes the LaTeX project or the measurements. If the PDF in the push was not made from them,
it makes it and commits it.

These jobs do not constitute CUDA, UCX, InfiniBand, RDMA, or GPUDirect
integration coverage. Those configurations require separately labelled
self-hosted runners with the applicable hardware and drivers.

## Checks that need a GPU

They are run by hand before a release, natively and through GVirtuS, and compare the
two outputs. See [Evaluation](../evaluation.md) for the last results.

| Script | Checks |
| --- | --- |
| `tests/acceptance/cuda_samples.py` | the samples of the CUDA toolkit |
| `tests/acceptance/pytorch_programs.py` | twelve PyTorch programs |
| `tests/acceptance/tensorflow_programs.py` | seven TensorFlow programs |
| `tests/acceptance/api/functions.py` | every function of the runtime, the driver, NVML, cuFFT, cuRAND, NPP, cuBLAS, cuDNN, cuSOLVER, cuSPARSE and nvJPEG, one at a time. `--memory pinned` and `pageable` put the arrays for the kernels in memory of the program |
| `tests/acceptance/process_numbers.py` | a program finds itself among the processes that NVML lists |
| `tests/acceptance/graph_host_memory.cpp` | graphs that read and write host memory, captured and built, through both interfaces |
| `tests/acceptance/sparse_host_memory.cpp` | a solver with all its arrays in host memory, changed by the program between two uses of the same cuSPARSE objects |
| `tests/acceptance/cudnn_host_memory.cpp` | fused operations, graphs and captured functions of cuDNN with every array in host memory |
| `tests/acceptance/captured_host_memory.cpp` | functions of cuBLAS, cuBLASLt, cuSPARSE, cuSOLVER and NPP on a captured stream, with every array in host memory |
| `tests/acceptance/registered_heap.cpp` | registered blocks that share pages with the rest of the heap, which the program uses in the meantime |
| `tests/acceptance/host_callbacks.cpp` | functions, files and memory of the program that libraries use: loggers, CPU routines, allocators, results of NPP |
| `tests/acceptance/shared_memory_io.cu` | files and sockets on memory shared with the GPU |
| `tests/acceptance/unified_memory.cu` | managed, pinned and registered memory used in turn by the program, by its threads, by kernels and by libraries |
| `tests/acceptance/ancillary_libraries.cpp` | compilers, linkers, cuFFTW, cuSOLVER-Mg, NVTX, cuFile and, with `-DWITH_NVBLAS`, NVBLAS |
| `tests/acceptance/frontend_only/portable_client.c` | clients without toolkit: ARM64, macOS |
| `tests/acceptance/device_reset.cpp` | large copies before and after the program releases all that it had on the GPU |
| `tests/acceptance/kernel_numbers.cu` | numbers given to kernels that are equal to addresses of pinned memory, and such addresses, one by one, packed by the program and in structures; copies to and from that memory, seen at once |
| `tests/acceptance/remembered_answers.cpp` | what the client answers by itself: attributes of devices and addresses, stack and flags of contexts, each asked again after what may change it |
| `tests/acceptance/concurrent_copies.cu` | copies of every size by several threads at once, each with its content verified |
| `tests/acceptance/posix_threads.cu` | threads that end, are cancelled, block signals, install handlers, or use CUDA in destructors and after the first thread |
| `tests/acceptance/openmp_threads.cu` | teams, nested teams and tasks of OpenMP, each thread with a stream; memory used by threads and kernels in turn |
| `tests/acceptance/mpi_openmp.cu` | processes of MPI with OpenMP threads that exchange borders in every kind of memory, compared with a loop on the processor |
| `tests/acceptance/mapped_copies.cpp` | copies of the driver without a direction, on pinned memory that the device has used, as MPI makes them |
| `tests/acceptance/protocol_faults.py` | the same program while processes are killed or stopped, strangers connect, one connection is cut, the network disappears, and client and server have the same addresses |
| [`examples/multigpu`](../../examples/multigpu/README.md) | `bench.sh features`: what programs do with one GPU and several, with and without MPI, for each way to expose the GPUs, those of other machines included |
| `tests/benchmarks/overhead.cu` | latency, bandwidth, a computation |
| `tests/benchmarks/first_copy.cpp` | the first large copies of a process, which open the lanes |

## Continuous delivery

`release.yml` runs on tags beginning with `v`. It first executes the CPU/TCP
release validation, then creates a source archive and SHA-256 checksum and
publishes them to the corresponding GitHub release. A manual run validates and
uploads workflow artifacts but does not publish a GitHub release.

Creating a tag does not certify CUDA integration. A stable release should only
be tagged after the required CUDA-capable validation has been completed and
recorded separately.

Dependabot checks GitHub Actions dependencies weekly.
