# Installation manual

*An installation of GVirtuS has two sides that must agree: a server next to the GPU, and clients that may have a
different processor, a different operating system, and no CUDA at all. This chapter explains how one tree of sources
produces both, what each build needs, and how to verify the outcome before a program depends on it.*

## Two kinds of build

The functions of GVirtuS are not written for one version of CUDA: they are generated from the toolkit found at
configuration time ([why](architecture.md#generated-wrappers)). A *complete build* therefore needs the toolkit,
although not a GPU. A *client-only build* needs just what the generator reads, the headers and the lists of exported
symbols, which a complete build has already extracted.

![The complete build gives server and clients; its headers and lists of symbols are the input of the client-only build](figures/installation.svg)

| | Complete build | Client-only build |
| --- | --- | --- |
| Where | Linux with the CUDA toolkit | Linux on x86-64 or ARM64, macOS |
| Result | server, and clients of the same architecture | clients |
| CUDA | headers and libraries | a copy of the headers, and the lists of symbols |
| Option | none | `GVIRTUS_FRONTEND_ONLY=ON`, the default on macOS |

Client and server must come **from the same sources and the same major version of the toolkit**. The session opens
with a check of the version of the [protocol](protocol.md#versions), and refuses a stranger.

## Complete build

Install the tools, here on Ubuntu:

```bash
sudo apt-get install build-essential cmake git python3 liblog4cplus-dev libssl-dev
```

```bash
export GVIRTUS_HOME=/opt/gvirtus && cmake -S . -B build -DGVIRTUS_CUDA_ROOT=/usr/local/cuda && cmake --build build -j 8 && cmake --install build
```

The result contains both sides and can be copied to the clients that have the same
architecture. The build directory remembers `GVIRTUS_HOME`: later builds, and the
configurations they start by themselves, install there even without the variable.
Without it the first time, the default is `$HOME/GVirtuS`.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `GVIRTUS_CUDA_ROOT` | `CUDA_HOME`, or where `nvcc` is | toolkit to support |
| `GVIRTUS_CUDNN_ROOT` | | cuDNN, when it is outside the toolkit |
| `GVIRTUS_DRIVER_INCLUDE` | | directory of a `cuda.h` newer than the toolkit; see [PyTorch and TensorFlow](deployment.md#pytorch-and-tensorflow) |
| `GVIRTUS_ENABLE_RDMA` | `OFF` | InfiniBand; needs `rdma-core` development files |
| `GVIRTUS_ENABLE_UCX`, `UCX_ROOT` | `OFF` | UCX, tested with 1.23, for InfiniBand, RoCE and shared memory; where it is installed |
| `GVIRTUS_SECURITY` | `AUTO` | authentication and encryption; needs OpenSSL 1.1.1 |
| `GVIRTUS_FRONTEND_ONLY` | `OFF`, `ON` on macOS | client side only |
| `GVIRTUS_CUDA_INCLUDE`, `GVIRTUS_CUDA_EXPORTS` | | headers and symbol lists, for a client without toolkit |
| `GVIRTUS_REMOTE_COMPILERS` | `OFF` | also forward NVRTC and nvJitLink |
| `GVIRTUS_BUILD_TESTS` | `OFF` | unit tests |
| `GVIRTUS_BUILD_CUDA_PLUGINS` | `ON` | `OFF` builds the core alone, to run the unit tests on a machine without CUDA |

### What is installed

| Path under `$GVIRTUS_HOME` | Content | Needed by |
| --- | --- | --- |
| `bin/gvirtus-backend` | the server | server |
| `bin/gvirtus-run` | the launcher of programs | client |
| `lib/frontend` | the libraries that take the place of those of NVIDIA, with the same names | client |
| `lib` | core, transports, security, and the plugins of the server | both |
| `etc/properties.json` | configuration, valid for both sides | both |
| `share/gvirtus` | for each library, the list of symbols and the [coverage report](cuda-coverage.md) | client-only builds |
| `include` | headers | developers |

## Optional transports

TCP is always built. The other two are options because they need the development files of the network:

```bash
cmake -S . -B build -DGVIRTUS_ENABLE_RDMA=ON -DGVIRTUS_ENABLE_UCX=ON -DUCX_ROOT=/opt/ucx
```

Both sides need the transport that they use. Which one to prefer is discussed in
[Deployment](deployment.md#remote-nodes).

## Single-board computers and other ARM64 clients

A 64-bit system is required, because CUDA structures have a different layout in
32-bit programs. The board needs only the client, built from three things copied from
the server: these sources, the `include` directory of the toolkit, and the symbol
lists in `$GVIRTUS_HOME/share/gvirtus`.

```bash
cmake -S . -B build -DGVIRTUS_FRONTEND_ONLY=ON -DGVIRTUS_CUDA_INCLUDE=$HOME/cuda-include -DGVIRTUS_CUDA_EXPORTS=$HOME/exports && cmake --build build -j 4 && cmake --install build
```

How to obtain a program for the board is explained in
[Deployment](deployment.md#raspberry-pi-and-other-single-board-computers).

## macOS

The command is the same. CMake builds the client only, because the server relies on facilities of Linux. CUDA has not
supported macOS since 2019, hence nothing of NVIDIA is installed: the copy of the headers and of the lists of symbols
is enough.

## Containers

The simplest way is to mount an installation of the host, as in [Deployment](deployment.md#containers). To put it in
an image instead, [the container of Ollama](../examples/ollama/container/Dockerfile) is a complete example: a
client-only build on Ubuntu, for x86-64 and ARM64.

## Verify the installation

Three checks, from the most local to the most complete.

1. **The core**, without a GPU and without CUDA. The unit tests cover transports, security, packing, shared memory and
   threads:

   ```bash
   cmake -S . -B build-tests -DGVIRTUS_BUILD_TESTS=ON -DGVIRTUS_BUILD_CUDA_PLUGINS=OFF && cmake --build build-tests -j 8 && ctest --test-dir build-tests --output-on-failure
   ```

   ![Terminal: the ten tests that macOS can run, all passed](figures/tests.svg)

   Linux also runs those of the server, which macOS cannot build.

2. **The client libraries** are those that the program loads. Each line must name `$GVIRTUS_HOME`:

   ```bash
   LD_LIBRARY_PATH=$GVIRTUS_HOME/lib/frontend:$GVIRTUS_HOME/lib ldd ./my_cuda_program | grep -E 'libcu|libnv'
   ```

3. **The whole path**, with a program whose native output is known: see [Getting
   started](getting-started.md#4-run-a-program).
   [`portable_client.c`](../tests/acceptance/frontend_only/portable_client.c) serves where there is no toolkit: it
   checks a kernel, cuBLAS, cuFFT, and pinned and managed memory against the processor.

## Update and remove

Stop the servers, build again in the same directory, install, and do the same for the clients: two versions of the
protocol do not talk to each other. To remove GVirtuS delete `$GVIRTUS_HOME`, as nothing is written elsewhere, except
the key that you may have created in `/etc/gvirtus`.
