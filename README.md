<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logos/gvirtus-logo-dark.svg">
    <img alt="GVirtuS" src="docs/logos/gvirtus-logo-light.svg" width="520">
  </picture>
</p>

<p align="center"><b>Run unmodified CUDA programs on a GPU that is somewhere else.</b></p>

<p align="center">
  <a href="https://github.com/gvirtus/GVirtuS/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/gvirtus/GVirtuS/actions/workflows/ci.yml/badge.svg?branch=development"></a>
  <a href="LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/badge/license-Apache%202.0-8CC152"></a>
  <a href="https://doi.org/10.1007/978-3-642-15277-1_37"><img alt="Euro-Par 2010" src="https://img.shields.io/badge/paper-Euro--Par%202010-141813"></a>
</p>

<p align="center">
  <a href="docs/getting-started.md">Getting started</a> ·
  <a href="docs/features.md">Features</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/performance.md">Performance</a> ·
  <a href="docs/videos/gvirtus-explained.mp4">Video, 5 minutes</a> ·
  <a href="#cite-gvirtus">Cite</a>
</p>

A GPU belongs to one machine. The programs that need it often run in another: a cluster node without accelerators, a
virtual machine, a container, a single-board computer, a laptop. **GVirtuS**, the *GPU Virtualization Service*,
separates the two. Client libraries take the place of those of CUDA, and send each call to a server next to the GPU,
which executes it on the original libraries. The program is neither changed nor recompiled, and its output is the
native one.

[![Opening of the video: a program here, a GPU
there](docs/videos/gvirtus-explained.png)](docs/videos/gvirtus-explained.mp4)

## What it does

* **Unmodified programs**: CUDA applications, PyTorch, TensorFlow, [OpenACC](examples/openacc/README.md), and language
  models with [Ollama](examples/ollama/README.md).
* **All the CUDA libraries**: runtime, driver, NVML, cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NPP, nvJPEG.
  The wrappers are generated from the installed toolkit, and were tested with CUDA 12.0, 12.8, 13.2 and 13.5. See
  [what is covered, and what is not](docs/cuda-coverage.md).
* **Everywhere**: cluster nodes, containers and virtual machines without access to the GPU, ARM64 single-board
  computers, macOS.
* **Parallel programs**: pthreads, OpenMP and MPI, also together; see [how to start
  them](docs/deployment.md#mpi-and-openmp).
* **Sharing**: many clients on one GPU, each isolated in a process of its own.
* **Many GPUs**: a server exposes each of its GPUs, all of them as one, or also [those of other
  machines](docs/deployment.md#which-gpus-a-client-sees), so that a program without MPI uses them as if they were in
  one computer.
* **TCP, InfiniBand RDMA and UCX**, with parallel and [packed](docs/data-flow.md#packing) transfers, and optional
  [authentication and encryption](docs/security.md).

## How it works

![Architecture: the client libraries encode the calls of the program, a session on the server executes them on the NVIDIA libraries](docs/figures/architecture.svg)

Most calls of a CUDA program only submit work, and travel without waiting for an answer. Those whose answer matters
wait for it, and what the client already knows is not asked at all. Memory shared by program and GPU is kept coherent
by the page protection of the client. Large copies overlap the network with the bus, on several connections. The
argument is developed in [Architecture](docs/architecture.md) and [Data flow](docs/data-flow.md).

## How fast it is

Computation runs at the native speed, because the kernels are the same on the same GPU. What is added is the distance:
5 µs for a call that waits on InfiniBand, 123 µs on gigabit Ethernet. Whole applications, with a Tesla V100 in another
node:

![Bars: time of whole applications on a remote GPU, as multiples of the native time](docs/figures/applications.svg)

Values below 1 come from the host memory and from the faster node of the client, not from the GPU: [how to read
them](examples/applications/README.md#how-to-read-them). On gigabit Ethernet programs that move much data become many
times slower. Every measure, with its conditions, is in [Performance](docs/performance.md); whether the results are
right, in [Evaluation](docs/evaluation.md).

## Quick start

On the machine with the GPU you need Linux, CMake 3.17, a C++17 compiler, Python 3, and the CUDA toolkit. On Ubuntu:

```bash
sudo apt-get install build-essential cmake git python3 liblog4cplus-dev libssl-dev
```

Build and install:

```bash
git clone https://github.com/gvirtus/GVirtuS.git && cd GVirtuS
```

```bash
export GVIRTUS_HOME=$HOME/GVirtuS-install && cmake -S . -B build && cmake --build build -j 8 && cmake --install build
```

Start the server:

```bash
$GVIRTUS_HOME/bin/gvirtus-backend $GVIRTUS_HOME/etc/properties.json
```

In another terminal, compile a program with the shared runtime and run it through the server:

```bash
nvcc -cudart shared program.cu -o program && $GVIRTUS_HOME/bin/gvirtus-run ./program
```

This uses the loopback interface. **Before listening on any other address, enable [security](docs/security.md)**:
whoever reaches an unprotected server can run code on it. Then move the client to another machine:

![Terminal on a Mac: portable_client runs on the remote GeForce RTX 4080 SUPER, all checks passed](docs/figures/mac.svg)

## Documentation

| To use it | To understand it | To judge it | To change it |
| --- | --- | --- | --- |
| [Getting started](docs/getting-started.md) | [Architecture](docs/architecture.md) | [Evaluation](docs/evaluation.md) | [Development manual](docs/development-manual.md) |
| [Installation manual](docs/installation-manual.md) | [Data flow](docs/data-flow.md) | [Performance](docs/performance.md) | [CI/CD](docs/development/ci-cd.md) |
| [User manual](docs/user-manual.md) | [Protocol](docs/protocol.md) | [Evaluation manual](docs/evaluation-manual.md) | [AGENTS.md](AGENTS.md) |
| [Deployment](docs/deployment.md) | [Security](docs/security.md), [coverage](docs/cuda-coverage.md) | [Examples](docs/README.md#judge) | [Videos](docs/videos/README.md), [logos](docs/logos/README.md) |

## The project

GVirtuS was born in 2009 at the University of Naples "Parthenope", to give GPUs to the virtual machines of scientific
clouds. It was extended to ARM clusters, Android devices and the edge, also within the European project RAPID, and now
carries modern CUDA with every library. History, authors, contributors and the institutions involved are in [The
project](docs/project.md).

## Cite GVirtuS

The paper that introduced it:

> Giunta, G., Montella, R., Agrillo, G., Coviello, G. (2010). [A GPGPU Transparent Virtualization Component for High
Performance > Computing Clouds](https://doi.org/10.1007/978-3-642-15277-1_37). In: Euro-Par 2010 – Parallel
Processing. Lecture Notes in Computer > Science, vol. 6271. Springer, Berlin, Heidelberg.

The most recent one, on deep learning:

> Yu, W., Aslanidis, T., Gowda, D. K. T., Luo, X., Chatzopoulos, D., Montella, R., & Kosta, S. (2026). [Virtualized
GPU Offloading for AI > Inference: Enabling Deep Learning Frameworks on GPU-less
Devices](https://doi.org/10.1109/icc59461.2026.11587741). In ICC 2026 – IEEE > International Conference on
Communications (pp. 1–6). IEEE.

All the publications, on the system and on its applications, are in [The project](docs/project.md#publications).

## Licence

[Apache License 2.0](LICENSE).
