# A GPGPU Transparent Virtualization Component for High Performance Computing Clouds #

The GPU Virtualization Service (GVirtuS) presented in this work tries to fill the gap between in-house hosted computing clusters, equipped with GPGPUs devices, and pay-for-use high performance virtual clusters deployed via public or private computing clouds. gVirtuS allows an instanced virtual machine to access GPGPUs in a transparent and hypervisor independent way, with an overhead slightly greater than a real machine/GPGPU setup. The performance of the components of gVirtuS is assessed through a suite of tests in different deployment scenarios, such as providing GPGPU power to cloud computing based HPC clusters and sharing remotely hosted GPGPUs among HPC nodes.

**[Click here to read the official GVirtuS paper.](https://link.springer.com/chapter/10.1007/978-3-642-15277-1_37)**

## What it does today ##

![Architecture](docs/figures/architecture.svg)

* **Unmodified programs**: CUDA applications, PyTorch and TensorFlow run on a GPU that is on another machine.
* **Parallel programs**: pthreads, OpenMP and MPI, also together; see [how to start them](docs/deployment.md#mpi-and-openmp).
* **Large language models**: [Ollama on a remote GPU](examples/ollama/README.md), measured against the processor and the native GPU, on a cluster, on workstations and from a Mac; and [a model of one billion parameters](examples/llm/README.md) trained and run with PyTorch, on one GPU and on several nodes.
* **Scientific applications**: [CUDASW++, LAMMPS, GPU-BLAST, MCX and GROMACS](examples/applications/README.md), with the time, and a check that each result is the native one.
* **OpenACC programs**: [miniWeather and POT3D](examples/openacc/README.md), built with the NVIDIA HPC SDK, the second also with MPI.
* **All the CUDA libraries**: runtime, driver, NVML, cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NPP, nvJPEG. The wrappers are generated from the installed toolkit; tested with CUDA 12.0, 12.8, 13.2 and 13.5. See [what is covered, and what is not](docs/cuda-coverage.md).
* **Everywhere**: cluster nodes, containers and virtual machines without access to the GPU, ARM64 single-board computers, macOS.
* **Sharing**: many clients on one GPU, each isolated in a process of its own.
* **Many GPUs**: a server exposes each of its GPUs, all of them as one, or also [those of other machines](docs/deployment.md#which-gpus-a-client-sees), so that one program uses the GPUs of several nodes without MPI: [measured](examples/multigpu/README.md).
* **TCP, InfiniBand RDMA and UCX**, with parallel and [packed](docs/data-flow.md#packing) transfers and optional [authentication and encryption](docs/security.md).
* **Close to native**: [measured on each system](docs/performance.md), with charts and tables.

**[Read the documentation](docs/README.md)**: architecture, data flow, [communication protocol](docs/protocol.md), deployment, security, performance, evaluation.

## Quick start ##

You need Linux, CMake 3.17, a C++17 compiler, Python 3, and the CUDA toolkit. On Ubuntu:

```bash
sudo apt-get install build-essential cmake git python3 liblog4cplus-dev libssl-dev
```

Build and install, on the machine with the GPU:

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

In another terminal run a program through it. Compile with the shared runtime:

```bash
nvcc -cudart shared program.cu -o program && $GVIRTUS_HOME/bin/gvirtus-run ./program
```

This uses the loopback interface. **Before listening on any other address, enable [security](docs/security.md)**: whoever reaches an unprotected server can run code on it. Then follow the [deployment guide](docs/deployment.md) for remote machines, containers, virtual machines, Raspberry Pi, macOS, PyTorch and TensorFlow.

## How to cite GVirtuS in your scientific papers ##

* Yu, W., Aslanidis, T., Gowda, D. K. T., Luo, X., Chatzopoulos, D., Montella, R., & Kosta, S. (2026, May). [Virtualized GPU Offloading for AI Inference: Enabling Deep Learning Frameworks on GPU-less Devices](https://doi.org/10.1109/icc59461.2026.11587741). In ICC 2026 - IEEE International Conference on Communications (pp. 1-6). IEEE.

* Montella, R., Di Luccio, D., De Vita, C. G., Mellone, G., Lapegna, M., Laccetti, G., Kosta, S., & Giunta, G. (2022, May). [Enabling the CUDA Unified Memory model in Edge, Cloud and HPC offloaded GPU kernels](https://doi.org/10.1109/ccgrid54584.2022.00099). In 2022 22nd IEEE International Symposium on Cluster, Cloud and Internet Computing (CCGrid) (pp. 834-841). IEEE.

* Montella, R., Ferraro, C., Kosta, S., Pelliccia, V., & Giunta, G. (2016, December). [Enabling android-based devices to high-end gpgpus](https://link.springer.com/chapter/10.1007%2F978-3-319-49583-5_9). In International Conference on Algorithms and Architectures for Parallel Processing (pp. 118-125). Springer, Cham.

* Mentone, A., Di Luccio, D., Landolfi, L., Kosta, S., & Montella, R. (2019, October). [CUDA virtualization and remoting for GPGPU based acceleration offloading at the edge](https://link.springer.com/chapter/10.1007/978-3-030-34914-1_39). In International Conference on Internet and Distributed Computing Systems (pp. 414-423). Springer, Cham.

* Montella, R., Giunta, G., Laccetti, G., Lapegna, M., Palmieri, C., Ferraro, C., ... & Nikolopoulos, D. S. (2017). [On the virtualization of CUDA based GPU remoting on ARM and X86 machines in the GVirtuS framework](https://link.springer.com/article/10.1007/s10766-016-0462-1). International Journal of Parallel Programming, 45(5), 1142-1163.

* Montella, R., Kosta, S., Oro, D., Vera, J., Fernández, C., Palmieri, C., ... & Laccetti, G. (2017). [Accelerating Linux and Android applications on low‐power devices through remote GPGPU offloading](https://onlinelibrary.wiley.com/doi/full/10.1002/cpe.4286?casa_token=VY2QbDZY7sMAAAAA%3Ah7KGKoE5jr36xowSzG05MeBFG673wawPA3-YIpeZgmjFFt6H7Rdig4e-dK7mkerI1Ov4r6Uxyk97tqE). Concurrency and Computation: Practice and Experience, 29(24), e4286.

* Montella, R., Giunta, G., & Laccetti, G. (2014). [Virtualizing high-end GPGPUs on ARM clusters for the next generation of high performance cloud computing](https://link.springer.com/content/pdf/10.1007/s10586-013-0341-0.pdf). Cluster computing, 17(1), 139-152.

* Laccetti, G., Montella, R., Palmieri, C., & Pelliccia, V. (2013, September). [The high performance internet of things: using GVirtuS to share high-end GPUs with ARM based cluster computing nodes](https://link.springer.com/chapter/10.1007/978-3-642-55224-3_69). In International Conference on Parallel Processing and Applied Mathematics (pp. 734-744). Springer, Berlin, Heidelberg.

* Montella, R., Coviello, G., Giunta, G., Laccetti, G., Isaila, F., & Blas, J. G. (2011, September). [A general-purpose virtualization service for HPC on cloud computing: an application to GPUs](https://link.springer.com/chapter/10.1007/978-3-642-31464-3_75). In International Conference on Parallel Processing and Applied Mathematics (pp. 740-749). Springer, Berlin, Heidelberg.

* Giunta, G., Montella, R., Agrillo, G., Coviello, G. (2010) [A GPGPU Transparent Virtualization Component for High Performance Computing Clouds](https://link.springer.com/chapter/10.1007/978-3-642-15277-1_37). In: Euro-Par 2010 - Parallel Processing. Euro-Par 2010. Lecture Notes in Computer Science, vol 6271. Springer, Berlin, Heidelberg

## GVirtuS applications ##

* Montella, R., Di Luccio, D., Marcellino, L., Galletti, A., Kosta, S., Giunta, G., & Foster, I. (2019). Workflow-based automatic processing for internet of floating things crowdsourced data. Future Generation Computer Systems, 94, 103-119.

* Montella, R., Marcellino, L., Galletti, A., Di Luccio, D., Kosta, S., Laccetti, G., & Giunta, G. (2018). Marine bathymetry processing through GPGPU virtualization in high performance cloud computing. Concurrency and Computation: Practice and Experience, 30(24), e4895.

* Deyannis, D., Tsirbas, R., Vasiliadis, G., Montella, R., Kosta, S., & Ioannidis, S. (2018, June). Enabling gpu-assisted antivirus protection on android devices through edge offloading. In Proceedings of the 1st International Workshop on Edge Systems, Analytics and Networking (pp. 13-18).

* Montella, R., Marcellino, L., Galletti, A., Di Luccio, D., Kosta, S., Laccetti, G., & Giunta, G. (2018). Marine bathymetry processing through GPGPU virtualization in high performance cloud computing. Concurrency and Computation: Practice and Experience, 30(24), e4895.

* Marcellino, L., Montella, R., Kosta, S., Galletti, A., Di Luccio, D., Santopietro, V., ... & Laccetti, G. (2017, September). Using GPGPU accelerated interpolation algorithms for marine bathymetry processing with on-premises and cloud based computational resources. In International Conference on Parallel Processing and Applied Mathematics (pp. 14-24). Springer, Cham.

* Galletti, A., Marcellino, L., Montella, R., Santopietro, V., & Kosta, S. (2017). A virtualized software based on the NVIDIA cuFFT library for image denoising: performance analysis. Procedia computer science, 113, 496-501.

* Di Lauro, R., Lucarelli, F., & Montella, R. (2012, July). SIaaS-sensing instrument as a service using cloud computing to turn physical instrument into ubiquitous service. In 2012 IEEE 10th International Symposium on Parallel and Distributed Processing with Applications (pp. 861-862). IEEE.

* Di Lauro, R., Giannone, F., Ambrosio, L., & Montella, R. (2012, July). Virtualizing general purpose GPUs for high performance cloud computing: an application to a fluid simulator. In 2012 IEEE 10th International Symposium on Parallel and Distributed Processing with Applications (pp. 863-864). IEEE.
