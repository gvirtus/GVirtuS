# Deployment

*The server owns the GPUs and runs `gvirtus-backend`; everything else is a client. What changes from a cluster to a
laptop is the network between the two, and the software around the program. This chapter goes through the scenarios,
and states for each what is particular to it. It assumes an [installation](installation-manual.md), and the notions of
the [user manual](user-manual.md).*

![Clients in cluster nodes, virtual machines, containers, single-board computers and workstations, sharing the GPUs of a server](figures/scenarios.svg)

| Scenario | Why | What to read |
| --- | --- | --- |
| **Cluster nodes without a GPU** | accelerators are few, and idle when they belong to one node | [Remote nodes](#remote-nodes), [GPUs](#which-gpus-a-client-sees), [MPI](#mpi-and-openmp) |
| **Virtual machines and containers** | no passthrough, no licences, no privileges | [Containers](#containers), [Virtual machines](#virtual-machines) |
| **The edge** | boards that could never host a GPU | [Single-board computers](#raspberry-pi-and-other-single-board-computers) |
| **Workstations** | a laptop, also a Mac, that develops on a remote GPU | [macOS](#macos) |
| **Artificial intelligence** | training and inference where the GPU is not | [PyTorch and TensorFlow](#pytorch-and-tensorflow), [Ollama](#ollama) |

## Remote nodes

On a cluster, prefer InfiniBand RDMA to TCP over the same adapter: the round trip is
less than half. `authenticate` is adequate if the network is trusted. With RDMA the
server also opens one ephemeral port for each client with several threads or with large copies,
and so does UCX; with TCP only the configured port is used.

| Network | Transport |
| --- | --- |
| InfiniBand | `ib`: the shortest round trip |
| RoCE, several adapters, or an installation where UCX is already tuned | `ucx` |
| anything else | `tcp` |

## Which GPUs a client sees

`CUDA_VISIBLE_DEVICES` in the environment of a server selects its GPUs. Without anything else, clients see them as local
devices 0, 1, …. The key `devices` of an endpoint, next to `endpoint` and `plugins`, says more:

| Key | Meaning |
| --- | --- |
| `expose` | `"each"`: every GPU is a device. `"bond"`: they are all one device, and each client process gets the GPU with fewest processes at that moment; if they are equal, the next one in turn |
| `gpus` | which: a list of numbers, as `CUDA_VISIBLE_DEVICES` of the server orders them, or of UUIDs. All, if missing. `[]`: none of this machine |
| `remote` | the GPUs of [other servers](#gpus-of-several-machines) |

```json
"endpoint": { "suite": "tcp/ip", "protocol": "tcp", "server_address": "10.0.0.1", "port": "9999" },
"devices": { "expose": "bond", "gpus": [0, 1] },
```

**A bond shares processes out, not the work of one.** A program of one process on a bond of four GPUs uses one of
them, and is as fast as on one. What becomes faster is many programs, or a parallel program with a process for each
GPU, none of which has to choose: each sees device 0. A program that divides its work among devices by itself needs
`each`. Memory can be shared between processes (`cudaIpcGetMemHandle`) as natively, if their GPUs are in the same
machine.

A server can have several endpoints, for example one of each kind on two ports. They count the processes together.

### GPUs of several machines

A server can expose, with its GPUs or in their place, those of other machines where a server runs. A program on a node
without a GPU then sees them all as devices of one computer, and needs neither MPI nor changes. Here a server
offers eight devices: four of its own, and four of the machine 10.0.0.2.

```json
"endpoint": { "suite": "infiniband-rdma", "protocol": "ib", "server_address": "10.0.0.1", "port": "9999" },
"devices": {
  "expose": "each",
  "remote": [ { "server_address": "10.0.0.2", "port": "9999", "gpus": 4 } ]
}
```

| Key of `remote` | Meaning |
| --- | --- |
| `server_address`, `port` | the other server, as **the client** reaches it |
| `gpus` | how many devices that server exposes there, or which of them: `[0, 2]`. It is written, not asked, so that the numbers of the devices do not depend on which server started first |
| `suite`, `protocol` | as in an endpoint. If missing, those of this one |

Devices are numbered from those of this machine, then server by server. The other servers need no change. With
`bond`, the GPUs of all the machines are one device, and the processes are shared out among the machines.

* **The client talks to each server directly.** The first only says who the others are, so a remote GPU is as fast as if
  the client had been configured for it, and the first machine is not a bottleneck.
* **All servers need the same security settings**, with the same key: the client uses its own for all of them.
* **Copies between two GPUs of different machines** pass through the client, which receives and sends at the same time.
* If one of the servers ends, calls for its GPUs return an error.
* At most 31 other servers. Theirs are not followed: what a server lists is what its clients see.

What a program cannot do across machines is in [CUDA coverage](cuda-coverage.md#gpus-of-several-machines). Measures
with up to five GPUs of three machines, and the scripts to repeat them, are in [the
example](../examples/multigpu/README.md).

## MPI and OpenMP

OpenMP and pthreads need nothing: every thread can use the GPU. With MPI, put `gvirtus-run` between `mpirun` and the
program, so that each process has it:

```bash
mpirun -n 4 --bind-to none $GVIRTUS_HOME/bin/gvirtus-run -b gpu-server:9999 ./my_hybrid_program
```

Each process has a session of its own on the server, so the processes of one program can be on different computers and
share GPUs, or choose different ones with `cudaSetDevice`. With more than one GPU server, let one of them
[expose the GPUs of the others](#gpus-of-several-machines), and nothing changes for the program; or give each process
its own `GVIRTUS_BACKEND`, for example from `OMPI_COMM_WORLD_RANK` in a script.

* **Binding.** `mpirun` binds each process to one core if there are few of them: then all the OpenMP threads share it,
  natively too. Use `--bind-to none`, or `--map-by slot:PE=8` for eight threads. The number of
  [lanes](data-flow.md#parallel-copies) is at most half of the processors that the process may use; with many
  processes on a computer, `GVIRTUS_LANES=0` or `1` leaves them to the program.
* **Levels.** If several threads call MPI, ask for `MPI_THREAD_MULTIPLE` and look at what `MPI_Init_thread` provides.
* **Messages.** `gvirtus-run` sets these variables, unless they exist, so that MPI copies the messages instead of
  letting others read them in place: [the reason](cuda-coverage.md#mpi). The `--mca` options of `mpirun` have the
  precedence. With `LD_LIBRARY_PATH` alone, set them yourself.

| Variable | Value | Effect |
| --- | --- | --- |
| `UCX_RNDV_THRESH` | `inf` | UCX copies the messages of any size |
| `UCX_RCACHE_ENABLE` | `n` | UCX does not keep memory registered with the adapter |
| `OMPI_MCA_btl` | `^uct,openib,ofi` | Open MPI without its UCX layer: TCP between computers, instead of RDMA |
| `OMPI_MCA_smsc`, `OMPI_MCA_btl_vader_single_copy_mechanism` | `^xpmem,cma,knem`; `none` | Open MPI 5 and 4: messages between processes of a computer go through shared memory |

They make large messages of MPI slower; GVirtuS itself does not use them. A program that gives MPI only ordinary memory
can set them back, for example `UCX_RNDV_THRESH=auto`. So can one that gives it only addresses of the device:
[POT3D](../examples/openacc/README.md) then takes 2.5 s in place of 7.2.

## Multiplexing

Nothing has to be configured: each client gets a process on the server, and the
driver shares the GPU among them. The capture shows a GPU used at the same time by
two instances of PyTorch and by a container.

![nvidia-smi on the server, with three gvirtus-backend processes](figures/multiplexing.svg)

The memory of the GPU is not partitioned; clients that need it all, such as
TensorFlow with its default settings, should be told to grow on demand
(`TF_FORCE_GPU_ALLOW_GROWTH=true`).

## Containers

The container needs the client libraries and a route to the server; no `--gpus`, no
device, no NVIDIA runtime. With the server on the same host, listening on the
address of the bridge, with security enabled:

```bash
docker run --rm -v $GVIRTUS_HOME:$GVIRTUS_HOME:ro -v /etc/gvirtus:/etc/gvirtus:ro -e GVIRTUS_BACKEND=172.17.0.1:9999 my-image $GVIRTUS_HOME/bin/gvirtus-run ./my_cuda_program
```

The image must have `libssl3` if security is used. The client needs no other library than those of C and C++:
`liblog4cplus` is for the server only. The key must belong to the user inside the container.

## Virtual machines

A QEMU/KVM guest needs neither PCI passthrough nor vGPU licences. Install the client
in the guest and point it to the host. With the user-mode network of QEMU the host is
`10.0.2.2`, and even a server on the loopback interface can be reached:

```bash
gvirtus-run -b 10.0.2.2:9999 ./my_cuda_program
```

With a bridged network use the address of the host, and enable security.

## Raspberry Pi and other single-board computers

The board needs a 64-bit system and the client only: how to build it is in the
[installation manual](installation-manual.md#single-board-computers-and-other-arm64-clients).

There are two ways to have a program for the board:

* cross-compile it with `nvcc -target-dir aarch64-linux -cudart shared` on a machine
  with the toolkit for ARM64 (not tested);
* write the host part in C and load the kernels as PTX, compiled anywhere: only a C
  compiler is needed. `tests/acceptance/frontend_only/portable_client.c` is a
  complete example, with cuBLAS and cuFFT.

Over Wi-Fi or gigabit Ethernet the link is the limit: 0.11 GB/s. Send little, compute
much. Use `encrypt`: the cipher adapts to processors without AES instructions.

> Tested on ARM64 in a Debian 12 container, the base of Raspberry Pi OS, with a
> remote server. No physical board was available.

## macOS

CUDA has not supported macOS since 2019, but a Mac can be a client. The build is
[that of any client](installation-manual.md#macos). A convenient and safe path to a server that
listens on loopback is an SSH tunnel:

```bash
ssh -N -L 9999:127.0.0.1:9999 user@gpu-server
```

## PyTorch and TensorFlow

The official packages run unmodified:

```bash
gvirtus-run -b gpu-server:9999 python train.py
```

They bring their own CUDA libraries, often newer than the toolkit on the server.
Three rules avoid surprises:

1. **The server must have libraries at least as new as the client's.** List the
   directories of the same packages in `cuda_libraries`, for example
   `…/site-packages/nvidia/cudnn/lib`, `…/nvidia/cublas/lib`.
2. **The major version must agree**: a build for CUDA 12 needs a GVirtuS built for
   CUDA 12.
3. **If the package uses functions newer than the toolkit**, point
   `GVIRTUS_DRIVER_INCLUDE` to newer `cuda.h` and `nvml.h` when building. TensorFlow
   2.22 with CUDA 12.0 requires it.

The GPU must be one the package supports. Recent cuDNN has no kernels for Volta, for
example, natively as well as remotely.

## OpenACC and MPI

Programs compiled by `nvfortran`, `nvc` or `nvc++` of the NVIDIA HPC SDK run without changes: their runtime,
`libaccdevice.so`, opens the driver by name and finds that of the client. It must be the shared one, as it is by
default. With MPI, `gvirtus-run` goes [after `mpirun`](#mpi-and-openmp):

```bash
mpirun -n 1 $GVIRTUS_HOME/bin/gvirtus-run ./program
```

On a client without a GPU do not use the `mpirun` in `comm_libs/mpi/bin` of the SDK: it chooses the version of CUDA by
the GPU that it finds, and without one takes the latest. Call that of `comm_libs/12.9/hpcx/*/ompi/bin`, or of your
version, with `OPAL_PREFIX` set to the directory above `bin`. Otherwise a program that gives device memory to MPI ends
with a segmentation fault in `libucp`. The [example](../examples/openacc/README.md) does this, and has the measures.

## Ollama

Ollama brings its CUDA libraries in `lib/ollama/cuda_v12`. Name that directory in `cuda_libraries` on the server, and
start the service through GVirtuS:

```bash
OLLAMA_LLM_LIBRARY=cuda_v12 LLAMA_ARG_BACKEND_SAMPLING=1 gvirtus-run -b gpu-server:9999 ollama serve
```

The second variable lets the GPU choose the tokens: otherwise half a megabyte of scores travels for each token. The
[example](../examples/ollama/README.md) has the scripts, a container for a Mac, and the measures.

Symptoms of problems, and their causes, are in the [user manual](user-manual.md#when-something-is-wrong).
