# Deployment

![Clients in cluster nodes, virtual machines, containers, single-board computers and workstations, sharing the GPUs of a server](figures/scenarios.svg)

The server owns the GPUs and runs `gvirtus-backend`. Everything else is a client:
the scenarios differ only in the network between the two.

## Build

On a machine with the CUDA toolkit:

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

| Option | Default | Meaning |
| --- | --- | --- |
| `GVIRTUS_CUDA_ROOT` | `CUDA_HOME`, or where `nvcc` is | toolkit to support |
| `GVIRTUS_CUDNN_ROOT` | | cuDNN, when it is outside the toolkit |
| `GVIRTUS_DRIVER_INCLUDE` | | directory of a `cuda.h` newer than the toolkit; see [below](#pytorch-and-tensorflow) |
| `GVIRTUS_ENABLE_RDMA` | `OFF` | InfiniBand; needs `rdma-core` development files |
| `GVIRTUS_ENABLE_UCX`, `UCX_ROOT` | `OFF` | UCX, tested with 1.23, for InfiniBand, RoCE and shared memory; where it is installed |
| `GVIRTUS_SECURITY` | `AUTO` | authentication and encryption; needs OpenSSL 1.1.1 |
| `GVIRTUS_FRONTEND_ONLY` | `OFF`, `ON` on macOS | client side only |
| `GVIRTUS_CUDA_INCLUDE`, `GVIRTUS_CUDA_EXPORTS` | | headers and symbol lists, for a client without toolkit |
| `GVIRTUS_REMOTE_COMPILERS` | `OFF` | also forward NVRTC and nvJitLink |
| `GVIRTUS_BUILD_TESTS` | `OFF` | unit tests |

## Configure

`$GVIRTUS_HOME/etc/properties.json` has the same format on both sides:

```json
{
  "communicator": [{
    "endpoint": { "suite": "tcp/ip", "protocol": "tcp",
                  "server_address": "10.0.0.5", "port": "9999" },
    "plugins": [ "cudart", "cuda", "cublas" ]
  }],
  "cuda_libraries": [],
  "security": { "mode": "encrypt", "psk_file": "/etc/gvirtus/psk" }
}
```

| Key | Meaning |
| --- | --- |
| `suite`, `protocol` | `tcp/ip`, `tcp`; `infiniband-rdma`, `ib`; or `ucx`, `ucx` |
| `server_address`, `port` | where the server listens and the client connects. For InfiniBand, the IP address of the InfiniBand interface |
| `plugins` | libraries loaded by the server; keep the installed list unless you want fewer |
| `cuda_libraries` | server: directories of CUDA libraries to use in place of the toolkit's |
| `security` | see [security](security.md). Do not listen outside the loopback interface without it |

| Variable | Meaning |
| --- | --- |
| `GVIRTUS_HOME` | installation directory |
| `GVIRTUS_CONFIG` | configuration file of the client |
| `GVIRTUS_BACKEND` | `host:port`, in place of the address in the file |
| `GVIRTUS_LOGLEVEL` | 0 (everything) to 60000 (nothing); 10000 is debug |
| `GVIRTUS_LANES` | connections for a [large copy](data-flow.md#parallel-copies), at most 16; 0: none of them. If it is set they open at the first such copy; otherwise, with RDMA and without encryption, [after 512 MiB](performance.md#the-first-large-copy) |
| `GVIRTUS_PACK` | `0`: large copies are never [packed](data-flow.md#packing); `1`: also between programs of one computer |
| `GVIRTUS_DUMP_STATS` | `1`: at the end, requests, bytes and seconds on the standard error |
| `UCX_TLS`, `UCX_NET_DEVICES`, … | the settings of UCX, if it is used: which paths and adapters it may choose |
| `GVIRTUS_SYNCHRONOUS` | `1`: every call waits, so that an error is reported by the call that caused it |

## Run

On the server:

```bash
$GVIRTUS_HOME/bin/gvirtus-backend $GVIRTUS_HOME/etc/properties.json
```

On the client:

```bash
$GVIRTUS_HOME/bin/gvirtus-run -b gpu-server:9999 ./my_cuda_program
```

`gvirtus-run` puts the client libraries before those of NVIDIA, and before the C library. For many programs
`LD_LIBRARY_PATH=$GVIRTUS_HOME/lib/frontend:$GVIRTUS_HOME/lib` is enough, but not for those that

* record library paths, as PyTorch does;
* use [MPI](#mpi-and-openmp), which needs other variables too;
* block signals or install handlers for them, with a C library older than 2.34:
  [the reason](data-flow.md#threads-and-processes).

Compile with the shared runtime, since a static one cannot be replaced:

```bash
nvcc -cudart shared program.cu -o program
```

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

**A bond shares processes out, not the work of one.** A program of one process on a bond of four GPUs uses one of them, and is
as fast as on one. What becomes faster is many programs, or a parallel program with a process for each GPU, none of which
has to choose: each sees device 0. A program that divides its work among devices by itself needs `each`. Memory can be
shared between processes (`cudaIpcGetMemHandle`) as natively, if their GPUs are in the same machine.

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

What a program cannot do across machines is in [CUDA coverage](cuda-coverage.md#gpus-of-several-machines). Measures with up to
five GPUs of three machines, and the scripts to repeat them, are in [the example](../examples/multigpu/README.md).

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

A 64-bit system is required, because CUDA structures have a different layout in
32-bit programs. The board needs only the client, built from three things copied from
the server: these sources, the `include` directory of the toolkit, and the symbol
lists in `$GVIRTUS_HOME/share/gvirtus`.

```bash
cmake -S . -B build -DGVIRTUS_FRONTEND_ONLY=ON -DGVIRTUS_CUDA_INCLUDE=$HOME/cuda-include -DGVIRTUS_CUDA_EXPORTS=$HOME/exports && cmake --build build -j 4 && cmake --install build
```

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

CUDA has not supported macOS since 2019, but a Mac can be a client. The build is the
one of the single-board computers. A convenient and safe path to a server that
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

Programs compiled by `nvfortran`, `nvc` or `nvc++` of the NVIDIA HPC SDK run without changes: their runtime, `libaccdevice.so`,
opens the driver by name and finds that of the client. It must be the shared one, as it is by default. With MPI, `gvirtus-run` goes [after `mpirun`](#mpi-and-openmp):

```bash
mpirun -n 1 $GVIRTUS_HOME/bin/gvirtus-run ./program
```

On a client without a GPU do not use the `mpirun` in `comm_libs/mpi/bin` of the SDK: it chooses the version of CUDA by the
GPU that it finds, and without one takes the latest. Call that of `comm_libs/12.9/hpcx/*/ompi/bin`, or of your version, with
`OPAL_PREFIX` set to the directory above `bin`. Otherwise a program that gives device memory to MPI ends with a segmentation fault in
`libucp`. The [example](../examples/openacc/README.md) does this, and has the measures.

## Ollama

Ollama brings its CUDA libraries in `lib/ollama/cuda_v12`. Name that directory in `cuda_libraries` on the server, and
start the service through GVirtuS:

```bash
OLLAMA_LLM_LIBRARY=cuda_v12 LLAMA_ARG_BACKEND_SAMPLING=1 gvirtus-run -b gpu-server:9999 ollama serve
```

The second variable lets the GPU choose the tokens: otherwise half a megabyte of scores travels for each token. The
[example](../examples/ollama/README.md) has the scripts, a container for a Mac, and the measures.

## When something is wrong

| Symptom | Cause |
| --- | --- |
| a program with MPI stops with a bus error, or its results are wrong, with pinned or managed memory | MPI reads the messages in place: start it with `gvirtus-run`, and see [MPI and OpenMP](#mpi-and-openmp) |
| `no answer from the backend` | server not running, address, firewall |
| `the peer is not authenticated`, handshake errors | different `mode` or key: the log of the server tells |
| `of another version`, `not a GVirtuS client` | client and server are of different versions: install the same |
| `the server has device memory only at addresses that this process uses` | the allocation failed, because its address would be ambiguous. Update the server: one installed before this protection has the same version of the protocol, and [ignores the request](protocol.md#addresses-of-the-client) without a message |
| `the session of this program has ended on the server` | the process of the session ended, and the content of device memory with it: start the program again, and see the log of the server |
| `not supported by the backend` | different versions of GVirtuS, or a library missing from `plugins` |
| a warning that names a function and a parameter | see [what does not work](cuda-coverage.md#what-does-not-work) |
| the program uses the local GPU, or finds none | CUDA linked statically: check with `ldd` |
| `connection closed in the middle of a message` | the process of the session has ended: look for `session crashed` in the log of the server |
| an error reported by an unrelated call | asynchronous error; repeat with `GVIRTUS_SYNCHRONOUS=1` |

The report of a crash is in the log of the server, also if the log level hides the rest:

```text
GVirtuS backend: session crashed in gvirtusLaunchKernel: SIGSEGV at address 0x1230, code 1, process 4242, thread 4250
```

It names the last call of the thread, which may already have ended; the signal, with the address if the processor
raised it, or the process that sent it; and then the functions that were being executed. If the cause is an exception
that nothing caught, a line before this one has its text. The other sessions go on.
