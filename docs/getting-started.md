# Getting started

*This chapter takes a reader who has never used GVirtuS from the sources to a first remote kernel. It deliberately
follows a single path, client and server on one Linux machine with a GPU, because the step from there to two machines
is a change of address. The reasons for each step are in the [installation](installation-manual.md) and
[user](user-manual.md) manuals.*

## What is about to happen

A CUDA program does not speak to the GPU. It calls functions of shared libraries, and these speak to the driver.
GVirtuS takes the place of those libraries: the program is loaded with others that have the same names, and that send
each call to a server. The server makes the call on the original libraries, and returns the result. The program is not
recompiled, and is not aware of the difference.

![Architecture: the client libraries encode the calls of the program, a session on the server executes them on the NVIDIA libraries](figures/architecture.svg)

Two processes are therefore needed: `gvirtus-backend`, the server, where the GPU is, and the program, started by
`gvirtus-run`, anywhere else.

## 1. Requirements

| | Server | Client |
| --- | --- | --- |
| System | Linux | Linux on x86-64 or ARM64, macOS |
| GPU and NVIDIA driver | yes | no |
| CUDA toolkit | to build | not installed; a build for another architecture needs [a copy of its headers](installation-manual.md#two-kinds-of-build) |
| To build | CMake 3.17, a C++17 compiler, Python 3, log4cplus, OpenSSL | the same, or a copy of the installation of the server |

On Ubuntu:

```bash
sudo apt-get install build-essential cmake git python3 liblog4cplus-dev libssl-dev
```

## 2. Build and install

```bash
git clone https://github.com/gvirtus/GVirtuS.git && cd GVirtuS
```

```bash
export GVIRTUS_HOME=$HOME/GVirtuS-install && cmake -S . -B build && cmake --build build -j 8 && cmake --install build
```

The second command reads the headers of the installed toolkit, writes the two sides of each CUDA function, compiles
them, and installs server and client in `$GVIRTUS_HOME`.

## 3. Start the server

```bash
$GVIRTUS_HOME/bin/gvirtus-backend $GVIRTUS_HOME/etc/properties.json
```

With the configuration just installed it listens on `127.0.0.1:9999`, which no other machine can reach.

## 4. Run a program

In another terminal, compile any CUDA program with the *shared* runtime. A runtime inside the executable could not be
replaced:

```bash
nvcc -cudart shared program.cu -o program
```

Run it natively, then through GVirtuS:

```bash
./program
```

```bash
$GVIRTUS_HOME/bin/gvirtus-run ./program
```

The output must be the same. That sentence is the definition of correctness of the whole project, and the subject of
its [evaluation](evaluation.md).

To see that the server was involved, ask for the statistics of the client:

```bash
GVIRTUS_DUMP_STATS=1 $GVIRTUS_HOME/bin/gvirtus-run ./program
```

## 5. Move the client away

Nothing changes in the program. Two things change around it:

1. the server listens on an address that the client can reach: `server_address` in `properties.json`;
2. the connections are protected, because **whoever reaches an unprotected server can run code on it**. Create a key,
   copy it to the client, and name it in the configuration of both sides, as [Security](security.md#configuration)
   explains.

Then the client names the server:

```bash
gvirtus-run -b gpu-server:9999 ./program
```

The recording below is a Mac, for which CUDA does not exist any more, that computes on a remote GeForce RTX 4080 SUPER
through an SSH tunnel:

![Terminal on a Mac: portable_client runs on the remote GeForce RTX 4080 SUPER, all checks passed](figures/mac.svg)

## If it does not work

The most frequent cause is that no server answers. The client then says so, and the program receives an ordinary CUDA
error, here 999. This recording comes from a container without a GPU, without the toolkit, and with no server running:

![Terminal: no NVIDIA device exists, and the connection to the server is refused](figures/noserver.svg)

Other symptoms and their causes are in the [user manual](user-manual.md#when-something-is-wrong).

## Where to go next

| You want to | Read |
| --- | --- |
| install on a cluster, a board or a Mac | [Installation manual](installation-manual.md) |
| choose GPUs, transports and protections, and use PyTorch, TensorFlow, MPI or Ollama | [User manual](user-manual.md), [Deployment](deployment.md) |
| know whether your program is supported | [Features](features.md), [CUDA coverage](cuda-coverage.md) |
| know what it will cost | [Performance](performance.md) |
| understand how it works | [Architecture](architecture.md), then [Data flow](data-flow.md) |
