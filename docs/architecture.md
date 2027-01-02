# Architecture

*GVirtuS separates a program from its accelerator at the level of the CUDA interface. This chapter motivates that
choice, presents the parts of the system and their responsibilities, and discusses the decisions that follow from two
requirements: that the program is not modified, and that its output is the native one. How the parts cooperate during
a call is the subject of [Data flow](data-flow.md).*

## The problem

A GPU is attached to one machine and is driven by software that assumes to run on that machine. Clusters, clouds and
edge devices break the assumption: the program may live in a virtual machine or a container without access to the
device, on a node that has no GPU, or on a single-board computer that could never host one.

GVirtuS separates the *program* from the *device* at the level of the application programming interface. The program
calls CUDA as usual; the calls are executed by another process, on the machine that owns the GPU. Nothing is changed
in the program, in the hypervisor, or in the driver.

## Why the API is the right place to cut

Between a program and a GPU there are several layers, and each boundary between two of them is a place where the two
halves of the system could be separated. The choice determines what must cross the distance, and who can use the
result.

![Four layers, from the framework to the device, with what would cross each boundary and its consequence](figures/levels.svg)

| Level | What crosses the boundary | Consequence |
| --- | --- | --- |
| Framework (tensors) | operations of one framework | every framework needs its own support |
| **API (GVirtuS)** | **documented calls of public libraries** | **portable, any distance, sharing for free** |
| Driver (`ioctl`) | private, undocumented structures | breaks at each driver release |
| Device (PCI passthrough) | registers, DMA | one guest for each GPU, same machine only |

Lower boundaries are narrow but private, and tie the two halves to one machine. Higher ones are convenient, but serve
one community at a time. The CUDA interface lies between: it is documented, versioned and stable, and every framework
rests on it. Its cost is its size. The CUDA libraries export about 18 000 functions in version 12.8, and GVirtuS does
not write them by hand: see [Generated wrappers](#generated-wrappers).

## Components

The system is a *split driver*, as it has been [since 2009](project.md#history): a front-end in the process of the
program, a back-end next to the GPU, and a communicator that hides the distance. The figure follows a call from the
top left, down to the network, and up again on the side of the server.

![Architecture: the client libraries encode the calls of the program, a session on the server executes them on the NVIDIA libraries](figures/architecture.svg)

**Client libraries.** For each CUDA library there is a replacement with the same
file name, the same exported functions, and the same symbol versions
(`libcudart.so.12`, `libcublas.so.12`, `libcuda.so.1`, `libnvidia-ml.so.1`, …). The
dynamic linker loads them in place of the originals. They need neither a GPU nor
the NVIDIA driver, and they also build on ARM64 and macOS.

**Frontend core** (`src/frontend`). It is shared by all the client libraries and
holds what the client must know: which addresses belong to the device, which host
memory the GPU can access, in which order the threads issued their work. It
encodes arguments and decodes results.

**Communicator** (`src/communicators`). It moves bytes and knows nothing of CUDA.
TCP, InfiniBand RDMA and UCX are available; [authentication and encryption](security.md)
are a layer on top of each. What they carry is described in
[The communication protocol](protocol.md).

**Listener and sessions** (`src/backend`). The server forks a process for every
client process. All the threads of the client reach the same process, each with a
connection and a thread of its own, because CUDA objects belong to a process and
are shared by its threads. OpenMP, pthreads and MPI need nothing else: see
[threads](data-flow.md#threads-and-processes). The session is the unit of isolation: a client that
crashes, leaks or corrupts its device memory loses only its own context. Several
sessions on the same GPU are what makes *multiplexing*: the driver schedules them
exactly as it schedules several local programs.

**Devices** (`src/backend/Devices.cpp`). Each GPU of the server can be a device of the client, or all of them can be
one, and then each new session gets the least used. A server can also [expose the GPUs of
others](deployment.md#gpus-of-several-machines). The client then has a session with each: `src/frontend/Servers.cpp`
decides where a call goes, from its arguments.

![A client with a session on each of three servers, the first of which told it about the others](figures/servers.svg)

**Backend plugins.** They decode each call and execute it on the original library.

## Generated wrappers

![The generator reads headers, exported symbols, rules and hand-written files, and writes both sides of each library](figures/generator.svg)

When the project is configured, `tools/wrapper-generator/generate.py` reads the
headers of the *installed* toolkit and the symbols exported by its libraries, and
writes both sides of every function. The same sources therefore support all the
CUDA versions they were tested with, from 12.0 to 13.5, and follow new functions
without being edited.

A C declaration says that a parameter is a `float *`; it does not say whether it is
an input or an output, nor how many elements it has. Three sources fill the gap:

1. *Types and conventions*: `const`, opaque handles, `size_t *` results.
2. *Rules* (`rules.py`): the extent of host arrays as a function of the other
   parameters, for example `spitch * (height - 1) + width`. Those of the arrays that the
   reference wants in device memory, and a program may have in its own, are tables in
   `extents.py`: one line describes, say, `A` for all the types of a routine. Images of
   NPP are derived there from the name of the function, which gives channels and layout.
   Objects of cuSPARSE, which keep the addresses of their arrays, are in `sparse.py`.
3. *Run-time knowledge*: the client knows every device allocation, so the same
   `double *` can be forwarded as an address or as content.

When the extent of a *host* array still is unknown, the call is **refused with a
warning**. A wrong guess would produce wrong numbers silently, which is worse than
an error. These functions are called *restricted* in the
[coverage report](cuda-coverage.md).

What a declaration cannot express is written by hand in
`plugins/generated/overrides`: kernel registration and launch, task graphs, shared
memory, callbacks, arrays, large copies.

## Design decisions

The decisions are listed with their reasons, because most of them look arbitrary without. They answer five questions.

### Isolation and deployment

A server serves clients that do not know each other. The process, which the operating system already isolates, is
therefore the unit of everything that can fail or must be released.

| Decision | Reason |
| --- | --- |
| One server process for each client process | isolation, exact CUDA semantics, no state to clean after a crash |
| Loopback and no security by default | nothing is exposed until the administrator chooses to |
| A bond chooses a GPU for a process, not for a call | the objects and the memory of a program live in one GPU: to move them between two calls would cost more than it gains, and would not be what CUDA does |

### Latency

A round trip costs more than most CUDA calls. What can be sent without waiting is, and what is already known is not
asked.

| Decision | Reason |
| --- | --- |
| Launches, asynchronous copies and most library calls have no reply | the round trip dominates remote execution; see [data flow](data-flow.md) |
| Errors of these calls are reported by the next call that waits | CUDA itself reports asynchronous errors this way |
| The client remembers what cannot have changed: attributes of devices and of ordinary blocks, the stack of contexts | programs ask again before each kernel or message. An answer belongs to the block, which has a number of its own, not to the address, which the driver gives again; it goes with the context |
| The client keeps the answers that only its own calls can change | frameworks ask the same questions around every launch, and each would cost a round trip |
| Large copies use several connections, and are packed between two computers | one processor core is slower than a fast network, and arrays of numbers waste bits: see [parallel copies](data-flow.md#parallel-copies) |

### Addresses

A pointer does not say on which side it lives. These decisions make the question answerable, and always with the same
answer.

| Decision | Reason |
| --- | --- |
| Managed memory has the same address on both sides | kernels can follow pointers stored in it |
| The client says which addresses it uses, and the server keeps device memory away from them | an address tells on which side the memory is only if it belongs to one side: see [data flow](data-flow.md#device-memory) |
| Pinned memory has the same address for the device, if the server has nothing there | a number given to a kernel can look like such an address: if nothing has to be replaced, [none is by mistake](data-flow.md). With several servers, one has the block, and the calls that give this address to the device go to it |
| A call goes to the server of its arguments | a stream, an event or an address says where it lives, also when another device is selected, as CUDA allows. If two arguments live on different servers the call is refused |
| GPUs of other machines are reached by the client, not through the first server | no byte crosses two machines, and the first is not a bottleneck. The servers need not know each other |

### Memory of the program used by the GPU

The kernels run where the memory of the program is not. Each way in which CUDA lets them use it needs a copy, whose
life is that of the use.

| Decision | Reason |
| --- | --- |
| An unknown extent is an error | correctness before coverage |
| An array in host memory that a kernel needs is copied to the device for one call | kernels of the server cannot reach the client. The call waits for them, so that nothing keeps the address of the copy |
| The arrays of a cuSPARSE object in host memory have a copy on the device as long as the object, or a graph that uses it, lives | the library keeps their addresses, and uses them in later calls. The copy is updated before each call that uses the object, and read back after those that write it. The states of a dropout descriptor of cuDNN are treated in the same way |
| The size of a tensor in host memory is asked to the library, when it is needed | the formats of descriptors are private, and change with the version |
| Host memory used by a graph has a copy on the server | a graph is recorded once and launched many times: the copy is updated before each launch, and read back after it |

### Coexistence with the program

The client lives in a process that belongs to somebody else, and must leave no trace in its threads, signals and end.

| Decision | Reason |
| --- | --- |
| What the client keeps for a thread is released after the destructors of the program | a program may call CUDA there, and from functions given to `atexit()` |
| The threads of the client take no signals, and use all the processors of the process | signals are for the program; OpenMP and MPI bind the thread that starts ours to one core |
| The client has no library that starts threads of its own, such as one for logs | a child made by `fork()` has one thread: at its end it would wait for the others for ever |
| Functions of the program run in a thread of the client | the server cannot call them; it waits for the end of those that the stream must wait for. Listeners of the log of the driver are told later than they would be natively; those of the libraries before the call returns. When the server needs an answer, as from an allocator, or when a graph is captured again and a node has changed, it waits for it, and gives up if the client is gone |

## Source layout

| Path | Content |
| --- | --- |
| `include/gvirtus`, `src/frontend`, `src/backend`, `src/communicators` | the core |
| `plugins/generated` | build of the wrappers, and hand-written parts |
| `plugins/cudart`, `plugins/cublas`, … | the previous hand-written plugins (`-DGVIRTUS_PLUGIN_SET=legacy`) |
| `tools/wrapper-generator` | generator and rules |
| `tools/gvirtus-run` | launcher for programs, PyTorch and TensorFlow included |
| `tests/acceptance`, `tests/benchmarks` | checks against native execution, measures |
| `examples` | [applications](../examples/applications/README.md), [Ollama](../examples/ollama/README.md), a [language model in PyTorch](../examples/llm/README.md), [several GPUs](../examples/multigpu/README.md) and [OpenACC](../examples/openacc/README.md), with their scripts and measures |
| `docs` | these chapters, the scripts that draw their figures, and the [videos](videos/README.md) |

Where to begin a change is in the [development manual](development-manual.md).
