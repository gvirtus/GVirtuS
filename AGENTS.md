# AGENTS.md

Guidance for those who change this repository, coding agents in particular. The
design is in [docs/](docs/README.md); here is what you need to work safely.

## What this is

CUDA calls of an unmodified program are encoded by client libraries, sent to a
server, and executed there on the real libraries. Correctness means: **the output is
the one of the native execution.** Speed comes second, coverage third.

## Map

| Path | Content |
| --- | --- |
| `src/frontend`, `include/gvirtus/frontend` | client: `Call` encodes, `AddressSpace` tells device from host memory and keeps shared memory coherent, `Frontend` owns connections |
| `src/backend`, `include/gvirtus/backend` | server: `Backend` listens, `Session` serves one client process, `Arguments` decodes |
| `src/communicators` | TCP, RDMA, UCX, security (TLS 1.3) |
| `include/gvirtus/backend/Devices.h`, `src/backend/Devices.cpp` | which GPUs a client sees: each, one bond, or those of other servers |
| `include/gvirtus/frontend/Servers.h` | with several servers: the one where a call goes, decided from its arguments |
| `src/frontend/Lanes.h`, `include/gvirtus/backend/Transfer.h` | large copies on several connections: client and server side |
| `include/gvirtus/communicators/Pack.h` | lossless packing of the parts of large copies |
| `examples/applications` | CUDASW++, LAMMPS, GPU-BLAST, MCX, GROMACS, AutoDock-GPU, WaComM++ and hashcat: how to build them, measure them and check their results |
| `examples/multigpu` | front-ends without a GPU, back-ends with several, MPI or not: features and scaling |
| `examples/openacc` | miniWeather and POT3D, written with OpenACC: how to build them, run them and check their results |
| `examples/ollama` | language models with Ollama on the processor, on a native GPU and through GVirtuS: scripts, measures, charts |
| `examples/llm` | a language model of one billion parameters in PyTorch, trained and run natively and through GVirtuS |
| `include/gvirtus/common/Wire.h`, `Session.h` | message format and session handshake, described in `docs/protocol.md` |
| `include/gvirtus/common/ClientFunctions.h` | functions of the program that the server asks the client to run |
| `include/gvirtus/frontend/Caches.h` | answers that the client keeps: state of the primary contexts, math mode of cuBLAS |
| `include/gvirtus/frontend/Threads.h` | what the client keeps for each thread, and the threads of its own |
| `include/gvirtus/common/HostPlaces.h` | memory of the server at the addresses of the client, for pinned memory |
| `include/gvirtus/frontend/GraphMemory.h` | host memory used by graphs: exchanged at each launch |
| `include/gvirtus/frontend/SparseObjects.h` | arrays in host memory that an object keeps (cuSPARSE, dropout of cuDNN): a copy on the device as long as the object |
| `tools/wrapper-generator/generate.py`, `rules.py`, `extents.py`, `sparse.py` | writes both sides of each CUDA function; `extents.py`: size of the arrays for the kernels, and of images; `sparse.py`: objects that keep arrays |
| `plugins/generated/overrides` | what cannot be generated. `<library>_client.h`: what the generated client calls, such as the size of a tensor; `cudnn_frontend_graphs.cpp`: graphs of cuDNN. `cufftw.cpp`, `nvblas.cpp`: libraries that exist on the client only |
| `docs/GVirtuS_Middleware_and_Applications` | LaTeX project of the paper, whose PDF is beside it. `measurements.py` takes the numbers from the data of `examples` and `docs`, `build.py` makes the PDF |
| `docs/videos/source` | text, music and scenes of the videos: measured numbers only, as in the documentation |
| `plugins/<library>` | old hand-written plugins, `-DGVIRTUS_PLUGIN_SET=legacy`: do not extend |

## Build and test

Without a GPU, on Linux or macOS:

```bash
cmake -S . -B build -DGVIRTUS_BUILD_TESTS=ON -DGVIRTUS_BUILD_CUDA_PLUGINS=OFF && cmake --build build -j 8 && ctest --test-dir build --output-on-failure
```

With the toolkit, but not necessarily a GPU, build everything: the wrappers are
compiled against the real headers, which finds most mistakes in the rules.

```bash
GVIRTUS_HOME=$PWD/install cmake -S . -B build-cuda -DGVIRTUS_CUDA_ROOT=/usr/local/cuda && cmake --build build-cuda -j 8 && cmake --install build-cuda
```

With a GPU, compare with native execution. A change to the core, the generator or the
overrides is not finished until these pass:

* `tests/acceptance/cuda_samples.py` with the samples of the installed toolkit;
* `tests/acceptance/pytorch_programs.py` and `tensorflow_programs.py`: `--save` a
  native reference, then `--compare` through `gvirtus-run`;
* `tests/acceptance/api/functions.py`, which calls each function of the runtime
  (`cudart`), the driver (`cuda`), NVML and the other libraries, if you touched their
  rules or the encoding of arguments. A new function, except of NPP, usually needs a
  sequence in `sequences.py`, or in `cudart.flows` and `cuda.flows`. Never let a test
  change the state of a GPU through NVML, or checkpoint a process;
* `graph_host_memory.cpp`, `host_callbacks.cpp`, `sparse_host_memory.cpp`,
  `cudnn_host_memory.cpp` and `captured_host_memory.cpp` of `tests/acceptance`, if you touched graphs, functions of the
  program that the server runs, host memory, or the objects of cuSPARSE and cuDNN: the output
  must be the native one;
* `device_reset.cpp`, if you touched the copies of the server, or what releases a context;
* `kernel_numbers.cu`, if you touched pinned memory, the parameters of a launch, or which calls wait: the output must be
  the native one;
* `remembered_answers.cpp`, if you touched `Caches`, or what allocates, releases or selects a context or a block: the
  output must be the native one;
* `unified_memory.cu`, if you touched `AddressSpace`, `HostMemory`, `Call` or `SystemCalls`, several
  times: it looks for races between threads; and `registered_heap.cpp`. `ancillary_libraries.cpp`, if you touched cuFFTW, NVBLAS
  or what the libraries of the toolkit call;
* `posix_threads.cu`, `openmp_threads.cu` (also with `OMP_PROC_BIND=close`), `mpi_openmp.cu` with several processes
  and threads, on one and two computers, and `mapped_copies.cpp`, if you touched `Threads`, `Frontend`, `Call`,
  `AddressSpace`, `SystemCalls`, `HostMemory` or `gvirtus-run`;
* `protocol_faults.py`, on each transport you can, if you touched `Frontend`, `Lanes`, `Transfer`, `Session` or a
  communicator; its test `vanished`, with TCP and with UCX, runs alone and takes three minutes;
* `examples/multigpu/scripts/bench.sh features`, if you touched `Devices` or `Servers`, or how a call finds its server: with
  GPUs of several machines too;
* `tests/benchmarks/overhead.cu`, if performance may change, and `first_copy.cpp`, if the lanes or their ring changed: a
  benchmark that repeats its copies does not see what the first one costs.

Report what you ran and what you did not. "It compiles" is not a test result.

## To add or fix a function

1. Find it in `$GVIRTUS_HOME/share/gvirtus/<library>.coverage.json`. If it is
   *restricted*, the report names the parameters whose extent is unknown.
2. Add a rule to `rules.py`, or to `extents.py` if the reference wants the array in device
   memory, or to `sparse.py` if an object keeps it: function regex, parameter regex,
   action. The first match wins. Check the size in the reference of the library; **never
   guess it.** Then test with `functions.py run --memory pinned` and, where the GPU reaches
   all the memory of the host, `pageable`. A function reported as not deterministic deserves
   a look: it must give different results natively.
3. If a declaration and a size are not enough (callbacks, structures with pointers,
   state on the client) write an override: `OVERRIDE(...)` in
   `<library>_frontend.cpp`, and a routine in `<library>_backend.cpp`. The generator
   skips overridden functions.
4. Do not edit generated files: they are in the build directory.

## Rules that are easy to break

* **Both sides follow the same order** of arguments. Changing `Call` means changing
  `Arguments`; changing the format means increasing `kSessionVersion`, and updating
  [docs/protocol.md](docs/protocol.md).
* **`Post` is for calls whose result nobody needs now.** A call that returns a value,
  or whose failure the program handles at once, must use `Invoke`.
* **What the server allocates dies with the context.** A function that releases one must be in the list of `Session.cpp`
  that changes the generation of the blocks: `cudaThreadExit` does it too. And it must call `caches::ForgetContexts`.
* **A benchmark with constant content measures packing, not the network.** Use random bytes, or real data, and say which.
* **A block of the ring is free only when the GPU has finished with it**, also after an asynchronous copy, and the
  lanes write into the free ones as soon as `Transfer::Begin` is called.
* **A wait must end.** A new one needs an answer to: what if the other side is dead? Do not rely on a library to end its
  requests when a connection closes: UCX never ends that of a message cut in half. Nor on `PeerClosed()` for a TCP
  connection that nobody reads: its end is behind the data, and does not arrive while the buffers are full. Nor on the
  probes of UCX over TCP. And a limit must not end a wait for a peer that is only busy, as `TCP_USER_TIMEOUT` does.
* **An answer kept by the client must be forgotten by every call that can change it.** Add that call to the rules next
  to those that use `caches::Forget`. After `fork()` nothing that was kept is valid.
* **With several servers, a call has one.** It is that of its arguments (`servers::Scope`, and the tables of the generator), or of
  the selected device. An object that outlives a call must not keep the server of its thread: see `Call::Leave`. A new kind of
  handle needs an entry in the tables, or its calls go to the wrong machine. An override does by itself what the tables do for the
  generated functions: `Call::Device` for the number of a device, `servers::Pushed` and the like for the context. What needs two
  servers is refused.
* **Order is global in a process.** Do not send requests around `Frontend`: the order
  numbers would have holes, and the server would wait for ever.
* **The thread that runs functions for the server is one.** While it runs a function,
  the server cannot ask for another (`client_functions::Run` returns no answer).
* **Host memory may be protected.** Before the kernel, or a library not instrumented,
  touches managed or pinned memory of the program, go through `ManagedMemory`. A
  system call on a protected page fails with `EFAULT`; it does not fault. The usual
  ones are replaced in `SystemCalls.cpp`; the client itself must not use those names
  while it holds an order number (deadlock), hence `syscall` in the communicator and in the log.
* **A transport touches the memory of the program only by copying it.** Protected pages cannot be
  registered with an adapter. Libraries such as UCX have threads of their own, which call `read` and
  the like: these go through `SystemCalls.cpp`, and must not wait for a lock held during a
  transfer (`Extents` in `AddressSpace.cpp`).
* **A page may hold the data of `malloc`.** Protect only pages that belong entirely to a block: otherwise `free`
  faults with its lock taken, and the handler waits for ever.
* **No `std::filesystem` in the client.** Programs bring a C++ library of their own, where its classes may have
  another layout and the same names.
* **An address is of the client or of the device, never of both.** The driver places device memory near what its process
  uses: nothing may call CUDA in a session before `gvirtusAddresses`, and no allocator may return an address of the client.
* **A number may look like an address.** Never replace a value because it lies in a block: pinned memory has the same address on
  both sides (`common/HostPlaces.h`), so that nothing needs to be replaced. The server maps there only what it reserved, or what is free.
* **A page becomes accessible only when its content is complete.** Otherwise another thread reads
  half of it, and its changes are lost. Write behind the protection (`Behind` in `AddressSpace.cpp`).
* **A capture of a stream is fragile.** While one is in progress (`graph_memory::NoCapture()`
  is false) the server must not allocate without `cudaThreadExchangeStreamCaptureMode`, nor
  wait for the device: the capture of the program would fail. An array for a captured function
  is a `Link`, exchanged at each launch: see `Call::On`.
* **No `thread_local` object with a destructor in the client**: the program may call CUDA later, in its own
  destructors. Use `ThreadOwned`. For the same reason no static object may be destroyed at `exit()`.
* **Threads of the client start with `StartHelperThread`**, or with all signals but faults blocked. No library of the
  client may start others: a child of `fork()` would wait for them at its end. Hence no log library there.
* **A question about an address must not move the memory to the device.** `DeviceAddress` and `Opaque` do so with
  pinned memory.
* **Another process, or an adapter, does not see protected pages**: it fails, or reads an old content. See
  `gvirtus-run`.
* **Signal handler and page faults**: no allocation, no locks that the interrupted
  code could hold.
* **State shared by the server and its plugins must be defined in one library.** A
  function-local static in a header becomes two objects.
* **CUDA versions differ.** No `#if` on versions in the core. In overrides, check that
  12.0 and 13.x compile. The server may run with an older runtime than the toolkit it
  was built with, such as that of PyTorch: there, call a recent function by name and
  never take its address, or the plugin does not load.
* **An unsupported case returns an error and prints one warning.** It never returns
  success, and never guesses.
* The client must build without CUDA libraries, on ARM64 and on macOS. It is loaded in programs made by any
  compiler: it must not contain or export what changes between versions of GCC, such as `std::filesystem`.

## Security

The server runs code for its clients. Never weaken a check to make a test pass, never
fall back to an unprotected connection, never listen on a public address in examples
or tests without `authenticate` or `encrypt`. Do not commit keys. Sizes that arrive
from the network must be checked before they are used.

## Style

C++17, 4 spaces, 120 columns, no trailing whitespace (CI rejects it). Names and
comments in English; a comment says why, not what. Keep the documentation in step:
figures are drawn by `docs/figures/diagrams.py` and `charts.py`; numbers live in
`docs/data`, and are measured, never estimated.

**The paper must be updated each time that features, performance or behaviour change**, in the same commit: both the LaTeX
project `docs/GVirtuS_Middleware_and_Applications` and `docs/GVirtuS_Middleware_and_Applications.pdf`.

1. Correct `main.tex` where the change makes it wrong or incomplete: text, questions, limitations, conditions, and the few
   numbers written there. A new example or measure needs a place in `measurements.py` too.
2. Run `python3 docs/GVirtuS_Middleware_and_Applications/build.py`, which writes `data/` and the PDF, and look at the pages.
3. Commit the sources, `data/` and the PDF together. `build.py --check` says whether they agree. If the PDF is left behind,
   a [workflow](.github/workflows/paper.yml) makes it after the push to `development`; it cannot correct the text.
