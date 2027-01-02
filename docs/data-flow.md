# Data flow

Remote execution is a problem of latency before it is one of bandwidth. A kernel
launch takes about 2 µs on a local GPU; a round trip takes 12 µs on InfiniBand and
more than 100 µs on gigabit Ethernet. A client that waited for the outcome of each
call would be slow on any network. This chapter follows a call from the program to
the GPU, and shows where GVirtuS avoids waiting.

## Four kinds of calls

![Sequence of one-way calls, two-way calls, calls answered by the client, and page faults](figures/call-flow.svg)

**One-way.** Launches, asynchronous copies, `memset`, events, and the compute
functions of cuBLAS, cuDNN, cuFFT and cuSPARSE only submit work. The client sends
them and returns at once. If one fails, the server remembers the first error and
attaches it to the next reply.

**Two-way.** Calls that return a value, or that wait, need the reply. They are also
the points where a deferred error emerges.

**Answered by the client.** The current device, for example, is known already.

**Page faults.** Memory shared by host and GPU is read by the program without any
call; the access itself is intercepted.

## Order

A CUDA program may launch work from one thread, signal another thread, and expect
the second one to see the effects. Each thread has its own connection, and
connections do not preserve a common order. Every one-way request therefore carries
a number that is unique in the client process, and every request states how many
one-way requests it follows. The server delays a request until those are done. The
price is one comparison when the order is already right, which is almost always.

Processes that share memory through CUDA IPC have no common counter. After the
first exchange of an IPC handle, all calls except launches become two-way.

## Memory

### Device memory

Device addresses are those of the server, passed as they are. The client records
every allocation, so that it can tell `cudaMemcpy(dst, src, n, cudaMemcpyDefault)`
from host to device from its opposite, and an array in device memory from the same
array on the host.

### Large copies

A copy of 256 KiB or more is split in blocks that travel through a ring of pinned
buffers on the server. While a block is on the network the previous one is on the
PCIe bus, so that the slower of the two sets the pace, not their sum.
[Measured](evaluation.md#overlapped-copies), the overlap is worth a factor between
1.5 and 2.6. With TCP the content goes directly from the memory of the program to the
connection; RDMA and UCX copy it in buffers that the adapter can read.

### Parallel copies

![A copy cut in parts, which travel on several lanes to a ring of pinned blocks and then to the GPU](figures/lanes.svg)

One connection is served by one processor core at each end, and a core is slower than a fast
network when it runs the TCP stack, encrypts, or copies what does not fit in its cache. Large
copies therefore use several connections, called *lanes*, each with a thread of its own at both
ends:

* The request of the copy travels on the connection of the thread that asked, in its order.
  Streams, contexts and errors are treated as for any other call.
* The content is cut in parts of 1 MiB. A lane takes the next part when it is free, so a slow one
  does not hold the others. Parts arrive in any order, and say where they belong.
* The server puts them in a ring of 64 MiB of pinned memory. A block is used again only when
  the GPU has finished with it, and the last one released is the first to be used: its memory is still in
  the cache of the processor. On a desktop processor this made large copies to
  the device 1.5 to 2 times as fast. If none is free the lanes stop reading, and the transport stops the client.
* Lanes are opened at the first copy that deserves them, with the same security as the other
  connections. Small programs do not pay for them.
* One copy at a time uses the lanes. If another thread copies in the meantime it uses its own
  connection, and so nobody waits.
* If a lane fails the copy fails on both sides, and the program receives an error. A
  copy is never completed in part and reported as good.

| Connection | Lanes | From |
| --- | ---: | ---: |
| TCP | 8 | 4 MiB |
| RDMA | 6 | 32 MiB |
| UCX | 8 | 8 MiB |
| any, encrypted | 8 | 4 MiB |
| TCP, RDMA or UCX, without packing | 4 | as above |

They are at most half of the processors of the client. One RDMA connection already fills the
network, and lanes help only when the content no longer fits in the cache of the processor that
copies it. UCX needs more work for each message, and gains earlier. The thresholds were
[measured](performance.md#parallel-copies). `GVIRTUS_LANES` changes the number, and 0 disables them.

### Packing

When client and server are two computers, the lanes also *pack* what they carry, without loss. Arrays of numbers
waste bits: coordinates of atoms in the same region have the same exponent, a fourth component is always the same, a
`double` that holds a sum of `float` ends with zeros. In a part, the words of 64 bits are seen as a table of 1 to 4
columns. For 128 rows at a time, and for each column, only the bits that change are sent
([format](protocol.md#packed-parts)).

* It costs about as much as a copy, and the processor works while the network is busy. More lanes share
  the work, hence 6 or 8 rather than 4.
* Before any work, a sample of each part says how much would be saved. Below one eighth the part travels as it is: text
  and random numbers lose next to nothing.
* Parts are independent, as before: nothing is remembered from one to the next, and a lost lane spoils nothing else.
* On one computer there is no network to save, and the client does not ask for it. It compares the two ends of its
  connection to know.

`GVIRTUS_PACK` decides instead of the client: 1 always, 0 never.

### Memory shared by host and GPU

![State diagram: a block is owned by the host or by the device](figures/coherence.svg)

Managed memory (`cudaMallocManaged`), pinned memory (`cudaMallocHost`) and
registered memory (`cudaHostRegister`) can be accessed by both sides. Across a
network there are two copies, kept coherent by the page protection of the client:

* before any call that may start the GPU, the bytes changed by the host are sent,
  and the pages are protected;
* the first access of the program faults; the client waits for the GPU, receives
  the content, and lets the access continue. The page stays protected until the whole
  content is there, which is written behind the protection: another thread that reads in
  the meantime waits too, and never sees half of it.

Where a small block shares a page with others, or up to 64 MB, only the bytes that the host
changed are sent. Two threads can therefore use two blocks in the same page while kernels
write other parts of it.

A large registered block may begin or end in the middle of a page, whose other part belongs to
another object of the program, or to the data of `malloc` itself. Protecting that page could stop
`free`, and with it the handler of the fault, for ever. Only the pages that are entirely inside the block
are protected; the two at the ends are compared with a copy, like small blocks.

Pinned memory that the device has never used has no content to keep coherent. It is not sent when the program only
waits, and a large copy from the device is received directly in it.

A block is the unit of transfer: the first access moves all of it, where the driver would
only move the pages that are touched. A program that reads one element of a large block after
each kernel pays for the whole block: it should copy the element, or keep it in a block of
its own.

A program that polls shared memory *without making any CUDA call*, waiting for a
kernel that is still running, does not see the change until the kernel ends. For
the same reason the client reports that the device does not support concurrent
access to managed memory: programs that ask have an alternative path.

An earlier design, described by [Montella et al. (2022)](https://doi.org/10.1109/ccgrid54584.2022.00099),
found managed memory among the arguments of a kernel, and copied it at each launch
and when the kernel ended.

## The message format

A request is a header of 40 bytes, the name of the function, and its arguments. A reply is a header of 40
bytes, the text printed by the kernels, and the results. The header of a request says whether the client waits,
and which requests come before it; that of a reply carries the status, and the first error of the one-way requests
before it. [The communication protocol](protocol.md) describes every message byte by byte.

The checksum of a header finds a stream that is out of step, or a peer that speaks something else, before a
wrong length is used. It does not stop an attacker: [encryption](security.md) does. A length
is never trusted: memory is allocated as the content arrives.

A pointer argument is a [tag](protocol.md#pointers) followed by what the tag requires: an address of the device, a content that is sent,
the size of one that is returned, or an array that a kernel needs. The client chooses the tag,
because only the client knows where an address lives.

### Arrays for the kernels in host memory

An argument that the reference wants in device memory is forwarded as an address when the
client knows it: device, managed, or pinned memory, which has a counterpart on the server.
Otherwise it is ordinary memory of the program, and the client sends the content with the
tag `Staged`. The server allocates device memory, copies the content, calls the function,
waits for the device, sends back what a kernel can have written, and releases the memory.

An array with gaps, such as a matrix whose leading dimension is larger than its rows, is
sent whole, but only the elements that belong to it are written back: the program may be
using the others. An array of pointers becomes an array of device addresses, and so do the
addresses inside the descriptors of a batch of images. An image begins before the address
that the function receives when the region of interest has a border on its left or above
it: the message says where. A work area is not sent nor returned: it starts from zero and
has a margin on both sides, because some functions of NPP read it before they write it,
beyond its end, or before its beginning.

The generic interface of cuSPARSE is different, because the address of an array is given
once, to the function that creates a vector or a matrix, and used by others later. The
client (`SparseObjects`) makes a copy on the device when the object is created, and gives
its address to the library. Before each call that uses the object, the content of the
program is sent again; after a call that can write it, it is read back. Functions that
ask an object for its addresses return those of the program. A work area is as large as
the largest size that the library gave for that operation, and stays at the same address
from the analysis to the last use. A program whose arrays are on the device pays one test
of a counter for each call.

cuDNN and cuBLASLt describe a tensor or a matrix with an object, so the client has to
know what it contains. It asks the library on the server, and only when it meets ordinary
memory: programs whose tensors are on the device do not pay for it. Descriptors of
cuBLASLt live in the client, which remembers the answers. Three cases need more:

* the description of a product of cuBLASLt can contain addresses, such as the one of a
  bias. `cublasLtMatmul` then sends a copy of the description with the addresses of copies
  on the device, and brings back those that the product writes;
* the factors of a product can be numbers of the host or arrays of the device, depending on
  an attribute. The client reads it once a program has used the second form;
* an operation of cuDNN described as a graph receives a list of addresses, and the meaning
  of each is in the graph. The client remembers the tensors that the program describes. If
  the list contains ordinary memory, the server builds another list for that execution. cuDNN
  does not say which tensors it writes: the client compares them with what it sent, and
  touches only those that changed. The packs of parameters of fused operations are treated in
  the same way: the client keeps the addresses of ordinary memory, and the sizes of the
  descriptors that the library copies into a plan.

A function called on a stream that is being captured does not run: it becomes a part of a
graph, which runs later and more than once. So does an operation of cuDNN that the program
adds to a graph. A copy for the time of the call would be useless, and to wait for the device
would invalidate the capture. The arrays then use the mechanism of the copies recorded in a
graph (`GraphMemory`): each has a counterpart in the pinned memory of the server, updated
before each launch and read back after it, and a work area has one in device memory. Before
it does this, the client asks the server whether the stream of the cuDNN handle is the one
captured; if it is not, the function runs at once, and the client waits for that stream only.
Without a capture in progress, the cost is the test of a counter.

The same holds for the other libraries, whose stream is the one of the handle, or an argument.
Three things differ from a simple array:

* a list of addresses, or of structures that contain them, is translated once, at the capture.
  The client remembers what the program had written, and does not launch the graph if it has
  changed;
* the copies of the objects of cuSPARSE are on the device already, at the address that the
  object knows. The graph exchanges their content, and keeps them, even if the program destroys
  the object before it launches the graph, as it may. Another function that uses the same array
  in a graph finds that copy, so that a product of cuSPARSE and a sum of cuBLAS can work on the
  same vector;
* a number such as a factor, or the result of a scalar product, is for the kernel if the pointer
  mode of the handle says so. The client remembers this mode, and treats the number as an array.

## Sessions

The first request of a connection is `gvirtusSession`, with a random 128-bit
identifier chosen by the client process and the version of the protocol. The reply has the
version of the server, and how many lanes it accepts. The client refuses a server of another version, with a
message that names both. A connection that carries the identifier
of a running session is handed to the process of that session; otherwise it starts
a new one. With TCP this uses the port of the server only. With RDMA, whose
connections cannot be handed over, and UCX, each session opens a second port for the
further threads of its client, and says so in the reply. The session lasts as long as one of its
connections: when the last thread that used CUDA ends, its connection stays open until the process ends, because
device memory belongs to the process and not to the thread. The sequence is in
[The communication protocol](protocol.md#opening-a-connection).

## When something fails

The program must receive an error, soon, and the server must free what the client had.

| What happens | What is done |
| --- | --- |
| the client ends or is killed | its connections close, and the session ends within five seconds, even in the middle of a kernel; the driver then frees the memory |
| the session or the server is killed | the call in progress, and all the following ones, return an error |
| one connection of a program is cut, and the others are not | a request may be lost: those that had to follow it fail, in every thread, instead of waiting |
| the other machine, or the network, disappears | TCP: after about 45 seconds without an answer, both sides give up. RDMA: a side that waits sends an empty write every 10 seconds, which the other adapter confirms without its processor; if it does not, the connection ends. UCX: its own probes, every 4 seconds |
| the network is absent for a few seconds | the transport sends again what was lost, and the copy goes on |
| a process is stopped for a while, by a debugger for example | the other side waits: the system of a stopped process still answers |
| a stranger connects and says nothing, or nonsense | dropped after 15 seconds, or at once. Each connection is a process of its own, and the others do not notice |

Nothing is tried again silently: a call may have had its effect before the connection was lost,
and the state of the GPU ended with the session. [Tested](performance.md#reliability) on each transport.
