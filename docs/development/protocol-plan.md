# From the Protocol v2 draft to the protocol in use

A draft called Protocol v2 lived beside the protocol that programs use, until January 2027. It was a library
tested on the CPU, never connected to CUDA. This page records what the draft
proposed, what the protocol in use already did, what was still missing and how it is added,
and what is left out on purpose. The plan is complete and the draft is deleted: one protocol, one description,
in [The communication protocol](../protocol.md).

## What the draft proposed

| Feature of the draft | In the protocol in use | Decision |
| --- | --- | --- |
| Header with magic, type, length | yes | keep |
| Version in the session, compared by both sides | sent, never compared | **add** |
| Exchange of capabilities and limits | no | **add** |
| Checksum of the header | no | **add** |
| Limit on the payload before memory is allocated | only for the name and the session | **add** |
| `Ping` and `Pong`: a peer that vanished is noticed | only if its system closes the connection | **add**, in the transports |
| Control messages separated from bulk data | no: one connection for each thread | **add**: lanes |
| Several transfers in flight, with a bounded queue | overlap of network and bus, on one connection | **add**: lanes |
| Registered memory, no intermediate copies | no | **leave out**: the pages of the program may be protected, and then cannot be registered |
| Choice of the transport, never a silent downgrade | by configuration, no fallback | keep |
| Statistics of the transport | requests and bytes | extend to lanes |
| Requests in flight without waiting, in order | one-way requests, numbered in the process | keep |
| Errors of requests already sent | reported by the next reply | keep |
| Coherence of managed memory | `AddressSpace`, by page faults | keep |
| Typed arguments, no guesses on pointers | wrappers generated from the headers and rules | keep |
| Metadata of kernels | taken from the program, used at each launch | keep |
| Opaque tokens in place of addresses and handles | no | **leave out** |
| Network byte order | little-endian | **leave out** |
| Unix-domain sockets | no | **leave out**: UCX uses shared memory on one machine |

Two decisions need a reason.

*Opaque tokens.* The draft never showed an address of the server to a client, and translated
tokens where the metadata of a kernel says that there is a pointer. Programs also put
addresses inside structures, in arrays of structures, and in device memory itself: nobody can
find them there, and the kernel would use a token as an address. The purpose, to keep clients
apart, is met by the system: each client has a process of its own on the server, with its own
CUDA contexts, and an address of another process means nothing there.

*Byte order.* CUDA exists on little-endian systems only. A conversion would cost
time at each call, and no machine would need it.

## What is added

### 1. Session: version, capabilities, limits

The reply to the first request carries the version, and the client refuses another one with a
message that names both. It also carries what the server can do: the number of lanes that it
accepts. The largest request is a constant of the server, and is not sent. The header of a request gains a checksum of its fields. It
finds a stream that is out of step at the first request, instead of reading a wrong length.
It does not protect from an attacker: TLS does.

A length is compared with the limit before any allocation, and a large request is
received in pieces, so that memory grows with what arrives and not with what is announced.

### 2. Peers that vanish

If a process dies, its system closes the connection. If the machine or the cable fails, nobody
says so, and the other side waits for ever. TCP gets short keep-alive intervals and a limit on
unacknowledged data. A queue pair notices a dead peer only when it sends something: one that
waits sends an empty RDMA write from time to time, which the adapter of the peer confirms
without its processor. UCX has probes of its own, but over TCP they do not notice every lost
peer: there the system probes the socket with which UCX opened the connection.

### 3. Lanes

A lane is a further connection of the same session, with the same security, which carries
only parts of large copies.

```text
program ── copy ──► control connection ─────────► thread of the session ──► GPU
             │                                             ▲
             ├─ part 0 ─► lane 0 ──► thread ──► pinned block ┤
             ├─ part 1 ─► lane 1 ──► thread ──► pinned block ┤
             └─ part 2 ─► lane 2 ──► thread ──► pinned block ┘
```

* The request of the copy travels on the connection of the thread that asked, in its order.
  Streams, contexts and errors remain as they are.
* Parts have a fixed size, and a lane takes the next one when it is free, so a slow lane does
  not hold the others.
* Blocks are a bounded ring of pinned memory: a server that cannot keep up stops reading, and
  the transport stops the client.
* Lanes are opened at the first copy that is large enough ([later](../data-flow.md#parallel-copies) with RDMA, since it was
  measured what they cost). Programs that never make one do not pay for them. If they are busy with another thread, the copy uses its own connection.
* If a lane fails the copy fails, and the program receives an error. It is never completed
  in part and reported as good.

What can be gained depends on what the limit is: with one TCP stream, and with TLS, it is one
processor core at each end; with RDMA, the copy between the memory of the program and the
registered buffers; on a slow network it is the network, and lanes change nothing.

### 4. UCX

A third transport, beside TCP and RDMA. UCX chooses the best path between two processes, such
as InfiniBand, RoCE or shared memory, and uses more than one adapter if they exist. It is
optional, like RDMA.

The first version gave UCX the memory of the program, which it registers to avoid a copy. It
failed with managed and pinned memory: GVirtuS protects those pages while the GPU owns them, and
a protected page cannot be registered. The content now passes through buffers of the
connection, as with RDMA. Lanes give back the speed that the copy costs.

The client must not let UCX load its modules for CUDA: they would call the CUDA libraries of
the client, which are GVirtuS.

### Left for when it can be tested

Direct transfers between the network adapter and the memory of the GPU need a
kernel module, `nvidia-peermem`, which none of the machines available for the tests has.

## How it is checked

| Condition | Check |
| --- | --- |
| Malformed, truncated, oversized requests; random bytes | `lanes` unit test, and `protocol_faults.py nonsense` against a real server |
| Parts in any order, slow lanes, many threads | unit test, with and without sanitizers |
| A lane or the peer is killed in the middle of a copy | unit test, then `protocol_faults.py` with a GPU |
| The peer stops answering | a stopped process, and a network that is unplugged for a while and for good |
| Client and server of different versions | the previous version against this one, in both directions |
| Results | all the acceptance tests, on each transport and each security mode |
| Performance | `overhead.cu`, with and without lanes, in turn |
