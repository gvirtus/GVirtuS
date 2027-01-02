# The communication protocol

*Two programs that share no memory must agree on every byte they exchange. This chapter is the specification of that
agreement, for those who read a capture, change the format or write another implementation.*

This is the reference of what client and server say to each other: each message byte by byte, the order in
which messages are valid, and what each side does when something is wrong. It is enough to write
another client, or to read a capture. *Why* the protocol is made this way, and what it gains, is in
[Data flow](data-flow.md).

It describes version **11** (`kSessionVersion`), whose requests begin with `GVS3`. The definitions are in
[`Wire.h`](../include/gvirtus/common/Wire.h) and [`Session.h`](../include/gvirtus/common/Session.h);
if this page and the code disagree, the code is right and this page has a defect.

* [Layers](#layers)
* [Conventions](#conventions)
* [Opening a connection](#opening-a-connection)
* [Requests and replies](#requests-and-replies)
* [Arguments](#arguments)
* [Results](#results)
* [Order](#order)
* [Errors](#errors)
* [Large copies](#large-copies)
* [Functions of the program](#functions-of-the-program)
* [Internal routines](#internal-routines)
* [Transports](#transports)
* [Limits and times](#limits-and-times)
* [An example, byte by byte](#an-example-byte-by-byte)
* [Changing the protocol](#changing-the-protocol)

## Layers

| Layer | What it adds | Code |
| --- | --- | --- |
| Arguments | the parameters of one function, each with its meaning | `Call` on the client, `Arguments` on the server |
| Messages | requests, replies, parts of large copies | `Frontend` and `Lanes`; `Session` and `Transfer` |
| Session | which connections belong to the same client process | `Frontend`, `Session` |
| Security, optional | proof of the key, or TLS 1.3 | `SecureCommunicator` |
| Transport | a stream of bytes, in order and without losses | `TcpCommunicator`, `RdmaCommunicator`, `UcxCommunicator` |

A layer does not know the ones above it. The transport sees bytes, not messages: where a message begins
can only be known by reading the previous one to its end. The protocol is the same on each transport.

Each thread of the client that calls CUDA has a *connection*. On it the client speaks first, and
there is at most one request without its reply, except for [one-way](#requests-and-replies) requests, which have none.
All the connections of a client process form a *session*, served by one process of the server.

## Conventions

* Integers are little-endian. Both sides are 64-bit, and structures have the layout of the C compiler of 64-bit Linux.
  There is no conversion: CUDA exists on little-endian systems only.
* `u16`, `u32`, `u64` are unsigned, `i32`, `i64` signed, `f64` is an IEEE 754 number of 64 bits.
* *Aligned* means at a position that is a multiple of 16 **from the beginning of the payload**. The bytes skipped
  are zero in the small parts of a request; nobody reads them.
* *Reserved* fields are sent as zero, and ignored.
* Device addresses, handles and streams are those of the server, and travel as `u64`.

### Checksum

The three kinds of header are 40 bytes long: 32 bytes of fields, `check`, and a reserved `u32`. `check` is computed
on the first 32 bytes, as four `u64`:

```text
sum = 0x9e3779b97f4a7c15
for each word of 64 bits:
    sum = (sum xor word) * 0xff51afd7ed558ccd      modulo 2^64
    sum = sum xor (sum >> 32)
check = the lower 32 bits of sum
```

It finds a stream that is out of step, or a peer that speaks something else, before a wrong length is used. It
does not cover the payload, whose integrity is the task of the transport, and it does not stop an attacker:
[encryption](security.md) does.

## Opening a connection

![Sequence: the first connection starts a session, a further one is handed to its process, and a lane is a further connection](figures/protocol-session.svg)

Each connection, lanes included, opens in the same way.

**1. Transport.** The client connects to the configured address. With RDMA and UCX, the connections after the first one
go to the port that the server gave in its first reply.

**2. Session request**, in clear. It is an ordinary request, whose name is `gvirtusSession`, without flags, with
`order` and `after` equal to 0. Its payload is *not* aligned:

| Offset | Type | Content |
| ---: | --- | --- |
| 0 | `u64` | length *n* of the identifier, with its final zero |
| 8 | `u64` | the same number again |
| 16 | *n* bytes | identifier, ending with zero |
| 16 + *n* | `u32` | version of the client |

The identifier is a random number of 128 bits that the process chooses once, in hexadecimal: *n* is 33. A process
created by `fork()` is another client: it appends `-` and its process number, and starts a session of its own. The
server accepts only these characters, and only an identifier that ends where its length says.

**3. Session reply**, in clear: a header with code 0, then

| Offset | Type | Content |
| ---: | --- | --- |
| 0 | `u32` | version of the server |
| 4 | `u32` | port for further connections of this session; 0: the same one |
| 8 | `u32` | lanes that the server accepts; 0: none |
| 12 | `u32` | 1: this connection started the session; 0: it joined one that exists |

A client that already had a session, and receives 1, knows that it ended, with all that the program had in
device memory: it must report an error and not go on.

The client **must not send anything else before it has this reply**. Until then the connection can move from one
process of the server to another, and what the first had already read would be lost. The client waits for the
reply to its first connection before it opens another, so the session exists when the second one arrives. After that
several can open together, as the lanes do.

**4. Security**, if it is configured: see [below](#security).

**5.** On the first connection of a session, before any other request, the client asks which
[other servers](#other-servers) there are, and then says which [addresses](#addresses-of-the-client) it uses. The first
question is only for the server of its configuration.

**6.** From now on the connection carries requests, or becomes a [lane](#lanes).

### How the server finds the session

*TCP.* The listener creates a process for each connection, which reads the session request. Then it tries to reach the
session, through a Unix socket with the abstract name `gvirtus/<process of the listener>/<identifier>`. If somebody
answers, and runs as the same user, it hands over the descriptor of the connection (`SCM_RIGHTS`) and ends, and the
process of the session sends the reply. If nobody does, it opens that socket, and is itself the session from now on.

*RDMA and UCX.* The state of a connection is in the memory of a process, and cannot be handed over. A process
listens, accepts one client, becomes its session, and the server starts another listener in its place. In
between, a client is refused and tries again, up to 100 times or 15 seconds. The session opens a port of its
own, chosen by the system, for the further connections of its client, and refuses there any identifier but its own.

### Other servers

`gvirtusServers` is an ordinary two-way request without payload, with `order` and `after` equal to 0. It asks whether
some devices of this client are [of other servers](deployment.md#gpus-of-several-machines). The reply is not aligned:

| Type | Content |
| --- | --- |
| `u32` | number of the other servers, at most 31 |
| for each, four strings | suite, protocol, address, port. A string is its length, the terminator included, twice as `u64`, and then its characters |
| `u32` | number of devices, at most 1024 |
| for each, `u32` and `u32` | its server, 0 for this one and 1 for the first of the list; its number there |

Both numbers are zero if all devices are of this server. A server that does not know the request answers with an
error, which means the same. Otherwise the client opens a session with each of the others, when it first needs one of
its devices, as it did with the first: nothing in the protocol says that they belong together. Each session has its
own order and its own errors.

### Addresses of the client

`gvirtusAddresses` is an ordinary two-way request, with `order` and `after` equal to 0, sent after the handshake. It
lets the server keep device memory [away from the memory of the client](data-flow.md#device-memory). The payload is
not aligned, and does not begin with the size of the results:

| Offset | Type | Content |
| ---: | --- | --- |
| 0 | `u64` | number of intervals, at most 1024 |
| 8 + 16 *i* | `u64` | first address of the interval *i* |
| 16 + 16 *i* | `u64` | the address after its last one |

The reply has no payload. The client takes the intervals from its own map of the memory, adds 1 TiB on each side, and
joins those that touch. Addresses below 2^42 are neither sent nor avoided, because the driver needs some of them. With
[several servers](#other-servers) each is also told to avoid the addresses left to the others, so that an address says
whose it is: see [Data flow](data-flow.md#gpus-of-several-servers). A client that cannot read its map, as on macOS, or
has more than 1024 intervals, does not send the request. A server that does not know it answers with an error, which
the client ignores: the two then work without this protection.

### Security

With `authenticate` and `encrypt` the two sides start TLS 1.3 right after the session reply, on the same connection:

* external pre-shared key, always with ephemeral Diffie-Hellman. The identity is `gvirtus`. The key is the SHA-256 of
  the text `GVirtuS pre-shared key v1`, a zero byte, and the content of the key file without the white space at its end;
* `TLS_AES_128_GCM_SHA256` or `TLS_CHACHA20_POLY1305_SHA256`. There are no session tickets, and no certificates:
  a server that offers one is refused;
* inside TLS the client sends the identifier of the session, in 256 bytes filled with zeros. The server compares it with
  the one received in clear, and answers with one byte, 1. An attacker who changed the first is found here.

With `encrypt` all that follows is inside TLS. With `authenticate` TLS ends here, without a closing message, and the
connection goes on in clear. Before this point, with and without security, the server refuses any request other than
`gvirtusSession`, and one of these longer than 1024 bytes. Each side renews the key with which it writes (`KeyUpdate`
of TLS) after 2^22 records: another client must accept this message, and should do the same. See
[Security](security.md) for what each mode protects from.

### Versions

The client compares the version of the server with its own, and refuses a different one with a message that
names both. The server receives the version of the client, but does not compare it. If the *header* changed, as
between version 7, which began with `GVS2` and had no checksum, and this one, the server does not understand the
first request and closes the connection; the client then reports that the server refused the session or is of
another version, and can only name its own.

## Requests and replies

![Layout of a request, a reply and a message of a lane, with the size of each field](figures/protocol-messages.svg)

### Request

| Offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | `u32` | `magic` | `0x33535647`, the characters `GVS3` |
| 4 | `u16` | `nameLength` | bytes of the name, 1 to 512, without a final zero |
| 6 | `u16` | `flags` | 1: one-way. 2: from the thread that [runs functions for the server](#functions-of-the-program) |
| 8 | `u64` | `payload` | bytes after the name |
| 16 | `u64` | `order` | number of this one-way request, from 1; 0 for the others |
| 24 | `u64` | `after` | how many one-way requests must have ended before this one starts |
| 32 | `u32` | `check` | [checksum](#checksum) |
| 36 | `u32` | | reserved |
| 40 | | name | the name of the function, such as `cudaMemset` |
| 40 + `nameLength` | | payload | the [arguments](#arguments) |

Functions are identified by name, not by number: client and server are generated from the headers of their
toolkits, which may differ, and a name has the same meaning in both.

**One-way** requests have no reply. They are for work that only has to be submitted: launches, asynchronous
copies, most functions of the libraries. **Two-way** requests have one, and the client reads it before it sends
anything else on that connection. The client decides, and the server obeys the flag. A call that could be
one-way becomes two-way when

* it returns something besides its status;
* the program shares memory or events with another process (CUDA IPC), unless the call is a launch: the other
  process learns by other means that the call returned;
* a stream is being captured, and the function works on a stream;
* the program listens to the log of a library;
* `GVIRTUS_SYNCHRONOUS` is set.

### Reply

| Offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | `i32` | `code` | status that the function returned, or an [error of GVirtuS](#errors) |
| 4 | `i32` | `deferred` | first error of the one-way requests of this connection since its last reply, or 0 |
| 8 | `f64` | `seconds` | time of execution on the server; 0 for large copies |
| 16 | `u64` | `payload` | bytes of the [results](#results) |
| 24 | `u32` | `output` | bytes of text for the standard output |
| 28 | `u32` | `errors` | bytes of text for the standard error |
| 32 | `u32` | `check` | [checksum](#checksum) |
| 36 | `u32` | | reserved |
| 40 | | | text for the output, text for the errors, results: in this order |

A reply has no magic number and no name: it answers the only request that is waiting.

The texts are what kernels print with `printf`, and what the driver says of failed assertions. They belong to
the whole session, and travel with the first reply that leaves after they were written, whichever connection it
is on. The reply to `gvirtusSession` never carries them, since it is in clear.

## Arguments

The payload of a request that calls a function of CUDA begins with the size of the results:

| Position | Type | Content |
| --- | --- | --- |
| 0 | `u64` | an upper limit for the bytes of the results |
| aligned | | the parameters, in the order of the declaration |

The server reserves the memory of the results before it runs the function, so that CUDA can write directly
there. The limit is the sum, for each result, of its size and 16, and of 1056 for each text. Results
beyond the limit are an error.

### Values

Numbers, enumerations, structures and streams are aligned, and copied as they are in memory. An `int` takes 4
bytes, and the next parameter starts at the next multiple of 16.

### Pointers

A pointer is a tag, an aligned `u32`, followed by what the tag requires, each item aligned.

| Tag | Name | What follows | What the function receives |
| ---: | --- | --- | --- |
| 0 | `Null` | nothing | null |
| 1 | `Opaque` | `u64` address or handle | the same address |
| 2 | `In` | `u64` size, content | the address of the content |
| 3 | `InOut` | `u64` size, content | the same; the content is returned afterwards |
| 4 | `Out` | `u64` size | memory for the result, which is returned |
| 5 | `OutString` | nothing | where to write the address of a text; the text is returned |
| 6 | `Strings` | `u64` count, then for each `u64` size, content | an array of addresses, with a null one at the end |
| 7 | `Scratch` | `u64` size | a work area, neither sent nor returned |
| 8 | `Staged` | `u64` size, `u32` flags, `i64` start, content if it is sent | a copy in device memory |
| 9 | `StagedList` | `u32` for a kernel, `u64` count, as many pointers | a list of addresses |
| 10 | `StagedStructures` | `u64` size, `u32` flags, content, `u64` count, then for each `u64` offset, pointer | structures in device memory, with these addresses in place |

**The client chooses the tag, and the server follows it**: only the client knows if an address is of the device
or of the program. A `double *` of cuBLAS is `Opaque` if it points to device memory, and `In` if it is a number
of the program. Any other tag ends the call with an error.

The address of pinned memory of the program is that of its counterpart on the server too or, if the server has
something else there, is replaced by it. The address of managed memory is the same on both sides.

Tags 8 to 10 are for [arrays that a kernel needs](data-flow.md#arrays-for-the-kernels-in-host-memory) and the
program keeps in ordinary memory. The server allocates device memory, copies the content, calls the function,
waits for the device, takes the results, and releases the memory.

* Flags: 1, the content is sent, because the kernel reads it; 2, it is returned, because the kernel writes it.
  Neither: a work area.
* `start` is the position of the first byte of the array with respect to the address that the function receives:
  the function receives the address of the copy minus `start`. It is negative if the function also reads before
  its address, as filters of NPP do.
* In `StagedList`, the first number is 1 if the kernel reads the list, which is then in device memory, and 0 if the
  function reads it. The pointers have tags of their own, and can be of any kind.
* In `StagedStructures`, `offset` says where to write, in the content, the address that the pointer gives.

### Content that is not copied

The client sends a content of 64 KiB or more directly from the memory of the program. Nothing changes in the
format. It is different for memory shared with the GPU, whose pages may be protected, and which is copied first.

## Results

The payload of a reply contains, each item aligned:

1. the content of each pointer with tag `InOut` or `Out`, and of the staged ones with flag 2, in the order of
   the parameters. The sizes are not repeated: the client knows them;
2. for each `OutString`, a `u64` with the length of the text and its final zero, then the text. 0 is a null pointer;
3. the value that the function returns, if it is not a status: a number, or a text written as above.

If the call failed, the client ignores the content of `Out`, and the variables of the program keep their value,
as with the real library. The exception are the positive codes of NPP, which are warnings: the results are
valid.

## Order

Each thread has a connection, and connections do not preserve a common order. A program can launch a kernel in one
thread, signal another one, and expect it to see the effects.

The client has a counter of the one-way requests of the whole process:

* a one-way request takes the next number: `after` is the count before it, `order` that count plus one;
* a two-way request takes no number, and its `after` is the present count.

The server keeps the largest number below which everything has ended, and delays a request until it reaches
`after`. It follows that one-way requests are executed one at a time, in the order of the program, and that a
two-way request sees the effects of all those issued before it. What ends is the *submission*: the work of the
GPU goes on, and its order is that of the streams.

A number that never arrives would stop all the following requests, because this wait has no limit of time. So
nothing may take a number without sending its request, and a request that is lost ends the wait with an error:

* when a connection closes in the middle of a message, or fails in any other way, the server knows that a request may be
  lost. From then on, a request that would have to wait closes its connection instead;
* when the client could not send a one-way request, perhaps not even its first byte, it opens one more connection and
  sends `gvirtusLost`: one-way, without payload, with `order` and `after` equal to 0. The effect is the same. A
  connection that closes between two messages, as at the end of a thread, loses nothing.

Two kinds of requests are outside this order. Those of the thread that runs functions for the server have
`after` equal to 0: the work before them may be waiting for that function. `gvirtusLane` and `gvirtusLost` have
neither number.

## Errors

| `code` | Meaning |
| ---: | --- |
| 0 | success |
| other | the code of the library, as it is |
| -1196818433 (`-0x47560001`) | the server has no such function: a plugin is missing, or the versions differ |
| -1196818434 (`-0x47560002`) | the server could not execute the call: the log of the server says why |
| -1196818435 (`-0x47560003`) | never sent: the client uses it when the connection failed |

The last three are outside the range of every CUDA library, and the client translates them in the code that each
library uses for "not supported", for an internal error and for a system that is not ready.

**Deferred errors.** The server remembers the first error of the one-way requests of a connection, and puts it
in the next reply of that connection. If the function did not belong to the runtime or to the driver, 65536 is
added to a positive code, because 1 means something else in cuBLAS and in CUDA. If the call that receives it
succeeded, the client returns the deferred error in its place: CUDA itself reports asynchronous errors in this
way. If the program ends before that, the client prints a warning.

**What ends a call, and what ends a connection.** When the arguments do not make sense, or the function throws,
only the call fails, with the second code. When the stream can no longer be followed, the connection ends: a
wrong checksum, a name or payload out of its limits, a message cut in the middle, a malformed large copy. The
log has the reason. Nothing is sent again: a call may have had its effect.

On the client a connection that failed stays so: every later call of that thread returns an error at once. What
happens when a process, a machine or the network disappears is in [Data
flow](data-flow.md#when-something-fails).

## Large copies

Copies between host and device of 256 KiB or more have two routines of their own, `gvirtusMemcpyUpload` and
`gvirtusMemcpyDownload`. The server does not wait for the end of the message: it moves blocks to or from the GPU
while the others travel. Copies from or to memory shared with the GPU are ordinary calls.

After the 8 bytes of the size of the results, and 8 of alignment, the payload has this structure (`BulkCopy`):

| Offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 16 | `u64` | `device` | address in device memory |
| 24 | `u64` | `size` | bytes to copy |
| 32 | `u64` | `stream` | |
| 40 | `u32` | `driver` | 1: called through the driver, 0: through the runtime |
| 44 | `u32` | `per_thread` | 1: the default stream is that of the thread |
| 48 | `u32` | `async` | 1: the program did not ask to wait |
| 52 | `u32` | `part` | largest part on a lane, 4 KiB to 16 MiB; 0 without lanes |
| 56 | `u64` | `transfer` | number of the copy on the lanes; 0: the content is on this connection |

**On one connection.** To the device, a pointer with tag `In` follows at offset 64, so that the content begins
at 96 and is the end of the payload; the request is one-way, except in the [cases above](#request). From the
device the payload ends at 64, and the content is the payload of the reply. The server sends the header of the
reply when the first block is ready: an error that comes later can no longer be reported in it, and ends the
connection.

### Lanes

A lane is a further connection of the session, which opens as the others, security included. Then the client
sends a one-way request named `gvirtusLane`, without payload, with `order` and `after` equal to 0. There is no
reply. From now on the connection carries only these messages:

| Offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | `u32` | `magic` | `0x4c535647`, the characters `GVSL` |
| 4 | `u32` | `kind` | 1 `Part`, 2 `Fetch`, 3 `End` |
| 8 | `u64` | `transfer` | number of the copy |
| 16 | `u64` | `offset` | position of the part in the copy; 0 in the others |
| 24 | `u64` | `size` | bytes of the part; 0 in the others |
| 32 | `u32` | `packed` | `Part`: bytes that follow the header, if its content is [packed](#packed-parts); 0: `size` bytes follow, as they are. `Fetch`: 1 if the parts may be packed. 0 in `End` |
| 36 | `u32` | `check` | [checksum](#checksum) |

The client numbers the copies from 1, and the numbers of a session only grow. The request of the copy travels on
the connection of the thread, in its [order](#order), with `transfer` and `part`, and without content.

**To the device.** The client sends `Part` messages on any lane, in any order, until all the bytes have left. The
server knows that the copy is complete when it has received `size` bytes, counted before packing. Parts may arrive
before the request: the lane waits for it. The request is one-way in the same cases as on one connection.

**From the device.** The client sends one `Fetch` on each lane. The server answers on each with any number of
`Part`, and one `End`. The outcome is the reply on the connection of the thread, which has no payload.

**When it fails:**

| What | To the device | From the device |
| --- | --- | --- |
| the GPU refuses the copy | the server reads the remaining parts and throws them away, so that the lanes stay in step; the error is that of the request | the lanes receive `End` early, and the reply has the error |
| a lane closes, or sends something malformed | the copy fails on both sides, and the connection of the thread closes. The client does not use lanes again | the same |
| a part of a copy that has already ended | the lane is closed | |
| `Fetch` of a copy that has already ended | | `End`, without parts |

The client makes one copy at a time on the lanes, with parts of 1 MiB. A server must not rely on the second. How
many lanes, from which size, and whether to pack, is the choice of the client: see
[Data flow](data-flow.md#parallel-copies).

### Packed parts

Each part is packed on its own, and without loss. Its content is an array of words of 64 bits, little-endian, seen as a
table with 1 to 4 columns. It is cut in frames of 128 rows.

| What | Bytes | Content |
| --- | ---: | --- |
| columns | 8 | `C`, 1 to 4 |
| for each whole frame, for each column: first | 8 | word of the first row |
| mask | 8 | the bits that are not the same in all the rows |
| bits | 16 n | n is the number of ones in the mask. For each row, its exclusive or with `first`, of which only the bits of the mask are kept, moved together to the right. The groups of n bits follow each other from the lowest bit of the first word |
| the rest | `size` mod 1024 `C` | as it is |

Before this, each half of a word is replaced by its Gray code, `h ^ (h >> 1)`: two numbers on the two sides of a power
of two then differ in one bit of the exponent, not in all of them. `first` and `mask` are those of the replaced words.

Who receives checks the number of columns, that no frame goes beyond `packed` bytes, and that they end together with the
part. `packed` is at most `size` + `size` / 32 + 64. Anything else is malformed, and the copy fails.

## Functions of the program

Some calls give CUDA a function to run: `cudaLaunchHostFunc`, listeners of a log, allocators. The server cannot
call them. It gives each one a number in a queue, and a thread of the client, with a connection of its own, asks
for them.

The thread sends `gvirtusNextCallback` again and again, with flag 2 and `after` equal to 0. Its only argument is
an `InOut` structure of 32 bytes (`Event`):

| Offset | Type | Field | From the server | From the client |
| ---: | --- | --- | --- | --- |
| 0 | `u64` | `function` | what to run, a value that the client gave when it registered the function; 0: nothing for now | as received |
| 8 | `u64` | `sequence` | number of this execution | the one that has just ended |
| 16 | `u64` | `length` | bytes of a message for the function | as received |
| 24 | `i64` | `level` | a number for the function, such as the level of a log | its answer, if it gives one |

The client runs only what it has registered: for any other value it prints a warning, and answers that there is no
result.

The same message therefore says that the previous function has ended, and asks for the next. If there is none
the server answers after 200 ms, so that it notices a client that went away. When `length` is not 0 the client
asks for the message with `gvirtusLogMessage`. A function that gives back more than a number sends it with
`gvirtusHostAnswer`, before it asks for the next.

If the server waits for an answer and the client has not asked for 10 seconds, without being in the middle of a
function, it goes on without. While the client runs a function, the requests of that function have flag 2: the
server must not ask for another one in the meantime, since nobody would run it.

## Internal routines

Most requests have the name of the CUDA function that the program called. Those whose arguments need another
form use a routine of GVirtuS, whose name starts with `gvirtus`. These belong to the core:

| Routine | Purpose |
| --- | --- |
| `gvirtusSession`, `gvirtusLane` | [open](#opening-a-connection) a connection |
| `gvirtusServers` | first request of a client: the [other servers](#other-servers) whose devices it sees |
| `gvirtusAddresses` | before any request that uses CUDA: the [addresses that the client uses](#addresses-of-the-client), to be avoided for device memory |
| `gvirtusSynchronizeOwner` | waits for all the work of the device that owns an address: before a copy between two servers |
| `gvirtusLost` | tells that a one-way request [did not leave](#order) |
| `gvirtusMemcpyUpload`, `gvirtusMemcpyDownload` | [large copies](#large-copies) |
| `gvirtusHostLink` | makes on the server the counterpart of a block of pinned memory. The client sends the address that it would like, its own, or null; the reply has the one that was given |
| `gvirtusHostUnlink` | releases a counterpart that has the address of the client. The others are released by `cudaFreeHost` |
| `gvirtusHostWrite`, `gvirtusHostPatch` | memory shared with the GPU: the content of a block, or the parts that changed |
| `gvirtusHostRead`, `gvirtusHostReadNow` | the content of a block, after waiting for the GPU or at once |
| `gvirtusHostPoke`, `gvirtusHostPeek`, `gvirtusWorkLink`, `gvirtusWorkPoke`, `gvirtusWorkPeek`, `gvirtusWorkUnlink` | host memory and work areas that a [graph](data-flow.md#arrays-for-the-kernels-in-host-memory) uses |
| `gvirtusHostResults` | waits, and returns results that a kernel wrote in memory of the server |
| `gvirtusCaptureState` | is this stream being captured? |
| `gvirtusNextCallback`, `gvirtusLogMessage`, `gvirtusHostAnswer` | [functions of the program](#functions-of-the-program) |
| `gvirtusLoadFatBinary`, `gvirtusKernelParameters`, `gvirtusLaunchKernel` | code of the program, layout of the parameters of a kernel, launch |
| `gvirtusExportHandle`, `gvirtusImportHandle` | memory shared between two clients |

The others are in `plugins/generated/overrides`, next to the functions that use them.

Four of them are sent while another request is being prepared, and do not follow the format of the
[arguments](#arguments): there is no size of the results, and numbers are not aligned.

| Routine | Payload | Payload of the reply |
| --- | --- | --- |
| `gvirtusHostWrite` | `u64` address, `u64` size, content at offset 16 | empty |
| `gvirtusHostPatch` | `u64` address, `u64` count, for each part `u64` offset and `u64` size; then the contents, each aligned | empty |
| `gvirtusHostRead`, `gvirtusHostReadNow` | `u64` address, `u64` size | the content |

`gvirtusHostRead` with size 0 only waits for the GPU.

## Transports

Each transport gives the same: bytes in order, and the end of the stream when the peer closes. None adds anything to the
messages above.

**TCP.** The stream is that of the socket, without further framing. Small writes are collected up to 64 KiB and
sent at the end of the message, with `TCP_NODELAY`: a small request is one segment.

**RDMA.** A reliable connected queue pair, opened with the connection manager (`RDMA_PS_TCP`). The stream is cut in
`SEND` messages of at most 64 KiB, whose boundaries mean nothing. Each side has 64 buffers for data and 4 more, posted
before the connection is established. The immediate value of each message, in network byte order, is the number of
buffers that the sender has freed since the previous one: the peer may have at most 64 messages in flight. A message
without content only returns buffers, and is sent when 32 are free. An empty `RDMA WRITE` is a probe. Until version 10
the messages had 256 KiB, and the buffers were 32: the two sides must agree, since a message larger than the buffer
ends the connection. The messages of the session are small, so that a different version is still told.

**UCX.** The stream is cut in messages of at most 1 MiB with the tag `0x47560001`, which UCX delivers in order,
with at most 8 in flight. An empty one is the end of the stream. If the peer dies when only a part of a message has
arrived, UCX never ends its reception: who waits for it gives up 2 seconds after UCX says that the connection closed.
When the connection opens, each side sends one byte, 1, the client first: only then it is known to work.
If UCX opened it over TCP, each side then has the system probe the socket of the opening, which stays open and carries
nothing else: after 15 s of silence, every 5 s, 6 times. Its end is the end of the connection.

A library for another transport implements `Communicator`. If its connections cannot move to another process it
says so (`Inheritable`), and provides `SessionListener`.

## Limits and times

| What | Value |
| --- | --- |
| name of a function | 512 bytes |
| payload of a request | 2^40 bytes. Memory grows with what arrives, not with what is announced |
| session request | 1024 bytes |
| lanes | 16 |
| intervals of addresses that a client sends | 1024 |
| other servers, devices of a client | 31, 1024 |
| part on a lane | 4 KiB to 16 MiB; the client uses 1 MiB |
| blocks for a copy on the lanes | 16 to 64 MiB of pinned memory, at most 64 blocks |
| blocks for a copy on one connection | 4, of 256 KiB to 2 MiB |
| text of a reply | 2^30 bytes for each of the two; the rest follows with the next |
| from the connection to the session request, however fast its bytes arrive | 15 s |
| TLS handshake, all of it | 15 s |
| wait of the client for the connection (TCP), and for the session reply | 20 s, 60 s |
| connections of a session not yet authenticated | 64: see [Security](security.md#before-authentication) |
| clients that have not yet a session | 128 |
| client gone during a request, or only lanes left and one that waits for a request | the session ends after 5 s |
| UCX: a message that has arrived only in part, after the connection closed | 2 s, then the call fails |
| peer that cannot be reached | see [Data flow](data-flow.md#when-something-fails) |

Requests for large copies are not subject to the limit of the payload, since they are never kept in memory.

## An example, byte by byte

These bytes were captured on TCP between the client library of this version and a small server written for the purpose
in Python, which shares no code with GVirtuS. That was version 8. The two messages of the session, the only ones here
that changed, were then exchanged again with the real server of version 10. Version 11 changes only its own number,
and RDMA. The program sets 4096 bytes of device memory to zero, then asks how many devices there are. There is no
security.

**Session request**: 40 + 14 + 53 bytes.

```text
47 56 53 33  0e 00  00 00   35 00 00 00 00 00 00 00      GVS3, name of 14 bytes, no flags, payload of 53
00 00 00 00 00 00 00 00     00 00 00 00 00 00 00 00      order 0, after 0
fd 2b 69 dc  00 00 00 00                                 check
67 76 69 72 74 75 73 53 65 73 73 69 6f 6e                gvirtusSession
21 00 00 00 00 00 00 00     21 00 00 00 00 00 00 00      33, twice
34 61 63 36 36 39 35 62 33 36 64 39 35 32 66 35          4ac6695b36d952f5
30 39 34 38 61 64 66 65 65 38 35 33 36 37 62 64  00      0948adfee85367bd, zero
0a 00 00 00                                              version 10
```

**Session reply**: 40 + 16 bytes.

```text
00 00 00 00  00 00 00 00    00 00 00 00 00 00 00 00      code 0, no deferred error, 0 seconds
10 00 00 00 00 00 00 00     00 00 00 00  00 00 00 00     payload of 16, no text
0c ac ea 1d  00 00 00 00                                 check
0a 00 00 00  00 00 00 00  10 00 00 00  01 00 00 00       version 10, same port, 16 lanes, new session
```

**`cudaMemset(0x7f0000001000, 0, 4096)`**: one-way, 40 + 10 + 72 bytes, and no reply.

```text
47 56 53 33  0a 00  01 00   48 00 00 00 00 00 00 00      GVS3, name of 10 bytes, one-way, payload of 72
01 00 00 00 00 00 00 00     00 00 00 00 00 00 00 00      order 1, after 0
a6 4d bd fe  00 00 00 00                                 check
63 75 64 61 4d 65 6d 73 65 74                            cudaMemset
00 00 00 00 00 00 00 00     00 00 00 00 00 00 00 00      no results; alignment
01 00 00 00  00 00 00 00 00 00 00 00 00 00 00 00         Opaque
00 10 00 00 00 7f 00 00     00 00 00 00 00 00 00 00      the address
00 00 00 00  00 00 00 00 00 00 00 00 00 00 00 00         value 0
00 10 00 00 00 00 00 00                                  4096 bytes
```

**`cudaGetDeviceCount(&n)`**: two-way, after the previous one. 40 + 18 + 40 bytes.

```text
47 56 53 33  12 00  00 00   28 00 00 00 00 00 00 00      GVS3, name of 18 bytes, no flags, payload of 40
00 00 00 00 00 00 00 00     01 00 00 00 00 00 00 00      order 0, after 1
dc fb 82 2f  00 00 00 00                                 check
63 75 64 61 47 65 74 44 65 76 69 63 65 43 6f 75 6e 74    cudaGetDeviceCount
14 00 00 00 00 00 00 00     00 00 00 00 00 00 00 00      results: at most 20 bytes, 4 and 16
04 00 00 00  00 00 00 00 00 00 00 00 00 00 00 00         Out
04 00 00 00 00 00 00 00                                  4 bytes
```

The reply, of 40 + 4 bytes, says that there are two devices:

```text
00 00 00 00  00 00 00 00    00 00 00 00 00 00 00 00      code 0, no deferred error, 0 seconds
04 00 00 00 00 00 00 00     00 00 00 00  00 00 00 00     payload of 4, no text
81 fc 73 94  00 00 00 00                                 check
02 00 00 00                                              2
```

The same server also received copies of 300 000 bytes on one connection, and of 8 400 953 bytes on four lanes,
and sent them back: the content was the same. It is not part of the sources: it does not execute anything.

## Changing the protocol

* A change of the format increases `kSessionVersion`. If the header itself changes, `magic` changes too. A new routine
  that the other side can ignore does not: `gvirtusAddresses` and `gvirtusServers` were added to version 10.
* `Call` and `Arguments` change together: both sides must read and write the same things in the same order.
* A new length that arrives from the network is checked before it is used. `tests/backend/ArgumentsTest.cpp` has
  the malformed requests.
* A new wait needs an answer to: what if the other side is dead?
* Update this page, and the figures drawn by `docs/figures/diagrams.py`.

The tests are `backend-arguments`, `lanes`, `pack`, `tcp-communicator-lifecycle`, `secure-communicator` and
`client-functions`, which need no GPU, `session`, which needs none but only runs on Linux, and
`tests/acceptance/protocol_faults.py`, which needs one: see [CI/CD](development/ci-cd.md). What was considered and
left out is in the [plan of the protocol](development/protocol-plan.md).
