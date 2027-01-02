# User manual

*GVirtuS asks nothing of the program, and little of its user: to say where the server is, and to start the program
through a launcher. This chapter describes those two acts, the settings that refine them, and how to read the signs of
a problem. What depends on the place, such as clusters, containers, frameworks and MPI, is in
[Deployment](deployment.md).*

## Concepts

| Term | Meaning |
| --- | --- |
| **Server**, or *back-end* | `gvirtus-backend`, on the machine with the GPU. It listens, and serves many clients |
| **Client**, or *front-end* | the libraries that take the place of those of CUDA in the process of a program |
| **Session** | what a server keeps for one client process: a process of its own, with its CUDA context. It ends with the program |
| **Transport** | how bytes travel: `tcp`, `ib` or `ucx` |
| **Lanes** | further connections of a session, for large copies |

Isolation follows from the third line. Two programs on the same GPU do not see each other, whoever started them,
exactly as two local programs.

## Run a program

Start the server:

```bash
$GVIRTUS_HOME/bin/gvirtus-backend $GVIRTUS_HOME/etc/properties.json
```

On the client, name it and start the program:

```bash
$GVIRTUS_HOME/bin/gvirtus-run -b gpu-server:9999 ./my_cuda_program
```

`gvirtus-run` puts the client libraries before those of NVIDIA, and before the C library. For many programs
`LD_LIBRARY_PATH=$GVIRTUS_HOME/lib/frontend:$GVIRTUS_HOME/lib` is enough, but not for those that

* record library paths, as PyTorch does;
* use [MPI](deployment.md#mpi-and-openmp), which needs other variables too;
* block signals or install handlers for them, with a C library older than 2.34:
  [the reason](data-flow.md#threads-and-processes).

Compile with the shared runtime, since a static one cannot be replaced:

```bash
nvcc -cudart shared program.cu -o program
```

The launcher has two options, and passes everything else to the program:

| `gvirtus-run` | Meaning |
| --- | --- |
| `-b host:port` | the server, in place of the address in the configuration |
| `-c file` | the configuration of the client, in place of `$GVIRTUS_HOME/etc/properties.json` |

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

## Choose transport and protection

The two decisions are independent. The network suggests the transport, and who else can reach it determines the
protection.

![Decision diagram: same machine, InfiniBand, RoCE or other networks, each with its transport and protection](figures/transports.svg)

| Question | Where the answer is |
| --- | --- |
| How much faster is RDMA? | [Performance](performance.md#calls): a round trip takes 11.9 µs instead of 30.3 on the same adapter |
| What does encryption cost? | [Performance](performance.md#security): 3 to 30 µs for a round trip, 1 to 5% of the bandwidth on the cluster |
| Who is kept out by each mode? | [Security](security.md#modes) |

## Write programs that travel well

Any supported program works, but some lose more than others when the GPU is far. The [measures](performance.md) suggest
four rules, which most native programs benefit from as well:

1. **Submit much, wait seldom.** A launch that nobody waits for costs 1 to 2 µs more than natively on any network; one
   that is waited for costs a round trip.
2. **Keep the data on the GPU.** A simulation that moves atoms on the GPU loses 7% with RDMA, and the same one with
   this step on the processor 16% ([GROMACS](../examples/applications/README.md#gromacs)).
3. **Read results together.** Ten small reads are ten round trips; one of ten values is one.
4. **Let the GPU reduce what returns.** With Ollama on gigabit Ethernet, to choose the token on the GPU instead of
   receiving all its scores takes the speed from 56 to 84% of the native one ([7 billion
   parameters](../examples/ollama/README.md#one-chat)).

## Observe

| To know | Use |
| --- | --- |
| which clients use the GPU | `nvidia-smi` on the server: each session is a `gvirtus-backend` process |
| how many requests a program makes, and how many bytes | `GVIRTUS_DUMP_STATS=1` |
| which call caused an error | `GVIRTUS_SYNCHRONOUS=1`, which makes each call wait |
| what the two sides do | `GVIRTUS_LOGLEVEL=10000` |

## When something is wrong

| Symptom | Cause |
| --- | --- |
| a program with MPI stops with a bus error, or its results are wrong, with pinned or managed memory | MPI reads the messages in place: start it with `gvirtus-run`, and see [MPI and OpenMP](deployment.md#mpi-and-openmp) |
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
