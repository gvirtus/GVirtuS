# GVirtuS documentation

GVirtuS lets a program use a GPU that is not in the machine, container or virtual
machine where it runs. The program is not modified: it calls the CUDA libraries, and
GVirtuS executes the calls on a server that owns the GPU.

| Chapter | Question it answers |
| --- | --- |
| [Architecture](architecture.md) | What are the parts, and why is it built this way? |
| [Data flow](data-flow.md) | What happens between a call and the GPU, and what makes it fast? |
| [CUDA coverage](cuda-coverage.md) | Which calls work, and which do not? |
| [Security](security.md) | Who can use the server, and what can be read on the network? |
| [Deployment](deployment.md) | How do I install it on clusters, containers, virtual machines, Raspberry Pi, macOS; with PyTorch and TensorFlow? |
| [Evaluation](evaluation.md) | Are the results correct, and what does it cost? |
| [CI/CD](development/ci-cd.md) | What is checked automatically? |

Those who change the code, people or programs, should start from
[AGENTS.md](../AGENTS.md).

## Experimental: Protocol v2

The library under `include/gvirtus/protocol` and `include/gvirtus/transport` is a
separate design study, tested on the CPU only. **Programs do not use it**: the
backend and the client libraries speak the protocol described in
[Data flow](data-flow.md#the-message-format). Its documents are kept with its code:

[framing](protocol/protocol-v2.md), [typed CUDA ABI](protocol/typed-cuda-abi.md),
[asynchronous engine](protocol/async-engine.md),
[virtual memory](protocol/virtual-memory.md),
[virtual objects](protocol/virtual-objects.md),
[memory operations](cuda/typed-memory-operations.md),
[kernel metadata](cuda/kernel-metadata.md),
[managed memory](cuda/unified-memory.md),
[support matrix](cuda/api-support-matrix.md),
[transport contract](transports/transport-v2.md),
[TCP](transports/tcp.md), [Unix sockets](transports/unix-socket.md).
