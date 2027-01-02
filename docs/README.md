# GVirtuS documentation

GVirtuS lets a program use a GPU that is not in the machine, container or virtual
machine where it runs. The program is not modified: it calls the CUDA libraries, and
GVirtuS executes the calls on a server that owns the GPU.

| Chapter | Question it answers |
| --- | --- |
| [Architecture](architecture.md) | What are the parts, and why is it built this way? |
| [Data flow](data-flow.md) | What happens between a call and the GPU, and what makes it fast? |
| [Communication protocol](protocol.md) | What exactly do client and server send to each other? |
| [CUDA coverage](cuda-coverage.md) | Which calls work, and which do not? |
| [Security](security.md) | Who can use the server, and what can be read on the network? |
| [Deployment](deployment.md) | How do I install it on clusters, containers, virtual machines, Raspberry Pi, macOS; with PyTorch, TensorFlow, MPI and OpenMP? |
| [Performance and features](performance.md) | What does it do, and how fast is it in each environment, compared with native execution? |
| [Five applications](../examples/applications/README.md) | How long do CUDASW++, LAMMPS, GPU-BLAST, MCX and GROMACS take with the GPU in another computer, and how is it measured? |
| [Example: several GPUs](../examples/multigpu/README.md) | How do programs without a GPU use one, several, or those of several machines, with and without MPI? |
| [Evaluation](evaluation.md) | Are the results correct, and how was it checked? |
| [Example: a language model in PyTorch](../examples/llm/README.md) | How do training and generation with one billion parameters compare with the native ones, on one GPU and on several nodes? |
| [Example: Ollama](../examples/ollama/README.md) | How fast does a language model answer without a GPU, with a local one and with a remote one? |
| [Example: OpenACC](../examples/openacc/README.md) | How do miniWeather and POT3D, whose kernels the compiler writes, run on a remote GPU, and are their results the same? |
| [CI/CD](development/ci-cd.md) | What is checked automatically? |

Those who change the code, people or programs, should start from
[AGENTS.md](../AGENTS.md).

The [plan of the protocol](development/protocol-plan.md) records how the draft called Protocol v2, now
removed, became part of the protocol in use, and what was left out.
