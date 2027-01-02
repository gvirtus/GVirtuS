<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logos/gvirtus-logo-dark.svg">
    <img alt="GVirtuS" src="logos/gvirtus-logo-light.svg" width="420">
  </picture>
</p>

# GVirtuS documentation

*GVirtuS lets a program use a GPU that is not in the machine, container or virtual machine where it runs. The program is
not modified: it calls the CUDA libraries, and GVirtuS executes the calls on a server that owns the GPU.*

[![Opening of the video: a program here, a GPU there](videos/gvirtus-explained.png)](videos/gvirtus-explained.mp4)

The documentation has three parts, for three kinds of reader. Those who want to *use* GVirtuS find manuals, which say
what to do. Those who want to *understand* it find chapters that argue, and can be read in order as the sections of a
paper: problem, design, mechanisms, specification, limits. Those who want to *judge* it find experiments, with their
data and with what they did not cover. A [video of five minutes](videos/README.md) introduces all three.

## Use

| Chapter | Question it answers |
| --- | --- |
| [Getting started](getting-started.md) | How do I run my first program on a remote GPU? |
| [Features](features.md) | What is it for, what does it do, and when should I not use it? |
| [Installation manual](installation-manual.md) | How do I build server and clients, and verify them? |
| [User manual](user-manual.md) | How do I run, configure and observe programs, and what do the errors mean? |
| [Deployment](deployment.md) | What is particular to clusters, containers, virtual machines, boards, macOS, PyTorch, TensorFlow, MPI and Ollama? |

## Understand

| Chapter | Question it answers |
| --- | --- |
| [Architecture](architecture.md) | What are the parts, and why is it built this way? |
| [Data flow](data-flow.md) | What happens between a call and the GPU, and what makes it fast? |
| [Communication protocol](protocol.md) | What exactly do client and server send to each other? |
| [Security](security.md) | Who can use the server, and what can be read on the network? |
| [CUDA coverage](cuda-coverage.md) | Which calls work, and which do not? |
| [The project](project.md) | Where does GVirtuS come from, who wrote it, and how do I cite it? |

## Judge

| Chapter | Question it answers |
| --- | --- |
| [Evaluation](evaluation.md) | Are the results correct, and what did the experiments find? |
| [Performance](performance.md) | How fast is it in each environment, compared with native execution? |
| [Evaluation manual](evaluation-manual.md) | How do I repeat the experiments, and avoid fooling myself? |

A [paper](GVirtuS_Middleware_and_Applications.pdf) gathers the results in a few pages, for those who ask whether their
application would work and how fast. Its [sources](GVirtuS_Middleware_and_Applications/README.md) take the numbers from the
measurements.

Each example is an experiment of its own, with programs, scripts, data and discussion:

| Example | What it shows |
| --- | --- |
| [Eight applications](../examples/applications/README.md) | CUDASW++, LAMMPS, GPU-BLAST, MCX, GROMACS, AutoDock-GPU, WaComM++ and hashcat with the GPU in another computer |
| [A language model in PyTorch](../examples/llm/README.md) | training and generation with one billion parameters, on one GPU and on several nodes |
| [Ollama](../examples/ollama/README.md) | how fast a language model answers without a GPU, with a local one and with a remote one |
| [Several GPUs](../examples/multigpu/README.md) | programs on nodes without a GPU that use one, several, or those of several machines |
| [OpenACC](../examples/openacc/README.md) | miniWeather and POT3D, whose kernels the compiler writes |

## Develop

| Chapter | Question it answers |
| --- | --- |
| [Development manual](development-manual.md) | How is the code organized, and how do I change it? |
| [CI/CD](development/ci-cd.md) | What is checked automatically, and what by hand? |
| [Plan of the protocol](development/protocol-plan.md) | What became of the draft called Protocol v2? |
| [AGENTS.md](../AGENTS.md) | Which rules must a change respect? For people and coding agents |

Logos, with their colours and how to use them, are in [`logos`](logos/README.md).
