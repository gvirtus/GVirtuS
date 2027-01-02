# Front-ends without a GPU, back-ends with several

Programs run on nodes that have no GPU, and use one, several, or all those of other nodes. Here are the programs, the
scripts that run them natively and through GVirtuS, and what they gave on a cluster: what works, how fast it is, and
whether each result is the native one. There are four ways to give out the GPUs, two kinds of program, and one
[extreme case](#the-extreme-case): a program on the head node of the cluster, with sixteen GPUs of four nodes.

**In short**, on nodes with Tesla V100 and InfiniBand at 56 Gb/s:

* **Every run gave the native result**, bit by bit, whoever offered the GPUs and however many they were.
* **One program without MPI, with five GPUs of three machines**, is 4.1 and 3.7 times as fast as with one native GPU. The same work with
  MPI on the machines of the GPUs: 4.2 and 3.7.
* **With the GPUs of one machine** the time is that of native execution plus 1 to 6%.
* **A bond gives the GPUs out by itself**: six programs that all ask for the first device end in 4.0 seconds, natively in 11.8, and in 4.5 if
  somebody gives a GPU to each by hand.
* **Gigabit Ethernet** is enough for one GPU and few copies. Programs whose GPUs exchange data become slower with more of them.

![Lines: speed with one to five GPUs, natively and through GVirtuS](figures/scaling.svg)

## Ways to expose the GPUs

The back-end decides, in its configuration: see [Deployment](../../docs/deployment.md#which-gpus-a-client-sees).

| Name here | What a program sees | Configuration of the back-end | For |
| --- | --- | --- | --- |
| `each` | every GPU of the back-end, as devices 0, 1, … | `"expose": "each"` | programs that use several GPUs |
| `bond` | one device. Each process gets the GPU with fewest processes | `"expose": "bond"` | many programs, or MPI programs with a process for each GPU, none of which has to choose |
| `all` | the GPUs of every back-end, as devices of one computer | `each`, and `"remote": [...]` | programs that use more GPUs than a node has, without MPI |
| `pool` | one device, of any back-end | `bond`, and `"remote": [...]` | as `bond`, on the whole cluster |

A bond does not make one process faster than one GPU: it shares processes out.

## Programs

| Program | What it does | What it stresses |
| --- | --- | --- |
| [`jacobi`](src/jacobi.cu) | heat on a plate, in double precision. At each iteration neighbours exchange a row, and the largest change is read | short kernels, many small copies, waits: the hard case |
| [`nbody`](src/nbody.cu) | gravity, each body with each other. At each step all positions are exchanged | long kernels: the easy case |
| [`copies`](src/copies.cu) | bandwidth of all the GPUs together, with random bytes; time of a small read and of an empty kernel; copies between GPUs | the network |
| [`features`](src/features.cu) | 30 things that programs do with CUDA, one GPU or several, with and without MPI. Each prints a result that must be the native one | correctness |

Each is built twice, for one process and, with `_mpi`, for several. `jacobi` and `nbody` print a digest of all their output, bit by bit,
which does not depend on how many GPUs were used: one number says that a run is right.

## Run it

You need nodes with GPUs, one or more nodes without, a directory that all see at the same path, and `ssh` without a password from
where you start to all of them. MPI is optional.

1. Build GVirtuS with the CUDA toolkit, and install it in the shared directory:

   ```bash
   GVIRTUS_HOME=$HOME/gvirtus-multigpu/inst cmake -S . -B build -DGVIRTUS_CUDA_ROOT=/usr/local/cuda && cmake --build build -j 8 && cmake --install build
   ```

2. Describe the cluster: copy [`scripts/settings.example.sh`](scripts/settings.example.sh), and change names, GPUs and networks.

   ```bash
   cp examples/multigpu/scripts/settings.example.sh my-cluster.sh
   ```

   ```bash
   export SETTINGS=$PWD/my-cluster.sh
   ```

3. With a scheduler, get the nodes first. [`scripts/hold.sbatch`](scripts/hold.sbatch) does it with Slurm, and prints which GPUs you got.

4. Build the programs, and start the back-ends. The script writes their configurations and a key in `$R/work`: every back-end asks for it.

   ```bash
   bash examples/multigpu/scripts/bench.sh build
   ```

   ```bash
   bash examples/multigpu/scripts/bench.sh start
   ```

5. What works? Then compare with the native execution.

   ```bash
   bash examples/multigpu/scripts/bench.sh features
   ```

   ```bash
   python3 examples/multigpu/scripts/compare.py ~/gvirtus-multigpu/results/features.csv
   ```

6. How fast is it? The experiments are `copies`, `single`, `all`, `mpi` and `throughput`; the number is that of the rounds.

   ```bash
   bash examples/multigpu/scripts/bench.sh single 3
   ```

   ```bash
   python3 examples/multigpu/scripts/collect.py ~/gvirtus-multigpu/results examples/multigpu/data/summary.csv
   ```

   ```bash
   python3 examples/multigpu/scripts/charts.py
   ```

7. Stop the back-ends.

   ```bash
   bash examples/multigpu/scripts/bench.sh stop
   ```

`PATHS`, `MODES`, `STEPS` and `PROGRAMS` limit what runs, as in `PATHS="native ib" MODES=all STEPS="1 4 8"`. Without arguments `bench.sh` lists its commands.
To try a program of yours with one of the configurations:

```bash
GVIRTUS_CONFIG=~/gvirtus-multigpu/work/client.gpu1.all.ib.json ~/gvirtus-multigpu/inst/bin/gvirtus-run ./my_program
```

## Files

| File | Content |
| --- | --- |
| `scripts/bench.sh` | configures and starts the back-ends, and runs the experiments |
| `scripts/rank.sh` | starts one process on the right path, with the right GPU |
| `scripts/compare.py`, `collect.py`, `charts.py` | features, medians and checks, figures |
| `scripts/hold.sbatch`, `extreme.sbatch` | jobs for Slurm |
| `data/cluster`, `data/head-node` | every run, as measured. `summary.csv` and `extreme.csv` have their medians |

Lines of `jacobi` and `nbody`: path, way to expose, `single` or `mpi`, GPUs, round, program, processes, GPUs of a process, size, steps,
seconds, a number for the residual or the energy, digest.

## Results

Nodes with Tesla V100 SXM2 of 32 GB (PCI Express 3, NVLink within a node) and two Xeon Gold 5218; front-ends with the same processors and no
GPU. InfiniBand at 56 Gb/s with RDMA, gigabit Ethernet with TCP, `authenticate`. CUDA 12.8, Open MPI 5.0.11. Five GPUs: three in
a node, one in each of two others. Medians of three rounds, seven for MPI with 4 and 5 GPUs, in seconds, with the difference from native execution.

### One program, the GPUs of one machine

| GPUs | `jacobi`, native | InfiniBand | Ethernet | `nbody`, native | InfiniBand | Ethernet |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.157 | 1.192 (+3.0%) | 1.206 (+4.2%) | 1.723 | 1.745 (+1.3%) | 2.263 (+31.3%) |
| 2 | 0.589 | 0.621 (+5.4%) | 0.680 (+15.5%) | 0.776 | 0.783 (+0.8%) | 1.475 (+90.0%) |
| 3 | 0.407 | 0.431 (+5.8%) | 0.554 (+36.0%) | 0.566 | 0.575 (+1.6%) | 1.457 (+157.4%) |

### The GPUs of three machines

Without MPI there is no native execution to compare with: the program cannot see the GPUs of another machine. The reference is MPI.

| GPUs | `jacobi`, native with MPI | One process, InfiniBand | MPI, InfiniBand | One process, Ethernet | MPI, Ethernet |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.157 | 1.193 | 1.189 | 1.202 | 1.203 |
| 2 | 0.602 | 0.616 | 0.614 | 0.687 | 1.357 |
| 3 | 0.414 | 0.430 | 0.425 | 0.531 | 3.058 |
| 4 | 0.321 | 0.328 | 0.322 | 1.502 | 3.942 |
| 5 | 0.275 | 0.282 | 0.273 | 2.660 | 4.072 |

| GPUs | `nbody`, native with MPI | One process, InfiniBand | MPI, InfiniBand | One process, Ethernet | MPI, Ethernet |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.743 | 1.747 | 1.745 | 2.261 | 2.276 |
| 2 | 0.803 | 0.780 | 0.786 | 1.472 | 1.683 |
| 3 | 0.596 | 0.577 | 0.612 | 1.467 | 1.937 |
| 4 | 0.478 | 0.476 | 0.525 | 1.631 | 1.582 |
| 5 | 0.463 | 0.471 | 0.504 | 1.799 | 1.836 |

MPI is here with `each`; the other ways are in `data/summary.csv`. The fourth GPU is in the second machine: over Ethernet the rows that `jacobi` exchanges
then cross the network twice, and the program stops gaining.

### Many programs

![Bars: time to the end of the last of 1, 3 and 6 programs](figures/throughput.svg)

Copies of `nbody` with one GPU, started together, on the three GPUs of a machine, or on five of three machines. Seconds to the end of the last:

| Programs | Native, nobody chooses | Native, a GPU given by hand | `bond` | `pool` | `bond`, Ethernet | `pool`, Ethernet |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.93 | 1.87 | 1.88 | 2.01 | 2.45 | 2.34 |
| 3 | 6.03 | 2.11 | 2.03 | 2.29 | 3.16 | 2.96 |
| 6 | 11.79 | 4.51 | 4.01 | 3.73 | 5.36 | 4.77 |

### Copies

All GPUs together, 256 MiB each (16 over Ethernet) of random bytes, in GB/s; then microseconds.

| | To the device | To the host | From the first GPU to the last | Read 4 bytes | Empty kernel and wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native, 1 GPU | 12.4 | 13.1 | | 7.8 | 6.6 |
| Native, 3 GPUs | 18.5 | 19.8 | 11.3 | 7.8 | 6.7 |
| InfiniBand, 1 GPU | 5.7 | 5.7 | | 12.8 | 11.7 |
| InfiniBand, 3 GPUs | 6.2 | 6.2 | 11.2, same machine | 12.8 | 11.9 |
| InfiniBand, 5 GPUs of 3 machines | 6.3 | 6.2 | 6.0, another machine | 13.0 | 12.1 |
| Ethernet, 1 GPU | 0.12 | 0.12 | | 117 | 174 |
| Ethernet, 5 GPUs of 3 machines | 0.12 | 0.12 | 0.09, another machine | 117 | 203 |

The adapter of the front-end is the limit: more GPUs do not bring more bandwidth. GPUs of one machine exchange data without the front-end, hence
at the native speed.

### How to read them

* **The nodes are shared.** Other users had work on other GPUs and processors of the same nodes. One of the rounds with four and five GPUs was slower for all, natively too; no run was left
  out, and four rounds were added. The extremes are in `data/summary.csv`. Differences under 5% between two columns mean nothing.
* **The front-ends are a little faster.** A test of the processor alone, without a GPU, took 4 to 5% less on the front-end than on the
  first back-end, which was busier. What the programs do on the processor is favoured by that; the overheads may be larger by as much.
* `nbody` gains more than twice with two GPUs, natively too. We did not look for the reason.
* At 262 144 bodies and five GPUs the exchange of positions costs as much as the forces: more GPUs need more bodies.

## Features

`bench.sh features`, with all the paths: InfiniBand and Ethernet gave the same table.

| | `each` | `bond` | `all` | `pool` |
| --- | --- | --- | --- | --- |
| 15 features of one GPU, and threads of the host: copies, kernels, streams, events, textures, atomics, managed and mapped memory, pools, graphs, functions of the host, `printf`, errors, cuFFT, cuBLAS | native | native | native | native |
| Several devices: different ones, all, a thread for each, copies, large copies, copies for a stream of another one, the stack of contexts, pinned memory used from two, events from one to another | native | one device | native | one device |
| A kernel that reads the memory of another GPU | native | one device | not offered between machines | one device |
| Memory shared by two processes | native | native | native | **only if both are on one machine** |
| MPI with pageable, pinned and device memory | native | native | native | native |

"Not offered": the program is told that it cannot, and uses copies. In a `pool` two processes can get GPUs of different machines, which have no memory in common:
opening the memory of the other is then an error. Use `bond` for programs that do it. All the limits are in
[CUDA coverage](../../docs/cuda-coverage.md#gpus-of-several-machines).

## The extreme case

The head node of the cluster has no GPU. A program there, of one process, sees the sixteen GPUs of four nodes as its own.
[`scripts/extreme.sbatch`](scripts/extreme.sbatch) keeps the four nodes, starts a back-end on each, runs the program on the head node with 1 to 16 GPUs, and then the
reference on the nodes of the GPUs, with MPI.

```bash
sbatch --export=ALL,SETTINGS=$PWD/extreme.sh,OUT=$HOME/gvirtus-multigpu/results-extreme scripts/extreme.sbatch
```

The settings are those of any cluster, with all the GPUs of the four nodes, the head node as the only front-end, and a directory and ports of their own:

```bash
WORK=$R/work16
BACKENDS="gpu1:0,1,2,3 gpu2:0,1,2,3 gpu3:0,1,2,3 gpu4:0,1,2,3"
CLIENTS="head"
PORT=24900
JACOBI="-n 32768 -i 200"
NBODY="-n 1048576 -i 10"
```

**Sixteen GPUs have not been measured yet**: they were never free at the same time. What follows is the same script, on the same head node, with the five GPUs
of three machines that we had. The results were the native ones. Seconds, medians of three rounds:

| GPUs | `jacobi` 32768 x 200, native with MPI | From the head node, one process | `nbody` 524288 x 10, native with MPI | From the head node, one process |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.756 | 5.145 | 6.775 | 6.349 |
| 2 | 2.350 | 3.015 | 3.572 | 3.567 |
| 3 | 1.712 | 1.734 | 2.704 | 2.755 |
| 4 | 1.349 | 1.335 | 1.708 | 1.635 |
| 5 | 1.003 | 1.229 | 1.422 | 1.476 |

![Lines: speed from the head node with one to five GPUs, and natively](figures/extreme.svg)

These vary much more than the others, up to 50% between rounds: everybody works on a head node, and its processor is of another kind. They show that
it works and scales, not a difference of some percent.

## What was not measured

* Sixteen GPUs, and more than three in one machine.
* UCX, and encryption, with several back-ends.
* The speed of the version of today. The times above are of the one before the client was made safe for threads, OpenMP and MPI, and
  before pinned memory had one address on both sides; the features were checked again after both.
* Machines with different GPUs, and programs other than these with the GPUs of several machines, apart from the
  [tests of correctness](../../docs/evaluation.md#gpus-of-several-machines).
