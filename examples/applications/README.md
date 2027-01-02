# Five applications, natively and with a remote GPU

CUDASW++ (search of protein sequences), LAMMPS and GROMACS (molecular dynamics), GPU-BLAST and MCX (light in tissues) run unmodified with the GPU in their own
computer, and then with the GPU in another: over InfiniBand with RDMA, over InfiniBand with TCP/IP, and over gigabit
Ethernet. The scripts measure time, energy and sharing of a GPU, and check that each result is the native one: to the
last digit, except for GROMACS, whose native runs already differ from each other.

| | What runs | What it stresses |
| --- | --- | --- |
| [CUDASW++ 4](https://github.com/asbschmidt/CUDASW4) | its 20 queries, of 144 to 5478 residues, against Swiss-Prot; a process for each | long kernels, one large copy |
| [LAMMPS](https://www.lammps.org) | `in.lj` and `in.eam` of its benchmarks, five times larger in each dimension: 4 000 000 atoms, 100 steps | two large copies at each step around a kernel of a few milliseconds: the hard case |
| [GPU-BLAST](https://sahinidis.coe.gatech.edu/software/bioinformatics-software/gpu-blast) 1.1 | 15 queries of its authors, of 2 to 1400 residues, against 6 031 291 sequences of `env_nr` | much work of the processor, and copies of the whole database |
| [MCX](https://github.com/fangq/mcx) | three volumes crossed by 10^8 photons each, by the Monte Carlo method: [below](#mcx) | one long kernel, and one large copy of the result |
| [GROMACS](https://www.gromacs.org) 2026.4 | a protein in water and a box of water, of its benchmarks, each with the steps on the GPU and on the processor: [below](#gromacs) | about 20 calls at each step of 1 ms, and copies of 1.6 MB |

## Run

```bash
R=$HOME/gvirtus-eval CUDA=/usr/local/cuda bash scripts/setup.sh fetch    # then cudasw, lammps, blast, env_nr, mcx, gromacs
```

`setup.sh` and `evaluate.sh` print what each step needs when they run without arguments. The second runs on a computer
that reaches by `ssh` a node with the GPU and one without, which share the directory `$R`, as in a cluster:

```bash
GPUNODE=gpu1 GPU=0 CLIENT=cpu1 IB=10.0.1.1 ETH=10.0.0.1 bash evaluate.sh cudasw 3
```

```bash
python3 scripts/collect.py data
```

The servers ask for authentication, with a key that the script makes in `$R/work`. It starts them on the addresses that you
give, and stops them at the end.

## Files

| File | Content |
| --- | --- |
| `scripts/setup.sh` | gets the programs and the databases from their authors, and builds them. It says which corrections the sources of 2013 need today |
| `scripts/evaluate.sh` | the measurements |
| `scripts/copies.cpp` | bandwidth with the contents of given files. Here, arrays that LAMMPS copied |
| `scripts/collect.py` | medians, overheads, and comparison of the results |
| `data/*.csv` | every run, as measured |
| `data/bandwidth.csv` | path, round, content, bytes, GB/s to the device and to the host |
| `data/gromacs-starts.csv` | first step of GROMACS, 20 times on each path: how far results that are right may be |
| `data/nodes.csv` | the processors of the two nodes compared, without a GPU |
| `data/summary.csv`, `data/phases.csv` | what `collect.py` makes of them |

## Results

Medians of three rounds or more, in seconds, with the difference from native execution. Tesla V100 (PCI Express 3), InfiniBand at
56 Gb/s. **Every run gave the native result**, GROMACS within [the limits below](#gromacs). Read [below](#how-to-read-them) before
comparing: differences of 2 or 3% in favour of the remote GPU come from the nodes.

| | Native | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: |
| CUDASW++, 20 queries | 70.2 | 65.7 (-6.5%) | 66.5 (-5.3%) | 106.8 (+52.0%) |
| GPU-BLAST, 15 queries | 199.3 | 192.0 (-3.7%) | 190.7 (-4.3%) | 304.2 (+52.6%) |
| LAMMPS `in.eam` | 17.6 | 18.6 (+6.2%) | 19.5 (+10.9%) | 126.1 (+618.5%) |
| LAMMPS `in.lj` | 13.5 | 14.7 (+9.0%) | 15.0 (+10.8%) | 108.7 (+705.0%) |

Before packing, LAMMPS with RDMA took 9.6% more than native with `in.eam`, and 11.5% with `in.lj`.

| `in.lj` several times on one GPU | 1 | 2 | 4 |
| --- | ---: | ---: | ---: |
| Native, s | 13.7 | 14.5 | 15.5 |
| InfiniBand, RDMA, s | 14.7 | 15.3 | 16.7 |

## MCX

Three of its built-in cases, each with 10^8 photons (`PHOTONS` changes it). Each is one long kernel, with one copy of the
result at the end: the opposite of LAMMPS. Medians of three rounds, in seconds; the 45 files written, compared byte by byte, are
the native ones.

| Case | Copied back | Native | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cube60`, one material | 1.7 MB | 1.63 | 1.68 (+2.7%) | 1.65 (+0.8%) | 1.99 (+21.8%) |
| `skinvessel`, a vessel in the skin | 64 MB | 12.88 | 12.90 (+0.2%) | 12.91 (+0.2%) | 13.44 (+4.3%) |
| `spherebox`, a sphere in a box, 50 intervals of time | 86 MB | 3.17 | 3.23 (+1.9%) | 3.21 (+1.3%) | 3.86 (+21.8%) |

* **This example made GVirtuS faster.** With RDMA the one copy of the result opened six connections first, for longer than
  the copy itself. They are now opened together, and only when a program copies enough to repay them: see
  [Performance](../../docs/performance.md#the-first-large-copy). Before, the overheads with RDMA were 3.2, 1.9 and 5.6%: path `before`
  of `data/mcx.csv`, commit 21815d5.
* **The result can be compared byte by byte.** This version adds the light in integers of 64 bits, whose sum does not depend on
  the order of the threads. With the seed of the case and `-A 2`, each thread has the same photons at each run. Native runs agree with
  each other: `collect.py` fails if they do not.
* **The number of threads depends on the model of the GPU**, and so does the result. Compare runs on the same model only.
* **Photons on the detectors are left out** (`-d 0`), because their order changes at each run.
* **The runtime must be shared.** The makefile of MCX links the static one: `setup.sh` changes this, and fails if it did not.
* **The progress bar** (`-D P`, not used here) reads pinned memory while the kernel runs. From its sources, we expect that with GVirtuS
  that read waits for the kernel, so that the bar would only move at the end. Not tried.
* The remote runs had the quieter node, as [below](#how-to-read-them). It was not measured how much this is worth for MCX:
  differences of 2 or 3% say little.

```bash
GPUNODE=gpu1 GPU=0 CLIENT=cpu1 IB=10.0.1.1 ETH=10.0.0.1 bash evaluate.sh mcx 3
```

## GROMACS

Two inputs of its authors: `adh`, an enzyme in water, 134 000 atoms, 5000 steps; `water`, 1 536 000 atoms, 400 steps. All the forces are
computed on the GPU. The atoms are moved there too (`-update gpu`), or by 8 threads of the processor (`-update cpu`): then positions and
forces cross the network at each step. Medians of three rounds. Time of a step, in ms, as GROMACS reports it:

| Case | Native | InfiniBand, RDMA, before | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adh-gpu` | 0.990 | 1.130 (+14.1%) | 1.093 (+10.4%) | 1.246 (+25.9%) | 6.78 (×6.9) |
| `adh-cpu` | 1.545 | 2.047 (+32.5%) | 1.921 (+24.3%) | 2.584 (+67.2%) | 31.1 (×20) |
| `water-gpu` | 17.31 | 18.24 (+5.4%) | 18.17 (+5.0%) | 18.31 (+5.8%) | 71.5 (×4.1) |
| `water-cpu` | 22.23 | 27.71 (+24.7%) | 27.29 (+22.8%) | 27.33 (+23.0%) | 307 (×14) |

Whole process, in seconds:

| Case | Native | InfiniBand, RDMA, before | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adh-gpu` | 8.48 | 9.28 (+9.5%) | 9.06 (+6.8%) | 9.81 (+15.7%) | 37.6 (+343.2%) |
| `adh-cpu` | 11.36 | 13.84 (+21.8%) | 13.22 (+16.4%) | 16.52 (+45.3%) | 159.3 (+1301.5%) |
| `water-gpu` | 10.02 | 10.52 (+5.0%) | 10.46 (+4.4%) | 10.54 (+5.2%) | 32.0 (+218.9%) |
| `water-cpu` | 12.02 | 14.32 (+19.1%) | 14.14 (+17.6%) | 14.15 (+17.7%) | 126.5 (+951.7%) |

* **With a remote GPU, use `-update gpu`.** It is also faster natively.
* **This example made GVirtuS faster** with RDMA: see [Performance](../../docs/performance.md#copies-at-each-step). The path `before` is
  commit 9528eb1. What remains with the steps on the processor is mostly the copies, which the network carries at half the speed of the bus.
* **The results cannot be compared digit by digit.** Threads add forces in any order, and two native runs already end with different
  atoms; `-reprod`, which should prevent it, refuses a GPU. So `collect.py` compares energies, temperature and pressure of the
  first step, which agree to 5 or 6 digits (the pressure of `water` to 3), and the averages of the run, with limits written in the script. All 60 runs are within them.
* **How the limit of the pressure was chosen.** In `water` it is -82 bar, a small difference of large terms. A first limit, 0.03% of the value, refused
  one of the native runs too. The first step was then repeated 20 times on each path: it varies by 0.014 bar (standard deviation) natively and
  0.015 with RDMA, and the limit is now 0.07 bar. An error smaller than these limits would not be seen.
* **The runtime must be shared**: `setup.sh` asks CMake for it, and fails if it is not.
* The balance of the work between processor and GPU is fixed (`-notunepme`): it would change from run to run. 8 threads, `THREADS` changes it.
* Not tried: several GPUs, MPI, and AMBER, CHARMM or free energy inputs.

```bash
GPUNODE=gpu1 GPU=0 CLIENT=cpu1 IB=10.0.1.1 ETH=10.0.0.1 bash evaluate.sh gromacs 3
```

## How to read them

* **Time is that of the whole process, and some overheads are below zero.** Natively the driver pins the host memory that a
  program asks for, page by page: we measured 0.11 s for 256 MiB and 0.46 s for 1 GiB, and something less to release it.
  The client of GVirtuS gives ordinary memory, at once. CUDASW++ asks for such buffers and, with the database already on the
  GPU, hardly uses them: this is worth 0.2 s at the start, and more at the end, while the search takes the same time. The GPU is
  not faster because it is remote.
* **The node without a GPU was faster.** The one with the GPU also worked for others. The same programs without any GPU took
  there 3.0% more (GPU-BLAST), and 1.8% and 2.0% more (LAMMPS): see `data/nodes.csv`. The programs with a remote GPU ran on the quiet
  node. This explains most of what GPU-BLAST seems to gain, and on equal nodes the overheads of LAMMPS with InfiniBand would be
  about two points higher than in the table: 11% for `in.lj` and 8% for `in.eam` with RDMA.
* **The paths take turns** in each round, and a run is repeated if another program used its GPU in the meantime. The other
  GPUs of the node, and the network, were used by other people.
* **The joules of the processors** are those of the node where the program ran. The node of the GPU was shared, so that the
  native ones include the work of others, and those of the server are not known. On Ethernet the node of the client was
  shared too.
* **Ethernet** was measured at the same time as the rest, from another node and on another GPU of the same server.
* **The version measured** had the copies of this one. Three corrections came later, or between two programs: see
  [Evaluation](../../docs/evaluation.md). They concern the client library, the release of a GPU and the end of a session.
* `before` is GVirtuS without [packing](../../docs/data-flow.md#packing), commit 05dcc3a; for MCX, commit 21815d5; for GROMACS, commit 9528eb1.
* `shared` counts in `case` the runs of `in.lj` that were on the GPU together; its time is that of the last one.
