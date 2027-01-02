# Eight applications, natively and with a remote GPU

CUDASW++ (search of protein sequences), LAMMPS and GROMACS (molecular dynamics), GPU-BLAST, MCX (light in tissues), AutoDock-GPU
(molecules that bind to proteins), WaComM++ (pollutants in the sea) and hashcat (password recovery) run unmodified with the GPU in their own
computer, and then with the GPU in another: over InfiniBand with RDMA, over InfiniBand with TCP/IP, and over gigabit
Ethernet. The scripts measure time, energy and sharing of a GPU, and check that each result is the native one: to the
last digit, except for GROMACS and two cases of AutoDock-GPU, whose native runs already differ from each other.

| | What runs | What it stresses |
| --- | --- | --- |
| [CUDASW++ 4](https://github.com/asbschmidt/CUDASW4) | its 20 queries, of 144 to 5478 residues, against Swiss-Prot; a process for each | long kernels, one large copy |
| [LAMMPS](https://www.lammps.org) | `in.lj` and `in.eam` of its benchmarks, five times larger in each dimension: 4 000 000 atoms, 100 steps | two large copies at each step around a kernel of a few milliseconds: the hard case |
| [GPU-BLAST](https://sahinidis.coe.gatech.edu/software/bioinformatics-software/gpu-blast) 1.1 | 15 queries of its authors, of 2 to 1400 residues, against 6 031 291 sequences of `env_nr` | much work of the processor, and copies of the whole database |
| [MCX](https://github.com/fangq/mcx) | three volumes crossed by 10^8 photons each, by the Monte Carlo method: [below](#mcx) | one long kernel, and one large copy of the result |
| [GROMACS](https://www.gromacs.org) 2026.4 | a protein in water and a box of water, of its benchmarks, each with the steps on the GPU and on the processor: [below](#gromacs) | about 20 calls at each step of 1 ms, and copies of 1.6 MB |
| [AutoDock-GPU](https://github.com/ccsb-scripps/AutoDock-GPU) | dockings of two ligands, and a list of 20 in one process: [below](#autodock-gpu) | short kernels, managed memory read by the processor at each generation |
| [WaComM++](https://github.com/WaComM/wacommplusplus) | six hours of particles from a river into the sea: [below](#wacomm) | 5 GB of sea copied to the GPU for some milliseconds of kernels |
| [hashcat](https://github.com/hashcat/hashcat) 8.1.0 | recovery of five passwords each of MD5, SHA-256 and sha512crypt, by brute force: [below](#hashcat) | thousands of short kernels, each followed by a synchronous read of the result: latency, on any network |

## Run

```bash
R=$HOME/gvirtus-eval CUDA=/usr/local/cuda bash scripts/setup.sh fetch    # then cudasw, lammps, blast, env_nr, mcx, gromacs, autodock, sarno, wacomm, hashcat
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
| `data/autodock-native.csv` | energies of 10 native runs of AutoDock-GPU, for its limits |
| `data/nodes.csv` | the processors of the two nodes compared, without a GPU |
| `data/summary.csv`, `data/phases.csv` | what `collect.py` makes of them |

## Results

Medians of three rounds or more, in seconds, with the difference from native execution. Tesla V100 (PCI Express 3), InfiniBand at
56 Gb/s. **Every run gave the native result**, GROMACS and AutoDock-GPU within the limits below. Read [below](#how-to-read-them) before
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

## AutoDock-GPU

It finds how a small molecule fits into a protein, with two complexes of its own repository: `1stp` and `3ce3`. Each docking has 100 runs of a
genetic algorithm. `screen` docks 20 ligands in one process, as in the search of a drug. Medians of five rounds, in seconds:

| Case | Native | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: |
| `1stp-exact`, a small ligand | 2.45 | 2.48 (+1.2%) | 2.46 (+0.4%) | 2.63 (+7.2%) |
| `3ce3-exact`, a larger one | 11.78 | 11.78 (-0.0%) | 11.76 (-0.2%) | 11.98 (+1.7%) |
| `3ce3-long`, 2 500 000 evaluations in each run | 9.51 | 9.62 (+1.2%) | 9.64 (+1.4%) | 9.91 (+4.2%) |
| `screen`, 20 ligands | 15.97 | 16.47 (+3.1%) | 16.51 (+3.3%) | 20.57 (+28.8%) |

* **Two builds.** As its authors build it, the threads add in any order and native runs differ from each other. With `REPRO=YES` it is
  slower, and always gives the same result: the cases `exact`. Their 40 runs, on all paths, gave the same poses and energies.
* **The other cases are compared by their energies**: the best and the average of the runs. The limits are five standard deviations of 10
  native runs (`data/autodock-native.csv`), or 0.05 kcal/mol for the best energies if that is more. They were set before looking at the
  campaign. All 40 runs are within them. An error smaller than these limits would not be seen.
* **Nothing had to change in GVirtuS.** The program reads the progress of each generation from managed memory, and copies its
  population, 3.8 MB, to the GPU and back once for each docking: little beside the kernels, except on Ethernet.
* **Only its default search can be compared exactly.** With `--lsmet sw`, eight native runs gave eight results, also with `REPRO`. `bfgs` fails
  natively in this version.
* The remote runs had the quieter node, as [below](#how-to-read-them): differences of 2 or 3% say little.

```bash
GPUNODE=gpu1 GPU=0 CLIENT=cpu1 IB=10.0.1.1 ETH=10.0.0.1 bash evaluate.sh autodock 5
```

## WaComM++

It follows the particles that a river brings into the sea, here those of the Sarno in the gulf of Naples on 1 July 2021, from 9 to 15: the
example `wacomm-sarno-lite` of its authors. Each hour, a grid of 1135 x 1528 cells and 30 levels is copied to the GPU, 0.8 GB (the
first time 1.7); then the particles are moved. Medians of five rounds, in seconds:

| Particles released each hour | Native | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: |
| 10 000, as in the example | 7.21 | 7.35 (+1.9%) | 7.29 (+1.1%) | 35.5 (+392.3%) |
| 1 000 000 | 11.20 | 12.44 (+11.1%) | 10.35 (-7.6%) | 53.6 (+378.5%) |

* **It is made of copies.** With 10 000 particles the kernels and the copies of the particles take about 0.02 s in all, and the copies of the sea more than 1 s.
* **The copies of the sea are faster through GVirtuS**, on InfiniBand. As the program measures them, in seconds for the whole run, medians of five with
  10 000 particles: 1.26 natively, 0.71 with RDMA, 0.67 with TCP/IP, 28.0 on Ethernet. Runs differ by 0.03 s or less, and by 0.1 s on Ethernet.
  With one GPU the program copies from ordinary memory with one thread; GVirtuS uses several connections, and packs. We did not measure what each is worth.
* **On InfiniBand the whole process does not show a difference.** Most of its time the processor reads and writes files, and
  runs of the same case differ by up to 2.7 s on the same path: +11.1% and -7.6% in the table are within that.
* **Ethernet is the wrong network for it**: each run copies 5 GB, and packing only makes them somewhat fewer.
* **The results are compared byte by byte**: seven values of each particle at the end of each interval, and the particles counted in
  each cell. The random numbers depend on the seed, the particle and the time, not on the order of the threads.
* **Without a GPU it computes on the processor, and says so only in its log.** It happened here with a server that had not
  started: the run ended without an error, and only the digest of its results was another. `evaluate.sh` refuses a run without the lines of the GPU.
* **With two GPUs** it copies from two threads, and from registered memory if it has fewer processors than GPUs. Tried once for each of the two,
  with 100 000 particles and the server on the same computer: the results are the native ones. Its own tests of the GPU,
  `cuda_particle_parity_test` and `cuda_device_forcing_test`, pass too, with RDMA. Not tried: MPI, and wind and waves.
* **The files** that it reads are in the memory of the node before the clock starts, and those that it writes go to `/dev/shm`: no disk is measured.
* The remote runs had another node, a quieter one, as [below](#how-to-read-them).

`setup.sh sarno` gets the sea from the University of Naples "Parthenope", 17 GB, and `setup.sh wacomm` turns it into the format of WaComM++.

```bash
GPUNODE=gpu1 GPU=0 CLIENT=cpu1 IB=10.0.1.1 ETH=10.0.0.1 bash evaluate.sh wacomm 5
```

## hashcat

It recovers passwords from their hashes by trying candidates on the GPU. Here five passwords of each of three kinds are
found by brute force over a fixed set of candidates whose last member is one of them, so the whole set is always
searched. hashcat loads the driver, NVRTC and NVML at run time, and compiles its kernels with NVRTC: through GVirtuS they
are compiled on the client, for the remote GPU. Medians of five rounds, in seconds:

| Hashes | Candidates | Native | InfiniBand, RDMA | InfiniBand, TCP/IP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: | ---: |
| MD5 | 2.1·10^12 | 44.9 | 86.1 (+91.5%) | 86.2 (+91.7%) | 86.3 (+91.9%) |
| SHA-256 | 2.1·10^11 | 21.9 | 41.1 (+88.0%) | 41.1 (+88.0%) | 41.1 (+88.2%) |
| sha512crypt, 5000 rounds | 1.2·10^7 | 26.0 | 47.9 (+84.3%) | 47.9 (+84.4%) | 48.1 (+85.2%) |

* **It is slower with a remote GPU by the same amount on every network.** RDMA, TCP/IP over InfiniBand and gigabit
  Ethernet are within 1% of each other. Unlike every other application here, Ethernet costs no more than InfiniBand: the
  time is not in the network.
* **Why.** hashcat launches a kernel, then reads a small buffer back to see what it found and waits, thousands of times.
  The launches are sent without waiting, but each read must wait for its answer. hashcat tunes every kernel to about the
  same short time, whatever the hash, so each wait leaves the GPU idle for about as long as it just worked. The wait is
  the fixed cost of a round trip through the client and the server, which the faster network does not shorten. Nothing in
  GVirtuS had to change: the launches are already sent without waiting, and a program that synchronized less would pay less.
* **The results are compared byte by byte**: the five recovered passwords of each kind, which depend only on the hashes.
  Every run, on every path, recovered the same five.
* **The candidates run on the GPU; little crosses the network**, only the mask and the recovered passwords. This is why
  bandwidth does not matter and latency does.
* **The kernels are compiled on the client.** NVRTC needs no GPU: it turns hashcat's CUDA into PTX for the remote GPU's
  compute capability, which the driver then loads on the server. The client needs `libnvrtc`, from the toolkit, beside
  the client libraries.
* **The hashes are of five known passwords of each kind**, made by `setup.sh` with a fixed salt, so the files are the
  same every time. They are test values, not anyone's secret.
* **Forced to the CUDA backend** (`--backend-ignore-opencl`), so the client and the remote GPU run the same kernels;
  GVirtuS has no OpenCL. The self-test that hashcat runs at startup, which checks each kernel against known vectors,
  passed on every path.
* Not tried: hashes with a salt of their own for each entry (bcrypt), several GPUs, and the rule and dictionary attacks.

```bash
GPUNODE=gpu1 GPU=0 CLIENT=cpu1 IB=10.0.1.1 ETH=10.0.0.1 bash evaluate.sh hashcat 5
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
  AutoDock-GPU and WaComM++ were measured with commit bf926ea. One round on InfiniBand, and for AutoDock-GPU on Ethernet, was then repeated with commit 79e1d22: the
  results are the native ones. hashcat was measured with commit fd67a5e, which has the same client and server as 79e1d22.
* `before` is GVirtuS without [packing](../../docs/data-flow.md#packing), commit 05dcc3a; for MCX, commit 21815d5; for GROMACS, commit 9528eb1.
* `shared` counts in `case` the runs of `in.lj` that were on the GPU together; its time is that of the last one.
