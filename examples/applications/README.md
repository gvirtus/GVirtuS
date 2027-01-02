# Three applications, natively and with a remote GPU

CUDASW++ (search of protein sequences), LAMMPS (molecular dynamics) and GPU-BLAST run unmodified with the GPU in their own
computer, and then with the GPU in another: over InfiniBand with RDMA, over InfiniBand with TCP/IP, and over gigabit
Ethernet. The scripts measure time, energy and sharing of a GPU, and check that each result is the native one.

| | What runs | What it stresses |
| --- | --- | --- |
| [CUDASW++ 4](https://github.com/asbschmidt/CUDASW4) | its 20 queries, of 144 to 5478 residues, against Swiss-Prot; a process for each | long kernels, one large copy |
| [LAMMPS](https://www.lammps.org) | `in.lj` and `in.eam` of its benchmarks, five times larger in each dimension: 4 000 000 atoms, 100 steps | two large copies at each step around a kernel of a few milliseconds: the hard case |
| [GPU-BLAST](https://sahinidis.coe.gatech.edu/software/bioinformatics-software/gpu-blast) 1.1 | 15 queries of its authors, of 2 to 1400 residues, against 6 031 291 sequences of `env_nr` | much work of the processor, and copies of the whole database |

## Run

```bash
R=$HOME/gvirtus-eval CUDA=/usr/local/cuda bash scripts/setup.sh fetch    # then cudasw, lammps, blast, env_nr
```

`setup.sh` and `evaluate.sh` print what each step needs when they run without arguments. The second runs on a computer
that reaches by `ssh` a node with the GPU and one without, which share the directory `$R`, as in a cluster:

```bash
GPUNODE=gn04 GPU=3 CLIENT=wn02 IB=192.168.4.104 ETH=192.168.0.104 bash evaluate.sh cudasw 3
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
| `data/nodes.csv` | the processors of the two nodes compared, without a GPU |
| `data/summary.csv`, `data/phases.csv` | what `collect.py` makes of them |

## Results

Medians of three rounds or more, in seconds, with the difference from native execution. Tesla V100 (PCI Express 3), InfiniBand at
56 Gb/s. **Every run gave the native result.** Read [below](#how-to-read-them) before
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
* `before` is GVirtuS without [packing](../../docs/data-flow.md#packing), commit 05dcc3a.
* `shared` counts in `case` the runs of `in.lj` that were on the GPU together; its time is that of the last one.
