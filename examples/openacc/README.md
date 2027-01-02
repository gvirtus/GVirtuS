# Two OpenACC programs, natively and with a remote GPU

Programs written with the directives of OpenACC call CUDA too: the compiler makes the kernels, and its runtime library
loads them, launches them and copies the data. Nobody wrote those calls for GVirtuS, or can change them. These two programs run
unmodified, natively and through GVirtuS, and the scripts check that the files with the solution are the same. They are.

| | What runs | What it stresses |
| --- | --- | --- |
| [miniWeather](https://github.com/mrnorman/miniWeather) | a rising thermal in a dry atmosphere, in Fortran: the grid of its tests, 100 x 50, and one of 2048 x 1024 | many short asynchronous kernels, with the halos copied to the host and back between them |
| [POT3D](https://github.com/predsci/POT3D) 3.1.0 | the magnetic field of the solar corona: conjugate gradient, on the grids of its `validation` and `small` tests | a reduction, whose result the host waits for, at each iteration; and messages of MPI, one process to itself, straight from device memory |

POT3D must be release `v3.1.0r`: the later ones use `do concurrent` and OpenMP in place of OpenACC.

## Run

The compiler is that of the [NVIDIA HPC SDK](https://developer.nvidia.com/hpc-sdk), which has a licence of its own.

```bash
bash scripts/setup.sh fetch    # then sdk, libraries, miniweather, pot3d
```

On the node with the GPU, at an address that the client can reach:

```bash
CUDA=/usr/local/cuda G=/opt/gvirtus bash scripts/compare.sh server 10.0.1.1 ib
```

```bash
bash scripts/compare.sh native 3
```

On the client, which shares the directory `$R`:

```bash
G=/opt/gvirtus bash scripts/compare.sh remote 3
```

```bash
bash scripts/compare.sh check
```

The server asks for authentication, with a key that the script makes in `$R/work`. Each script prints what it needs when
it runs without arguments.

## Results

Medians of three rounds, in seconds, as each program measures its own computation. Tesla V100-SXM2, driver 570.86, HPC SDK 25.9 with
CUDA 12.9. The client has no GPU, and reaches the server with RDMA on InfiniBand at 56 Gb/s, authenticated. Nothing else used
the GPU. **Every run in the table gave the native result.**

| | Native | Remote GPU | Before |
| --- | ---: | ---: | ---: |
| miniWeather, 100 x 50 | 0.060 | 0.056 (-7%) | 0.123 (×2.0) |
| miniWeather, 2048 x 1024 | 2.923 | 2.945 (+0.7%) | 2.951 (+0.9%) |
| POT3D, `validation` | 1.416 | 2.569 (+81%) | 4.850 (×3.4) |
| POT3D, `small` | 141.7 | 163.4 (+15%) | failed in some runs |

The third column is version 9528eb1 of GVirtuS; the second is the same with two changes: the client
[remembers](../../docs/data-flow.md) the answers that cannot change, and pinned memory has one address on both sides. Without the latter the
`small` case failed with an illegal address in 3 of 18 runs, stopped after its first seconds; with it, in none of 71. Native and remote runs of
the three short cases were in turns. The processes, with the start of MPI and the reading and writing of files, took 0.97, 5.67, 2.01 and 142.4 s natively, and 0.75,
5.59, 3.17 and 164.1 s with the remote GPU. The two nodes have different processors, so differences of a few hundredths of a second say nothing.

Both changes were then joined to a later version, whose runs gave the native results too: 0.056, 2.954 and 2.53 s for the first three cases.

What changed is the number of questions, not the work:

| Requests to the server | Before | Now |
| --- | ---: | ---: |
| miniWeather, 100 x 50 | 29 738 | 15 313 |
| miniWeather, 2048 x 1024 | 30 836 | 16 051 |
| POT3D, `validation` | 581 869 | 282 391 |
| POT3D, `small` | | 1 605 081 |

The runtime of OpenACC asked for the same attribute of the device before each of about 14 400 kernels of miniWeather. In POT3D UCX asked, for each
message, what its addresses are, in which context, and who allocated them.

**Why POT3D is still slower.** Its `validation` grid is tiny, 63 x 91 x 225. In 1.4 s it launches about 31 600 kernels, and waits
for a stream about 52 000 times: for the result of a reduction, or before a message. Each wait is a round trip. The `small` grid has
much more computation for each request, and loses 15%. In miniWeather the larger grid has about as many requests as the small one, and 50 times the
computation: there they do not show.

Not measured: Ethernet, TCP between two nodes, and several MPI processes.

**A setting of UCX.** `gvirtus-run` makes UCX copy the messages of any size, which is [necessary](../../docs/cuda-coverage.md#mpi) for
pinned and managed memory. POT3D gives MPI only device memory, so `compare.sh` sets `UCX_RNDV_THRESH=auto`. Without it `validation`
takes 7.2 s, with 1 159 924 requests, and the same result.

## Files

| File | Content |
| --- | --- |
| `scripts/setup.sh` | gets the programs and their libraries from their authors, and builds them |
| `scripts/environment.sh` | the compiler, and the MPI that goes with it |
| `scripts/compare.sh` | runs the programs, and compares times and results |
| `data/runs.csv` | every run: case, path, round, seconds of the process, seconds that the program measured, digest of the solution. `remote` is the remote GPU, `before` the same with 9528eb1. `OUT=data bash scripts/compare.sh check` makes the table |
| `data/requests.csv` | requests and megabytes of one run, from `GVIRTUS_DUMP_STATS=1` |

## How the results are checked

* miniWeather: the file `output.nc` must be the native one, byte by byte.
* POT3D: so must the three components of the field, which the script asks the program to write. The energies are also compared
  with those that its authors publish.
* `check` fails if the native runs do not agree with each other: then there is nothing to compare with.

## When it does not work

* *Segmentation fault in `libucp`, in POT3D*: MPI took an address of the GPU for memory of the host. Its version of CUDA is not that of the
  program, or it does not find `libcudart.so.12`. It happens natively too. `environment.sh` chooses the right one; do not use the
  `mpirun` of `comm_libs/mpi`, which on a client without a GPU takes that of CUDA 13.
* *The program never starts, in a job of Slurm*: without `mpirun`, `MPI_Init` waits for a server that does not answer.
* *POT3D takes many times longer, also natively*: another program uses the same GPU. Look at `nvidia-smi` before measuring.
