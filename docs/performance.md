# Performance

*How much slower is a program when its GPU is somewhere else? There is no single answer, because three costs of
different nature are involved: that of a round trip, that of moving bytes, and that of computing, which does not
change. This chapter measures each of them, then whole programs, and relates the second to the first.*

Every comparison is with **native** execution: the same program, on the same GPU, without GVirtuS. Every number was
measured on the systems below; none is an estimate. Most tables are older than the last changes of the lanes: [the
first large copy](#the-first-large-copy) says what is different since then. Whether results are *correct* is the
subject of the [evaluation](evaluation.md), how to repeat the measures that of the [evaluation
manual](evaluation-manual.md), and what the system does that of [Features](features.md).

## Summary

| | In short |
| --- | --- |
| **Computation** | runs at native speed: the kernels are the same, on the same GPU |
| **Launching kernels** | about 1 to 2 µs more each on any network, 5 from a container, because nobody waits for the answer |
| **A call that waits** | one round trip more: 5 µs with InfiniBand, 5 to 18 µs on one machine, 123 µs with gigabit Ethernet |
| **Large copies** | what the network can carry: 6.4 GB/s with InfiniBand at 56 Gb/s; 9.8 to 16.5 GB/s on one machine |
| **Training** | +9% and +6% with InfiniBand, +6% and +1% on one machine |

| Client | GPU | A call that waits | Copies of 64 MiB, GB/s | of native | N-body | PyTorch training |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Another node, InfiniBand, RDMA | V100 | +5 µs | 6.21 and 6.19 | 50% and 47% | +1.2% | 1.89 s (+9%) |
| Another node, InfiniBand, UCX | V100 | +5 µs | 6.05 and 6.00 | 49% and 46% | +2.1% | – |
| Another node, InfiniBand, TCP | V100 | +24 µs | 5.96 and 5.90 | 48% and 45% | +2.1% | – |
| Another node, gigabit Ethernet | V100 | +123 µs | 0.118 and 0.117 | 1% and 1% | ×2.0 | 4.35 s (×2.5) |
| Same machine | V100 | +18 µs | 10.97 and 11.70 | 89% and 89% | -0.7% | – |
| Same machine | RTX 4080 | +7 µs | 11.30 and 9.85 | 42% and 38% | +1.0% | 1.16 s (+6%) |
| Docker container | RTX 4080 | +7 µs | 12.14 and 9.43 | 45% and 36% | +1.3% | – |
| KVM virtual machine, user network | RTX 4080 | +70 µs | 0.21 and 0.61 | 1% and 2% | ×1.9 | – |
| Same machine | RTX PRO 6000 | +5 µs | 16.48 and 12.85 | 31% and 25% | +1.0% | – |

The two networks at the extremes show the first two costs. From InfiniBand with RDMA to gigabit Ethernet, the time
added to a call that waits grows from 5 to 123 µs, and the bandwidth falls by a factor of fifty. The computation
itself is the same everywhere.

*Same machine* means TCP on the loopback interface. The connections are authenticated, except on the RTX PRO 6000,
where they are not protected. N-body and training: difference from the native time.

## Systems

| System | GPU | CUDA | Client and server |
| --- | --- | --- | --- |
| Cluster, 2 × Xeon Gold 5218 for each node | Tesla V100-SXM2 | 12.8 | on one node; on two nodes, with InfiniBand at 56 Gb/s or Ethernet at 1 Gb/s |
| Workstation, 12 cores | GeForce RTX 4080 SUPER | 12.0, 13.2 | on one machine; client in a Docker container; client in a KVM virtual machine |
| Server | RTX PRO 6000 Blackwell | 12.8, 13.5 | on one machine |

`tests/benchmarks/overhead.cu` measures calls, launches, copies of each size in both directions, and an N-body
simulation of 65 536 bodies. It ran five times in each configuration (three on Ethernet), in turn with the
others and with native execution. The values are medians; [data/performance.csv](data/performance.csv) has
also the least and the greatest. Half of the measures vary by less than 3% of their value between runs, and
nine in ten by less than 23%. The workstation was also used by other people: its values vary most.

## Calls

The first cost is that of asking. It concerns only calls whose answer the program needs, and depends on the network
alone.

![Bars: time of a query and of a launch that waits, for each connection](figures/latency.svg)

Tesla V100, authenticated:

| Connection | Query | Launch and wait | Launch, without waiting |
| --- | ---: | ---: | ---: |
| Native | 6.65 µs | 6.76 µs | 1.98 µs |
| Same machine, TCP | 25.0 µs | 24.8 µs | 3.28 µs |
| InfiniBand, RDMA | 11.89 µs | 11.98 µs | 2.85 µs |
| InfiniBand, UCX | 11.87 µs | 11.34 µs | 3.22 µs |
| InfiniBand, TCP | 30.3 µs | 45.4 µs | 3.15 µs |
| Gigabit Ethernet | 130 µs | 201 µs | 3.17 µs |

A call whose result the program needs costs a round trip. RDMA between two nodes is faster than TCP
inside one machine, because it does not involve the kernel of the system. A launch that nobody waits for is only written
on the connection: its cost hardly depends on the network. Programs that wait after each small operation
suffer most, those that launch much work and wait seldom do not notice.

## Copies

The second cost is that of moving content. Here the network has a limit that no protocol can exceed, and the question
is how close to it a copy comes, and from which size.

![Bars: bandwidth of copies of 256 MiB for each connection, in both directions](figures/connections.svg)

![Lines: bandwidth of copies from 4 KiB to 256 MiB for each connection](figures/bandwidth.svg)

From pinned memory to the GPU, Tesla V100, authenticated; in parentheses the part of native bandwidth:

| GB/s | 64 KiB | 1 MiB | 16 MiB | 256 MiB |
| --- | ---: | ---: | ---: | ---: |
| Native | 4.36 | 11.07 | 12.31 | 12.41 |
| Same machine, TCP | 1.11 (26%) | 4.98 (45%) | 10.08 (82%) | 11.64 (94%) |
| InfiniBand, RDMA | 1.23 (28%) | 4.25 (38%) | 5.81 (47%) | 6.45 (52%) |
| InfiniBand, UCX | 1.32 (30%) | 2.85 (26%) | 5.04 (41%) | 6.34 (51%) |
| InfiniBand, TCP | 0.77 (18%) | 2.77 (25%) | 5.18 (42%) | 6.16 (50%) |
| Gigabit Ethernet | 0.084 (2%) | 0.114 (1%) | 0.117 (1%) | 0.118 (1%) |

From the GPU to pinned memory:

| GB/s | 64 KiB | 1 MiB | 16 MiB | 256 MiB |
| --- | ---: | ---: | ---: | ---: |
| Native | 5.55 | 12.07 | 13.10 | 13.18 |
| Same machine, TCP | 1.03 (19%) | 3.82 (32%) | 10.21 (78%) | 12.39 (94%) |
| InfiniBand, RDMA | 1.27 (23%) | 4.25 (35%) | 5.81 (44%) | 6.45 (49%) |
| InfiniBand, UCX | 1.27 (23%) | 3.52 (29%) | 5.31 (41%) | 6.33 (48%) |
| InfiniBand, TCP | 0.67 (12%) | 2.62 (22%) | 5.37 (41%) | 6.14 (47%) |
| Gigabit Ethernet | 0.086 (2%) | 0.113 (1%) | 0.117 (1%) | 0.118 (1%) |

From ordinary memory to the GPU:

| GB/s | 64 KiB | 1 MiB | 16 MiB | 256 MiB |
| --- | ---: | ---: | ---: | ---: |
| Native | 2.42 | 3.74 | 5.30 | 4.95 |
| Same machine, TCP | 1.11 (46%) | 5.00 (134%) | 10.00 (189%) | 11.65 (235%) |
| InfiniBand, RDMA | 1.23 (51%) | 4.25 (114%) | 5.82 (110%) | 6.45 (130%) |
| InfiniBand, UCX | 1.32 (54%) | 2.84 (76%) | 5.04 (95%) | 6.34 (128%) |
| InfiniBand, TCP | 0.75 (31%) | 2.82 (75%) | 5.11 (97%) | 6.17 (125%) |
| Gigabit Ethernet | 0.084 (3%) | 0.114 (3%) | 0.117 (2%) | 0.118 (2%) |

InfiniBand at 56 Gb/s can carry 7 GB/s, and the bus of this GPU 13. Large copies reach 92% of the network with RDMA.
On gigabit Ethernet the network is full from 1 MiB on. From ordinary memory GVirtuS can exceed 100%: the native driver
copies the content through a pinned buffer with one processor, GVirtuS with several.

## Parallel copies

![Bars: bandwidth with one connection and with parallel lanes](figures/lanes-effect.svg)

| 256 MiB, GB/s | To device, one connection | with lanes | To host, one connection | with lanes |
| --- | ---: | ---: | ---: | ---: |
| Same machine, TCP | 5.24 | 11.64 (×2.2) | 5.41 | 12.39 (×2.3) |
| Same machine, TCP, encrypted | 2.05 | 11.49 (×5.6) | 2.05 | 11.99 (×5.9) |
| InfiniBand, RDMA | 6.47 | 6.45 (×1.0) | 3.32 | 6.45 (×1.9) |
| InfiniBand, RDMA, encrypted | 3.03 | 6.36 (×2.1) | 2.19 | 6.39 (×2.9) |
| InfiniBand, UCX | 4.92 | 6.34 (×1.3) | 3.42 | 6.33 (×1.9) |
| InfiniBand, UCX, encrypted | 2.31 | 6.04 (×2.6) | 1.91 | 6.17 (×3.2) |
| InfiniBand, TCP | 4.29 | 6.16 (×1.4) | 3.86 | 6.14 (×1.6) |
| InfiniBand, TCP, encrypted | 1.82 | 6.10 (×3.4) | 1.61 | 6.03 (×3.7) |

Copies of 4 MiB or more travel on several connections at once, [the lanes](data-flow.md#parallel-copies): for this
table four, or eight with encryption. One connection is served by one processor at each end, and where that is the
limit the lanes multiply it. One RDMA connection already fills the network towards the device: there they only help in
the other direction, where the processor of the client has to copy what arrives, and only from 32 MiB. With UCX they
help from 8 MiB. Each byte returned was compared with the original, in all these configurations.

This table was measured when the lanes always opened at the first such copy. Now, with RDMA and without encryption, a
program has one connection until its large copies reach 512 MiB, unless `GVIRTUS_LANES` is set.

### The first large copy

The lanes must be opened, and the server must pin its blocks. A program that copies one result at its end pays for
both and gains little: [MCX](../examples/applications/README.md#mcx) showed it. Time of a copy in a new process, V100,
authenticated, medians of five processes, in ms:

| Device to host | RDMA, before | RDMA | InfiniBand, TCP, before | InfiniBand, TCP |
| --- | ---: | ---: | ---: | ---: |
| 32 MiB, first copy | 103.5 | 6.4 | 60.7 | 28.1 |
| 128 MiB, first copy | 118.2 | 26.5 | 77.0 | 44.0 |
| 128 MiB, second to fourth | 21.1 | 27.0 | 22.2 | 22.2 |
| 128 MiB that can be packed, second to fourth | 11.3 | 27.0 | 11.6 | 13.0 |

![Bars: first large copy of a process, before and after the change](figures/first-copy.svg)

Three changes: the lanes open together and not one after the other, the server pins 16 MiB and more only if they are
needed, and with RDMA without encryption the lanes wait until the large copies of the program reach 512 MiB. That is
where the time spared, 0 to 15 ms in 128 MiB, repays the 50 ms still needed to open them, if the content can be
packed; random bytes need more. The cost is in the last two rows: until then, copies use one connection and are not
packed. `GVIRTUS_LANES=6` opens the lanes at once. With TCP they still open at the first copy, because on a slow
network they repay it at once. UCX and encryption were not measured here, and open at the first copy too. Every case,
in both directions: `docs/data/first-copy.csv`, by `tests/benchmarks/first_copy.cpp`.

### Copies at each step

Simulations such as [GROMACS](../examples/applications/README.md#gromacs) copy 1 or 2 MB at each step: too little for
the lanes. With RDMA such copies became faster with messages of 64 KiB instead of 256, and the server now [stays
awake](data-flow.md#a-server-that-stays-awake) between two steps. Pinned memory, V100, authenticated, medians of three
runs, GB/s. The tables above, measured before, have the old values for RDMA:

| RDMA | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 16 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| To device, before | 1.27 | 2.31 | 4.32 | 5.61 | 5.95 |
| To device | 1.30 | 3.01 (+30%) | 4.99 (+15%) | 5.85 (+4%) | 6.02 (+1%) |
| To host, before | 1.25 | 2.27 | 4.20 | 5.53 | 5.96 |
| To host | 1.26 | 3.06 (+35%) | 4.95 (+18%) | 5.85 (+6%) | 6.05 (+2%) |

Calls, launches and larger copies did not change. Every run: `docs/data/rdma-messages.csv`, by
`tests/benchmarks/overhead.cu`.

## Packed copies and applications

Between two computers the lanes [pack](data-flow.md#packing) what they carry. The tables above were measured before,
and remain valid for contents that cannot be packed: the last row below. 96 MB from and to pinned memory of the
program (positions: 71 MB), V100, authenticated, GB/s:

| Content | Native | RDMA, before | RDMA | InfiniBand, TCP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positions of atoms in LAMMPS | 12.39 and 13.16 | 6.26 and 6.32 | 9.64 and 10.68 | 9.10 and 10.04 | 0.229 and 0.229 |
| Forces | 12.39 and 13.17 | 6.32 and 6.37 | 7.61 and 7.68 | 7.09 and 7.20 | 0.151 and 0.151 |
| Random bytes | 12.39 and 13.17 | 6.32 and 6.38 | 6.23 and 6.34 | 5.97 and 6.07 | 0.118 and 0.118 |

Eight applications, unmodified. The figure shows the whole time on InfiniBand as a multiple of the native one; the
table has the seconds, and gigabit Ethernet.

![Bars: time of whole applications on a remote GPU, as multiples of the native time](figures/applications.svg)

| | Native | InfiniBand, RDMA | InfiniBand, TCP | Gigabit Ethernet |
| --- | ---: | ---: | ---: | ---: |
| CUDASW++, 20 queries | 70.2 | 65.7 (-6.5%) | 66.5 (-5.3%) | 106.8 (+52.0%) |
| GPU-BLAST, 15 queries | 199.3 | 192.0 (-3.7%) | 190.7 (-4.3%) | 304.2 (+52.6%) |
| LAMMPS `in.eam` | 17.6 | 18.6 (+6.2%) | 19.5 (+10.9%) | 126.1 (+618.5%) |
| LAMMPS `in.lj` | 13.5 | 14.7 (+9.0%) | 15.0 (+10.8%) | 108.7 (+705.0%) |
| MCX `cube60` | 1.63 | 1.68 (+2.7%) | 1.65 (+0.8%) | 1.99 (+21.8%) |
| MCX `skinvessel` | 12.88 | 12.90 (+0.2%) | 12.91 (+0.2%) | 13.44 (+4.3%) |
| MCX `spherebox` | 3.17 | 3.23 (+1.9%) | 3.21 (+1.3%) | 3.86 (+21.8%) |
| GROMACS `adh`, steps on the GPU | 8.48 | 9.06 (+6.8%) | 9.81 (+15.7%) | 37.6 (+343.2%) |
| GROMACS `adh`, steps on the processor | 11.36 | 13.22 (+16.4%) | 16.52 (+45.3%) | 159.3 (+1301.5%) |
| GROMACS `water`, steps on the GPU | 10.02 | 10.46 (+4.4%) | 10.54 (+5.2%) | 32.0 (+218.9%) |
| GROMACS `water`, steps on the processor | 12.02 | 14.14 (+17.6%) | 14.15 (+17.7%) | 126.5 (+951.7%) |
| AutoDock-GPU `3ce3`, one ligand | 9.51 | 9.62 (+1.2%) | 9.64 (+1.4%) | 9.91 (+4.2%) |
| AutoDock-GPU, 20 ligands | 15.97 | 16.47 (+3.1%) | 16.51 (+3.3%) | 20.6 (+28.8%) |
| WaComM++, 10 000 particles each hour | 7.21 | 7.35 (+1.9%) | 7.29 (+1.1%) | 35.5 (+392.3%) |
| WaComM++, 1 000 000 particles each hour | 11.20 | 12.44 (+11.1%) | 10.35 (-7.6%) | 53.6 (+378.5%) |
| hashcat, MD5 | 44.9 | 86.1 (+91.5%) | 86.2 (+91.7%) | 86.3 (+91.9%) |
| hashcat, SHA-256 | 21.9 | 41.1 (+88.0%) | 41.1 (+88.0%) | 41.1 (+88.2%) |
| hashcat, sha512crypt | 26.0 | 47.9 (+84.3%) | 47.9 (+84.4%) | 48.1 (+85.2%) |

How they were measured, every run, energy, and several programs on one GPU:
[examples/applications](../examples/applications/README.md). The remote runs had the quieter node: on equal nodes
those of GPU-BLAST would take about as long as the native ones, and LAMMPS with RDMA about 11% and 8% more. The GPU is
not faster because it is remote. On InfiniBand, WaComM++ takes as long as natively: its runs differ from each other by
more than the paths do. On Ethernet it is slow, because it copies 5 GB for some milliseconds of kernels. hashcat is the
one that costs the same on every network, Ethernet included: it launches a short kernel and waits for its result
thousands of times, and those waits, not the data, are what a remote GPU adds.

### OpenACC

Two programs whose kernels are written by the compiler, from directives; times that they measure themselves, in
seconds, RDMA:

| | Native | Remote GPU |
| --- | ---: | ---: |
| miniWeather, 100 x 50 | 0.060 | 0.056 (-7%) |
| miniWeather, 2048 x 1024 | 2.923 | 2.945 (+0.7%) |
| POT3D, smallest grid of its tests | 1.416 | 2.569 (+81%) |
| POT3D, a larger one | 141.7 | 163.4 (+15%) |

The third is the hard case: in 1.4 s about 31 600 kernels, and 52 000 waits of one round trip each. It was ×3.4 until
the client [remembered](data-flow.md) what the runtime of OpenACC and MPI ask again each time. How they were measured:
[examples/openacc](../examples/openacc/README.md).

## On one machine: containers and virtual machines

![Bars: bandwidth of copies of 64 MiB, native, on the same machine, from a container, from a virtual machine](figures/local.svg)

Copies of 64 MiB from and to pinned memory:

| System | Connection | Query, µs | Launch and wait, µs | To device, GB/s | To host, GB/s | N-body, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4080 SUPER, CUDA 13.2 | Native | 2.76 | 3.83 | 26.7 | 26.2 | 93.4 |
| RTX 4080 SUPER, CUDA 13.2 | Same machine, TCP | 9.28 | 12.59 | 11.30 (42%) | 9.85 (38%) | 94.3 (+1.0%) |
| RTX 4080 SUPER, CUDA 13.2 | Docker container | 9.64 | 14.28 | 12.14 (45%) | 9.43 (36%) | 94.6 (+1.3%) |
| RTX 4080 SUPER, CUDA 13.2 | KVM virtual machine | 72.4 | 145 | 0.21 (1%) | 0.61 (2%) | 176 (+88.4%) |
| RTX PRO 6000, CUDA 13.5 | Native | 14.58 | 4.64 | 53.4 | 52.2 | 110 |
| RTX PRO 6000, CUDA 13.5 | Same machine, TCP | 19.42 | 9.54 | 16.48 (31%) | 12.85 (25%) | 112 (+1.0%) |

Another process or a container on the same machine reaches the GPU through the memory of the host, which each byte
crosses several times: this, and not the bus, is the limit of desktop processors. Computation is not affected. CUDA
12.0 and 12.8 on the same systems gives 11.71 and 9.69 GB/s on the RTX 4080, 20.1 and 13.07 on the RTX PRO 6000.

The virtual machine used the *user network* of QEMU, which needs no privileges on the host and is an emulation in one
thread: its bandwidth is that of this network, 0.21 to 0.61 GB/s, not of GVirtuS. The bridged or vhost network that
production systems use was not measured.

## Security

![Bars: bandwidth with authentication, with encryption, and with encryption on one connection](figures/security-cost.svg)

Tesla V100, copies of 256 MiB:

| Connection | Query, µs | encrypted | To device, GB/s | encrypted | To host, GB/s | encrypted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same machine, TCP | 25.0 | 30.4 | 11.64 | 11.49 | 12.39 | 11.99 |
| InfiniBand, RDMA | 11.89 | 15.08 | 6.45 | 6.36 | 6.45 | 6.39 |
| InfiniBand, UCX | 11.87 | 14.78 | 6.34 | 6.04 | 6.33 | 6.17 |
| InfiniBand, TCP | 30.3 | 34.1 | 6.16 | 6.10 | 6.14 | 6.03 |
| Gigabit Ethernet | 130 | 157 | 0.118 | 0.117 | 0.118 | 0.117 |

Authentication has a cost only when a connection opens: on the same machine 11.64 GB/s with it, and 11.65 without.
Encryption adds 3 to 30 µs to a round trip, and takes 1 to 5% of bandwidth to large copies, on these nodes, since
eight connections encrypt in parallel. With one connection it was limited to what one processor can do, 1.7 to 3 GB/s.
On the RTX 4080 the encrypted bandwidth for 64 MiB is 6.78 GB/s to the device and 6.07 to the host, about 40% less
than without. It was not measured on the RTX PRO 6000, where the development files of OpenSSL are not installed.

## Programs

Programs of frameworks combine the three costs in proportions that their authors did not choose. Training, whose
kernels are long, is close to native; programs that execute each operation once show the cost of starting.

![Bars: seconds of each PyTorch program on the V100](figures/pytorch-v100.svg)

![Bars: seconds of each TensorFlow program on the V100](figures/tensorflow-v100.svg)

Tesla V100, medians of five runs; PyTorch 2.7.1, TensorFlow 2.18:

| Program | Native | InfiniBand, RDMA | Gigabit Ethernet |
| --- | ---: | ---: | ---: |
| PyTorch, `tensors` | 0.27 s | 0.34 s (+26%) | 1.29 s (×4.8) |
| PyTorch, `transfers` | 0.11 s | 0.11 s (+0%) | 0.45 s (×4.1) |
| PyTorch, `linear_algebra` | 0.10 s | 0.15 s (+50%) | 0.46 s (×4.6) |
| PyTorch, `train_convnet` | 1.74 s | 1.89 s (+9%) | 4.35 s (×2.5) |
| PyTorch, `transformer_mixed_precision` | 0.22 s | 0.32 s (+45%) | 3.07 s (×14.0) |
| PyTorch, `resnet_inference` | 0.43 s | 0.49 s (+14%) | 1.69 s (×3.9) |
| TensorFlow, `tensors` | 0.33 s | 0.38 s (+15%) | 0.58 s (+76%) |
| TensorFlow, `convolution_gradients` | 0.59 s | 0.74 s (+25%) | 3.30 s (×5.6) |
| TensorFlow, `compiled_xla` | 0.18 s | 0.21 s (+17%) | 0.43 s (×2.4) |
| TensorFlow, `train_keras` | 2.30 s | 2.44 s (+6%) | 5.69 s (×2.5) |
| TensorFlow, `recurrent` | 0.20 s | 0.20 s (+0%) | 0.25 s (+25%) |

![Bars: seconds of each PyTorch program on the RTX 4080 SUPER](figures/pytorch-rtx4080.svg)

![Bars: seconds of each TensorFlow program on the RTX 4080 SUPER](figures/tensorflow-rtx4080.svg)

RTX 4080 SUPER, client and server on one machine; PyTorch 2.16, TensorFlow 2.22:

| Program | Native | Same machine, TCP |
| --- | ---: | ---: |
| PyTorch, `tensors` | 0.16 s | 0.15 s (-6%) |
| PyTorch, `linear_algebra` | 0.14 s | 0.15 s (+7%) |
| PyTorch, `train_convnet` | 1.09 s | 1.16 s (+6%) |
| PyTorch, `transformer_mixed_precision` | 0.12 s | 0.26 s (×2.2) |
| PyTorch, `resnet_inference` | 0.12 s | 0.22 s (+83%) |
| PyTorch, `compiled` | 1.13 s | 1.01 s (-11%) |
| PyTorch, `memory_and_errors` | 0.14 s | 0.15 s (+7%) |
| TensorFlow, `tensors` | 0.16 s | 0.21 s (+31%) |
| TensorFlow, `convolution_gradients` | 0.45 s | 0.67 s (+49%) |
| TensorFlow, `compiled_xla` | 0.89 s | 0.96 s (+8%) |
| TensorFlow, `train_keras` | 3.29 s | 3.32 s (+1%) |
| TensorFlow, `recurrent` | 0.15 s | 0.16 s (+7%) |

Training costs a few percent, except on Ethernet. The short programs execute each operation once: the first call of
each kind has to load code and open connections, and this weighs more than the work. Those below 0.1 s natively are
only in [the data](data/frameworks.csv), and small differences are noise. On gigabit Ethernet most programs take two
to six times as long, and those that read many small results much more.

Language models are measured apart, in the [example of Ollama](../examples/ollama/README.md): tokens per
second on the processor, on the native GPU and through GVirtuS, on each system and from a Mac.

## Several GPUs

One program without MPI on a node without a GPU, with five Tesla V100 of three machines over InfiniBand, is 4.1 times
(heat on a plate) and 3.7 times (n-body) as fast as with one native GPU; with MPI, natively, 4.2 and 3.7. With the
GPUs of one machine it takes 1 to 6% more than natively. Programs, tables and conditions are in [the
example](../examples/multigpu/README.md#results).

![Speed with one to five GPUs, natively and through GVirtuS](../examples/multigpu/figures/scaling.svg)

## Reliability

A protocol is fast only if its results are right. `protocol_faults.py` runs these cases against a
real server, and `concurrent_copies` verifies each byte of what it copies.

| Case | TCP | RDMA | UCX |
| --- | --- | --- | --- |
| 8 threads that copy at the same time, each byte verified | right | right | right |
| 6 programs at once; 0, 1, 3 and 16 lanes | right | right | right |
| client killed during copies | session ends, next client served | same | same |
| session killed during copies | error after 0.1 s | error after 0.1 s | error after 0.1 to 40 s |
| server killed, then started again | error after 0.1 s, next client served | same | error after 0.1 to 35 s, next client served |
| client and server stopped for a while, then resumed | right | right | right |
| 25 s without a request | right | right | right |
| client and server with the same layout of addresses | right | right | right |
| random bytes; connections that say nothing | dropped, other clients not disturbed | not tested: the test uses sockets | not tested: the test uses sockets |
| strangers who send slowly, or are hundreds | dropped or limited, other clients served | not tested: the test uses sockets | not tested: the test uses sockets |
| 16 clients frozen while they connect | next client served within a second | same | same |
| one connection of a program cut | error in every thread | not tested: the test uses sockets | not tested: the test uses sockets |
| network absent for 8 s, then back | right | not testable here | right, over TCP |
| network absent for good | error after 46 s, session ends after 57 s | not testable here | over TCP: error after 43 to 51 s, and the session ends |
| a client of another version | refused, with the two versions | the same code, not repeated | the same code, not repeated |

**Addresses.** Client and server place their memory in similar regions, and device memory could be given an address
that the client uses for something else: the program could then read wrong data. By chance this is rare: 5 collisions
in 900 short programs, of which 3 had wrong data. A second run of 900, on another node, had none with wrong data.
Without random addresses, and with blocks of 512 MiB, the overlap is certain. An older version, which did not look for
it, gave wrong data in 8 programs of 8, without a message. The next one asked for another address: 12 runs of 12 were
right, but took 39 to 59 s. Now the server [avoids the addresses of the client](data-flow.md#device-memory): 28 of 28
are right, in about 1 s, and so are 900 short programs of 900 in each of two runs. `same_addresses` repeats the
certain case.

With UCX, a program could wait for ever when its server was killed during copies: 13 of 208 did. UCX had reported that
the peer was dead, but it never ends the reception of a message of which only the first fragments have arrived. Now
such a wait ends two seconds after the connection closes: of 180 programs 15 were in that state, and all ended with an
error. Client and server were on one machine, with and without packing and encryption. Noticing a dead server still
takes longer than with RDMA, which is also faster: prefer it on InfiniBand.

With UCX over TCP, a program could also wait for ever when the network disappeared for good: UCX does not probe its
connections in every state. In 3 runs of 3 the program had not ended after 120 s, and neither had its session. Now the system
probes the socket with which each connection was opened: 7 runs of 7 end with an error. The time limit that UCX offers for TCP
(`UCX_TCP_USER_TIMEOUT`) is not a substitute: set to 45 s, it ended the connection to a server that was only busy, and in 4
runs of 8 the program still waited.

The other cases pass on each transport without security, with authentication and with encryption. The absence of
the network was obtained with network namespaces, which InfiniBand does not go through: for RDMA, and for
UCX on InfiniBand, only the harmlessness of the probes was verified, not that they notice a node that disappears.

## Discussion

Two questions tell most of what to expect from a program: how often does it wait for the GPU, and how many bytes does
it move?

* **Programs that mostly compute** are close to native on InfiniBand: 0.2 to 3% more for MCX, 1 to 2% for N-body, 6 to
  9% for the training of small networks.
* **Programs that move data at each step** pay for the network. GROMACS loses 7% and 4% with the steps on the GPU, and
  16% and 18% with the steps on the processor: moving the step to the GPU is the remedy.
* **Programs that wait at each step** pay for the distance. POT3D on its smallest grid waits 52 000 times in 1.4 s,
  and takes 81% more; on a larger grid, 15%.
* **The network decides which of them are practical.** InfiniBand was adequate for nearly all those measured. Gigabit
  Ethernet suits programs that send little and compute much, such as MCX, or language models that choose their tokens
  on the GPU.

This is a guide, not a formula. The 52 000 waits of POT3D, at 5 µs each, explain about a quarter of the 1.15 s that it
loses; the rest is spread over 282 000 requests, and was not broken down further.

## What was not measured

* GPUDirect: no system had the kernel module that it needs.
* RoCE, and InfiniBand faster than 56 Gb/s.
* A virtual machine with a bridged network.
* More than five GPUs, and GPUs of several machines with UCX or encryption.
* Several clients that compete for one GPU, except copies of [one program](../examples/applications/README.md#results).
* OpenACC programs with several MPI processes, or on Ethernet.
* Clients on ARM64 and macOS on a local network: they work, but reached the server through a public network,
  whose speed says little of GVirtuS.
