# The cluster, for bench.sh. Copy it to a file of your own, change it, and give its name in $SETTINGS.

# A directory that all nodes see at the same path. Programs, keys, logs and results go there.
R=$HOME/gvirtus-multigpu
# Of the keys, configurations and logs: two sets of back-ends at the same time need two of these, and two ports.
WORK=$R/work
# The installation of GVirtuS, the CUDA toolkit, and Open MPI (empty: no MPI).
G=$R/inst
CUDA=/usr/local/cuda
MPI=/usr/lib/x86_64-linux-gnu/openmpi

# Back-ends, in the order in which GPUs are taken: node:GPUs, as nvidia-smi numbers them. All of one kind, or the times
# of several GPUs say little. Front-ends: nodes that need no GPU; processes are shared out among them.
BACKENDS="gpu1:0,1,2,3 gpu2:0,1"
CLIENTS="cpu1 cpu2"

# Networks: name:transport:suffix. The address of a back-end is that of its name with the suffix. Transports: ib (RDMA) or tcp.
NETWORKS="ib:ib:-ib0 eth:tcp:"
# Those of 10 Gb/s or less: their bandwidth is measured with smaller copies.
SLOW="eth"
# The first of four ports for each network.
PORT=19900

# Work. Long enough that a second of noise does not matter, short enough to be repeated.
JACOBI="-n 16384 -i 200"
NBODY="-n 262144 -i 10"
