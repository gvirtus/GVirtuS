#!/bin/bash
# The extreme case: a program on a node without a GPU, here the head node, uses all the GPUs of four nodes as devices of
# its own, sixteen of them. The job keeps the four nodes, starts a back-end on each, and runs the program on the head
# node with ssh. The reference is native, with MPI: one process for each GPU, on the same nodes.
#
#     sbatch --export=ALL,SETTINGS=/shared/extreme.sh scripts/extreme.sbatch       from the directory of this example
#
# In the settings $BACKENDS has the four nodes with all their GPUs and $CLIENTS the head node, with $WORK and $PORT of
# their own. The head node is shared by everybody: one program at a time runs there, for some minutes.
#SBATCH --job-name=extreme
#SBATCH --time=00:30:00
#SBATCH --nodes=4 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:4
B=${BENCH:-$PWD/scripts/bench.sh}
export STEPS=${STEPS:-1 2 4 8 12 16}
bash "$B" start || exit
trap 'bash "$B" stop' EXIT
for round in $(seq "${ROUNDS:-3}"); do
    PATHS=native bash "$B" mpi 1
    PATHS=${NETWORK:-ib} bash "$B" all 1
done
PATHS=${NETWORK:-ib} bash "$B" copies 1
