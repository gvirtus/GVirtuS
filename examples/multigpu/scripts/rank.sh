#!/bin/bash
# Runs a process of a program, natively or through GVirtuS. Called by bench.sh, also through mpirun:
#
#     rank.sh PATH MODE PROGRAM [ARGUMENT...]      PATH: native, or a network; MODE: each, bond, all or pool
#
# Process i uses the GPU at line i of $W/slots: "node, index among the GPUs of that node for this benchmark, GPUs of that
# node". With "bond" and "pool" the index is not used: the back-end chooses. With "all" and "pool" every process asks the
# first back-end, which knows the others; the devices of "all" are then in the order of the lines.
path=$1 mode=$2; shift 2
rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${SLURM_PROCID:-0}}}
mapfile -t slots < "$W/slots"
read -r node index gpus <<< "${slots[$((rank % ${#slots[@]}))]}"
export BENCH_DEVICE=$index
if [ "$path" = native ]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPUS:-$gpus} LD_LIBRARY_PATH=$CUDA/lib64:$LD_LIBRARY_PATH
    exec "$@"
fi
if [ "$mode" = all ] || [ "$mode" = pool ]; then
    read -r node _ <<< "${slots[0]}"
    export BENCH_DEVICE=$((rank % ${#slots[@]}))
fi
export GVIRTUS_CONFIG=$W/client.$node.$mode.$path.json LD_LIBRARY_PATH=$CUDA/lib64:$LD_LIBRARY_PATH
exec "$G/bin/gvirtus-run" "$@"
