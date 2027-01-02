#!/bin/bash
# Keeps the nodes for bench.sh, which reaches them with ssh, where the scheduler is Slurm. Adapt names and numbers:
# a part for the back-ends, with their GPUs, and one for the front-ends, without. The log says which GPUs of each node are
# yours, as IDX: write those numbers in $BACKENDS. Not those of $CUDA_VISIBLE_DEVICES: where Slurm hides the other GPUs from a
# job it counts from 0, but bench.sh arrives with ssh and sees them all. Cancel the job when the measures are done.
#SBATCH --job-name=multigpu
#SBATCH --time=02:00:00
#SBATCH --nodes=2 --ntasks-per-node=1 --cpus-per-task=16 --gres=gpu:4
#SBATCH hetjob
#SBATCH --nodes=2 --ntasks-per-node=1 --cpus-per-task=32
scontrol -d show job "$SLURM_JOB_ID" | grep -o 'Nodes=.*IDX:[^)]*'
sleep infinity
