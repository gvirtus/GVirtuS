#!/bin/bash
# The measurements on a cluster. Run from the front end, where /home is shared with the nodes:
#
#     cluster.sh gpu PASSES      native, and GVirtuS on the same node, over InfiniBand and over Ethernet
#     cluster.sh cache PASSES    native and over Ethernet, when conversations that end are not kept
#     cluster.sh cpu             no accelerator, on the client node
#
# Set GPUNODE and GPU, where the server runs, and CLIENT, a node without GPU. The GPU must not be used by others: the script
# waits until it is free, but only before each start. Reserve GPU and nodes with the scheduler, if there is one.
# Records go to ROOT/ex/data/raw/cluster/.
export ROOT=${ROOT:-$HOME/gvirtus-ollama}; E=$ROOT/ex; OUT=$E/data/raw/cluster
GPU=${GPU:-0} MODELS=${MODELS:-qwen2.5:1.5b qwen2.5:7b qwen2.5:32b}
on() { local h=$1; shift; ssh -o BatchMode=yes -o LogLevel=ERROR $h "ROOT=$ROOT GPU=$GPU $*" < /dev/null 2>&1 | grep -vE 'Loading|gcc-8.5.0/'; }
address() { getent hosts $1 | awk '{print $1}'; }
idle() {
    for _ in $(seq 180); do
        [ "$(on $GPUNODE nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tail -1)" -lt 100 ] && return
        sleep 5
    done
    echo "GPU $GPU of $GPUNODE is busy" >&2; exit 1
}
run() {  # NODE PATH LABEL MODEL PASS [variable]
    idle
    on $1 "LABEL=$3 $6 bash $E/scripts/measure.sh $2 $4 $OUT/$3.${4/:/-}.$5.json --system cluster --gpu V100 --rounds 3 --first-round $((5 * $5 - 4))"
}
[ $# = 0 ] || : ${GPUNODE:?} ${CLIENT:?}
case $1 in
gpu)
    on $GPUNODE "bash $E/scripts/server.sh start local tcp 127.0.0.1 18801 authenticate $GPU"
    on $GPUNODE "bash $E/scripts/server.sh start ib ib $(address $GPUNODE-ib0) 18802 authenticate $GPU"
    on $GPUNODE "bash $E/scripts/server.sh start eth tcp $(address $GPUNODE) 18803 authenticate $GPU"
    sleep 3
    for pass in $(seq ${2:-2}); do for m in $MODELS; do
        run $GPUNODE native native $m $pass; run $GPUNODE native native-gs $m $pass GPU_SAMPLING=1
        run $GPUNODE local local $m $pass; run $GPUNODE local local-gs $m $pass GPU_SAMPLING=1
        run $CLIENT ib ib $m $pass; run $CLIENT ib ib-gs $m $pass GPU_SAMPLING=1
        run $CLIENT eth eth $m $pass; run $CLIENT eth eth-gs $m $pass GPU_SAMPLING=1
    done; done
    for s in local ib eth; do on $GPUNODE "bash $E/scripts/server.sh stop $s"; done;;
cache)
    on $GPUNODE "bash $E/scripts/server.sh start eth tcp $(address $GPUNODE) 18803 authenticate $GPU"; sleep 3
    for pass in $(seq ${2:-2}); do for m in $MODELS; do
        run $GPUNODE native native-gs-nc $m $pass "GPU_SAMPLING=1 PROMPT_CACHE=0"
        run $CLIENT eth eth-gs-nc $m $pass "GPU_SAMPLING=1 PROMPT_CACHE=0"
    done; done
    on $GPUNODE "bash $E/scripts/server.sh stop eth";;
cpu)
    for m in $MODELS; do
        on $CLIENT "bash $E/scripts/measure.sh cpu $m $OUT/cpu.${m/:/-}.1.json --system cluster --gpu none --rounds 1"
    done;;
*) sed -n '2,11s/^# \{0,1\}//p' $0;;
esac
