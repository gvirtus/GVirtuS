#!/bin/bash
# The measurements on two workstations, rainbow (GeForce RTX 4080 SUPER) and sunbow (RTX PRO 6000), and between them,
# on gigabit Ethernet. Run from a machine that reaches both with ssh:
#
#     RAINBOW=user@host SUNBOW=user@host RAINBOW_IP=... SUNBOW_IP=... RAINBOW_ROOT=... SUNBOW_ROOT=... \
#         workstations.sh gpu PASSES | cpu
#
# The servers that listen on the network encrypt, and are stopped at the end, also after an error. The GPU of sunbow is
# almost full of the work of others: only the smallest model fits, and FIT_TARGET lets it use what is left.
: ${RAINBOW:?} ${SUNBOW:?} ${RAINBOW_IP:?} ${SUNBOW_IP:?} ${RAINBOW_ROOT:?} ${SUNBOW_ROOT:?}
on() {  # rainbow|sunbow command
    local h=$RAINBOW r=$RAINBOW_ROOT; [ $1 = sunbow ] && h=$SUNBOW r=$SUNBOW_ROOT; shift
    ssh -o BatchMode=yes $h "export ROOT=$r FIT_TARGET=200; cd $r; $*" < /dev/null 2>&1
}
stop() { for s in local lan; do on rainbow "bash ex/scripts/server.sh stop $s"; on sunbow "bash ex/scripts/server.sh stop $s"; done; }
# run CLIENT GPUHOST PATH LABEL MODEL PASS [variable]
run() {
    local gpu=RTX4080; [ $2 = sunbow ] && gpu=RTXPRO6000; [ $2 = none ] && gpu=none
    on $1 "LABEL=$4 $7 bash ex/scripts/measure.sh $3 $5 ex/data/raw/$1/$4.$2.${5/:/-}.$6.json --system $1 --gpu $gpu --rounds 3 --first-round $((5 * $6 - 4))"
}
S=qwen2.5:1.5b M=qwen2.5:7b
if [ "$1" = cpu ]; then
    # Only sunbow: rainbow has the same processor, and others use all of it.
    for m in $S $M; do run sunbow none cpu cpu $m 1; done
    exit
fi
trap stop EXIT
on rainbow "bash ex/scripts/server.sh start local tcp 127.0.0.1 18801 authenticate 0; bash ex/scripts/server.sh start lan tcp $RAINBOW_IP 18805 encrypt 0"
on sunbow "bash ex/scripts/server.sh start local tcp 127.0.0.1 18801 authenticate 0; bash ex/scripts/server.sh start lan tcp $SUNBOW_IP 18805 encrypt 0"
# A client needs the address of the server of the other.
on rainbow "sed 's/$RAINBOW_IP/$SUNBOW_IP/' work/lan.json > work/remote.json"
on sunbow "sed 's/$SUNBOW_IP/$RAINBOW_IP/' work/lan.json > work/remote.json"
sleep 2
for pass in $(seq ${2:-2}); do
    for m in $S $M; do
        for v in "" -gs; do
            e=; [ -n "$v" ] && e=GPU_SAMPLING=1
            run rainbow rainbow native native$v $m $pass $e
            run rainbow rainbow local local$v $m $pass $e
            run sunbow rainbow remote lan$v $m $pass $e
        done
    done
    for v in "" -gs; do
        e=; [ -n "$v" ] && e=GPU_SAMPLING=1
        run sunbow sunbow native native$v $S $pass $e
        run sunbow sunbow local local$v $S $pass $e
        run rainbow sunbow remote lan$v $S $pass $e
    done
done
