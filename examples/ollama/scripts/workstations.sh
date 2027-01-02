#!/bin/bash
# The measurements on two workstations, 1 (GeForce RTX 4080 SUPER) and 2 (RTX PRO 6000), and between them,
# on gigabit Ethernet. Run from a machine that reaches both with ssh:
#
#     WORKSTATION1=user@host WORKSTATION2=user@host WORKSTATION1_IP=... WORKSTATION2_IP=... WORKSTATION1_ROOT=... WORKSTATION2_ROOT=... \
#         workstations.sh gpu PASSES | cpu
#
# The servers that listen on the network encrypt, and are stopped at the end, also after an error. The GPU of workstation 2 is
# almost full of the work of others: only the smallest model fits, and FIT_TARGET lets it use what is left.
: ${WORKSTATION1:?} ${WORKSTATION2:?} ${WORKSTATION1_IP:?} ${WORKSTATION2_IP:?} ${WORKSTATION1_ROOT:?} ${WORKSTATION2_ROOT:?}
on() {  # workstation1|workstation2 command
    local h=$WORKSTATION1 r=$WORKSTATION1_ROOT; [ $1 = workstation2 ] && h=$WORKSTATION2 r=$WORKSTATION2_ROOT; shift
    ssh -o BatchMode=yes $h "export ROOT=$r FIT_TARGET=200; cd $r; $*" < /dev/null 2>&1
}
stop() { for s in local lan; do on workstation1 "bash ex/scripts/server.sh stop $s"; on workstation2 "bash ex/scripts/server.sh stop $s"; done; }
# run CLIENT GPUHOST PATH LABEL MODEL PASS [variable]
run() {
    local gpu=RTX4080; [ $2 = workstation2 ] && gpu=RTXPRO6000; [ $2 = none ] && gpu=none
    on $1 "LABEL=$4 $7 bash ex/scripts/measure.sh $3 $5 ex/data/raw/$1/$4.$2.${5/:/-}.$6.json --system $1 --gpu $gpu --rounds 3 --first-round $((5 * $6 - 4))"
}
S=qwen2.5:1.5b M=qwen2.5:7b
if [ "$1" = cpu ]; then
    # Only workstation 2: the other has the same processor, and others use all of it.
    for m in $S $M; do run workstation2 none cpu cpu $m 1; done
    exit
fi
trap stop EXIT
on workstation1 "bash ex/scripts/server.sh start local tcp 127.0.0.1 18801 authenticate 0; bash ex/scripts/server.sh start lan tcp $WORKSTATION1_IP 18805 encrypt 0"
on workstation2 "bash ex/scripts/server.sh start local tcp 127.0.0.1 18801 authenticate 0; bash ex/scripts/server.sh start lan tcp $WORKSTATION2_IP 18805 encrypt 0"
# A client needs the address of the server of the other.
on workstation1 "sed 's/$WORKSTATION1_IP/$WORKSTATION2_IP/' work/lan.json > work/remote.json"
on workstation2 "sed 's/$WORKSTATION2_IP/$WORKSTATION1_IP/' work/lan.json > work/remote.json"
sleep 2
for pass in $(seq ${2:-2}); do
    for m in $S $M; do
        for v in "" -gs; do
            e=; [ -n "$v" ] && e=GPU_SAMPLING=1
            run workstation1 workstation1 native native$v $m $pass $e
            run workstation1 workstation1 local local$v $m $pass $e
            run workstation2 workstation1 remote lan$v $m $pass $e
        done
    done
    for v in "" -gs; do
        e=; [ -n "$v" ] && e=GPU_SAMPLING=1
        run workstation2 workstation2 native native$v $S $pass $e
        run workstation2 workstation2 local local$v $S $pass $e
        run workstation1 workstation2 remote lan$v $S $pass $e
    done
done
