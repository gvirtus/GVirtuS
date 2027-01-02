#!/bin/bash
# The measurements of the example on a cluster of GPU nodes and CPU nodes, connected by InfiniBand and by Ethernet.
# Describe the cluster in cluster.env (see cluster.env.example), then run, on a node that reaches the others by ssh:
#
#     bash cluster.sh setup                # key, corpus
#     bash cluster.sh reference STEPS      # trains natively, and keeps the weights for generation
#     bash cluster.sh single ROUNDS        # one GPU: native, and GVirtuS on each connection
#     bash cluster.sh distributed ROUNDS [FIRST]   # several nodes; ONLY=gvirtus skips the native runs
#     bash cluster.sh long STEPS           # the same long training natively and through GVirtuS
#
# Each run writes a JSON record in data/raw/<experiment>/; collect.py turns them into tables. Nodes are used
# directly, without a batch scheduler, on GPUs that nobody else uses: a run waits until its GPU is free.
#
# Layout: $ROOT holds the installation of GVirtuS (inst), the one before the changes made for this example
# (inst-base, optional: path ib-base), the Python environment (venv), the example (llm) and the work directory
# (work: key, configurations, logs, weights). All the nodes see $ROOT at the same place.
HERE=$(cd "$(dirname "$0")" && pwd)
. "${CLUSTER_ENV:-$HERE/cluster.env}" || exit 1
R=$ROOT; G=$R/inst; PY=$R/venv/bin/python; E=$R/llm; W=$R/work; S=$E/scripts/cluster.sh
OUT=$E/data/raw; NV=$R/venv/lib/python3.11/site-packages/nvidia
mkdir -p $W $OUT
on() { local h=$1; shift; ssh -o BatchMode=yes -o LogLevel=ERROR $h "$@" < /dev/null; }
ip_of() { getent hosts $1 | awk '{print $1; exit}'; }
fast() { ip_of $1$FAST_SUFFIX; }

# Waits until nobody else uses GPU $2 of node $1 (less than 100 MiB allocated).
wait_gpu() {
    local used
    for _ in $(seq 360); do
        used=$(on $1 "nvidia-smi -i $2 --query-gpu=memory.used --format=csv,noheader,nounits" | tr -d ' ')
        [ -n "$used" ] && [ "$used" -lt 100 ] && return 0
        sleep 10
    done
    echo "GPU $2 of $1 still busy" >&2; return 1
}

# server NAME SUITE ADDRESS PORT MODE GPU: on the GPU node. The server uses the CUDA libraries of the Python
# environment, the same that PyTorch loads natively, so that both run the same kernels.
server() {
    local n=$1 suite=$2 addr=$3 port=$4 mode=$5 gpu=$6 libs= l protocol=tcp
    [ $suite = ib ] && suite=infiniband-rdma protocol=ib
    [ $suite = ucx ] && protocol=ucx
    [ $suite = tcp ] && suite=tcp/ip
    for l in cuda_runtime cublas cufft curand cusolver cusparse nvjitlink cudnn; do
        [ -d $NV/$l/lib ] && libs="$libs${libs:+, }\"$NV/$l/lib\""
    done
    sed "s|\"tcp/ip\"|\"$suite\"|;s|\"protocol\": \"tcp\"|\"protocol\": \"$protocol\"|;s/127.0.0.1/$addr/;s/9999/$port/
         s|\"mode\": \"none\"|\"mode\": \"$mode\"|;s|/etc/gvirtus/psk|$W/psk|
         s|\"cuda_libraries\": \[\]|\"cuda_libraries\": [$libs]|" $G/etc/properties.json > $W/$n.json
    [ -f $W/$n.pid ] && kill $(cat $W/$n.pid) 2>/dev/null && sleep 1
    CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID GVIRTUS_HOME=$G LD_LIBRARY_PATH=$G/lib \
        nohup $G/bin/gvirtus-backend $W/$n.json > $W/$n.log 2>&1 < /dev/null & echo $! > $W/$n.pid
}

stop() { [ -f $W/$1.pid ] && kill $(cat $W/$1.pid) 2>/dev/null; rm -f $W/$1.pid; }

# run NAME PROGRAM ARGS...: natively (NAME native) or through the server NAME, on this node.
run() {
    local n=$1; shift
    cd $E
    if [ $n = native ]; then
        NODE_ROLE=gpu-node CUDA_VISIBLE_DEVICES=${RUN_GPU:-$GPU} CUDA_DEVICE_ORDER=PCI_BUS_ID timeout ${LIMIT:-1200} $PY "$@"
    elif [[ $n == *-base ]]; then  # the client of $ROOT/inst-base: GVirtuS before the changes made for this example
        GVIRTUS_CONFIG=$W/${n%-base}.json timeout ${LIMIT:-1200} $R/inst-base/bin/gvirtus-run $PY "$@"
    else
        GVIRTUS_CONFIG=$W/$n.json timeout ${LIMIT:-1200} $G/bin/gvirtus-run $PY "$@"
    fi
}

# The servers of the single-GPU experiment, all on $GPU_NODE, GPU $GPU, authenticated unless said otherwise.
SERVERS="local:tcp:127.0.0.1:18701:authenticate ib:ib:FAST:18702:authenticate ucx:ucx:FAST:18703:authenticate
         ipoib:tcp:FAST:18704:authenticate eth:tcp:ETH:18705:authenticate ib-enc:ib:FAST:18706:encrypt"
servers() {
    local s n suite addr port mode ib=$(fast $GPU_NODE) eth=$(ip_of $GPU_NODE)
    for s in $SERVERS; do
        IFS=: read n suite addr port mode <<< "$s"
        addr=${addr/FAST/$ib}; addr=${addr/ETH/$eth}
        on $GPU_NODE "bash $S server $n $suite $addr $port $mode $GPU"
    done
    sleep 3
}

# one EXPERIMENT PATH ROUND PROGRAM ARGS...: native and local on the GPU node, the others on the client node.
one() {
    local x=$1 path=$2 round=$3 program=$4 host=$CLIENT_NODE role=cpu-node; shift 4
    [ $path = native ] || [ $path = local ] && host=$GPU_NODE role=gpu-node
    mkdir -p $OUT/$x
    wait_gpu $GPU_NODE $GPU || return
    echo "$(date +%T) $x $path $round $program"
    on $host "NODE_ROLE=$role bash $S run $path $program.py --label $path --out $OUT/$x/$program.$path.$round.json $*" \
        > $W/$x.$program.$path.$round.log 2>&1
    echo "$(date +%T) exit $?"
}

TRAIN="--steps 40 --skip 8 --batch 8 --seq 512"
GENERATE="--weights $W/model.pt --batches 1,8,32 --modes eager,graph --new 256 --repeat 3"

# ranks EXPERIMENT LABEL PROGRAM "ARGS" HOST:WHERE...: a distributed run, one process for each HOST:WHERE. WHERE is
# the GPU for a native process, the name of its server for one through GVirtuS. The first host is the master.
ranks() {
    local x=$1 label=$2 program=$3 args=$4; shift 4
    local world=$# master=$(fast ${1%%:*}) port=$((29500 + RANDOM % 1000)) r=0 l pids= spec h w env
    mkdir -p $OUT/$x
    echo "$(date +%T) $x $label"
    declare -A local_rank
    for spec in "$@"; do
        h=${spec%%:*} w=${spec#*:}; l=${local_rank[$h]:-0}; local_rank[$h]=$((l + 1))
        env="RANK=$r WORLD_SIZE=$world LOCAL_RANK=$l MASTER_ADDR=$master MASTER_PORT=$port GLOO_SOCKET_IFNAME=$IFNAME"
        env="$env NCCL_SOCKET_IFNAME=$IFNAME NCCL_IB_HCA=$NCCL_ADAPTER NCCL_DEBUG=WARN"
        if [[ $w =~ ^[0-9]+$ ]]; then
            on $h "cd $E; env $env NODE_ROLE=gpu-node CUDA_VISIBLE_DEVICES=$w CUDA_DEVICE_ORDER=PCI_BUS_ID timeout 1800 $PY $program.py --label $label --out $OUT/$x/$program.$label.json $args" \
                > $W/$x.$program.$label.$r.log 2>&1 &
        else
            on $h "cd $E; env $env NODE_ROLE=cpu-node GVIRTUS_CONFIG=$W/$w.json timeout 1800 $G/bin/gvirtus-run $PY $program.py --label $label --out $OUT/$x/$program.$label.json $args" \
                > $W/$x.$program.$label.$r.log 2>&1 &
        fi
        pids="$pids $!"; r=$((r + 1))
    done
    wait $pids
    echo "$(date +%T) done"
}

# shape "NODE:GPU ...": nodes x processes per node, for the label of a run.
shape() {
    local nodes=$(for s in $1; do echo ${s%%:*}; done | sort -u | wc -l) count=$(echo $1 | wc -w)
    echo "${nodes}x$((count / nodes))"
}

case $1 in
setup)
    [ -s $W/psk ] || (umask 077; $PY -c "import secrets; print(secrets.token_hex(32))" > $W/psk)
    (cd $E/data && $PY make_corpus.py);;
server) shift; server "$@";;
stop) stop $2;;
run) shift; run "$@";;
reference)
    wait_gpu $GPU_NODE $GPU
    on $GPU_NODE "NODE_ROLE=gpu-node bash $S run native train.py --steps ${2:-400} --skip 8 --batch 8 --seq 512 --save $W/model.pt --label reference --out $OUT/reference/train.native.json" \
        > $W/reference.log 2>&1; tail -3 $W/reference.log;;
single)
    servers
    for round in $(seq ${2:-3}); do
        for path in native local ib ib-base ucx ipoib ib-enc eth; do
            [ $path = ib-base ] && [ ! -d $R/inst-base ] && continue
            one single $path $round train $TRAIN
            one single $path $round generate $GENERATE
        done
    done
    for s in $SERVERS; do on $GPU_NODE "bash $S stop ${s%%:*}"; done;;
distributed)
    # Native processes on the GPU nodes; through GVirtuS, processes on the CPU nodes, each with a GPU of its own
    # on the GPU nodes, over RDMA. The interface of the fast network carries Gloo and the rendezvous.
    IFNAME=$(on ${CLIENTS%% *} "ip -o -4 addr show | awk -v a=$(fast ${CLIENTS%% *}) '\$4 ~ \"^\"a\"/\" {print \$2}'")
    export IFNAME
    i=0; names=; clients=($CLIENTS)
    for spec in $DIST_4; do
        h=${spec%%:*} g=${spec#*:}; i=$((i + 1))
        on $h "bash $S server d$i ib $(fast $h) $((18710 + i)) authenticate $g"; names="$names $h:d$i"
    done
    sleep 3
    gv() { local n=$1 k=0 out=; for s in $names; do [ $k -lt $n ] && out="$out ${clients[$k]}:${s#*:}"; k=$((k + 1)); done; echo $out; }
    DT="--steps 20 --skip 4 --batch 8 --seq 512 --accumulate 4"
    DG="--weights $W/model.pt --batches 8,32 --modes eager,graph --new 256 --repeat 3"
    for round in $(seq ${3:-1} ${2:-3}); do
        for spec in $DIST_4; do wait_gpu ${spec%%:*} ${spec#*:}; done
        for program in train generate; do
            [ $program = train ] && args="$DT" || args="$DG"
            for backend in nccl gloo; do
                [ "$ONLY" = gvirtus ] && continue
                [ $program = generate ] && [ $backend = nccl ] && continue
                for set in "$DIST_1" "$DIST_2" "$DIST_4"; do
                    ranks distributed native-$backend-$(shape "$set").$round $program "$args --backend $backend" $set
                done
            done
            for n in 1 2 4; do
                ranks distributed gvirtus-gloo-${n}x1.$round $program "$args --backend gloo" $(gv $n)
            done
        done
    done
    i=0; for spec in $DIST_4; do i=$((i + 1)); on ${spec%%:*} "bash $S stop d$i"; done;;
long)
    # The same training natively and through GVirtuS, to compare the curves of the loss.
    on $LONG_GPU_NODE "bash $S server long ib $(fast $LONG_GPU_NODE) 18720 authenticate $LONG_GPU"; sleep 3
    for path in native long; do
        host=$LONG_CLIENT_NODE role=cpu-node; [ $path = native ] && host=$LONG_GPU_NODE role=gpu-node
        wait_gpu $LONG_GPU_NODE $LONG_GPU
        on $host "NODE_ROLE=$role RUN_GPU=$LONG_GPU bash $S run $path train.py --steps ${2:-300} --skip 8 --batch 8 --seq 512 --label $path --out $OUT/long/train.$path.json" \
            > $W/long.$path.log 2>&1; tail -1 $W/long.$path.log | cut -c1-200
    done
    on $LONG_GPU_NODE "bash $S stop long";;
*) sed -n '2,13s/^# \{0,1\}//p' $0;;
esac
