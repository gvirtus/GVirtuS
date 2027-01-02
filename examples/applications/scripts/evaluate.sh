#!/bin/bash
# Measures the applications natively and through GVirtuS, on each network. From a front end that reaches the nodes:
#
#     bash evaluate.sh cudasw ROUNDS [PATH...]     # 20 queries against Swiss-Prot, a process for each
#     bash evaluate.sh lammps ROUNDS [PATH...]     # in.lj and in.eam with 4 000 000 atoms
#     bash evaluate.sh blast  ROUNDS [PATH...]     # 15 queries against 6 031 291 sequences of env_nr
#     bash evaluate.sh shared ROUNDS [PATH...]     # 1, 2 and 4 runs of in.lj on one GPU at the same time
#     bash evaluate.sh copies ROUNDS [PATH...]     # bandwidth, with the contents of data/buffers and with random bytes
#     bash evaluate.sh idle   ROUNDS               # 30 s without work, for the energy
#
# PATH: native (on the GPU node), fdr (InfiniBand, RDMA), ipoib (InfiniBand, TCP), eth (gigabit Ethernet), and before:
# RDMA with the installation in $BEFORE, to compare two versions. Each run adds a line to raw/EXPERIMENT.csv:
#
#     case, path, round, seconds of the whole process, digest of its results,
#     joules of the processors where the program ran, joules of the GPU, seconds to which the last refers
#
# The paths take turns within a round. A run waits until nobody else uses its GPU.
#
# Settings: $GPUNODE, $GPU, $CLIENT; $IB and $ETH, addresses of the GPU node on the two networks; $R as in setup.sh;
# $G and $BEFORE, installations of GVirtuS; $CUDA, the toolkit. Two campaigns can run together, on other nodes or GPUs, if
# each has its $W, for logs and settings, $OUT, for results, and $PORT, the first of four.
R=${R:-$HOME/gvirtus-eval}; CUDA=${CUDA:-/opt/share/libs/nvidia/cuda-12.8.0}; G=${G:-$R/inst}; BEFORE=${BEFORE:-$R/inst-base}
GPUNODE=${GPUNODE:-gn04}; GPU=${GPU:-2}; CLIENT=${CLIENT:-wn02}; IB=${IB:-192.168.4.104}; ETH=${ETH:-192.168.0.104}
W=${W:-$R/work}; PORT=${PORT:-19801}; OUT=${OUT:-$R/raw}; S=$R/evaluate.sh; BLAST=$R/src/blast/ncbi-blast-2.2.28+-src/c++/GCC482-ReleaseMT64/bin
mkdir -p $W $OUT; export CUDA_DEVICE_ORDER=PCI_BUS_ID
settings="R=$R CUDA=$CUDA G=$G BEFORE=$BEFORE GPUNODE=$GPUNODE GPU=$GPU CLIENT=$CLIENT IB=$IB ETH=$ETH OUT=$OUT W=$W PORT=$PORT"
on() { local h=$1; shift; ssh -o BatchMode=yes -o LogLevel=ERROR $h "env $settings bash $S $*" < /dev/null 2> >(grep -v -i load >&2); }

# server PATH SUITE ADDRESS PORT HOME: on the GPU node
server() {
    local n=$1 suite=$2 addr=$3 port=$4 home=$5 protocol=tcp
    [ $suite = ib ] && suite=infiniband-rdma protocol=ib; [ $suite = tcp ] && suite=tcp/ip
    sed "s|\"tcp/ip\"|\"$suite\"|;s|\"protocol\": \"tcp\"|\"protocol\": \"$protocol\"|;s/127.0.0.1/$addr/;s/9999/$port/
         s|\"mode\": \"none\"|\"mode\": \"authenticate\"|;s|/etc/gvirtus/psk|$W/psk|" $home/etc/properties.json > $W/$n.json
    CUDA_VISIBLE_DEVICES=$GPU GVIRTUS_HOME=$home LD_LIBRARY_PATH=$home/lib:$CUDA/lib64 \
        nohup $home/bin/gvirtus-backend $W/$n.json > $W/$n.log 2>&1 < /dev/null & echo $! > $W/$n.pid
}
servers() {
    [ -s $W/psk ] || (umask 077; openssl rand -hex 32 > $W/psk)
    on $GPUNODE server fdr ib $IB $PORT $G; on $GPUNODE server ipoib tcp $IB $((PORT + 1)) $G
    on $GPUNODE server eth tcp $ETH $((PORT + 2)) $G; on $GPUNODE server before ib $IB $((PORT + 3)) $BEFORE; sleep 3
}
trap '[ -n "$started" ] && for n in fdr ipoib eth before; do on $GPUNODE stop $n; done' EXIT

# run PATH COMMAND...: on this node, natively or through a server
run() {
    local n=$1 home=$G; shift
    [ $n = before ] && home=$BEFORE
    if [ $n = native ]; then CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=$CUDA/lib64 "$@"
    else GVIRTUS_CONFIG=$W/$n.json LD_LIBRARY_PATH=$CUDA/lib64 $home/bin/gvirtus-run "$@"; fi
}
digest() { md5sum | cut -c1-12; }

# one EXPERIMENT CASE PATH ROUND: a run on this node. The digest is of what does not depend on the time.
one() {
    local x=$1 c=$2 path=$3 round=$4 from to result status before log=$W/$1.$2.$3.$4.log; cd $R
    before=$(processors); from=$(date +%s.%N)
    case $x in
    cudasw) run $path src/CUDASW4/align --query $W/query$c.fasta --db data/sprot/sprot --top 10 --uploadFull --prefetchDBFile \
                --mat blosum62 --verbose --of $log.out > $log 2>&1; status=$?;;
    lammps) lammps $path $c > $log 2>&1; status=$?;;
    shared) local p=(); status=0
        for i in $(seq $c); do lammps $path lj > $log.$i 2>&1 & p+=($!); done
        for i in ${p[*]}; do wait $i || status=1; done;;
    blast) run $path $BLAST/blastp -query data/queries/SequenceLength_$(printf %08d $c).txt -db data/env_nr/sorted_env_nr \
                -gpu t -out $log.out > $log 2>&1; status=$?;;
    copies) run $path $W/copies data/buffers/* random > $log 2>&1; status=$?;;
    idle) sleep 30; status=0;;
    esac
    to=$(date +%s.%N)
    case $x in
    lammps) result=$(thermo < $log);;
    shared) result=$(for i in $(seq $c); do thermo < $log.$i; done | sort -u | tr '\n' ' ' | sed 's/ $//');;  # one, if all agree
    copies) result=$(grep -c ok $log); sed "s/^/$path,$round,/" $log >> $OUT/bandwidth.csv;;
    idle) result=-;;
    *) result=$(digest < $log.out);;
    esac
    [ $status = 0 ] || result=failed
    echo "$c,$path,$round,$(echo "$to - $from" | bc),$result,$(processors $before)"
}
lammps() { cd $R/src/lammps/bench; run $1 $R/src/lammps-build/lmp -sf gpu -pk gpu 1 -in in.$2 -v x 5 -v y 5 -v z 5 -log none; }
thermo() { grep -E '^ +(0|100) +-?[0-9]' | digest; }

# Energy counter of each processor, in microjoules; or joules since those given: the counters start again from 0.
processors() {
    local total=0 d now; if [ $# = 0 ]; then cat /sys/class/powercap/intel-rapl:?/energy_uj | tr '\n' ' '; return; fi
    for d in /sys/class/powercap/intel-rapl:?; do
        now=$(cat $d/energy_uj); total=$((total + now - $1 + (now < $1 ? $(cat $d/max_energy_range_uj) : 0))); shift
    done; echo $((total / 1000000))
}
# Millijoules of the GPU since the driver started, and the time. It only reads.
gpu_energy() {
    python3 - $GPU <<-END
	import ctypes, sys, time
	nvml, device, energy = ctypes.CDLL('libnvidia-ml.so.1'), ctypes.c_void_p(), ctypes.c_ulonglong()
	assert nvml.nvmlInit_v2() == 0 and nvml.nvmlDeviceGetHandleByIndex_v2(int(sys.argv[1]), ctypes.byref(device)) == 0
	assert nvml.nvmlDeviceGetTotalEnergyConsumption(device, ctypes.byref(energy)) == 0
	print(energy.value, time.time())
	END
}

# The GPU must be idle: less than 100 MiB in use, apart from the sessions of these servers, which have ended.
wait_gpu() {
    for _ in $(seq ${1:-1800}); do
        [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] && gpu_energy && return; sleep 1
    done; echo "the GPU is busy" >&2; exit 1
}
where() { [ $1 = native ] && echo $GPUNODE || echo $CLIENT; }

# campaign EXPERIMENT ROUNDS "CASES" PATH...
campaign() {
    local x=$1 rounds=$2 cases=$3 round c path before after line; shift 3
    for round in $(seq $rounds); do for c in $cases; do for path in "$@"; do
        for _ in 1 2 3 4 5; do
            before=$(on $GPUNODE wait_gpu) || exit 1
            line=$(on $(where $path) one $x $c $path ${FIRST:+$FIRST.}$round)
            after=$(on $GPUNODE gpu_energy)
            on $GPUNODE wait_gpu 3 > /dev/null && break; line=
            echo "$x $c $path $round: another program took the GPU in the meantime. Once more" >&2
        done; [ -n "$line" ] || continue
        echo "$line,$(echo $before $after | awk '{printf "%.1f,%.3f", ($3 - $1) / 1000, $4 - $2}')" | tee -a $OUT/$x.csv
    done; done; done
}

queries() { awk -v w=$W '/^>/ {n++} {print > (w "/query" n - 1 ".fasta")}' $R/src/CUDASW4/allqueries.fasta; }

case $1 in
server|run|one|wait_gpu|gpu_energy) "$@";;
stop) [ -f $W/$2.pid ] && kill $(cat $W/$2.pid) 2> /dev/null; rm -f $W/$2.pid;;
cudasw|lammps|blast|shared|copies|idle)
    x=$1 rounds=${2:-3}; shift 2; queries; started=1; servers
    case $x in
    cudasw) cases=${CASES:-$(seq 0 19)};; lammps) cases=${CASES:-"lj eam"};;
    blast) cases=${CASES:-"2 $(seq 100 100 1400)"};; shared) cases=${CASES:-"1 2 4"}; set -- ${*:-native fdr};;
    copies) cases=all; g++ -O2 -I$CUDA/include $(dirname $0)/copies.cpp -L$CUDA/lib64 -lcudart -o $W/copies || exit;;
    idle) cases=30; set -- fdr;;  # on the client
    esac
    campaign $x $rounds "$cases" ${*:-native fdr ipoib eth};;
*) sed -n '2,25s/^# \{0,1\}//p' $0;;
esac
