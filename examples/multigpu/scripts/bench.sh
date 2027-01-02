#!/bin/bash
# Front-ends without a GPU, back-ends with several. From a node that reaches all of them with ssh:
#
#     export SETTINGS=my-cluster.sh                see settings.example.sh
#     bash bench.sh build                          the programs, on the first front-end
#     bash bench.sh start | stop                   the back-ends
#     bash bench.sh features                       what works, natively and with each way to expose the GPUs
#     bash bench.sh copies     [ROUNDS]            latency, and bandwidth of all GPUs together
#     bash bench.sh single     [ROUNDS]            one program that uses 1, 2, ... GPUs of a back-end
#     bash bench.sh all        [ROUNDS]            one program that uses 1, 2, ... GPUs, of all the back-ends
#     bash bench.sh mpi        [ROUNDS]            one process for each GPU, also of several back-ends
#     bash bench.sh throughput [ROUNDS]            independent programs of one GPU, started together
#     bash bench.sh describe                       nodes, GPUs, versions
#
# Results are added to $R/results/EXPERIMENT.csv: see README.md. Paths take turns within a round, so that what else happens
# on the nodes hits all of them. $PATHS and $MODES limit what runs, as in PATHS="native ib" MODES="each all", and $STEPS
# the numbers of GPUs of "all" and "mpi", as in STEPS="1 4 16".
: "${SETTINGS:?the file with the settings}"; SETTINGS=$(readlink -f "$SETTINGS"); . "$SETTINGS" || exit
S=$(readlink -f "$0"); D=$(dirname "$S"); W=${WORK:-$R/work}; OUT=${OUT:-$R/results}; BIN=$R/bin
export W G CUDA; mkdir -p "$W" "$OUT" || exit
read -ra backends <<< "$BACKENDS"; read -ra clients <<< "$CLIENTS"
client=${clients[0]} first=${backends[0]%%:*} first_gpus=${backends[0]#*:}
networks=$(for n in $NETWORKS; do echo "${n%%:*}"; done)
PATHS=${PATHS:-native $(echo $networks)}
on() { local node=$1; shift; ssh -o BatchMode=yes -o LogLevel=ERROR "$node" "SETTINGS=$SETTINGS OUT=$OUT GPUS=$GPUS MODES='$MODES' bash $S $*" < /dev/null; }
count() { local list=${1//,/ }; set -- $list; echo $#; }

# ---------------------------------------------------------------------------------------------- back-ends
# For each back-end: a file for the server, with an endpoint for each network and way to expose the GPUs, and one for each
# client. The ways: "each" GPU of the node is a device, or they are one ("bond"); "all" and "pool" are the same with the
# GPUs of every back-end. Every endpoint is authenticated: the key is made once.
configure() {
    (umask 077; [ -s "$W/psk" ] || od -An -N32 -tx1 /dev/urandom | tr -d ' \n' > "$W/psk")
    : > "$W/slots"
    local b node gpus i
    for b in "${backends[@]}"; do
        node=${b%%:*} gpus=${b#*:}
        for i in $(seq 0 $(($(count "$gpus") - 1))); do echo "$node $i $gpus" >> "$W/slots"; done
    done
    python3 - "$W" "$G/etc/properties.json" "$PORT" "$BACKENDS" $NETWORKS <<-'END'
	import copy, json, socket, sys
	work, template, port = sys.argv[1], json.load(open(sys.argv[2])), int(sys.argv[3])
	backends = [(b.split(":")[0], len(b.split(":")[1].split(","))) for b in sys.argv[4].split()]
	template["security"] = {"mode": "authenticate", "psk_file": work + "/psk"}
	servers = {node: dict(copy.deepcopy(template), communicator=[]) for node, _ in backends}
	for network in sys.argv[5:]:
	    name, transport, suffix = network.split(":")
	    address = {node: socket.gethostbyname(node + suffix) for node, _ in backends}
	    for k, mode in enumerate(("each", "bond", "all", "pool")):
	        for node, _ in backends:
	            one = copy.deepcopy(template["communicator"][0])
	            one["endpoint"] = {"suite": "infiniband-rdma" if transport == "ib" else "tcp/ip", "protocol": transport,
	                               "server_address": address[node], "port": str(port + k)}
	            client = dict(template, communicator=[copy.deepcopy(one)])
	            json.dump(client, open(f"{work}/client.{node}.{mode}.{name}.json", "w"), indent=2)
	            # Without "gpus": all those in CUDA_VISIBLE_DEVICES, which is how a scheduler says what a job may use.
	            one["devices"] = {"expose": "each" if mode in ("each", "all") else "bond"}
	            # Those of the other back-ends too, from where they expose each GPU.
	            others = [{"server_address": address[n], "port": str(port), "gpus": g} for n, g in backends if n != node]
	            if mode in ("all", "pool") and others:
	                one["devices"]["remote"] = others
	            servers[node]["communicator"].append(one)
	    port += 4
	for node, server in servers.items():
	    json.dump(server, open(f"{work}/server.{node}.json", "w"), indent=2)
	END
}
serve() {  # on the back-end
    local node=$1 gpus=$2
    if [ -f "$W/server.$node.pid" ] && kill -0 "$(cat "$W/server.$node.pid")" 2> /dev/null; then echo "$node: already running"; return; fi
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpus GVIRTUS_HOME=$G LD_LIBRARY_PATH=$G/lib:$CUDA/lib64 \
        nohup "$G/bin/gvirtus-backend" "$W/server.$node.json" > "$W/server.$node.log" 2>&1 < /dev/null &
    echo $! > "$W/server.$node.pid"; sleep 3
    kill -0 "$(cat "$W/server.$node.pid")" && grep -h Endpoint "$W/server.$node.log"
}
unserve() { kill "$(cat "$W/server.$1.pid")" && rm -f "$W/server.$1.pid"; }

# ------------------------------------------------------------------------------------------------- runs
# launch PATH MODE PROCESSES PROGRAM ARGUMENT...: where that path runs. One process is started without MPI.
launch() {
    local path=$1 mode=$2 processes=$3 program=$4 where=$client; shift 4
    [ "$path" = native ] && where=$first
    if [ "$processes" = 0 ]; then on "$where" local "$path" "$mode" "$program" "$*"
    else on "$where" parallel "$path" "$mode" "$processes" "$program" "$*"; fi
}
run_one() { local path=$1 mode=$2 program=$3; shift 3; timeout 600 bash "$D/rank.sh" "$path" "$mode" "$BIN/$program" "$@"; }
run_parallel() {
    local path=$1 mode=$2 processes=$3 program=$4 hosts= b i=0; shift 4
    if [ "$path" = native ]; then for b in "${backends[@]}"; do hosts=$hosts,${b%%:*}:$(count "${b#*:}"); done
    else for b in "${clients[@]}"; do hosts=$hosts,$b:64; done; fi
    # Not bound to processors: a process of GVirtuS has threads for its connections, and the two should be treated alike.
    PATH=$MPI/bin:$PATH LD_LIBRARY_PATH=$MPI/lib timeout 600 "$MPI/bin/mpirun" $MPIFLAGS --host "${hosts#,}" -np "$processes" \
        --map-by "$([ "$path" = native ] && echo slot || echo node)" --bind-to none \
        -x W -x G -x CUDA -x LD_LIBRARY_PATH ${GPUS:+-x GPUS} bash "$D/rank.sh" "$path" "$mode" "$BIN/${program}_mpi" "$@"
}
# add EXPERIMENT PATH MODE STYLE GPUS ROUND: each line of the program, or a failure, after what was run
add() {
    local x=$1 prefix=$2,$3,$4,$5,$6 lines; lines=$(cat)
    [ -n "$lines" ] || lines=failed
    sed "s/^/$prefix,/" <<< "$lines" | tee -a "$OUT/$x.csv"
}
modes() { [ "$1" = native ] && echo each || echo ${MODES:-each bond all pool}; }
log() { echo "$W/$1.log"; }

features() {
    local path mode
    for path in $PATHS; do for mode in $(modes "$path"); do
        on "$([ "$path" = native ] && echo "$first" || echo "$client")" features_here "$path" "$mode" &
    done; wait; done
}
# Each in a process of its own, several at a time: here the results count, not the time.
features_here() {
    local path=$1 mode=$2
    { run_one native each features list one; run_one native each features list several; } 2> /dev/null |
        xargs -P 6 -I{} bash -c 'line=$(timeout 90 bash "$0" "$@" {} 2>> "$W/features.log" | grep "^{},"); echo "${line:-{\},error,no answer}"' \
            "$D/rank.sh" "$path" "$mode" "$BIN/features" | add features "$path" "$mode" single - 1
    [ -n "$MPI" ] || return
    local f n; n=$(wc -l < "$W/slots"); [ "$n" -gt 3 ] && n=3
    for f in $(run_one native each features_mpi list ranks 2> /dev/null); do
        { run_parallel "$path" "$mode" "$n" features "$f" 2>> "$W/features.log" | grep "^$f," | sort -u | head -1 | grep . || echo "$f,error,no answer"; } |
            add features "$path" "$mode" mpi "$n" 1
    done
}
# In MiB: a slow network does not need more to be measured.
size() { [[ " $SLOW " == *" $1 "* ]] && echo "-m 16"; }
copies() {
    local round path g n total; n=$(count "$first_gpus") total=$(wc -l < "$W/slots")
    for round in $(seq "${1:-3}"); do for path in $PATHS; do
        for g in 1 "$n"; do
            launch "$path" each 0 copies $(size "$path") -g "$g" 2>> "$(log copies)" | add copies "$path" each single "$g" "$round"
        done
        [ "$path" != native ] || continue
        # With GPUs of other machines: the copies between devices are from the first to the last, hence between two machines.
        [ "$total" = "$n" ] || launch "$path" all 0 copies $(size "$path") -g "$total" 2>> "$(log copies)" | add copies "$path" all single "$total" "$round"
        [ -z "$MPI" ] || launch "$path" bond "$n" copies $(size "$path") 2>> "$(log copies)" | add copies "$path" bond mpi "$n" "$round"
    done; done
}
arguments() { [ "$1" = jacobi ] && echo "$JACOBI" || echo "$NBODY"; }
PROGRAMS=${PROGRAMS:-jacobi nbody}
single() {
    local round path g program
    for round in $(seq "${1:-3}"); do for program in $PROGRAMS; do for g in $(seq "$(count "$first_gpus")"); do for path in $PATHS; do
        launch "$path" each 0 "$program" "$(arguments "$program")" -g "$g" 2>> "$(log single)" | add single "$path" each single "$g" "$round"
    done; done; done; done
}
# A program without MPI, on the GPUs of several machines. Natively there is no such thing: compare with MPI.
all() {
    local round path g program total; total=$(wc -l < "$W/slots")
    for round in $(seq "${1:-3}"); do for program in $PROGRAMS; do for g in ${STEPS:-$(seq "$total")}; do for path in $PATHS; do
        [ "$path" = native ] || launch "$path" all 0 "$program" "$(arguments "$program")" -g "$g" 2>> "$(log all)" |
            add all "$path" all single "$g" "$round"
    done; done; done; done
}
mpi() {
    local round path g program mode
    for round in $(seq "${1:-3}"); do for program in $PROGRAMS; do for g in ${STEPS:-$(seq "$(wc -l < "$W/slots")")}; do for path in $PATHS; do
        for mode in $(modes "$path"); do
            launch "$path" "$mode" "$g" "$program" "$(arguments "$program")" 2>> "$(log mpi)" | add mpi "$path" "$mode" mpi "$g" "$round"
        done
    done; done; done; done
}
# Programs that know nothing of each other. Natively, someone has to give each its GPU; "first" is what happens if nobody does,
# and so is "each". With "bond" it is the back-end that gives them.
throughput() {
    local round path mode jobs n; n=$(count "$first_gpus")
    for round in $(seq "${1:-3}"); do for jobs in 1 "$n" $((2 * n)); do for path in $PATHS; do
        for mode in $([ "$path" = native ] && echo first byhand || echo ${MODES:-bond pool}); do
            on "$([ "$path" = native ] && echo "$first" || echo "$client")" jobs_here "$path" "$mode" "$jobs" |
                add throughput "$path" "$mode" single "$jobs" "$round"
        done
    done; done; done
}
jobs_here() {  # prints: seconds from the start of all to the end of the last, different digests, failures
    local path=$1 mode=$2 jobs=$3 i from pids=() bad=0 list out; list=(${first_gpus//,/ }); out=$W/job.$path.$mode
    from=$(date +%s.%N)
    for i in $(seq 0 $((jobs - 1))); do
        ( [ "$mode" = byhand ] && export GPUS=${list[$((i % ${#list[@]}))]}
          run_one "$path" "$([ "$path" = native ] && echo each || echo "$mode")" nbody $NBODY -g 1 ) > "$out.$i" 2>> "$W/throughput.log" &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i" || bad=$((bad + 1)); done
    echo "nbody,$(echo "$(date +%s.%N) - $from" | bc),$(for i in $(seq 0 $((jobs - 1))); do cut -d, -f8 "$out.$i"; done | sort -u | tr '\n' ' ' | sed 's/ $//'),$bad"
}
describe() {
    local b
    for b in "${backends[@]}"; do ssh -o BatchMode=yes -o LogLevel=ERROR "${b%%:*}" "hostname -s; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
        lscpu | grep 'Model name'; nproc; uname -r; nvidia-smi topo -m" < /dev/null; done
    for b in "${clients[@]}"; do ssh -o BatchMode=yes -o LogLevel=ERROR "$b" "hostname -s; ls /dev/nvidia* 2>&1 | head -2; lscpu | grep 'Model name'; nproc; free -g | sed -n 2p" < /dev/null; done
    "$CUDA/bin/nvcc" --version | tail -2; [ -z "$MPI" ] || "$MPI/bin/mpirun" --version | head -1
}

case $1 in
build) on "$client" build_here;;
build_here) make -C "$D/.." -j 8 CUDA="$CUDA" MPI="$MPI" BIN="$BIN";;
start) configure; for b in "${backends[@]}"; do GPUS= on "${b%%:*}" serve "${b%%:*}" "${b#*:}" || { echo "no back-end on ${b%%:*}: see $W" >&2; exit 1; }; done;;
stop) for b in "${backends[@]}"; do on "${b%%:*}" unserve "${b%%:*}"; done;;
serve|unserve|features_here|jobs_here) [ -n "$GPUS" ] || unset GPUS; "$@";;
local) shift; [ -n "$GPUS" ] || unset GPUS; run_one "$@";;
parallel) shift; [ -n "$GPUS" ] || unset GPUS; run_parallel "$@";;
features|copies|single|all|mpi|throughput|describe) "$@";;
*) sed -n '2,20s/^# \{0,1\}//p' "$S"; exit 64;;
esac
