#!/bin/bash
# Measures the applications natively and through GVirtuS, on each network. From a front end that reaches the nodes:
#
#     bash evaluate.sh cudasw ROUNDS [PATH...]     # 20 queries against Swiss-Prot, a process for each
#     bash evaluate.sh lammps ROUNDS [PATH...]     # in.lj and in.eam with 4 000 000 atoms
#     bash evaluate.sh blast  ROUNDS [PATH...]     # 15 queries against 6 031 291 sequences of env_nr
#     bash evaluate.sh mcx    ROUNDS [PATH...]     # light in three volumes, $PHOTONS photons each
#     bash evaluate.sh gromacs ROUNDS [PATH...]    # a protein and a box of water, with the steps on the GPU and off it
#     bash evaluate.sh autodock ROUNDS [PATH...]   # dockings of two ligands, and a list of 20 in one process
#     bash evaluate.sh wacomm ROUNDS [PATH...]     # six hours of particles in the sea, 10 000 and 1 000 000 each hour
#     bash evaluate.sh hashcat ROUNDS [PATH...]    # recovers five passwords each of MD5, SHA-256 and sha512crypt
#     bash evaluate.sh shared ROUNDS [PATH...]     # 1, 2 and 4 runs of in.lj on one GPU at the same time
#     bash evaluate.sh copies ROUNDS [PATH...]     # bandwidth, with the contents of data/buffers and with random bytes
#     bash evaluate.sh idle   ROUNDS               # 30 s without work, for the energy
#
# PATH: native (on the GPU node), fdr (InfiniBand, RDMA), ipoib (InfiniBand, TCP), eth (gigabit Ethernet), and before:
# RDMA with the installation in $BEFORE, to compare two versions. Each run adds a line to raw/EXPERIMENT.csv:
#
#     case, path, round, seconds of the whole process, digest of its results (or energies, see collect.py),
#     joules of the processors where the program ran, joules of the GPU, seconds to which the last refers
#
# The paths take turns within a round. A run waits until nobody else uses its GPU.
#
# Settings: $GPUNODE, $GPU, $CLIENT; $IB and $ETH, addresses of the GPU node on the two networks; $R as in setup.sh;
# $G and $BEFORE, installations of GVirtuS; $CUDA, the toolkit. Two campaigns can run together, on other nodes or GPUs, if
# each has its $W, for logs and settings, $OUT, for results, and $PORT, the first of four. $PHOTONS, for mcx: 1e8.
# $THREADS of the processor, for gromacs, autodock and wacomm: 8. $SPOOL, for the files that wacomm writes, up to 5 GB a run:
# /dev/shm, so that no disk is measured.
R=${R:-$HOME/gvirtus-eval}; CUDA=${CUDA:-/usr/local/cuda}; G=${G:-$R/inst}; BEFORE=${BEFORE:-$R/inst-base}
GPU=${GPU:-0}; PHOTONS=${PHOTONS:-1e8}; THREADS=${THREADS:-8}; SPOOL=${SPOOL:-/dev/shm}
W=${W:-$R/work}; PORT=${PORT:-19801}; OUT=${OUT:-$R/raw}; S=$R/evaluate.sh; BLAST=$R/src/blast/ncbi-blast-2.2.28+-src/c++/GCC482-ReleaseMT64/bin
mkdir -p $W $OUT; export CUDA_DEVICE_ORDER=PCI_BUS_ID
settings="R=$R CUDA=$CUDA G=$G BEFORE=$BEFORE GPUNODE=$GPUNODE GPU=$GPU CLIENT=$CLIENT IB=$IB ETH=$ETH OUT=$OUT W=$W PORT=$PORT"
settings="$settings PHOTONS=$PHOTONS THREADS=$THREADS SPOOL=$SPOOL"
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
    [ -s $W/psk ] || (umask 077; od -An -N32 -tx1 /dev/urandom | tr -d ' \n' > $W/psk)
    on $GPUNODE server fdr ib $IB $PORT $G; on $GPUNODE server ipoib tcp $IB $((PORT + 1)) $G
    on $GPUNODE server eth tcp $ETH $((PORT + 2)) $G; on $GPUNODE server before ib $IB $((PORT + 3)) $BEFORE; sleep 3
    for n in $*; do [ $n = native ] || on $GPUNODE running $n || { echo "no server for $n: see $W/$n.log" >&2; exit 1; }; done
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
    [ $x != wacomm ] || cat data/sarno/native/*.nc > /dev/null  # from the memory of the node, not from the network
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
    mcx) mcx $path $c $x.$c.$path.$round > $log 2>&1; status=$?;;
    gromacs) gromacs $path $c $x.$c.$path.$round > $log 2>&1; status=$?;;
    autodock) autodock $path $c $x.$c.$path.$round > $log 2>&1; status=$?;;
    wacomm) wacomm $path $c $x.$c.$path.$round > $log 2>&1; status=$?;;
    hashcat) hashcat $path $c $x.$c.$path.$round > $log 2>&1; status=$?;;
    copies) run $path $W/copies data/buffers/* random > $log 2>&1; status=$?;;
    idle) sleep 30; status=0;;
    esac
    to=$(date +%s.%N)
    case $x in
    lammps) result=$(thermo < $log);;
    shared) result=$(for i in $(seq $c); do thermo < $log.$i; done | sort -u | tr '\n' ' ' | sed 's/ $//');;  # one, if all agree
    copies) result=$(grep -c ok $log); sed "s/^/$path,$round,/" $log >> $OUT/bandwidth.csv;;
    idle) result=-;;
    mcx) [ -s $log.mc2 ] || status=1; result=$(digest < $log.mc2); rm -f $log.mc2;;  # up to 43 MB
    gromacs) result=$(energies < $log.files/md.log) || status=1; rm -rf $log.files;;
    autodock)
        # Each pose of each run, or for each ligand the best energy and the average of all runs.
        if [ ${c#*-} = exact ]; then result=$(grep -hE '^DOCKED|RANKING' $log.files/*.dlg | digest)
            [ $(grep -ch RANKING $log.files/*.dlg) = 100 ] || status=1
        else result=$(docked $log.files) || status=1; fi; rm -rf $log.files;;
    wacomm)  # without a GPU it says nothing, and computes on the processor
        [ $(grep -c 'GPU Processed' $log) = 5 ] || status=1
        result=$(drifted $SPOOL/$x.$c.$path.$round) || status=1; rm -rf $SPOOL/$x.$c.$path.$round;;
    hashcat)  # the five passwords it recovered, which do not depend on anything but the hashes
        [ "$(wc -l < $W/$x.$c.$path.$round.cracked 2> /dev/null)" = 5 ] || status=1
        result=$(sort $W/$x.$c.$path.$round.cracked 2> /dev/null | digest); rm -f $W/$x.$c.$path.$round.cracked;;
    *) result=$(digest < $log.out);;
    esac
    [ $status = 0 ] || result=failed
    echo "$c,$path,$round,$(echo "$to - $from" | bc),$result,$(processors $before)"
}
lammps() { cd $R/src/lammps/bench; run $1 $R/src/lammps-build/lmp -sf gpu -pk gpu 1 -in in.$2 -v x 5 -v y 5 -v z 5 -log none; }
# mcx PATH CASE NAME: writes $W/NAME.log.mc2, the light in each voxel and interval of time. With -A 2 each thread has its
# photons from the start, and with the seed of the case the result is always the same. That is not so for the order of the
# photons that reach a detector: -d 0 leaves them out.
mcx() { cd $W && rm -f $3.log.mc2 && run $1 $R/src/mcx/bin/mcx -Q $2 -n $PHOTONS -A 2 -G 1 -d 0 -F mc2 -s $3.log; }
# gromacs PATH CASE NAME: in $W/NAME.log.files. CASE is SYSTEM-UPDATE: where the atoms are moved at each step. The water has
# no bonded forces that a GPU could compute. The balance of the work is fixed: it would change from run to run.
gromacs() {
    local system=${2%-*} update=${2#*-} steps=5000 bonded=gpu; [ $system = water ] && steps=400 bonded=auto
    mkdir -p $W/$3.log.files && cd $W/$3.log.files && rm -f * && run $1 $R/tools/gromacs/bin/gmx mdrun -s $R/data/$system.tpr \
        -ntmpi 1 -ntomp $THREADS -nb gpu -pme gpu -bonded $bonded -update $update -nsteps $steps -notunepme \
        -g md.log -e e.edr -c c.gro -o t.trr -cpo s.cpt
}
# autodock PATH CASE NAME: in $W/NAME.log.files. Each docking has 100 runs. Exact: built with REPRO. Long: as many evaluations
# as AutoDock 4 has by default, and no early stop. Results of a list are written where the list is.
autodock() {
    local build=autodock d=$W/$3.log.files c i options; [ ${2#*-} = exact ] && build=autodock-exact
    mkdir -p $d && cd $d && rm -f * || return 1
    local input=$R/src/$build/input; c=${2%-*}
    options="--ffile $input/$c/derived/${c}_protein.maps.fld --lfile $input/$c/derived/${c}_ligand.pdbqt --resnam $c"
    [ ${2#*-} = long ] && options="$options --heuristics 0 --autostop 0 --nev 2500000"
    if [ $2 = screen ]; then
        for c in 1stp 3ce3; do
            echo $input/$c/derived/${c}_protein.maps.fld
            for i in $(seq 10); do echo $input/$c/derived/${c}_ligand.pdbqt; echo $c-$i; done
        done > list; options="--filelist $d/list"
    fi
    OMP_NUM_THREADS=$THREADS run $1 $R/src/$build/bin/autodock_gpu_128wi $options --nrun 100 --seed 11,23,37
}
# Best and average energy of the runs in the results of a directory, in kcal/mol, for each ligand.
docked() {
    python3 -c "
import collections, glob, os, re, sys
runs = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + '/*.dlg'):
    found = re.findall(r'^ +\d+ +\d+ +\d+ +(\S+) .*RANKING', open(f).read(), re.M)
    assert len(found) == 100, f
    runs[os.path.basename(f)[:4]] += map(float, found)
assert runs
print(' '.join('%.2f %.4f' % (min(e), sum(e) / len(e)) for _, e in sorted(runs.items())))" $1
}
# wacomm PATH RATE NAME: in $SPOOL/NAME, with RATE particles in each hour at the mouth of the river. The random numbers
# depend on the seed, the particle and the time only.
wacomm() {
    mkdir -p $SPOOL/$3 && cd $SPOOL/$3 && rm -f * && python3 - $R $2 <<-END || return 1
	import json, sys
	root, rate = sys.argv[1], int(sys.argv[2])
	examples = root + '/src/wacomm/examples/'
	c = json.load(open(examples + 'wacomm-sarno-lite/wacomm-sarno-lite.json'))
	c['io'].update(base_path=root + '/data/sarno/native/', ocean_model='WaComM', save_input=False, nc_output_root='grid_',
	               history_root='particles_', nc_inputs=['ocm3_d03_20210701Z%s.nc' % h for h in ('09', '10', '11', '13', '14', '15')])
	c['sources']['sources_file'] = 'sources.json'
	json.dump(c, open('wacomm.json', 'w'), indent=1)
	s = json.load(open(examples + 'sources-sarno_river/sources-sarno_river.json'))
	s['features'][0]['properties']['emission']['rate'] = rate
	json.dump(s, open('sources.json', 'w'), indent=1)
	END
    OMP_NUM_THREADS=$THREADS run $1 $R/src/wacomm-build/wacommplusplus wacomm.json
}
# Digest of each particle at the end of each interval, and of the particles counted in each cell of the sea.
drifted() {
    [ $(ls $1/particles_*.nc $1/grid_*.nc | wc -l) = 10 ] || return 1
    for f in $1/particles_*.nc $1/grid_*.nc; do
        v="conc"; [[ $f = */grid_* ]] || v="id k j i health age time"
        for v in $v; do h5dump -d /$v -b LE -o $1/values $f > /dev/null && cat $1/values || echo failed $f $v; rm -f $1/values; done
    done | digest
}
# hashcat PATH CASE NAME: recovers five passwords of one kind by brute force over a fixed keyspace whose last candidate is
# one of them, so the whole space is always searched. The candidates are made and hashed on the GPU; only the mask and the
# recovered passwords cross the network. The kernels are compiled here, by NVRTC, for the remote GPU.
hashcat() {
    local mode mask out=$W/$3.cracked; cd $R/src/hashcat
    case $2 in
    md5)         mode=0    mask='?l?l?l?l?l?l?l?l?d';;
    sha256)      mode=1400 mask='?l?l?l?l?l?l?l?l';;
    sha512crypt) mode=1800 mask='?l?l?l?l?l';;
    esac
    rm -f $out
    run $1 ./hashcat -m $mode -a 3 -O -w 3 -d 1 --backend-ignore-opencl --backend-ignore-hip \
        --potfile-disable --quiet --outfile $out --outfile-format 2 --session $3 $R/data/hashcat/$2.hash "$mask"
}

# Potential energy, conserved energy, temperature and pressure: at the first step, then averages of the run.
energies() {
    python3 -c "
import re, sys
blocks = re.findall(r'Energies \(kJ/mol\)\n((?: .*\n)+)', sys.stdin.read())
def values(block):
    lines = block.rstrip('\n').split('\n')
    cells = lambda line: [line[i:i + 15].strip() for i in range(0, len(line), 15)]
    return {n: v for a, b in zip(lines[::2], lines[1::2]) for n, v in zip(cells(a), cells(b))}
names = ['Potential', 'Conserved En.', 'Temperature', 'Pressure (bar)']
print(' '.join(values(b)[n] for b in (blocks[0], blocks[-1]) for n in names))"
}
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

running() { kill -0 $(cat $W/$1.pid); }

case $1 in
server|running|run|one|wait_gpu|gpu_energy) "$@";;
stop) [ -f $W/$2.pid ] && kill $(cat $W/$2.pid) 2> /dev/null; rm -f $W/$2.pid;;
cudasw|lammps|blast|mcx|gromacs|autodock|wacomm|hashcat|shared|copies|idle)
    : ${GPUNODE:?} ${CLIENT:?} ${IB:?} ${ETH:?}
    x=$1 rounds=${2:-3}; shift 2; [ $x != cudasw ] || queries; started=1; servers ${*:-fdr ipoib eth}
    case $x in
    cudasw) cases=${CASES:-$(seq 0 19)};; lammps) cases=${CASES:-"lj eam"};;
    blast) cases=${CASES:-"2 $(seq 100 100 1400)"};; shared) cases=${CASES:-"1 2 4"}; set -- ${*:-native fdr};;
    mcx) cases=${CASES:-"cube60 skinvessel spherebox"};;
    autodock) cases=${CASES:-"1stp-exact 3ce3-exact 3ce3-long screen"};;
    wacomm) cases=${CASES:-"10000 1000000"};;
    hashcat) cases=${CASES:-"md5 sha256 sha512crypt"};;
    gromacs) cases=${CASES:-"adh-gpu adh-cpu water-gpu water-cpu"};;
    copies) cases=all; g++ -O2 -I$CUDA/include $(dirname $0)/copies.cpp -L$CUDA/lib64 -lcudart -o $W/copies || exit;;
    idle) cases=30; set -- fdr;;  # on the client
    esac
    campaign $x $rounds "$cases" ${*:-native fdr ipoib eth};;
*) sed -n '2,28s/^# \{0,1\}//p' $0;;
esac
