#!/bin/bash
# Runs the programs natively and through GVirtuS, and checks that the results are the same:
#
#     bash compare.sh server ADDRESS [tcp|ib]      # on the node with the GPU, until it is interrupted
#     bash compare.sh native ROUNDS [CASE...]      # there
#     bash compare.sh remote ROUNDS [CASE...]      # on any node that shares $R: with a GPU or without
#     bash compare.sh check                        # table of the times. Fails if a result is not the native one
#
# Cases: mw_test, mw_big, pot3d_validation, pot3d_small. Settings: $R and $SDK, as in setup.sh; $G, GVirtuS; $CUDA, the
# toolkit that it was built with; $PORT; $W, for what the runs write; $OUT, where the results go.
R=${R:-$HOME/gvirtus-openacc}; SDK=${SDK:-$R/sdk}; G=${G:-$R/inst}; CUDA=${CUDA:-/usr/local/cuda}; PORT=${PORT:-19851}
W=${W:-$R/work}; OUT=${OUT:-$R/raw}; mkdir -p $W $OUT
digest() { md5sum | cut -c1-12; }

# one PATH CASE ROUND: appends case, path, round, seconds of the process, seconds that the program measured, digest. The digest
# covers the files with the solution. Without mpirun, MPI_Init starts a server of its own, which never answers in a job of Slurm.
one() {
    local path=$1 c=$2 d=$W/$2.$1.$3 run= program=$2 from to inner result
    rm -rf $d; mkdir -p $d; cd $d || exit
    # Only device memory is given to MPI: UCX needs not copy the large messages twice, as gvirtus-run asks for the other kinds.
    [ $path = native ] || run="env GVIRTUS_CONFIG=$W/server.json UCX_RNDV_THRESH=${UCX_RNDV_THRESH:-auto} $G/bin/gvirtus-run"
    case $c in pot3d_*)
        program=pot3d; cp $R/src/POT3D/testsuite/${c#pot3d_}/input/* .
        sed -i "s/brfile=''/brfile='br.h5'/;s/btfile=''/btfile='bt.h5'/;s/bpfile=''/bpfile='bp.h5'/" pot3d.dat;;
    esac
    from=$(date +%s.%N); $MPI/bin/mpirun -n 1 $run $R/bin/$program > out 2> err || result=failed; to=$(date +%s.%N)
    case $c in
    mw_*) inner=$(awk '/CPU Time/ {print $3}' out); [ -s output.nc ] && : ${result:=$(digest < output.nc)};;
    *) inner=$(awk '/Total time used/ {print $5; exit}' timing.out); [ -s br.h5 ] && : ${result:=$(for f in br bt bp; do h5dump $f.h5; done | digest)}  # the text: without dates of the files
        bash $R/src/POT3D/scripts/pot3d_validation.sh pot3d.out $R/src/POT3D/testsuite/${c#pot3d_}/validation/pot3d.out >&2;;
    esac
    echo "$c,$path,$3,$(echo "$to - $from" | bc),${inner:-0},${result:-failed}" | tee -a $OUT/runs.csv
}

case $1 in
server)
    [ -s $W/psk ] || (umask 077; openssl rand -hex 32 > $W/psk)
    suite=tcp/ip protocol=tcp; [ "$3" = ib ] && suite=infiniband-rdma protocol=ib
    sed "s|\"tcp/ip\"|\"$suite\"|;s|\"protocol\": \"tcp\"|\"protocol\": \"$protocol\"|;s/127.0.0.1/${2:?address}/;s/9999/$PORT/
         s|\"mode\": \"none\"|\"mode\": \"authenticate\"|;s|/etc/gvirtus/psk|$W/psk|" $G/etc/properties.json > $W/server.json
    GVIRTUS_HOME=$G LD_LIBRARY_PATH=$G/lib:$CUDA/lib64 exec $G/bin/gvirtus-backend $W/server.json;;
native|remote)
    source "$(dirname "$0")/environment.sh"; path=$1 rounds=${2:-3}; shift 2
    for round in $(seq $rounds); do for c in ${*:-mw_test pot3d_validation mw_big}; do one $path $c $round; done; done;;
check)
    python3 - $OUT/runs.csv <<-'END'
	import csv, sys
	from statistics import median
	runs, wrong = {}, False
	for case, path, _, seconds, inner, digest in csv.reader(open(sys.argv[1])):
	    runs.setdefault(case, {}).setdefault(path, []).append((float(seconds), float(inner), digest))
	for case, paths in runs.items():
	    native = {d for _, _, d in paths.get('native', [])}
	    for path, found in paths.items():
	        good = len(native) == 1 and 'failed' not in native and {d for _, _, d in found} == native
	        wrong |= not good
	        print('%-18s %-7s %2d runs, median %8.3f s, of which the program %8.3f, %s' % (
	            case, path, len(found), median(f[0] for f in found), median(f[1] for f in found), 'the native result' if good else 'RESULTS DIFFER'))
	sys.exit(wrong or not runs)
	END
    ;;
*) sed -n '2,10s/^# \{0,1\}//p' "$0";;
esac
