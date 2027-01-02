#!/bin/bash
# Gets and builds the applications, from the sites of their authors. Each step can run on a different node:
#
#     bash setup.sh fetch       # sources, databases and queries, about 3 GB
#     bash setup.sh cudasw      # on a node with the GPU: it is built for the one that it finds
#     bash setup.sh lammps
#     bash setup.sh blast       # GPU-BLAST inside NCBI BLAST+ 2.2.28, about 20 minutes
#     bash setup.sh env_nr      # the database of GPU-BLAST: after fetch, and after blast
#     bash setup.sh mcx         # its sources too, if fetch did not get them
#     bash setup.sh gromacs     # the same, and its two inputs: 3 minutes on 32 processors. Needs CMake 3.28, $CMAKE
#     bash setup.sh autodock    # its sources too, with the molecules: 1 minute
#     bash setup.sh sarno       # the sea of WaComM++, 17 GB: not part of fetch
#     bash setup.sh wacomm      # its sources and libraries too, then the sea in its own format: after sarno. Needs $CMAKE
#     bash setup.sh hashcat     # its sources and a build, then five test hashes of each kind: needs no GPU and no CUDA
#
# Settings: $R, where everything goes; $CUDA, the toolkit; $GCC12, a compiler with all of C++17.
R=${R:-$HOME/gvirtus-eval}; CUDA=${CUDA:-/usr/local/cuda}; GCC12=${GCC12:-/opt/rh/gcc-toolset-12/root/usr/bin}; J=${J:-16}
CMAKE=${CMAKE:-cmake}
export PATH=$CUDA/bin:$PATH; mkdir -p $R/{src,data,work,tools}
NCBI=https://ftp.ncbi.nlm.nih.gov/blast; GPUBLAST=https://sahinidis.coe.gatech.edu/public/content/gpublast
CUDASW_COMMIT=8a3bec1 SEQUENCES=6031291  # of env_nr: as many as in the instructions of GPU-BLAST
B=$R/src/blast C=$R/src/blast/ncbi-blast-2.2.28+-src/c++; P=$C/GCC482-ReleaseMT64

MCX_COMMIT=0fd6fcc91d61d336dd8271663b364e43aa5cce5b  # of 28 December 2026
mcx_sources() {
    [ -d $R/src/mcx ] || git clone -q https://github.com/fangq/mcx $R/src/mcx
    git -C $R/src/mcx checkout -q $MCX_COMMIT
}

AUTODOCK_COMMIT=e28e6318fbb437db47262baba3bd920bbba60f43  # of 22 December 2026
autodock_sources() {
    [ -d $R/src/autodock ] || git clone -q https://github.com/ccsb-scripps/AutoDock-GPU $R/src/autodock
    git -C $R/src/autodock checkout -q $AUTODOCK_COMMIT
    [ -d $R/src/autodock-exact ] || cp -r $R/src/autodock $R/src/autodock-exact
}

WACOMM_COMMIT=297ebd717588c219389184fc711753209427cac6  # of 2 December 2026
SARNO=https://data.meteo.uniparthenope.it/files/rms3/d03/history/2021/07/01
wacomm_sources() {
    [ -d $R/src/wacomm ] || git clone -q https://github.com/WaComM/wacommplusplus $R/src/wacomm
    git -C $R/src/wacomm checkout -q $WACOMM_COMMIT
}

HASHCAT_COMMIT=b09d6f32499d820a69fbf52c762e3f941dc19d2b  # v8.1.0
hashcat_sources() {
    [ -d $R/src/hashcat ] || git clone -q https://github.com/hashcat/hashcat $R/src/hashcat
    git -C $R/src/hashcat checkout -q $HASHCAT_COMMIT
}

GROMACS=gromacs-2026.4 GROMACS_SITE=https://ftp.gromacs.org
gromacs_sources() {
    local f; cd $R/src
    for f in gromacs/$GROMACS pub/benchmarks/ADH_bench_systems pub/benchmarks/water_GMX50_bare; do
        [ -s $(basename $f).tar.gz ] || curl -sSfO $GROMACS_SITE/$f.tar.gz &
    done; wait
    [ -d $GROMACS ] || tar xzf $GROMACS.tar.gz
    cd $R/data; [ -d ADH ] || tar xzf ../src/ADH_bench_systems.tar.gz
    [ -d water-cut1.0_GMX50_bare/1536 ] || tar xzf ../src/water_GMX50_bare.tar.gz water-cut1.0_GMX50_bare/1536
}

case $1 in
fetch)
    cd $R/src
    mcx_sources &
    (gromacs_sources) &
    autodock_sources &
    wacomm_sources &
    hashcat_sources &
    git clone https://github.com/asbschmidt/CUDASW4 && git -C CUDASW4 checkout -q $CUDASW_COMMIT &
    git clone -q --depth 1 -b stable https://github.com/lammps/lammps &
    curl -sSfO $NCBI/executables/blast+/2.2.28/ncbi-blast-2.2.28+-src.tar.gz &
    curl -sSfO $GPUBLAST/gpu-blast-1.1_ncbi-blast-2.2.28.tar.gz &
    (mkdir -p $R/data/queries $R/data/env_nr; cd $R/data
     curl -sSfO https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz
     curl -sSf $GPUBLAST/queries.tar.gz | tar xz -C queries
     cd env_nr; for i in 00 01 02; do curl -sSf $NCBI/db/env_nr.$i.tar.gz | tar xz; done
     # The tools of today read the format of today: from there to FASTA, which those of 2013 read.
     curl -sSf $NCBI/executables/blast+/2.17.0/ncbi-blast-2.17.0+-x64-linux.tar.gz | tar xz) &
    wait;;
cudasw)
    # The runtime must be a shared library, or there is nothing for GVirtuS to replace.
    cd $R/src/CUDASW4; export PATH=$GCC12:$PATH NVCC_APPEND_FLAGS="-cudart=shared -ldl"
    make -j $J makedb align && mkdir -p $R/data/sprot && ./makedb $R/data/uniprot_sprot.fasta.gz $R/data/sprot/sprot;;
lammps)
    cd $R/src; cmake -S lammps/cmake -B lammps-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON -DPKG_GPU=on \
        -DGPU_API=cuda -DGPU_ARCH=${ARCH:-sm_70} -DCUDPP_OPT=no -DCUDA_MPS_SUPPORT=off -DPKG_MANYBODY=on \
        -DBUILD_MPI=off -DBUILD_OMP=off && cmake --build lammps-build -j $J;;
blast)
    # The sources are of 2013. What they need to compile today, and nothing else: no change to what they compute.
    printf '#!/bin/bash\n[ "$*" = -dumpversion ] && echo 4.8.2 && exit  # the form that configure knows\nexec /usr/bin/gcc "$@"\n' > $R/tools/gcc
    cat > $R/tools/g++ <<-END
	#!/bin/bash
	[ "\$*" = -dumpversion ] && echo 4.8.2 && exit
	# GCC 8 crashes with this file. What GCC 12 makes of it needs, when linking, a function of its own library.
	case " \$* " in
	*objmgr/util/sequence.cpp*) exec $GCC12/g++ "\$@";;
	*" -c "*) exec /usr/bin/g++ "\$@";;
	*) exec /usr/bin/g++ "\$@" \$($GCC12/g++ -print-file-name=libstdc++_nonshared.a);;
	esac
	END
    chmod +x $R/tools/gcc $R/tools/g++
    mkdir -p $B; cd $B; tar xzf ../ncbi-blast-2.2.28+-src.tar.gz; tar xzf ../gpu-blast-1.1_ncbi-blast-2.2.28.tar.gz
    sed -i '3739s/IStringDecoder\* GetEncoder/IStringEncoder* GetEncoder/' $C/include/corelib/ncbistr.hpp  # wrong type
    sed -i 's/^texture<int, 1, cudaReadModeElementType> texRef;//' gpu_blast/gpu_blastp_kernel.h  # unused, not in CUDA 12
    cd $C; CC=$R/tools/gcc CXX=$R/tools/g++ CXXFLAGS="-std=gnu++98 -fpermissive -w -O2" CFLAGS="-w -O2" ./configure \
        --without-debug --with-mt --without-sybase --without-ftds --without-fastcgi --without-ncbi-c --without-sssdb \
        --without-sss --without-geo --without-sp --without-orbacus --without-boost --without-gnutls --without-openssl || exit
    cd $B/gpu_blast && sh ./modify $C && make -B NVCC_PATH=$CUDA/bin/nvcc PROJ_DIR=$P CXX_DIR=$C CUDA_LIB=$CUDA/lib64 || exit
    sed -i '/^CONF_LIBS/ s/$/ -lgpublast -lcudart/' $P/build/Makefile.mk
    # The code that is generated first has a race between parallel jobs.
    make -C $P/build/serial/datatool all_r; make -C $P/build/objects all_r; make -C $P/build -j $J all_r
    ls -l $P/bin/blastp $P/bin/makeblastdb;;
env_nr)
    cd $R/data/env_nr
    ./ncbi-blast-2.17.0+/bin/blastdbcmd -db env_nr -entry all -outfmt %f 2> /dev/null |
        awk -v most=$SEQUENCES '/^>/{if (++n > most) exit} {print}' > env_nr.fasta
    $P/bin/makeblastdb -in env_nr.fasta -out sorted_env_nr -dbtype prot -sort_volumes -max_file_sz 500MB
    # The form of the database for the GPU. It is written once, and then read by each search. The name needs a directory.
    LD_LIBRARY_PATH=$CUDA/lib64 $P/bin/blastp -query $R/data/queries/SequenceLength_00000100.txt -db $PWD/sorted_env_nr \
        -gpu t -method 2 -gpu_blocks 256 -gpu_threads 32 > /dev/null; ls -l *.gpu;;
mcx)
    # Its makefile links the static runtime, which GVirtuS cannot replace. Nothing else changes: the sums stay in integers,
    # as by default, so that they do not depend on the order in which the threads of the GPU add.
    mcx_sources && make -C $R/src/mcx/src -j $J CUDA_HOME=$CUDA CUDART=-lcudart CUGENCODE=-arch=${ARCH:-sm_70} || exit
    LD_LIBRARY_PATH=$CUDA/lib64 ldd $R/src/mcx/bin/mcx | grep libcudart;;  # fails if the runtime is not shared
gromacs)
    (gromacs_sources) && cd $R/src || exit
    # CMake would link the static runtime of CUDA, which GVirtuS cannot replace.
    $CMAKE -S $GROMACS -B gromacs-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$R/tools/gromacs \
        -DCMAKE_C_COMPILER=$GCC12/gcc -DCMAKE_CXX_COMPILER=$GCC12/g++ -DCMAKE_CUDA_HOST_COMPILER=$GCC12/g++ \
        -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCUDAToolkit_ROOT=$CUDA -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
        -DGMX_GPU=CUDA -DGMX_CUDA_TARGET_SM=${SM:-70} -DGMX_MPI=OFF -DGMX_BUILD_OWN_FFTW=ON -DGMXAPI=OFF \
        -DGMX_INSTALL_NBLIB_API=OFF && $CMAKE --build gromacs-build -j $J && $CMAKE --install gromacs-build || exit
    # Older inputs: this version warns about them.
    export LD_LIBRARY_PATH=$CUDA/lib64
    while read name mdp directory; do
        (cd $R/data/$directory && $R/tools/gromacs/bin/gmx -quiet grompp -f $mdp -c conf.gro -p topol.top -maxwarn 2 \
            -po $R/work/$name.mdout -o $R/data/$name.tpr < /dev/null) || exit
    done <<-END
	adh pme_verlet.mdp ADH/adh_cubic
	water pme.mdp water-cut1.0_GMX50_bare/1536
	END
    ldd $R/tools/gromacs/lib*/libgromacs.so | grep libcudart;;  # fails if the runtime is not shared
autodock)
    # Twice: as its authors build it, and with REPRO, slower, whose results are always the same. Its makefile links the shared
    # runtime. The programs use std::filesystem, which GCC 8 does not link by itself.
    autodock_sources || exit
    for x in autodock: autodock-exact:YES; do
        GPU_INCLUDE_PATH=$CUDA/include GPU_LIBRARY_PATH=$CUDA/lib64 make -C $R/src/${x%:*} DEVICE=GPU NUMWI=128 \
            TARGETS=${SM:-70} CPP=$GCC12/g++ REPRO=${x#*:} || exit
        ldd $R/src/${x%:*}/bin/autodock_gpu_128wi | grep libcudart || exit
    done;;
sarno)
    # The sea in front of the Sarno river, by the model ROMS: 1 July 2021, from 9 to 15. There is no file for 12.
    mkdir -p $R/data/sarno/roms && cd $R/data/sarno/roms || exit
    for h in 09 10 11 13 14 15; do
        f=rms3_d03_20210701Z${h}00.nc; [ -s $f ] || { curl -sSfo $f.part $SARNO/$f && mv $f.part $f; } || exit
    done;;
wacomm)
    # It builds its own NetCDF, HDF5 and OpenSSL: the last one needs all the modules of Perl (perl-core).
    # It checks the archives that it gets: one that this computer cannot download may be put in $R/src/wacomm-archives.
    wacomm_sources || exit
    export MAKEFLAGS=-j$J CMAKE_BUILD_PARALLEL_LEVEL=$J
    $CMAKE -S $R/src/wacomm -B $R/src/wacomm-build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DUSE_OMP=ON -DUSE_MPI=OFF \
        -DWACOMM_BOOTSTRAP_DEPENDENCIES=ON -DWACOMM_DEPENDENCY_DOWNLOAD_DIR=$R/src/wacomm-archives \
        -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCMAKE_CUDA_ARCHITECTURES=${SM:-70} \
        -DCMAKE_C_COMPILER=$GCC12/gcc -DCMAKE_CXX_COMPILER=$GCC12/g++ -DCMAKE_CUDA_HOST_COMPILER=$GCC12/g++ &&
        $CMAKE --build $R/src/wacomm-build --parallel $J || exit
    ldd $R/src/wacomm-build/wacommplusplus | grep libcudart || exit  # fails if the runtime is not shared
    # Without particles ("dry") it only turns the files of ROMS into its own.
    cd $R/data/sarno && mkdir -p native && python3 - $R/src/wacomm/examples/wacomm-sarno-lite/wacomm-sarno-lite.json <<-END || exit
	import json, sys
	c = json.load(open(sys.argv[1]))
	c['simulation']['dry'] = True
	c['sources'] = {'active': False}
	c['io'].update(base_path='roms/', save_input=True, nc_input_root='native/ocm3_d03_')
	json.dump(c, open('convert.json', 'w'), indent=1)
	END
    LD_LIBRARY_PATH=$CUDA/lib64 CUDA_VISIBLE_DEVICES= $R/src/wacomm-build/wacommplusplus convert.json && ls -l native;;
hashcat)
    # hashcat dlopens the driver, NVRTC and NVML at run time, and compiles its kernels with NVRTC; through GVirtuS that
    # happens here, for the remote GPU. It needs neither a GPU nor CUDA to build.
    hashcat_sources || exit
    make -C $R/src/hashcat -j$J || exit
    # Five passwords of each kind to recover. The last of each is the final candidate of its mask in evaluate.sh, so the
    # whole keyspace is searched. sha512crypt has a fixed salt, so the file is the same every time.
    mkdir -p $R/data/hashcat && python3 - $R/data/hashcat <<-'END' || exit
	import crypt, hashlib, sys
	salt = '$6$GViRtuSsalt9xTz$'
	sets = {'md5':         (hashlib.md5,    ['aardvark1', 'computer5', 'security9', 'virtuoso0', 'zzzzzzzz9']),
	        'sha256':      (hashlib.sha256, ['aardvark', 'computer', 'security', 'vacation', 'zzzzzzzz']),
	        'sha512crypt': (None,           ['eagle', 'storm', 'brave', 'vivid', 'zzzzz'])}
	for name, (fn, passwords) in sets.items():
	    lines = [crypt.crypt(p, salt) if fn is None else fn(p.encode()).hexdigest() for p in passwords]
	    open('%s/%s.hash' % (sys.argv[1], name), 'w').write('\n'.join(lines) + '\n')
	END
    ls -l $R/data/hashcat;;
*) sed -n '2,17s/^# \{0,1\}//p' $0;;
esac
