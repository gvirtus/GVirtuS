#!/bin/bash
# Gets and builds the programs, from the sites of their authors:
#
#     bash setup.sh fetch       # sources of the programs and of their libraries, 60 MB
#     bash setup.sh sdk         # NVIDIA HPC SDK, 15 GB to download: only if $SDK has none
#     bash setup.sh libraries   # PnetCDF and HDF5, whose Fortran modules must be of the same compiler
#     bash setup.sh miniweather
#     bash setup.sh pot3d
#
# Settings: $R, where everything goes; $SDK, the directory with Linux_x86_64; $ARCH, the GPU: cc70 is a V100;
# $SDK_CUDA, the toolkit of the SDK to use: CUDA 13 no longer has the V100.
R=${R:-$HOME/gvirtus-openacc}; SDK=${SDK:-$R/sdk}; ARCH=${ARCH:-cc70}; SDK_CUDA=${SDK_CUDA:-cuda12.9}; J=${J:-16}
source "$(dirname "$0")/environment.sh"; mkdir -p $R/{dl,src,bin,deps,build}
MINIWEATHER_COMMIT=b001069e1f7654914744641013e2bd408a9206fb
POT3D_TAG=v3.1.0r  # the last release with OpenACC: later ones use do concurrent and OpenMP
ACC="-acc=gpu -gpu=$ARCH,$SDK_CUDA -Minfo=accel"

# The runtime of OpenACC must be shared: libaccdevice opens libcuda.so by name, and finds that of GVirtuS.
shared() {
    readelf -d $1 | grep -q 'NEEDED.*libaccdevice\.so' || { echo "$1: the runtime of OpenACC is not shared" >&2; exit 1; }
}
# miniweather NAME NX NZ SECONDS INTERVAL: the size is part of the program
miniweather() {
    mpif90 -O3 -Mextend -DNO_INFORM $ACC -I$R/deps/include -D_NX=$2 -D_NZ=$3 -D_SIM_TIME=$4 -D_OUT_FREQ=$5 \
        -D_DATA_SPEC=DATA_SPEC_THERMAL $R/src/miniWeather/fortran/miniWeather_mpi_openacc.F90 \
        -module $R/build/$1 -o $R/bin/$1 -L$R/deps/lib -lpnetcdf && shared $R/bin/$1
}

case $1 in
fetch)
    cd $R/src
    [ -d miniWeather ] || { git clone -q https://github.com/mrnorman/miniWeather && git -C miniWeather checkout -q $MINIWEATHER_COMMIT; } &
    [ -d POT3D ] || git clone -q --depth 1 -b $POT3D_TAG https://github.com/predsci/POT3D &
    curl -fsSL -o $R/dl/pnetcdf.tar.gz https://parallel-netcdf.github.io/Release/pnetcdf-1.14.0.tar.gz &
    curl -fsSL -o $R/dl/hdf5.tar.gz https://github.com/HDFGroup/hdf5/archive/refs/tags/hdf5_1.14.6.tar.gz &
    wait;;
sdk)
    [ "$ACCEPT_NVIDIA_LICENSE" = yes ] || { echo "read the licence of the HPC SDK, then set ACCEPT_NVIDIA_LICENSE=yes" >&2; exit 1; }
    curl -fL -C - -o $R/dl/nvhpc.tar.gz https://developer.download.nvidia.com/hpc-sdk/25.9/nvhpc_2025_259_Linux_x86_64_cuda_multi.tar.gz &&
        mkdir -p $R/dl/nvhpc && tar xzf $R/dl/nvhpc.tar.gz -C $R/dl/nvhpc --strip-components=1 &&
        NVHPC_SILENT=true NVHPC_INSTALL_DIR=$SDK NVHPC_INSTALL_TYPE=single $R/dl/nvhpc/install;;
libraries)
    mkdir -p $R/build/{pnetcdf,hdf5}
    (tar xzf $R/dl/pnetcdf.tar.gz -C $R/build/pnetcdf --strip-components=1 && cd $R/build/pnetcdf &&
     ./configure --prefix=$R/deps --disable-cxx MPICC=mpicc MPICXX=mpicxx MPIF90=mpif90 MPIF77=mpif90 \
        CFLAGS=-fPIC FFLAGS=-fPIC FCFLAGS=-fPIC &&
     make -j $J && make install) || exit
    tar xzf $R/dl/hdf5.tar.gz -C $R/build/hdf5 --strip-components=1 &&
        CC=nvc FC=nvfortran cmake -S $R/build/hdf5 -B $R/build/hdf5-build -DCMAKE_INSTALL_PREFIX=$R/deps -DCMAKE_INSTALL_LIBDIR=lib \
            -DCMAKE_BUILD_TYPE=Release -DHDF5_BUILD_FORTRAN=ON -DHDF5_BUILD_CPP_LIB=OFF -DBUILD_TESTING=OFF \
            -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_ENABLE_Z_LIB_SUPPORT=OFF -DHDF5_ENABLE_SZIP_SUPPORT=OFF &&
        cmake --build $R/build/hdf5-build -j $J && cmake --install $R/build/hdf5-build;;
miniweather)
    mkdir -p $R/build/mw_{test,big}
    miniweather mw_test 100 50 400 400 && miniweather mw_big 2048 1024 20 10;;  # that of its tests, and one to measure
pot3d)
    rm -rf $R/build/pot3d; cp -r $R/src/POT3D $R/build/pot3d && cd $R/build/pot3d || exit
    modules=$(dirname "$(find $R/deps -iname hdf5.mod | head -1)")
    sed -i -e "s|^HDF5_INCLUDE_DIR=.*|HDF5_INCLUDE_DIR=\"$modules\"|" -e "s|^HDF5_LIB_DIR=.*|HDF5_LIB_DIR=\"$R/deps/lib\"|" \
        -e 's|^HDF5_LIB_FLAGS=.*|HDF5_LIB_FLAGS="-lhdf5_fortran -lhdf5_hl_fortran -lhdf5 -lhdf5_hl"|' \
        -e "s|^FFLAGS=.*|FFLAGS=\"-O3 $ACC\"|" build.sh
    bash build.sh; cp bin/pot3d $R/bin/ || { tail -20 src/build.err >&2; exit 1; }; shared $R/bin/pot3d;;
*) sed -n '2,11s/^# \{0,1\}//p' "$0";;
esac
