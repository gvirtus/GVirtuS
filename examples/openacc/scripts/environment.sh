# The compiler, its MPI and the libraries of setup.sh. Read by the other scripts, after they set $R and $SDK.
NVHPC=$(ls -d $SDK/Linux_x86_64/[0-9]*.[0-9]* 2> /dev/null | sort -V | tail -1); SDK_CUDA=${SDK_CUDA:-cuda12.9}
# The compilers of comm_libs/mpi link an MPI that must be told where it is, or MPI_Init fails. The one for the same version of
# CUDA as the programs, with the runtime: without it UCX takes the addresses of the GPU, which POT3D gives to MPI, for memory of
# the host, and the program crashes, also natively. Start programs with $MPI/bin/mpirun: that of comm_libs/mpi chooses the version
# of CUDA by the GPU that it finds, and on a client without one takes the latest.
MPI=$(ls -d $NVHPC/comm_libs/${SDK_CUDA#cuda}/hpcx/hpcx-*/ompi 2> /dev/null | sort -V | tail -1)
export PATH=$NVHPC/comm_libs/mpi/bin:$NVHPC/compilers/bin:$PATH OPAL_PREFIX=$MPI
export LD_LIBRARY_PATH=$MPI/lib:$R/deps/lib:$NVHPC/cuda/${SDK_CUDA#cuda}/lib64
export OMPI_CC=nvc OMPI_CXX=nvc++ OMPI_FC=nvfortran OMPI_F77=nvfortran
