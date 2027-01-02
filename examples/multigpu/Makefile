# The programs, each for one process and, if $(MPI) is set, for several. They need the shared runtime of CUDA: the
# static one cannot be replaced by the client of GVirtuS.
#
#     make -j CUDA=/usr/local/cuda MPI=/usr/lib/x86_64-linux-gnu/openmpi BIN=/shared/multigpu/bin
CUDA ?= /usr/local/cuda
MPI ?=
BIN ?= bin
NVCC = $(CUDA)/bin/nvcc -O3 -std=c++17 -cudart shared -Wno-deprecated-declarations
LIBS = -lcublas -lcufft -lcuda -lpthread
PROGRAMS = jacobi nbody copies features

all: $(PROGRAMS:%=$(BIN)/%) $(if $(MPI),$(PROGRAMS:%=$(BIN)/%_mpi))

$(BIN)/%_mpi: src/%.cu src/common.h
	@mkdir -p $(BIN)
	$(NVCC) -DWITH_MPI -I$(MPI)/include $< -o $@ -L$(MPI)/lib -Xlinker -rpath -Xlinker $(MPI)/lib -lmpi $(LIBS)
$(BIN)/%: src/%.cu src/common.h
	@mkdir -p $(BIN)
	$(NVCC) $< -o $@ $(LIBS)
clean:
	rm -f $(PROGRAMS:%=$(BIN)/%) $(PROGRAMS:%=$(BIN)/%_mpi)
.PHONY: all clean
