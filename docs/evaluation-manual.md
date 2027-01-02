# Evaluation manual

*A claim about remote execution is worth as much as the experiment behind it. This chapter explains how the claims of
this documentation are tested, so that they can be repeated, extended to other systems, or refuted. The results are in
[Evaluation](evaluation.md), for correctness, and in [Performance](performance.md), for cost.*

## Principles

![The same program runs natively and through GVirtuS; outputs and times are compared](figures/method.svg)

1. **The native execution is the reference**, not an expected value written by hand. A library may be wrong, or not
   deterministic: GVirtuS must be wrong, or vary, in the same way.
2. **First learn what varies natively.** The native program runs at least twice. What is equal in both runs must be
   equal remotely to the last digit; the rest, such as times and addresses, is compared without numbers.
3. **Correctness comes before cost.** A time is reported only for runs whose results were checked.
4. **Use data that cannot flatter.** Copies between two computers are [packed](data-flow.md#packing), and constant
   content would measure the packing. Benchmarks use random bytes, or real data, and say which.
5. **Take turns.** Configurations alternate within each round, so that a busy moment harms all of them.
6. **Report the median with the extremes, and what was not measured.** Each chapter of results ends with such a list.

## Levels

| Level | Question | Needs a GPU |
| --- | --- | --- |
| [Unit tests](#unit-tests) | do the mechanisms work in isolation? | no |
| [Functions](#one-function-at-a-time) | does each function of each library give the native result? | yes |
| [Programs](#programs) | do functions work together? | yes |
| [Failures](#failures) | does a fault end in an error, and soon? | yes |
| [Benchmarks](#cost) | what does it cost? | yes |
| [Applications](#applications) | what does a user gain or lose? | yes |

The order is also that of the diagnosis: when an application fails, look for the smallest level that shows it.

## Preparation

* **Equal GPUs.** Native and remote runs must use the same model, better the same device. Set `CUDA_VISIBLE_DEVICES` for
  the native runs to the devices of the server.
* **Equal libraries.** If a program brings its own, name them in
  [`cuda_libraries`](deployment.md#pytorch-and-tensorflow) on the server.
* **Equal processors**, or a measured correction. On the cluster of these experiments the client node was 2 to 3% faster
  than the node of the GPU, [enough to make a remote GPU look faster than a local
  one](../examples/applications/README.md#how-to-read-them).
* **Idle nodes.** On shared ones, check that nobody else uses the GPU before and after each run.
* **Security as in production.** The measures of the cluster use `authenticate`, where not said otherwise.

## Unit tests

```bash
cmake -S . -B build -DGVIRTUS_BUILD_TESTS=ON -DGVIRTUS_BUILD_CUDA_PLUGINS=OFF && cmake --build build -j 8 && ctest --test-dir build --output-on-failure
```

They run on Linux and macOS, and on Linux at [each push](development/ci-cd.md) to the main branches.

![Terminal: the ten tests that macOS can run, all passed](figures/tests.svg)

## One function at a time

`tests/acceptance/api/functions.py` reads the headers, writes a program that calls each function of a library, and
compares status, results and all the device memory that the function can write:

```bash
python3 tests/acceptance/api/functions.py build cublas --include /usr/local/cuda/include --libs /usr/local/cuda/lib64 --out work
```

```bash
python3 tests/acceptance/api/functions.py run cublas --out work --native /usr/local/cuda/lib64 --client $GVIRTUS_HOME/lib/frontend:$GVIRTUS_HOME/lib --report cublas.json
```

```bash
python3 tests/acceptance/api/functions.py summary cublas.json
```

`--memory pinned` and `--memory pageable` put the arrays for the kernels in memory of the program. The second needs a
GPU that can reach it. The report distinguishes what *differs*, which is a defect, from what was *refused*, *not
deterministic*, or failed *with the same error*, which proves little. `--help` explains each word.

## Programs

**Samples of the toolkit.** They must be built with the shared runtime.

```bash
python3 tests/acceptance/cuda_samples.py --dir samples-build --config test_args.json --native /usr/local/cuda/lib64 --client $GVIRTUS_HOME/lib/frontend:$GVIRTUS_HOME/lib --backend $GVIRTUS_HOME/etc/properties.json --report samples.json
```

**PyTorch and TensorFlow.** Save the native results, then compare:

```bash
python3 tests/acceptance/pytorch_programs.py --save native.json
```

```bash
gvirtus-run python3 tests/acceptance/pytorch_programs.py --compare native.json
```

`tensorflow_programs.py` has the same options.

**Mechanisms.** Each program of `tests/acceptance` insists on one aspect, such as graphs, threads, shared memory,
callbacks or MPI, and prints lines that must be the native ones. Its first comment says how to build it. The
comparison is that of two files:

```bash
./unified_memory > native.txt; gvirtus-run ./unified_memory > remote.txt; diff native.txt remote.txt && echo equal
```

Some look for races between threads: run them several times. The complete list, with what each one checks, is in
[CI/CD](development/ci-cd.md#checks-that-need-a-gpu).

## Failures

`protocol_faults.py` starts a server and a client, and kills, stops, cuts or confuses one of them during copies. After
each fault the server must serve a new client, and nothing of the old one may remain.

```bash
python3 tests/acceptance/protocol_faults.py --home $GVIRTUS_HOME --program ./concurrent_copies --transport tcp
```

## Cost

| Program | Measures |
| --- | --- |
| [`overhead.cu`](../tests/benchmarks/overhead.cu) | a query, a launch, a launch that waits, copies of each size in both directions, an N-body simulation. Prints CSV |
| [`first_copy.cpp`](../tests/benchmarks/first_copy.cpp) | the first large copies of a process, which also pay for opening the lanes |

```bash
nvcc -O3 -cudart shared tests/benchmarks/overhead.cu -o overhead && ./overhead > native.csv && gvirtus-run -b gpu-server:9999 ./overhead > remote.csv
```

Read the results with three distinctions in mind, or the same table supports opposite conclusions:

* *latency* decides for programs that wait often, *bandwidth* for those that move much data, neither for those that only
  compute;
* *the first time* differs from the following ones: code is loaded, connections open;
* *a small difference* is not a result. Half of [our measures](performance.md#systems) vary by less than 3% of their
  value between runs, and nine in ten by less than 23%.

## Applications

Each directory of `examples` is an experiment that can be repeated, with its scripts, its data, and a description of how
to read them.

| Experiment | What it adds |
| --- | --- |
| [Eight applications](../examples/applications/README.md) | CUDASW++, LAMMPS, GPU-BLAST, MCX, GROMACS, AutoDock-GPU, WaComM++, hashcat: time, energy, sharing |
| [A language model in PyTorch](../examples/llm/docs/README.md) | training and generation with a billion parameters, on one and several nodes |
| [Ollama](../examples/ollama/README.md) | tokens per second against the processor and the native GPU |
| [Several GPUs](../examples/multigpu/README.md) | each way to expose them, with and without MPI |
| [OpenACC](../examples/openacc/README.md) | kernels written by a compiler |

## Report a result

Record the commit, the version of CUDA and of the driver, both processors, the GPU, the network, the security mode,
the number of runs, and everything that was *not* run. Put the raw numbers in a CSV of [`docs/data`](data/), and let a
script draw the figures:

```bash
python3 docs/figures/diagrams.py && python3 docs/figures/charts.py && python3 docs/figures/captures.py
```

Numbers are measured, never estimated. A failure that cannot be explained is published as such: the
[evaluation](evaluation.md#published-evaluations) contains one.
