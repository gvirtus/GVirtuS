# Development manual

*GVirtuS replaces libraries that their authors did not intend to be replaced, in processes that it does not control.
Most of its rules come from that position, and many were learnt from a defect. This chapter introduces a new developer
to the structure of the code, the normal course of a change, and the reasons of those rules. The concise list for
daily use, for people and for coding agents, is [AGENTS.md](../AGENTS.md).*

## The code in one page

![The generator reads headers, exported symbols, rules and hand-written files, and writes both sides of each library](figures/generator.svg)

Read the sources in the order in which a call crosses them:

| Step | Where | Question it answers |
| --- | --- | --- |
| 1 | generated client, [`plugins/generated/overrides`](../plugins/generated/overrides) | what does this function need? |
| 2 | [`Call`](../src/frontend/Call.cpp), [`AddressSpace`](../src/frontend/AddressSpace.cpp) | is this pointer of the host or of the device, and how much is behind it? |
| 3 | [`Frontend`](../src/frontend/Frontend.cpp), [`Servers`](../src/frontend/Servers.cpp), [`Lanes`](../src/frontend/Lanes.cpp) | which server, in which order, on which connection? |
| 4 | [`src/communicators`](../src/communicators) | how do bytes travel, and are they protected? |
| 5 | [`Backend`](../src/backend/Backend.cpp), [`Session`](../src/backend/Session.cpp) | whose process serves this client? |
| 6 | [`Arguments`](../include/gvirtus/backend/Arguments.h), generated plugin | what are the arguments on this side? |

[Architecture](architecture.md) explains the parts, [Data flow](data-flow.md) their cooperation, and
[the protocol](protocol.md) each message. The directories `plugins/cudart`, `plugins/cublas` and the like are the
previous, hand-written plugins: they document the history, and are not extended.

## Work without a GPU

Much of the core can be developed on a laptop, because the unit tests need neither a GPU nor CUDA:

```bash
cmake -S . -B build -DGVIRTUS_BUILD_TESTS=ON -DGVIRTUS_BUILD_CUDA_PLUGINS=OFF && cmake --build build -j 8 && ctest --test-dir build --output-on-failure
```

A machine with the toolkit, even without a GPU, should then build everything. The wrappers are compiled against the real
headers, and the compiler finds most of the mistakes in the rules:

```bash
GVIRTUS_HOME=$PWD/install cmake -S . -B build-cuda -DGVIRTUS_CUDA_ROOT=/usr/local/cuda && cmake --build build-cuda -j 8 && cmake --install build-cuda
```

## Add support for a function

The change often begins with a warning that names a function and a parameter.

![Seven steps: warning, reference, rule, build, comparison, measure, documentation](figures/development.svg)

1. Find the function in `$GVIRTUS_HOME/share/gvirtus/<library>.coverage.json`. If it is *restricted*, the report says
   which parameters have an unknown extent.
2. Read in the reference of the library how large the array is. **Never guess**: a wrong extent gives wrong numbers
   without an error.
3. Write the knowledge where it belongs:

   | File | For |
   | --- | --- |
   | `rules.py` | the extent of an array of the host, as a function of other parameters; what a call means |
   | `extents.py` | arrays that the reference wants in device memory, and images |
   | `sparse.py` | objects that keep the address of an array after the call |
   | `plugins/generated/overrides` | callbacks, structures with pointers, state on the client: what a declaration and a size do not express |

4. Build. Both sides come from the same description. Generated files are in the build directory, and are not edited.
5. Compare with the native execution, as the [evaluation manual](evaluation-manual.md#one-function-at-a-time) explains.

## Change the core

Both sides follow the same order of arguments: a change of `Call` is a change of `Arguments`. A change of the format
also increases `kSessionVersion`, and updates [the protocol](protocol.md#changing-the-protocol). Beyond that, five
principles explain most of the rules in [AGENTS.md](../AGENTS.md#rules-that-are-easy-to-break):

| Principle | Why | Examples of its rules |
| --- | --- | --- |
| **The client is a guest** in the process of somebody else | the program has its own allocator, signals, C++ library, threads and end | no allocation in a fault handler, no `std::filesystem`, no library that starts threads, no objects destroyed at `exit()` |
| **An address has one owner** | a pointer does not say on which side it lives | the server avoids the addresses of the client; a number is never replaced because it looks like an address |
| **Order is global** | a thread may depend on the work of another | requests are numbered, and never sent around `Frontend` |
| **A wait must end** | the other side may be dead, and not every library says so | each new wait answers the question: what if nobody replies? |
| **Refuse rather than guess** | a wrong result is worse than an error | unknown extents and unsupported cases return an error and print one warning |

## Before a change is finished

Which tests a change requires depends on what it touches, and is listed in [AGENTS.md](../AGENTS.md#build-and-test). A
change to the core, to the generator or to the overrides needs at least the samples of the toolkit, and the programs of
PyTorch and TensorFlow. If performance may change, run `overhead.cu` before and after, on the same nodes.

Then describe what you ran *and what you did not*. "It compiles" is not a test result.

## Style, documentation, releases

* C++17, 4 spaces, 120 columns, no trailing whitespace, which the [continuous integration](development/ci-cd.md)
  rejects. Names and comments are in English, and a comment says why.
* A change of behaviour changes the documentation too. Diagrams are drawn by [`diagrams.py`](figures/diagrams.py),
  charts by [`charts.py`](figures/charts.py) from the files of [`data`](data/), and recorded terminals by
  [`captures.py`](figures/captures.py).
* The videos are made by the scripts described in [Videos](videos/README.md).
* Releases are made by a tag that begins with `v`: see [CI/CD](development/ci-cd.md#continuous-delivery).

## Contribute

Open an issue that says which program fails, with the warning and the versions of CUDA on the two sides; or a pull
request against `development`. Security deserves particular care, because the server runs code for its clients: never
weaken a check to make a test pass. Contributors are listed in [`contributors.txt`](../contributors.txt).
