# Ollama on a GPU that is somewhere else

[Ollama](https://ollama.com) runs large language models. Here it runs unmodified, as it is downloaded, on machines
that have no NVIDIA GPU, and uses one in the same machine, across InfiniBand, across gigabit Ethernet, or across the
Internet from a Mac. It is an extreme case for GVirtuS: each token is a few dozen calls that wait for each other, and
gigabytes of weights, conversations and scores move between host and device.

**In short**

* **Same machine, InfiniBand**: 95% of the native speed with 7 billion parameters, 99% with 32 billion (Tesla V100).
* **Gigabit Ethernet**: 85% and 96% of it, if the GPU also chooses the tokens, which is a variable to set; 56% and 83% otherwise.
* **Against no GPU**: a workstation generates 13 tokens per second on its processor and 121 on the RTX 4080 of another
  workstation, 9 times as many, with 7 billion parameters. It reads a document 13 times faster.
  With 32 billion, a node of the cluster goes from 3.5 to 30 through gigabit Ethernet.
* **Across the Internet, from a Mac**: it works, and it is too slow to be useful.
* **The text is the native one**, token by token, in all the 408 requests that were compared.

![Bars: tokens per second of a model of 7 billion parameters on each system](figures/chat-7b.svg)

## Contents

| File | What it does |
| --- | --- |
| [`bench.py`](bench.py) | measures a server of Ollama through its HTTP interface; standard library only |
| [`scripts/server.sh`](scripts/server.sh) | the server of GVirtuS, with the libraries of Ollama |
| [`scripts/measure.sh`](scripts/measure.sh) | a private Ollama on one path: processor, native GPU, or GVirtuS |
| [`scripts/cluster.sh`](scripts/cluster.sh), [`workstations.sh`](scripts/workstations.sh), [`mac.sh`](scripts/mac.sh) | all the measures of each system |
| [`container/Dockerfile`](container/Dockerfile) | Ollama for Linux with the client of GVirtuS, for a Mac or a board |
| [`collect.py`](collect.py), [`charts.py`](charts.py) | the tables and the figures |
| [`data/runs.csv`](data/runs.csv) | every request that was measured |

## Try it

On the machine with the GPU and on the client, in the same directory `ROOT` (`$HOME/gvirtus-ollama` if not given):

1. Build GVirtuS with the toolkit and install it in `ROOT/inst`:

   ```bash
   GVIRTUS_HOME=$HOME/gvirtus-ollama/inst cmake -S . -B build && cmake --build build -j 8 && cmake --install build
   ```

2. Unpack Ollama in `ROOT/ollama`, the same version on both sides:

   ```bash
   mkdir -p $HOME/gvirtus-ollama/ollama && curl -fL https://github.com/ollama/ollama/releases/download/v0.40.26/ollama-linux-amd64.tar.zst | tar --zstd -x -C $HOME/gvirtus-ollama/ollama
   ```

3. Create a key once, and copy it to the client with `scp`:

   ```bash
   (umask 077 && openssl rand -hex 32 > $HOME/gvirtus-ollama/psk)
   ```

4. Start the server of GVirtuS: name, `tcp` or `ib`, its address, port, security, GPU. Use `encrypt` outside a cluster.

   ```bash
   bash examples/ollama/scripts/server.sh start far tcp 192.0.2.10 18805 encrypt 0
   ```

5. Copy `ROOT/work/far.json` to the same place on the client, where the model is stored. Then start Ollama there:

   ```bash
   export OLLAMA_MODELS=$HOME/gvirtus-ollama/models OLLAMA_LLM_LIBRARY=cuda_v12 LLAMA_ARG_BACKEND_SAMPLING=1 GVIRTUS_CONFIG=$HOME/gvirtus-ollama/work/far.json
   ```

   ```bash
   $HOME/gvirtus-ollama/inst/bin/gvirtus-run $HOME/gvirtus-ollama/ollama/bin/ollama serve
   ```

`ollama pull qwen2.5:7b` and `ollama run qwen2.5:7b` then work as usual. `ollama ps` must say `100% GPU`.

## Two settings that matter at a distance

Ollama passes them to the engine, llama.cpp. With the same settings the text is the native one:
see [Correctness](#correctness). Without the prompt cache it can differ from that with it, natively as well.

* **`LLAMA_ARG_BACKEND_SAMPLING=1`** lets the GPU choose the next token. Otherwise the scores of all the words of the
  vocabulary, about 152,000, go to the processor for each token: 0.6 MB, or 5 ms of a gigabit link. With it, a reply of 257 tokens
  receives 0.41 MB instead of 150 MB.
* **`LLAMA_ARG_CACHE_RAM=0`** does not keep the conversations that end. Otherwise, when a different one begins, the state of
  the last goes from the GPU to the memory of the client, tens or hundreds of MB, and the first token waits for it. Do not
  use it if the same few conversations alternate: each would be read again.

## Results

### One chat

Tokens per second; in brackets, the part of the native speed of the same GPU with the same settings that is left. – : not measured.

| Path | 1.5B | 7B | 32B |
| --- | ---: | ---: | ---: |
| Ryzen 9 9900X, no GPU | 54 | 12.8 | – |
| 2 × Xeon Gold 5218, no GPU | 42 | 14.9 | 3.5 |
| Apple M4 Max, processor | 192 | 55 | – |
| Apple M4 Max, Metal | 257 | 92 | – |
| **Tesla V100**, native | 276 | 120 | 32 |
| GVirtuS, same node | 245 (89%) | 114 (95%) | 31 (99%) |
| GVirtuS, InfiniBand | 255 (92%) | 116 (96%) | 31 (99%) |
| GVirtuS, gigabit Ethernet | 98 (35%) | 67 (56%) | 26 (83%) |
| native, GPU sampling | 294 | 123 | 32 |
| GVirtuS, gigabit Ethernet, GPU sampling | 205 (70%) | 104 (85%) | 30 (96%) |
| **RTX 4080 SUPER**, native | 451 | 140 | – |
| GVirtuS, same machine | 426 (94%) | 137 (98%) | – |
| GVirtuS, from workstation 2 | 117 (26%) | 74 (53%) | – |
| native, GPU sampling | 464 | 141 | – |
| GVirtuS, same machine, GPU sampling | 442 (95%) | 139 (98%) | – |
| GVirtuS, from workstation 2, GPU sampling | 301 (65%) | 121 (85%) | – |
| GVirtuS, from the Mac, Internet | 2.5 (1%) | – | – |
| GVirtuS, from the Mac, Internet, GPU sampling | 4.9 (1%) | – | – |
| **RTX PRO 6000**, native | 553 | – | – |
| GVirtuS, same machine | 510 (92%) | – | – |
| GVirtuS, from workstation 1 | 115 (21%) | – | – |
| native, GPU sampling | 564 | – | – |
| GVirtuS, from workstation 1, GPU sampling | 274 (49%) | – | – |

![Bars: tokens per second of a model of 1.5 billion parameters on each system](figures/chat-1.5b.svg)

Inside a machine and over InfiniBand the cost is less than 2% with the large model and about 5% with the middle one. On gigabit Ethernet
the scores of the vocabulary are the limit, and sampling on the GPU removes most of the cost. What is left is the time
of the messages, about the same for each token whatever the model: the larger the model, the less it weighs.

![Bars: part of the native speed for each size of the model](figures/model-size.svg)

### Reading a document

Milliseconds from the request to the first token, with about 1,400 tokens to read:

| Path | 1.5B | 7B | 32B |
| --- | ---: | ---: | ---: |
| Ryzen 9 9900X, no GPU | 1372 | 5899 | – |
| 2 × Xeon Gold 5218, no GPU | 2206 | 7921 | 36944 |
| Apple M4 Max, processor | 1627 | 7662 | – |
| Apple M4 Max, Metal | 334 | 1512 | – |
| **Tesla V100**, native | 160 | 450 | 1812 |
| GVirtuS, same node | 173 | 478 | 1884 |
| GVirtuS, InfiniBand | 137 | 432 | 1876 |
| GVirtuS, gigabit Ethernet | 299 | 736 | 2656 |
| native, GPU sampling | 164 | 455 | 1832 |
| GVirtuS, gigabit Ethernet, GPU sampling | 301 | 718 | 2666 |
| **RTX 4080 SUPER**, native | 54 | 164 | – |
| GVirtuS, same machine | 64 | 172 | – |
| GVirtuS, from workstation 2 | 220 | 439 | – |
| native, GPU sampling | 53 | 166 | – |
| GVirtuS, same machine, GPU sampling | 66 | 177 | – |
| GVirtuS, from workstation 2, GPU sampling | 212 | 436 | – |
| GVirtuS, from the Mac, Internet | 10866 | – | – |
| GVirtuS, from the Mac, Internet, GPU sampling | 8393 | – | – |
| **RTX PRO 6000**, native | 38 | – | – |
| GVirtuS, same machine | 42 | – | – |
| GVirtuS, from workstation 1 | 240 | – | – |
| native, GPU sampling | 38 | – | – |
| GVirtuS, from workstation 1, GPU sampling | 243 | – | – |

Here a GPU far away wins by the largest factor: the processor of a workstation needs 5.9 s to read what the RTX 4080 on the
other side of a gigabit link reads in 0.4 s.

### Four chats at the same time

Tokens per second, total:

| Path | 1.5B | 7B | 32B |
| --- | ---: | ---: | ---: |
| Ryzen 9 9900X, no GPU | 109 | 47 | – |
| 2 × Xeon Gold 5218, no GPU | 82 | 47 | 12.8 |
| Apple M4 Max, processor | 306 | 106 | – |
| Apple M4 Max, Metal | 575 | 214 | – |
| **Tesla V100**, native | 449 | 300 | 79 |
| GVirtuS, same node | 421 (94%) | 274 (91%) | 76 (97%) |
| GVirtuS, InfiniBand | 401 (89%) | 288 (96%) | 77 (98%) |
| GVirtuS, gigabit Ethernet | 110 (24%) | 98 (33%) | 47 (59%) |
| native, GPU sampling | 496 | 320 | 80 |
| GVirtuS, gigabit Ethernet, GPU sampling | 324 (65%) | 201 (63%) | 61 (76%) |
| **RTX 4080 SUPER**, native | 988 | 465 | – |
| GVirtuS, same machine | 919 (93%) | 437 (94%) | – |
| GVirtuS, from workstation 2 | 132 (13%) | 114 (25%) | – |
| native, GPU sampling | 1028 | 480 | – |
| GVirtuS, same machine, GPU sampling | 1169 (114%) | 455 (95%) | – |
| GVirtuS, from workstation 2, GPU sampling | 144 (14%) | 270 (56%) | – |
| GVirtuS, from the Mac, Internet | 3.1 (0%) | – | – |
| GVirtuS, from the Mac, Internet, GPU sampling | 5.3 (1%) | – | – |
| **RTX PRO 6000**, native | 1164 | – | – |
| GVirtuS, same machine | 1031 (89%) | – | – |
| GVirtuS, from workstation 1 | 122 (10%) | – | – |
| native, GPU sampling | 979 | – | – |
| GVirtuS, from workstation 1, GPU sampling | 378 (39%) | – | – |

These vary more than the others, mostly with the small model: the four answers do not always share the GPU in the same way.
One value is above that of the native GPU, and one far below the others: see the [limits](#limits-of-these-measures).
See the single rounds in [the data](data/runs.csv).

### The first token after another conversation

![Bars: milliseconds to the first token after another conversation](figures/first-token.svg)

Milliseconds, Tesla V100, sampling on the GPU. The conversation that ends is saved to the client, unless the prompt cache is off:

| Path | 1.5B | 7B | 32B |
| --- | ---: | ---: | ---: |
| Native | 33 | 59 | 241 |
| GVirtuS, same node | 65 | 117 | 446 |
| GVirtuS, InfiniBand | 60 | 108 | 487 |
| GVirtuS, gigabit Ethernet | 422 | 811 | 3584 |
| Native, no prompt cache | 17 | 28 | 109 |
| GVirtuS, gigabit Ethernet, no prompt cache | 21 | 34 | 114 |

### Loading the model

Seconds, from the file of the client to the GPU, on gigabit Ethernet: 16 for 1.5B, 44 for 7B, 174 for 32B. It happens once:
Ollama keeps a model for five minutes after the last request, or as long as `OLLAMA_KEEP_ALIVE` says.

### Across the Internet, from a Mac

It works: a Mac, whose system has had no CUDA since 2019, generates on an RTX 4080 that is on another network, with the
same text. But it is **not worth it**: 2.5 to 5 tokens per second against 192 of the processor of the same Mac. Loading 1 GB
took 8 to 9 minutes, and the first token 3 to 7 s. Each token needs several answers from the server, and each waits for
about 17 ms. Run Ollama near the GPU, and send the questions across the Internet, not the calls of CUDA.

The speed depends on the moment more than on the settings. With sampling on the GPU it was 4.9 here, and 2.5 without; in
a session of the same day, with an earlier version, 2.5 and 3.4. So these measures do not tell whether that setting helps
on such a link, nor can they compare two versions. The texts were always the same.

## What had to change in GVirtuS

Ollama did not work before this example. What was wrong, each corrected in the core and not with a special case:

| Problem | Cause | Correction |
| --- | --- | --- |
| The client crashed at the start | The libraries of Ollama export `std::filesystem::path` with the layout of an older compiler, and the client got theirs | No `std::filesystem` in the client |
| With 7 billion parameters, it stopped for ever | llama.cpp registers a block of the heap. Its last page also held data of `malloc`, which the client protected: `free` faulted with its lock taken, and the handler of the fault needed the same lock | Only the pages entirely inside a block are protected, the two at the ends are compared |
| Saving a conversation sent it to the GPU, received it twice | Pinned memory that the GPU had never used was treated as if its content mattered | It is not sent if the program only waits, and a copy from the device is received directly in it: 51 ms became 21 for 17 MB |
| The security library did not load on one system | Headers of a version of OpenSSL, library of another, and no error when building | The linker refuses it |

`tests/acceptance/registered_heap.cpp` reproduces the second.

## Correctness

Each request has temperature 0 and a fixed seed. `collect.py` compares the text of each chat and
document through GVirtuS with those of the native execution on the same GPU, with the same model, prompt and settings:
**408 of 408 are identical**, on three GPUs, also with encryption and from ARM64.

Two native runs can differ too, after several requests at the same time: which one ends first decides what part of the
next prompt is already in the cache, and with it the last bits of the numbers. This is why `bench.py` runs the parallel
requests last and does not compare their texts.

## How it was measured

| System | Processor | GPU, driver | Network | System |
| --- | --- | --- | --- | --- |
| Cluster, node with GPU | 2 × Xeon Gold 5218, 32 cores | Tesla V100 SXM2 32 GB, 570.86.10 | InfiniBand 56 Gb/s, Ethernet 1 Gb/s | Rocky Linux 8.10 |
| Cluster, client node | the same | none | the same | the same |
| Workstation 1 | Ryzen 9 9900X, 12 cores | RTX 4080 SUPER 16 GB, 595.58.03 | Ethernet 1 Gb/s | Ubuntu 24.04 |
| Workstation 2 | Ryzen 9 9900X, 12 cores | RTX PRO 6000 Blackwell 96 GB, 620.70.06 | Ethernet 1 Gb/s | Ubuntu 24.04 |
| Mac | Apple M4 Max, 64 GB | its own, with Metal | home Internet, about 9 Mb/s up, 60 Mb/s down, 17 ms to workstation 1 | macOS 27.3.1; the client in Docker, ARM64 |

Ollama 0.40.26 with its CUDA 12.8 libraries; models Qwen 2.5 of 1.5, 7 and 32 billion parameters, Q4_K_M, as Ollama
distributes them; context of 2048 tokens for each of 4 slots; flash attention and the rest as Ollama decides. 2 January 2027.
GVirtuS at commit `6cdd18b`, protocol 11. What does not use GVirtuS nor is a reference for it, that is the processors and
Metal, was measured once, some hours before.
Security: `authenticate` inside a machine and the cluster, `encrypt` between workstations and from the Mac.

Three workloads, with streaming, as a chat program does:

* **chat**: a short question, 256 tokens of answer. The speed is that of generation, without reading the question.
* **document**: a text of about 1,400 tokens to read, 64 to write. The time to the first token is the time to read it.
* **four chats**: four questions at the same time. The speed is the total, with everything included.

Each start of Ollama measures three rounds, and everything is repeated in a second pass, except on the processor and from
the Mac; on the processor of the cluster there is one round. The tables have the medians. Each prompt contains the number of the round, or the cache would skip the reading.

To repeat it, put models (`ollama pull` with `OLLAMA_MODELS=ROOT/models`) and this directory (as `ROOT/ex`) on each machine:

```bash
bash ex/scripts/cluster.sh gpu 2 && bash ex/scripts/cluster.sh cache 2 && bash ex/scripts/cluster.sh cpu
```

```bash
bash ex/scripts/workstations.sh gpu 2 && bash ex/scripts/workstations.sh cpu
```

The variables that name hosts, GPUs and addresses are described at the top of each script. Where a scheduler manages the
cluster, reserve the GPU and both nodes with it for the whole time, about 75 minutes. On the Mac, with
`include` of the toolkit and `inst/share/gvirtus` copied from the server:

```bash
docker build -t gvirtus-ollama -f examples/ollama/container/Dockerfile --build-context cuda=CUDA_INCLUDE --build-context exports=EXPORTS .
```

```bash
bash examples/ollama/scripts/mac.sh cpu && bash examples/ollama/scripts/mac.sh metal && KEY=$HOME/gvirtus-ollama/psk bash examples/ollama/scripts/mac.sh remote 192.0.2.10 18805 remote RTX4080
```

Then copy the records of each system to `data/raw/<system>/`, and:

```bash
python3 examples/ollama/collect.py && python3 examples/ollama/charts.py
```

## Limits of these measures

* **The processor of workstation 1 was not measured**: another user's simulation occupied it when the others were. Workstation 2
  has the same one. The simulation had ended when GVirtuS was measured.
* **Workstation 2's GPU was almost full** of another service, which was not stopped: only the smallest model fitted, with
  `LLAMA_ARG_FIT_TARGET=200`, and the other service was idle as far as could be seen.
* **Ollama finds a GPU through Vulkan too**, also with `CUDA_VISIBLE_DEVICES=-1`. A first measure of the "processor" was
  one of the GPU. `bench.py` refuses it if any memory of the GPU is in use.
* The largest model was measured on the V100 only: it did not fit in what was free elsewhere.
* From the Mac only the smallest model was measured: at the speed of that link 4.7 GB take more than an hour.
* Loading depends on whether the file is in the memory of the system. Compare it only between remote paths, where the
  network decides.
* **Other programs used the other GPUs of the node** of the cluster. The one measured was reserved with the scheduler.
* **Four chats at the same time vary, the most with the smallest model between the workstations**: from 122 to 411 tokens per
  second in the six rounds from workstation 2 with sampling on the GPU. In the slow rounds the answers stop, often for about
  225 ms. The cause is in workstation 2, not in GVirtuS: its network card (Realtek RTL8125, driver `r8169`, Linux 7.0.0-44) had
  received the answer of the server, and the driver did not take it until another packet came, often the one that TCP
  sends again after 200 ms. It was so in all the 38 pauses above 150 ms of one trace. With a packet of one byte sent to it every 5 ms, 14 rounds had
  no pause above 100 ms; 10 rounds without, just after, had 76. Whether the card or the driver is wrong is not known, and the
  pauses with workstation 1 as the client were not examined. On the cluster none was seen. These rounds are not in the data.
* **The version measured before has the same pauses**: 18 rounds of each in turn, not in the data, gave a median of 374
  tokens per second with this one and of 454 with that. Chance can explain the difference (permutation of the means, p = 0.46), but
  a small loss is not excluded.
* **An earlier session of the same day**, at commit `632affb`, gave the same texts and, for one chat, about the same speeds: within
  2.5% on the cluster. On the workstations they are now the same or up to 9% higher, probably because the simulation has ended.
* Later versions of GVirtuS, which [handle pinned memory in another way](../../docs/data-flow.md#memory-shared-by-host-and-gpu), were not measured here.
* One client at a time. Several programs on one GPU were not measured.
