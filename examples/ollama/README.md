# Ollama on a GPU that is somewhere else

[Ollama](https://ollama.com) runs large language models. Here it runs unmodified, as it is downloaded, on machines
that have no NVIDIA GPU, and uses one in the same machine, across InfiniBand, across gigabit Ethernet, or across the
Internet from a Mac. It is an extreme case for GVirtuS: each token is a few dozen calls that wait for each other, and
gigabytes of weights, conversations and scores move between host and device.

**In short**

* **Same machine, InfiniBand**: 95% of the native speed with 7 billion parameters, 98% with 32 billion (Tesla V100).
* **Gigabit Ethernet**: 84% and 96% of it, if the GPU also chooses the tokens, which is a variable to set; 56% and 82% otherwise.
* **Against no GPU**: a workstation generates 13 tokens per second on its processor and 119 on the RTX 4080 of another
  workstation, 9 times as many, with 7 billion parameters. It reads a document 13 times faster.
  With 32 billion, a node of the cluster goes from 3.5 to 31 through gigabit Ethernet.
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

* **`LLAMA_ARG_BACKEND_SAMPLING=1`** lets the GPU choose the next token. Otherwise the scores of all the 151,936 words of
  the vocabulary go to the processor for each token: 0.6 MB, or 5 ms of a gigabit link. With it, a reply of 257 tokens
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
| GVirtuS, same node | 249 (90%) | 114 (95%) | 31 (98%) |
| GVirtuS, InfiniBand | 250 (90%) | 115 (96%) | 31 (98%) |
| GVirtuS, gigabit Ethernet | 97 (35%) | 67 (56%) | 26 (82%) |
| native, GPU sampling | 294 | 123 | 32 |
| GVirtuS, gigabit Ethernet, GPU sampling | 208 (71%) | 104 (84%) | 31 (96%) |
| **RTX 4080 SUPER**, native | 448 | 140 | – |
| GVirtuS, same machine | 401 (89%) | 135 (97%) | – |
| GVirtuS, from workstation 2 | 116 (26%) | 74 (53%) | – |
| native, GPU sampling | 462 | 141 | – |
| GVirtuS, same machine, GPU sampling | 424 (92%) | 137 (97%) | – |
| GVirtuS, from workstation 2, GPU sampling | 277 (60%) | 119 (84%) | – |
| GVirtuS, from the Mac, Internet | 3.4 (1%) | – | – |
| GVirtuS, from the Mac, Internet, GPU sampling | 2.5 (1%) | – | – |
| **RTX PRO 6000**, native | 552 | – | – |
| GVirtuS, same machine | 512 (93%) | – | – |
| GVirtuS, from workstation 1 | 115 (21%) | – | – |
| native, GPU sampling | 566 | – | – |
| GVirtuS, from workstation 1, GPU sampling | 274 (48%) | – | – |

![Bars: tokens per second of a model of 1.5 billion parameters on each system](figures/chat-1.5b.svg)

Inside a machine and over InfiniBand the cost is 2% with the large model and about 5% with the middle one. On gigabit Ethernet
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
| **Tesla V100**, native | 161 | 449 | 1810 |
| GVirtuS, same node | 186 | 470 | 1890 |
| GVirtuS, InfiniBand | 142 | 474 | 1857 |
| GVirtuS, gigabit Ethernet | 302 | 705 | 2654 |
| native, GPU sampling | 161 | 451 | 1833 |
| GVirtuS, gigabit Ethernet, GPU sampling | 312 | 705 | 2688 |
| **RTX 4080 SUPER**, native | 74 | 186 | – |
| GVirtuS, same machine | 89 | 206 | – |
| GVirtuS, from workstation 2 | 218 | 441 | – |
| native, GPU sampling | 70 | 185 | – |
| GVirtuS, same machine, GPU sampling | 211 | 219 | – |
| GVirtuS, from workstation 2, GPU sampling | 212 | 438 | – |
| GVirtuS, from the Mac, Internet | 9611 | – | – |
| GVirtuS, from the Mac, Internet, GPU sampling | 14117 | – | – |
| **RTX PRO 6000**, native | 38 | – | – |
| GVirtuS, same machine | 43 | – | – |
| GVirtuS, from workstation 1 | 396 | – | – |
| native, GPU sampling | 39 | – | – |
| GVirtuS, from workstation 1, GPU sampling | 434 | – | – |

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
| **Tesla V100**, native | 449 | 301 | 79 |
| GVirtuS, same node | 419 (93%) | 276 (92%) | 76 (96%) |
| GVirtuS, InfiniBand | 392 (87%) | 284 (94%) | 77 (98%) |
| GVirtuS, gigabit Ethernet | 109 (24%) | 98 (33%) | 47 (59%) |
| native, GPU sampling | 665 | 319 | 79 |
| GVirtuS, gigabit Ethernet, GPU sampling | 187 (28%) | 200 (63%) | 61 (76%) |
| **RTX 4080 SUPER**, native | 894 | 459 | – |
| GVirtuS, same machine | 553 (62%) | 430 (94%) | – |
| GVirtuS, from workstation 2 | 137 (15%) | 114 (25%) | – |
| native, GPU sampling | 991 | 476 | – |
| GVirtuS, same machine, GPU sampling | 950 (96%) | 443 (93%) | – |
| GVirtuS, from workstation 2, GPU sampling | 385 (39%) | 262 (55%) | – |
| GVirtuS, from the Mac, Internet | 3.1 (0%) | – | – |
| GVirtuS, from the Mac, Internet, GPU sampling | 2.8 (0%) | – | – |
| **RTX PRO 6000**, native | 1071 | – | – |
| GVirtuS, same machine | 927 (87%) | – | – |
| GVirtuS, from workstation 1 | 112 (11%) | – | – |
| native, GPU sampling | 1119 | – | – |
| GVirtuS, from workstation 1, GPU sampling | 374 (33%) | – | – |

These vary more than the others, mostly with the small model: the four answers do not always share the GPU in the same way.
See the single rounds in [the data](data/runs.csv).

### The first token after another conversation

![Bars: milliseconds to the first token after another conversation](figures/first-token.svg)

Milliseconds, Tesla V100, sampling on the GPU. The conversation that ends is saved to the client, unless the prompt cache is off:

| Path | 1.5B | 7B | 32B |
| --- | ---: | ---: | ---: |
| Native | 36 | 63 | 261 |
| GVirtuS, same node | 63 | 121 | 482 |
| GVirtuS, InfiniBand | 67 | 122 | 527 |
| GVirtuS, gigabit Ethernet | 417 | 802 | 3600 |
| Native, no prompt cache | 17 | 29 | 110 |
| GVirtuS, gigabit Ethernet, no prompt cache | 21 | 33 | 116 |

### Loading the model

Seconds, from the file of the client to the GPU, on gigabit Ethernet: 16 for 1.5B, 44 for 7B, 174 for 32B. It happens once:
Ollama keeps a model for five minutes after the last request, or as long as `OLLAMA_KEEP_ALIVE` says.

### Across the Internet, from a Mac

It works: a Mac, whose system has had no CUDA since 2019, generates on an RTX 4080 that is on another network, with the
same text. But it is **not worth it**: 3.4 tokens per second against 192 of the processor of the same Mac. Loading 1 GB took
about 8 minutes, and the first token 3 to 9 s. Each token needs several answers from the server, and each waits for
about 17 ms. Sampling on the GPU, which helps on Ethernet, made it slower here (2.5). The probable reason, not verified, is
that it adds messages that wait, and on this link time counts more than size. Run Ollama near the GPU, and
send the questions across the Internet, not the calls of CUDA.

The speed depends on the moment. The same version, without sampling on the GPU, gave 3.4 and, an hour and a half later, 4.5 and 4.8. An
earlier session, with the version before protocol 10, had given 4.9; that version, repeated just before the last ones, gave 2.6.
Only the first is in the data, and two versions cannot be compared with so few runs. The texts were always the same.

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
GVirtuS at commit `632affb`, protocol 10. What does not use GVirtuS nor is a reference for it, that is the processors and
Metal, was measured once, a few hours before.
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

* **Workstation 1 was busy.** A simulation of another user kept 11 of its 12 cores occupied. Its processor was therefore
  not measured: workstation 2 has the same one, free. Client and server had to share the cores with the simulation: some
  single rounds are slow, such as one of 153 tokens per second between others of 275. They are in the data, see the
  minimum printed by `collect.py`.
* **Workstation 2's GPU was almost full** of another service, which was not stopped: only the smallest model fitted, with
  `LLAMA_ARG_FIT_TARGET=200`, and the other service was idle as far as could be seen.
* **Ollama finds a GPU through Vulkan too**, also with `CUDA_VISIBLE_DEVICES=-1`. A first measure of the "processor" was
  one of the GPU. `bench.py` refuses it if any memory of the GPU is in use.
* The largest model was measured on the V100 only: it did not fit in what was free elsewhere.
* From the Mac only the smallest model was measured: at the speed of that link 4.7 GB take more than an hour.
* Loading depends on whether the file is in the memory of the system. Compare it only between remote paths, where the
  network decides.
* **13 runs on the cluster were repeated.** One had failed for an error of `measure.sh`, now corrected, which read the log of the
  earlier pass. The others are all those without prompt cache: other programs had begun to use the same GPU and node, and some
  rounds were up to 18% slower. The repetition had the GPU reserved by the scheduler. Reserve it from the beginning.
* **An earlier session**, with the version before protocol 10, gave the same speeds within 3% for one chat, and the same
  texts. There are two exceptions. One run on workstation 1, of the smallest model inside the machine with sampling on
  the GPU, gave 40 tokens per second instead of 410: it was not explained, and did not happen again. The other is the
  Internet, see [above](#across-the-internet-from-a-mac). Four chats at the same time with the smallest model differed
  by up to 53%, in both directions, and by up to 19% natively.
* Later versions of GVirtuS also [keep device memory away from the addresses of the client](../../docs/data-flow.md#device-memory).
  They were not measured here.
* One client at a time. Several programs on one GPU were not measured.
