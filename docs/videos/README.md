# Videos

*Two videos introduce GVirtuS to those who have never met it: one of five minutes, which tells the whole story, and one
of less than a minute, to share. Both can be made again from the sources in this repository.*

[![Opening of the video: a program here, a GPU there](gvirtus-explained.png)](gvirtus-explained.mp4)

| Video | Length | Format | Subtitles | For |
| --- | --- | --- | --- | --- |
| [`gvirtus-explained.mp4`](gvirtus-explained.mp4) | 5:00 | 1920 × 1080, H.264 and AAC | a track in the file, and [`.srt`](gvirtus-explained.srt) | talks, lessons, the page of the project |
| [`gvirtus-short.mp4`](gvirtus-short.mp4) | 0:54 | 1080 × 1920, vertical | always visible, and [`.srt`](gvirtus-short.srt) | social networks, where most watch without sound |

![Nine moments of the video of five minutes](frames.png)

## What the numbers are

Every number shown was measured, and comes from this documentation: the cost of a call and the applications from
[Performance](../performance.md), the language model from the [example with Ollama](../../examples/ollama/README.md),
the functions from [CUDA coverage](../cuda-coverage.md), history and people from [The project](../project.md). The only
chart that is not data is the bar of busy and idle times, and it says so. The video also shows where GVirtuS is slow:
gigabit Ethernet, with programs that move data at each step.

## Transcript

**0:00, Opening.** A graphics processor sits in one machine. The program that needs it often runs in another. GVirtuS
closes that distance. It lets an unmodified CUDA program use a GPU that is somewhere else. This is what it solves, how
it works, and who is behind it.

**0:18, The problem.** GPUs are expensive, and each is tied to the computer that holds it. In a cluster, many nodes
have none. A virtual machine, or a container, often cannot reach the one of its host. A small board at the edge has no
room for it. And a GPU reserved for one program is idle whenever that program does something else. The usual answers
are to move the program, to rewrite it, or to buy more hardware.

**0:46, What GVirtuS is.** GVirtuS, the GPU Virtualization Service, takes another way: it separates the program from
the device. The program calls the CUDA libraries, as always. In their place it finds the client libraries of GVirtuS,
with the same names and the same functions. They send each call to a server next to the GPU, which executes it on the
original NVIDIA libraries, and returns the result. The source code does not change. And the goal is strict: the output
must be that of a native execution.

**1:20, Use cases.** What is it for? Cluster nodes without accelerators can use those of other nodes. Virtual machines
and containers can compute on a GPU that they cannot see. Several users can share one device, each in a separate
process. ARM boards, and even a Mac, can run CUDA programs. One program can use the GPUs of several machines, as if
they were in one computer. And language models can answer on a workstation that has no GPU at all.

**1:51, How it works: one call.** How does it work? Follow a single call. The client library encodes the function and
its arguments in a message. On the server, a session, one process for each client, decodes it, and calls the real
library.

**2:07, How it works: calls that do not wait.** Done naively, this would be slow: every call would cross the network,
and come back. So most calls travel one way. They only submit work, and the program goes on. Only a call whose answer
matters waits for it.

**2:22, How it works: large copies.** Large copies are cut into parts, which travel on several connections, while the
GPU already receives those that have arrived.

**2:31, How it works: shared memory.** Memory shared by the program and the GPU is kept coherent through the page
protection of the operating system.

**2:40, How it works: generated wrappers.** And the wrappers are not written by hand. A generator reads the headers of
the installed toolkit, and writes both sides of about sixteen thousand functions.

**2:51, What a call costs.** What does it cost? That depends on the network. A call that waits takes about five
microseconds more on InfiniBand, and about one hundred and twenty on gigabit Ethernet.

**3:03, What applications cost.** With the GPU in another node, reached by RDMA, molecular dynamics with LAMMPS took
six to nine percent more than native execution. The simulation of light with MCX, less than one percent. A language
model of thirty-two billion parameters ran at ninety-eight percent of the native speed. Ordinary Ethernet is another
matter. Programs that move data at every step become many times slower. Those that send little, and compute much,
remain practical.

**3:36, The story.** The story begins in 2009, at the University of Naples Parthenope, with a question: how can a
virtual machine in a scientific cloud use a GPU? The first paper was presented at Euro-Par, in 2010. In the following
years GVirtuS reached clusters of ARM processors. Then came the European project RAPID, and Android devices.
Applications followed, from maps of the sea floor to the cleaning of images. Later came the edge, unified memory,
RDMA, and deep learning. Today, the generated wrappers cover the libraries of CUDA.

**4:16, Authors and contributors.** The authors of the original design are Giulio Giunta, Raffaele Montella, Giuseppe
Agrillo, and Giuseppe Coviello, who wrote the first implementation. Many others have contributed to the code since
then. These are their names.

**4:33, Institutions.** Around Parthenope, universities and research centres took part in the research: from Naples,
Rome and Madrid, to Copenhagen, Belfast and Dublin, to Chicago, Crete, and Abu Dhabi.

**4:47, Closing.** GVirtuS is free software, with the Apache License. The code, the manuals, and the measurements are
on GitHub. Your program stays here. The GPU can be somewhere else.

The text of the short one is in [`narration.py`](source/narration.py).

## How to make them again

The [sources](source) are four files: [`narration.py`](source/narration.py) has the text, and gives it a voice;
[`music.py`](source/music.py) computes the music; [`scenes.html`](source/scenes.html) draws each scene as a function
of the time; [`render.py`](source/render.py) takes the frames with Chrome, and joins everything. The times of the
sentences move the scenes, so that a change of the text needs no other change.

You need Python 3 with `kokoro-onnx`, `soundfile`, `numpy`, `scipy` and `playwright`, then Google Chrome, and `ffmpeg`
with `libx264`. The files `kokoro-v1.0.onnx` and `voices-v1.0.bin` come from the [releases of
kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx/releases); put them in a folder, here `model`. The font is
Avenir Next, of macOS; elsewhere another one takes its place, and the frames must be looked at again.

```bash
mkdir -p work && python docs/videos/source/narration.py explained model work
```

```bash
python docs/videos/source/music.py work/explained-timeline.json work/explained-music.wav
```

```bash
python docs/videos/source/render.py explained work docs/videos
```

With `short` in the place of `explained` they make the other one. To look at single frames before, add
`--frames 3,40,95` to the last command, with the seconds that you want.

## Rights

| Part | Origin | Terms |
| --- | --- | --- |
| Music | composed by `music.py`: oscillators and filtered noise, no samples and no recordings | original, free of royalties, [Apache License 2.0](../../LICENSE) as the repository |
| Voice | synthetic, [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), voice `af_heart` | model with the Apache License 2.0 |
| Drawings, text | made for this project | Apache License 2.0 |
| Logo | [`docs/logos`](../logos/README.md) | of the project |

CUDA and NVIDIA are trademarks of NVIDIA Corporation, and the other names belong to their owners. The institutions are
listed because they took part in the research, the projects or the code; this does not imply an endorsement.
