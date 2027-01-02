# A language model of one billion parameters, trained and served through GVirtuS

PyTorch trains a decoder-only language model of 0.97 billion parameters (the architecture of Llama, the sizes of
TinyLlama-1.1B) and generates text with it, natively and through GVirtuS, on one GPU and on several nodes. The
programs are not modified for GVirtuS: `gvirtus-run` starts them. What was measured, and how, is in
[docs](docs/README.md).

| File | Content |
| --- | --- |
| `model.py` | the model, in plain PyTorch: no other package, no download |
| `train.py` | training in mixed precision, on one GPU or several (DDP), and its measures |
| `generate.py` | greedy generation with a cache of keys and values, eager or in CUDA graphs, and its measures |
| `common.py` | data, processes, times, records |
| `data/make_corpus.py` | the training text, generated: `data/corpus/train.txt` and `val.txt` |
| `data/raw/` | one JSON record for each run |
| `data/collect.py` | the records as tables, `data/*.csv` |
| `docs/charts.py` | the charts, `docs/figures/*.svg` |
| `scripts/cluster.sh` | every measurement, on a cluster of GPU nodes and CPU nodes; `cluster.env.example` describes it |

## Quick start

On a machine with a GPU and PyTorch:

```bash
python3 train.py --steps 600 --save model.pt
```

```bash
python3 generate.py --weights model.pt
```

Through a GVirtuS server, with the client libraries installed in `$GVIRTUS_HOME`:

```bash
$GVIRTUS_HOME/bin/gvirtus-run -b gpu-server:9999 python3 train.py --steps 40 --out train.json
```

```bash
$GVIRTUS_HOME/bin/gvirtus-run -b gpu-server:9999 python3 generate.py --weights model.pt --out generate.json
```

The server should ask for a key (`"mode": "authenticate"` or `"encrypt"` in its configuration, see
[security](../../docs/security.md)) whenever it listens on an address that other machines reach. It should also
load the CUDA libraries of the Python environment of the client: list their directories in
`cuda_libraries` of its configuration (see [deployment](../../docs/deployment.md#pytorch-and-tensorflow)); then
both execute the same kernels, and the tokens are the same.

On several nodes, one process each, through GVirtuS with Gloo (GVirtuS does not forward NCCL):

```bash
RANK=0 WORLD_SIZE=2 LOCAL_RANK=0 MASTER_ADDR=node1 MASTER_PORT=29500 $GVIRTUS_HOME/bin/gvirtus-run -b gpu1:9999 python3 train.py --backend gloo --accumulate 4
```

Training on several nodes through GVirtuS needs fixes that are not merged yet: see the note in
[docs](docs/README.md).

Without a GPU, `--size tiny` runs the same code on the processor, in a few seconds.
