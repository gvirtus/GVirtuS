#!/usr/bin/env python3
"""Generates text with the weights saved by train.py, and measures how fast.

    python3 generate.py --weights model.pt --out run.json
    gvirtus-run -b gpu-server:9999 python3 generate.py --weights model.pt --out run.json

For each batch size, prompts of --prompt bytes taken from the beginnings of the stories of the validation text
are continued by --new bytes, greedily, the way a service streams an answer: every new token is read by the
host as soon as it is computed. Keys and values are kept in a cache. Two ways of running a step of decoding:

* eager: PyTorch launches the kernels of the step one by one, several hundred of them;
* graph: the step is captured once in a CUDA graph, then launched as a whole.

Measured: the time to read the weights and to copy them to the GPU; for each batch size and way, the time to
the first token (the prompt is processed in one pass), the time of each following token, and the throughput.
The tokens are kept as a digest, to compare runs.

With several processes (RANK, WORLD_SIZE, ...), each serves its own prompts on its own GPU: data parallelism,
which needs no communication between GPUs. The throughput of the run is that of all the processes together.
"""
import argparse

import torch

import common
from model import SIZES, Model, parameters


def prompts(count, length, skip):
    """count prompts: the first length bytes of the stories of the validation text, starting at story skip."""
    val = common.text('val.txt')
    marks = (val[:-1] == 10).logical_and(val[1:] == 10).nonzero().flatten() + 2  # a story follows a blank line
    starts = torch.cat((torch.zeros(1, dtype=torch.long), marks))
    starts = starts[starts + length < len(val)]
    chosen = starts[(skip + torch.arange(count)) % len(starts)]
    return torch.stack([val[s:s + length] for s in chosen.tolist()]).long()


class Generator:
    def __init__(self, model, batch, prompt, new, device):
        c = model.config
        self.model, self.prompt_length, self.new, self.length = model, prompt.shape[1], new, prompt.shape[1] + new
        dtype = next(model.parameters()).dtype
        self.cache = [tuple(torch.zeros(batch, c.kv_heads, self.length, c.head_dim, dtype=dtype, device=device)
                            for _ in range(2)) for _ in range(c.layers)]
        self.prompt = prompt.pin_memory() if device.type == 'cuda' else prompt
        self.token = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.where = torch.zeros(1, dtype=torch.long, device=device)
        self.device, self.graph, self.out = device, None, None

    def prefill(self):
        tokens = self.prompt.to(self.device, non_blocking=True)
        logits = self.model(tokens, self.cache, self.model.positions[:self.prompt_length])
        return logits[:, -1].argmax(-1)

    def step(self):
        """One token for each sequence. Reads and writes only tensors, so that it can be captured."""
        logits = self.model(self.token, self.cache, self.where)
        nxt = logits[:, -1].argmax(-1)
        self.token.copy_(nxt[:, None])
        self.where.add_(1)
        return nxt

    def capture(self):
        """A CUDA graph of step, after the warm-up on a side stream that capture requires."""
        self.where.fill_(self.prompt_length)  # the warm-up writes the cache: not beyond its end
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self.step()

    def run(self):
        """Tokens [batch, new], the time of the first and the times of the others, in seconds."""
        start = common.synchronized()
        nxt = self.prefill()
        tokens = [nxt.tolist()]  # the first token reaches the host
        marks = [common.now()]
        self.token.copy_(nxt[:, None])
        self.where.fill_(self.prompt_length)
        for _ in range(self.new - 1):
            if self.graph is None:
                nxt = self.step()
            else:
                self.graph.replay()
                nxt = self.out
            tokens.append(nxt.tolist())
            marks.append(common.now())
        gaps = [b - a for a, b in zip(marks, marks[1:])]
        return [list(t) for t in zip(*tokens)], marks[0] - start, gaps, marks[-1] - start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', required=True, help='file written by train.py --save')
    p.add_argument('--size', default='1b', choices=SIZES)
    p.add_argument('--batches', default='1,8,32', help='batch sizes')
    p.add_argument('--modes', default='eager,graph')
    p.add_argument('--prompt', type=int, default=128, help='bytes of each prompt')
    p.add_argument('--new', type=int, default=256, help='bytes to generate')
    p.add_argument('--repeat', type=int, default=3, help='measured generations for each batch size and mode')
    p.add_argument('--backend', default='gloo', choices=('gloo', 'nccl'))
    p.add_argument('--label', default='')
    p.add_argument('--out')
    a = p.parse_args()

    dist = common.Distributed(a.backend)
    cuda = torch.cuda.is_available()
    device = torch.device('cuda', torch.cuda.current_device()) if cuda else torch.device('cpu')
    torch.ones(1, device=device).sum().item()
    startup = common.synchronized() - common.START

    t = common.now()
    state = torch.load(a.weights, map_location='cpu', weights_only=True, mmap=False)
    read = common.now() - t
    dtype = torch.float16 if cuda else torch.float32
    with torch.device('meta'):
        model = Model(SIZES[a.size]).to(dtype)
    model = model.to_empty(device=device)
    model.make_buffers(device)
    t = common.synchronized()
    model.load_state_dict({k: v.to(dtype) for k, v in state.items()} if not cuda else state)
    copy = common.synchronized() - t
    size = sum(v.numel() * v.element_size() for v in state.values())
    del state
    model.eval()

    results = []
    with torch.inference_mode():
        for batch in [int(b) for b in a.batches.split(',')]:
            prompt = prompts(batch, a.prompt, dist.rank * 1000)
            for mode in a.modes.split(','):
                if mode == 'graph' and not cuda:
                    continue
                g = Generator(model, batch, prompt, a.new, device)
                g.run()  # warm-up: algorithms, memory pool
                if mode == 'graph':
                    g.capture()
                runs = []
                for _ in range(a.repeat):
                    dist.barrier()
                    runs.append(g.run())
                tokens = runs[0][0]
                first = [r[1] for r in runs]
                gaps = [x for r in runs for x in r[2]]
                total = common.summary([r[3] for r in runs])['median']
                everyone = dist.gather({'total': total, 'digest': common.digest(tokens)})
                results.append({
                    'batch': batch, 'mode': mode, 'first_token': common.summary(first), 'token': common.summary(gaps),
                    'total': total, 'tokens_per_second': batch * a.new / total,
                    'decode_tokens_per_second': batch * (a.new - 1) / (total - common.summary(first)['median']),
                    'run_tokens_per_second': dist.world * batch * a.new / max(e['total'] for e in everyone),
                    'digest': common.digest(tokens), 'digests': [e['digest'] for e in everyone],
                    'same_in_every_run': all(r[0] == tokens for r in runs),
                    'sample': bytes(tokens[0]).decode('utf-8', 'replace'),
                })
                if dist.rank == 0:
                    r = results[-1]
                    print('batch %3d %-5s first %7.1f ms  token %6.2f ms  %8.0f tokens/s' % (
                        batch, mode, 1e3 * r['first_token']['median'], 1e3 * r['token']['median'],
                        r['run_tokens_per_second']), flush=True)
                del g

    record = common.describe(a.label)
    record.update({
        'program': 'generate', 'size': a.size, 'parameters': parameters(model), 'world': dist.world,
        'prompt': a.prompt, 'new': a.new, 'repeat': a.repeat, 'startup': startup, 'read': read,
        'copy': copy, 'bytes': size, 'copy_gbps': size / copy / 1e9,
        'peak_memory': torch.cuda.max_memory_allocated() if cuda else 0, 'results': results,
        'wall': common.now() - common.START,
    })
    if dist.rank == 0:
        common.save(record, a.out)
    dist.close()


if __name__ == '__main__':
    main()
