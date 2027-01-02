#!/usr/bin/env python3
"""Trains the language model of model.py on the corpus in data/corpus, and measures how fast.

One GPU:

    python3 train.py --steps 40 --out run.json

Through GVirtuS, unmodified:

    gvirtus-run -b gpu-server:9999 python3 train.py --steps 40 --out run.json

On several GPUs, one process each, with torchrun or any launcher that sets RANK, WORLD_SIZE, LOCAL_RANK,
MASTER_ADDR and MASTER_PORT. GVirtuS does not forward NCCL: use --backend gloo, which reduces the gradients in
host memory and sends them over TCP.

Mixed precision (float16 with a scaled loss, single-precision weights), AdamW, a warm-up followed by a cosine
decay of the learning rate. The first --skip steps are not timed: they include the choice of algorithms and the
growth of the memory pool. The loss is read at each step, as training programs do to report it.
"""
import argparse
import contextlib
import math

import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

import common
from model import SIZES, Model, parameters


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--size', default='1b', choices=SIZES)
    p.add_argument('--steps', type=int, default=40, help='optimizer steps')
    p.add_argument('--skip', type=int, default=8, help='first steps, not timed')
    p.add_argument('--batch', type=int, default=8, help='sequences per micro-batch and process')
    p.add_argument('--seq', type=int, default=512, help='bytes per sequence')
    p.add_argument('--accumulate', type=int, default=1, help='micro-batches per optimizer step')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--warmup', type=int, default=30, help='steps of linear warm-up of the learning rate')
    p.add_argument('--decay', type=int, default=0, help='steps of the cosine decay; default: --steps')
    p.add_argument('--checkpointing', action='store_true', help='recompute activations, to save memory')
    p.add_argument('--backend', default='gloo', choices=('gloo', 'nccl'))
    p.add_argument('--evaluate', type=int, default=8, help='batches of the validation text at the end')
    p.add_argument('--save', help='file for the weights at the end, in half precision')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--label', default='')
    p.add_argument('--out')
    a = p.parse_args()

    dist = common.Distributed(a.backend)
    cuda = torch.cuda.is_available()
    device = torch.device('cuda', torch.cuda.current_device()) if cuda else torch.device('cpu')
    torch.ones(1, device=device).sum().item()
    startup = common.synchronized() - common.START  # includes the connection to the server with GVirtuS

    start = common.now()
    torch.manual_seed(a.seed)  # same weights in every process; DDP also sends those of the first
    with device:
        model = Model(SIZES[a.size], a.checkpointing)
    net = DistributedDataParallel(model, device_ids=[device.index] if cuda else None,
                                  gradient_as_bucket_view=True) if dist.world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=cuda)
    scaler = torch.amp.GradScaler(enabled=cuda)
    build = common.synchronized() - start

    data, val = common.text('train.txt'), common.text('val.txt')
    generator = torch.Generator().manual_seed(a.seed + 1000 * dist.rank)  # each process reads its own windows

    def batch(source, g):
        starts = torch.randint(0, len(source) - a.seq - 1, (a.batch,), generator=g)
        x = torch.stack([source[s:s + a.seq + 1] for s in starts.tolist()]).long()
        if cuda:
            x = x.pin_memory().to(device, non_blocking=True)
        return x[:, :-1], x[:, 1:]

    def loss_of(x, y):
        with torch.autocast(device.type, torch.float16, enabled=cuda):
            logits = net(x)
        return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())

    decay = a.decay or a.steps

    def rate(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        t = min(1.0, (step - a.warmup) / max(1, decay - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    losses, times = [], []
    model.train()
    for step in range(a.steps):
        t = common.now()
        for group in optimizer.param_groups:
            group['lr'] = rate(step)
        for micro in range(a.accumulate):
            x, y = batch(data, generator)
            quiet = net.no_sync() if dist.world > 1 and micro < a.accumulate - 1 else contextlib.nullcontext()
            with quiet:
                loss = loss_of(x, y)
                scaler.scale(loss / a.accumulate).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())  # waits for the step
        times.append(common.now() - t)
        if dist.rank == 0 and (step % 50 == 0 or step == a.steps - 1):
            print('step %4d  loss %.4f  %.3f s' % (step, losses[-1], times[-1]), flush=True)

    model.eval()
    g = torch.Generator().manual_seed(a.seed)  # the same validation windows in every run and process
    with torch.no_grad():
        validation = sum(loss_of(*batch(val, g)).item() for _ in range(a.evaluate)) / max(1, a.evaluate)

    saved = {}
    if a.save and dist.rank == 0:
        t = common.synchronized()
        state = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
        saved['to_host'] = common.now() - t
        t = common.now()
        torch.save(state, a.save)
        saved['write'] = common.now() - t
        saved['bytes'] = sum(v.numel() * v.element_size() for v in state.values())

    timed = times[a.skip:] or times
    step_time = common.summary(timed)['median']
    tokens = a.batch * a.seq * a.accumulate * dist.world
    ranks = dist.gather({'node': common.describe('')['node'], 'step': step_time, 'losses': losses})
    record = common.describe(a.label)
    record.update({
        'program': 'train', 'size': a.size, 'parameters': parameters(model), 'world': dist.world,
        'backend': dist.backend, 'batch': a.batch, 'seq': a.seq, 'accumulate': a.accumulate, 'steps': a.steps,
        'skip': a.skip, 'startup': startup, 'build': build, 'step': common.summary(timed),
        'tokens_per_step': tokens, 'tokens_per_second': tokens / step_time,
        'slowest_rank_step': max(r['step'] for r in ranks), 'losses': losses, 'validation_loss': validation,
        'peak_memory': torch.cuda.max_memory_allocated() if cuda else 0, 'save': saved,
        'ranks': [{'node': r['node'], 'step': r['step'], 'digest': common.digest(r['losses'])} for r in ranks],
        'wall': common.now() - common.START,
    })
    if dist.rank == 0:
        common.save(record, a.out)
    dist.close()


if __name__ == '__main__':
    main()
