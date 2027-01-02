#!/usr/bin/env python3
"""PyTorch programs whose results must not depend on where the GPU is.

Run it natively and through GVirtuS on the same GPU, then compare:

    python3 pytorch_programs.py --save native.json
    gvirtus-run python3 pytorch_programs.py --compare native.json

Every program is seeded. Results are compared exactly, or with the tolerance the
program declares when it uses operations that are not deterministic by design.
"""
import argparse
import json
import sys
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

PROGRAMS = {}


def program(tolerance=0.0):
    def register(f):
        PROGRAMS[f.__name__] = (f, tolerance)
        return f
    return register


def digest(*tensors):
    """A few numbers that depend on every element."""
    out = []
    for t in tensors:
        t = t.detach().to('cpu')
        t = (torch.view_as_real(t) if t.is_complex() else t).double()
        w = torch.arange(1, t.numel() + 1, dtype=torch.float64).remainder(97) + 1
        out += [t.sum().item(), (t.flatten() * w).sum().item()]
    return out


@program()
def tensors():
    a = torch.arange(1 << 20, device='cuda', dtype=torch.float32).reshape(1024, 1024) / 1e6
    b = (a @ a.T).softmax(-1)
    c = torch.randn(1000, 1000, device='cuda').sort(dim=1).values.cumsum(0)
    d = torch.randperm(100000, device='cuda')[:10]
    return digest(b, c, d, a.half() * 2, a[::7, ::5].contiguous(), torch.topk(a.flatten(), 5).values)


@program()
def transfers():
    x = torch.randn(3, 1 << 20)
    p = x.pin_memory()
    y = p.to('cuda', non_blocking=True)
    z = torch.empty_like(p).pin_memory()
    z.copy_(y * 2, non_blocking=True)
    torch.cuda.synchronize()
    assert torch.equal(z, x * 2)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        w = y.sum(dim=1)
    torch.cuda.current_stream().wait_stream(s)
    return digest(z, w)


@program(1e-4)
def linear_algebra():
    a = torch.randn(200, 200, device='cuda', dtype=torch.float64)
    spd = a @ a.T + 200 * torch.eye(200, device='cuda', dtype=torch.float64)
    l = torch.linalg.cholesky(spd)
    x = torch.linalg.solve(a, torch.ones(200, 1, device='cuda', dtype=torch.float64))
    return digest(l, x, torch.linalg.svdvals(a), torch.linalg.eigvalsh(spd), torch.linalg.det(a / 10), torch.linalg.qr(a)[1].abs())


@program(1e-5)
def fourier():
    x = torch.randn(16, 256, 256, device='cuda')
    f = torch.fft.rfft2(x)
    y = torch.fft.irfft2(f)
    assert torch.allclose(x, y, atol=1e-5)
    return digest(f, torch.fft.fft(x[0].to(torch.complex64), dim=0))


@program(1e-5)
def sparse():
    i = torch.randint(0, 1000, (2, 5000), device='cuda')
    m = torch.sparse_coo_tensor(i, torch.randn(5000, device='cuda'), (1000, 1000)).coalesce()
    d = torch.randn(1000, 32, device='cuda')
    return digest(torch.sparse.mm(m, d), m.to_sparse_csr() @ d)


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.g = nn.Sequential(nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10))

    def forward(self, x):
        return self.g(self.f(x))


class Digits(torch.utils.data.Dataset):
    """Synthetic digits: the class is the position of a bright square."""

    def __len__(self):
        return 2048

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        x, y = torch.rand(1, 28, 28, generator=g) * 0.5, i % 10
        r, c = divmod(y, 4)
        x[0, 2 + 8 * r:8 + 8 * r, 1 + 7 * c:6 + 7 * c] += 1
        return x, y


@program(1e-3)
def train_convnet():
    loader = torch.utils.data.DataLoader(Digits(), batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
    model = ConvNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    losses = []
    for _ in range(3):
        for x, y in loader:
            loss = F.cross_entropy(model(x.cuda(non_blocking=True)), y.cuda(non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        hits = sum((model(x.cuda()).argmax(1).cpu() == y).sum().item() for x, y in loader)
    assert hits / 2048 > 0.98, hits
    return losses[:5] + [hits]


@program(1e-3)
def transformer_mixed_precision():
    layer = nn.TransformerEncoderLayer(128, 4, 256, batch_first=True, dropout=0)
    model = nn.Sequential(nn.Embedding(100, 128), nn.TransformerEncoder(layer, 2), nn.Linear(128, 100)).cuda()
    optimizer = torch.optim.SGD(model.parameters(), 0.1)
    scaler = torch.amp.GradScaler('cuda')
    tokens = torch.randint(0, 100, (16, 33), device='cuda')
    losses = []
    for _ in range(20):
        with torch.autocast('cuda', dtype=torch.float16):
            loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    return losses


@program(1e-3)
def recurrent():
    model = nn.LSTM(32, 64, 2, batch_first=True).cuda()
    x = torch.randn(8, 20, 32, device='cuda', requires_grad=True)
    y, (h, c) = model(x)
    y.square().mean().backward()
    return digest(y, h, c, x.grad)


@program(1e-3)
def resnet_inference():
    import torchvision
    model = torchvision.models.resnet18(weights=None).cuda().eval()
    with torch.inference_mode():
        a = model(torch.randn(8, 3, 224, 224, device='cuda'))
        b = model.to(memory_format=torch.channels_last)(torch.randn(8, 3, 224, 224, device='cuda'))
    return digest(a, b)


@program(1e-3)
def compiled():
    model = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)).cuda()
    fast = torch.compile(model)
    x = torch.randn(256, 64, device='cuda')
    a, b = model(x), fast(x)
    assert torch.allclose(a, b, atol=1e-5)
    b.sum().backward()
    return digest(b, model[0].weight.grad)


@program()
def threads():
    import threading
    results = [None] * 4

    def work(i):
        x = torch.full((512, 512), float(i + 1), device='cuda')
        for _ in range(50):
            x = (x @ x).clamp(max=2.0) * 0.5
        results[i] = x.sum().item()

    pool = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in pool]
    [t.join() for t in pool]
    return results


@program()
def memory_and_errors():
    before = torch.cuda.memory_allocated()
    x = torch.empty(1 << 26, dtype=torch.uint8, device='cuda')
    assert torch.cuda.memory_allocated() - before == 1 << 26
    del x
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    assert 0 < free <= total
    try:
        torch.empty(1 << 46, dtype=torch.uint8, device='cuda')
        raise AssertionError('no error for an impossible allocation')
    except torch.OutOfMemoryError as e:
        # PyTorch looks for its own process among those on the GPU. In a container it may not be there.
        return [float('this process has' in str(e))]


def close(a, b, tolerance):
    return len(a) == len(b) and all(x == y or abs(x - y) <= tolerance * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def main():
    torch.set_num_threads(1)  # sums on the CPU depend on it in the last digit
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--save')
    p.add_argument('--compare')
    p.add_argument('--only', default='')
    a = p.parse_args()
    print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name())
    reference = json.load(open(a.compare)) if a.compare else {}
    results, failed = {}, 0
    for name, (f, tolerance) in PROGRAMS.items():
        if a.only and name not in a.only.split(','):
            continue
        torch.manual_seed(1234)
        start = time.perf_counter()
        try:
            value, verdict = f(), 'pass'
            torch.cuda.synchronize()
            if name in reference and not close(value, reference[name]['value'], tolerance):
                verdict = 'DIFFERS: %s instead of %s' % (value[:4], reference[name]['value'][:4])
        except Exception as e:
            value, verdict = [], 'FAIL: ' + repr(e)[:300]
            traceback.print_exc(limit=-3)
        seconds = time.perf_counter() - start
        failed += verdict != 'pass'
        results[name] = {'value': value, 'seconds': seconds, 'verdict': verdict}
        print('%-28s %7.2f s  %7s  %s' % (name, seconds, '%.2f s' % reference[name]['seconds'] if name in reference else '', verdict), flush=True)
    if a.save:
        json.dump(results, open(a.save, 'w'), indent=1)
    print('%d of %d programs pass' % (len(results) - failed, len(results)))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
