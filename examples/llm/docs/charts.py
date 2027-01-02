#!/usr/bin/env python3
"""Draws the charts of the LLM example from the tables in ../data, in the style of docs/figures.

    python3 charts.py       # writes figures/*.svg
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'docs', 'figures'))
import charts as C  # noqa: E402
import diagrams  # noqa: E402

diagrams.HERE = os.path.join(HERE, 'figures')  # where Drawing.save writes
os.makedirs(diagrams.HERE, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = C.BLUE, C.ORANGE, C.AQUA, C.YELLOW, C.MAGENTA
GREY = '#9a9a9a'


def read(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def ticks(top, count=6):
    """Round steps up to at least top."""
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000):
        if step * count >= top:
            return [round(step * i, 3) for i in range(int(top / step) + 2)]
    return [0, top]


def training():
    rows = read('training.csv')
    if not rows:
        return
    names = [r['name'] for r in rows]
    values = [[float(r['tokens_per_s'])] for r in rows]
    top = max(v[0] for v in values)
    C.grouped('training.svg', 'Training, tokens per second, one Tesla V100 (higher is better)', names,
              [('Tokens per second', BLUE)], values, 'tokens/s', ticks(top * 1.05), '%.0f', left=230)


def inference():
    rows = read('inference.csv')
    if not rows:
        return
    paths = []
    for r in rows:
        if r['name'] not in paths:
            paths.append(r['name'])
    for batch in sorted({int(r['batch']) for r in rows}):
        get = {(r['name'], r['mode']): float(r['token_ms']) for r in rows if int(r['batch']) == batch}
        values = [[get.get((p, 'eager')), get.get((p, 'graph'))] for p in paths]
        top = max(v for row in values for v in row if v is not None)
        C.grouped('token-batch%d.svg' % batch, 'Time of a token, batch of %d (lower is better)' % batch, paths,
                  [('Eager', ORANGE), ('CUDA graph', BLUE)], values, 'milliseconds', ticks(top * 1.05), '%.2f',
                  left=230)
    get = {(r['name'], int(r['batch'])): float(r['tokens_per_s']) for r in rows if r['mode'] == 'graph'}
    batches = sorted({int(r['batch']) for r in rows})
    values = [[get.get((p, b)) for b in batches] for p in paths]
    top = max(v for row in values for v in row if v is not None)
    C.grouped('throughput.svg', 'Generation with CUDA graphs, tokens per second (higher is better)', paths,
              [('Batch %d' % b, c) for b, c in zip(batches, (AQUA, BLUE, ORANGE))], values, 'tokens/s',
              ticks(top * 1.05), '%.0f', left=230)


def loading():
    rows = read('loading.csv')
    if not rows:
        return
    values = [[float(r['copy_gbps'])] for r in rows]
    C.grouped('loading.svg', 'Copy of the weights to the GPU, 1.94 GB (higher is better)', [r['name'] for r in rows],
              [('GB/s', AQUA)], values, 'GB/s', ticks(max(v[0] for v in values) * 1.05), '%.2f', left=230)


def distributed():
    rows = read('distributed.csv')
    if not rows:
        return
    colors = {'native-nccl': BLUE, 'native-gloo': AQUA, 'gvirtus-gloo': ORANGE}
    names = {'native-nccl': 'Native, NCCL', 'native-gloo': 'Native, Gloo', 'gvirtus-gloo': 'GVirtuS, Gloo'}
    train = [r for r in rows if r['program'] == 'train']
    if train:
        worlds = sorted({int(r['world']) for r in train})
        kinds = [k for k in colors if any(r['kind'] == k for r in train)]
        get = {(r['kind'], int(r['world'])): float(r['tokens_per_s']) for r in train}
        values = [[get.get((k, w)) for k in kinds] for w in worlds]
        top = max(v for row in values for v in row if v is not None)
        C.grouped('distributed-training.svg', 'Distributed training, tokens per second (higher is better)',
                  ['%d GPU%s' % (w, 's' if w > 1 else '') for w in worlds], [(names[k], colors[k]) for k in kinds],
                  values, 'tokens/s', ticks(top * 1.05), '%.0f', left=110)
    gen = [r for r in rows if r['program'] == 'generate' and r['mode'] == 'graph']
    if gen:
        batch = max(int(r['batch']) for r in gen)
        gen = [r for r in gen if int(r['batch']) == batch]
        worlds = sorted({int(r['world']) for r in gen})
        kinds = [k for k in colors if any(r['kind'] == k for r in gen)]
        get = {(r['kind'], int(r['world'])): float(r['tokens_per_s']) for r in gen}
        values = [[get.get((k, w)) for k in kinds] for w in worlds]
        top = max(v for row in values for v in row if v is not None)
        C.grouped('distributed-inference.svg', 'Data-parallel generation, CUDA graphs, batch of %d per GPU, '
                  'tokens per second' % batch, ['%d GPU%s' % (w, 's' if w > 1 else '') for w in worlds],
                  [(names[k], colors[k]) for k in kinds], values, 'tokens/s', ticks(top * 1.05), '%.0f', left=110)


def loss():
    rows = read('loss.csv')
    if not rows:
        return
    labels = {'native': ('Native', BLUE), 'native-again': ('Native, again', AQUA),
              'long': ('GVirtuS, InfiniBand, RDMA', ORANGE)}
    series = [k for k in labels if k in rows[0]] + [k for k in rows[0] if k != 'step' and k not in labels]
    steps = [int(r['step']) for r in rows]
    d = C.Chart(1000, 430, 'Training loss, native and through GVirtuS')
    d.text(16, 24, 'Training loss, the same run natively and through GVirtuS', 15, C.INK, bold=True)
    d.legend(16, 48, [labels.get(s, (s, GREY)) for s in series], line=True)
    left, right, top, bottom = 70, 970, 80, 380
    high = max(float(r[s]) for r in rows for s in series)
    high = ticks(high)[-1]
    x_of = lambda i: left + (i - steps[0]) / max(1, steps[-1] - steps[0]) * (right - left)
    y_of = lambda v: bottom - v / high * (bottom - top)
    for t in ticks(high)[:-1] + [high]:
        d.body.append('<path d="M%g %g H%g" stroke="%s" stroke-width="1"/>' % (left, y_of(t), right, C.GRID))
        d.text(left - 8, y_of(t) + 4, '%g' % t, 11, C.SOFT, 'end')
    for t in ticks(steps[-1], 6):
        if t <= steps[-1]:
            d.text(x_of(t), bottom + 18, '%g' % t, 11, C.SOFT, 'middle')
    d.text((left + right) / 2, bottom + 38, 'step', 11, C.SOFT, 'middle')
    d.text(left - 50, top - 10, 'nats per byte', 11, C.SOFT)
    for s, width in zip(series, (4, 2.5, 1.2, 1.2)):
        points = ' L'.join('%.1f %.1f' % (x_of(i), y_of(float(r[s]))) for i, r in zip(steps, rows))
        d.body.append('<path d="M%s" fill="none" stroke="%s" stroke-width="%g" stroke-linejoin="round"/>' % (
            points, labels.get(s, (s, GREY))[1], width))
    d.save('loss.svg')


def main():
    training()
    inference()
    loading()
    distributed()
    loss()


if __name__ == '__main__':
    main()
