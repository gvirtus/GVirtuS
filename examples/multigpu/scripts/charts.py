#!/usr/bin/env python3
"""Draws the figures of this example from data/summary.csv, which collect.py writes, with the style of the documentation."""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'docs', 'figures'))
sys.dont_write_bytecode = True
import diagrams  # noqa: E402
from charts import AQUA, BLUE, GRID, MAGENTA, ORANGE, SOFT, SURFACE, Chart, grouped  # noqa: E402
from diagrams import INK  # noqa: E402

DATA = os.path.join(HERE, '..', 'data')
diagrams.HERE = os.path.join(HERE, '..', 'figures')
os.makedirs(diagrams.HERE, exist_ok=True)


def read(name):
    path = os.path.join(DATA, name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def speedup(name, title, rows, lines, most):
    """One panel for each program: how many times faster than natively on one GPU. `lines`: experiment, path, name, color."""
    d = Chart(1000, 440, title)
    d.text(16, 24, title, 15, INK, bold=True)
    d.legend(16, 48, [(n, c) for _, _, n, c in lines] + [('Ideal', GRID)], line=True)
    top, bottom, step = 96, 380, max(1, most // 8)
    for x0, program in ((50, 'jacobi'), (550, 'nbody')):
        mine = [r for r in rows if r['what'].startswith(program)]
        one = [r for r in mine if r['path'] == 'native' and r['gpus'] == '1']
        if not one:
            continue
        base = float(one[0]['median'])
        x_of = lambda g: x0 + 10 + (g - 1) / (most - 1) * 400
        y_of = lambda s: bottom - s / most * (bottom - top)
        d.text(x0, 80, one[0]['what'] + ', times as fast as one native GPU', 12, SOFT)
        for v in range(0, most + 1, step):
            d.body.append('<path d="M%g %g h420" stroke="%s" stroke-width="1"/>' % (x0, y_of(v), GRID))
            d.text(x0 - 8, y_of(v) + 4, str(v), 11, SOFT, 'end')
        d.body.append('<path d="M%g %g L%g %g" stroke="#b5b5b5" stroke-dasharray="5 4"/>' % (x_of(1), y_of(1), x_of(most), y_of(most)))
        for g in sorted({int(r['gpus']) for r in mine}):
            d.text(x_of(g), bottom + 18, str(g), 11, SOFT, 'middle')
        for experiment, path, _, color in lines:
            points = sorted((int(r['gpus']), base / float(r['median'])) for r in mine
                            if r['experiment'] == experiment and r['path'] == path)
            if not points:
                continue
            d.body.append('<path d="M%s" fill="none" stroke="%s" stroke-width="2"/>' % (
                ' L'.join('%.1f %.1f' % (x_of(g), y_of(s)) for g, s in points), color))
            for g, s in points:
                d.body.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (
                    x_of(g), y_of(s), color, SURFACE))
        d.text(x0 + 210, bottom + 38, 'GPUs', 11, SOFT, 'middle')
    d.save(name)


rows = read('summary.csv')
lines = [('mpi', 'native', 'Native, MPI', BLUE), ('mpi', 'ib each', 'InfiniBand, MPI', AQUA),
         ('all', 'ib all', 'InfiniBand, one process', ORANGE), ('all', 'eth all', 'Ethernet, one process', MAGENTA)]
speedup('scaling.svg', 'GPUs of three machines, from nodes without one', rows, lines, max(int(r['gpus']) for r in rows if r['experiment'] == 'all'))

times = {(r['path'], int(r['gpus'])): float(r['median']) for r in rows if r['experiment'] == 'throughput'}
jobs = sorted({j for _, j in times})
series = [('native first', 'Native, nobody chooses', BLUE), ('native byhand', 'Native, a GPU given by hand to each', ORANGE),
          ('ib bond', 'Bond of one machine', AQUA), ('ib pool', 'Bond of three machines', MAGENTA)]
top = max(times.values())
tick = next(t for t in (1, 2, 5, 10, 20) if top / t <= 8)
grouped('throughput.svg', 'Independent programs started together: time to the end of the last', [f'{j} program' + 's' * (j > 1) for j in jobs],
        [(n, c) for _, n, c in series], [[times.get((p, j)) for p, _, _ in series] for j in jobs], 'seconds',
        range(0, int(top // tick + 2) * tick, tick), '%.1f', left=120)

extreme = read('extreme.csv')
if extreme:
    speedup('extreme.svg', 'One program on the head node, with GPUs of other machines', extreme,
            [('mpi', 'native', 'Native, MPI', BLUE), ('all', 'ib all', 'InfiniBand, one process', ORANGE)],
            max(int(r['gpus']) for r in extreme if r['experiment'] == 'all'))
