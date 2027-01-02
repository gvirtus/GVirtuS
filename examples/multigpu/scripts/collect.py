#!/usr/bin/env python3
"""Medians of the measures, compared with the native execution, and a check that every result is the native one.

    collect.py RESULTS [OUTPUT.csv]

RESULTS is the directory where bench.sh writes. Prints a table in Markdown for each experiment. The medians are written to
OUTPUT.csv, which charts.py draws. The exit code is 1 if a program failed, or computed something else."""
import csv
import os
import sys
from collections import defaultdict
from statistics import median


def rows(name):
    path = os.path.join(sys.argv[1], name + '.csv')
    return [row for row in csv.reader(open(path)) if row] if os.path.exists(path) else []


def label(path, mode, style):
    return 'native' + (' ' + mode if mode in ('first', 'byhand') else '') if path == 'native' else f'{path} {mode}'


bad, summary = [], []
digests = defaultdict(set)


def table(title, first, lines, columns, cell):
    print(f'\n### {title}\n\n| {first} | ' + ' | '.join(columns) + ' |\n| --- |' + ' ---: |' * len(columns))
    for line in lines:
        print(f'| {line} | ' + ' | '.join(cell(line, column) for column in columns) + ' |')


def distinct(values):
    return list(dict.fromkeys(values))


def add(experiment, what, column, gpus, values, unit):
    summary.append([experiment, what, column, gpus, len(values), f'{median(values):.4f}', f'{min(values):.4f}', f'{max(values):.4f}', unit])


# ------------------------------------------------------------------------------- copies
data = defaultdict(list)
for row in rows('copies'):
    path, mode, style, gpus = row[:4]
    if row[5] == 'failed':
        bad.append(row)
        continue
    data[row[5], f'{label(path, mode, style)}, {gpus} GPU{"s" if gpus != "1" else ""}' + (', MPI' if style == 'mpi' else '')].append((float(row[9]), row[10], gpus))
for (metric, column), values in data.items():
    add('copies', metric, column, values[0][2], [v[0] for v in values], values[0][1])
if data:
    metrics, columns = distinct(k[0] for k in data), distinct(k[1] for k in data)
    table('Copies', 'path', columns, metrics, lambda c, m: '%.4g %s' % (median(v[0] for v in data[m, c]), data[m, c][0][1]) if (m, c) in data else '-')

# ------------------------------------------------------------------------------- programs
for experiment in ('single', 'all', 'mpi'):
    times = defaultdict(list)
    for row in rows(experiment):
        path, mode, style, gpus = row[:4]
        if row[5] == 'failed':
            bad.append([experiment] + row)
            continue
        program, size, steps, seconds, number, digest = row[5], row[8], row[9], float(row[10]), row[11], row[12]
        digests[program, size, steps].add((number, digest))
        times[f'{program} {size} x {steps}', label(path, mode, style), int(gpus)].append(seconds)
    for (what, column, gpus), values in times.items():
        add(experiment, what, column, gpus, values, 's')
    for what in distinct(k[0] for k in times):
        columns = distinct(k[1] for k in times if k[0] == what)
        counts = sorted({k[2] for k in times if k[0] == what})

        def cell(gpus, column):
            if (what, column, gpus) not in times:
                return '-'
            value, native = median(times[what, column, gpus]), times.get((what, 'native', gpus))
            return f'{value:.3f}' + (f' ({100 * (value / median(native) - 1):+.1f}%)' if native and column != 'native' else '')
        table(f'{experiment}: {what}, seconds', 'GPUs', counts, columns, cell)

# ------------------------------------------------------------------------------- throughput
times = defaultdict(list)
for row in rows('throughput'):
    path, mode, style, jobs = row[:4]
    if row[5] == 'failed' or row[8] != '0' or ' ' in row[7] or not row[7]:
        bad.append(['throughput'] + row)
        continue
    times[int(jobs), label(path, mode, style)].append(float(row[6]))
    digests['throughput of', row[5], ''].add(row[7])
for (jobs, column), values in times.items():
    add('throughput', 'programs', column, jobs, values, 's')
if times:
    table('Independent programs started together, seconds to the end of the last', 'programs', sorted({k[0] for k in times}),
          distinct(k[1] for k in times), lambda j, c: f'{median(times[j, c]):.2f}' if (j, c) in times else '-')

# ------------------------------------------------------------------------------- correctness
print()
for what, found in digests.items():
    print(f'{" ".join(what).strip()}: ' + ('one result in every run' if len(found) == 1 else f'{len(found)} DIFFERENT RESULTS: {found}'))
    if len(found) != 1:
        bad.append(what)
for row in bad:
    print('FAILED', *row)
if len(sys.argv) > 2:
    with open(sys.argv[2], 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([['experiment', 'what', 'path', 'gpus', 'runs', 'median', 'min', 'max', 'unit']] + summary)
sys.exit(bool(bad))
