#!/usr/bin/env python3
"""The features of results/features.csv, one for each line, and a column for each path and way to expose the GPUs.

    compare.py features.csv

The table is in Markdown. "ok" means that the result is that of the native execution, not only that the program ended. The exit code is 1 if a feature
that works natively fails or gives something else."""
import csv
import sys
from collections import OrderedDict

results, columns = OrderedDict(), []
for path, mode, style, gpus, _, name, status, value in (row[:8] for row in csv.reader(open(sys.argv[1]))):
    column = 'native' if path == 'native' else f'{path} {mode}'
    if column not in columns:
        columns.append(column)
    results.setdefault((style, name), {}).setdefault(column, set()).add((status, value))

bad, table = 0, []
for (style, name), row in results.items():
    native = row.get('native', set())
    line = [name + (' (MPI)' if style == 'mpi' else '')]
    for column in columns:
        got = row.get(column)
        if not got:
            text = '-'
        elif len(got) > 1 or any(status not in ('ok', 'skipped') for status, _ in got):
            text = ' / '.join(sorted(f'{status}: {value}' for status, value in got))
            bad += 1
        elif got == {('skipped', '')}:
            text = 'not offered'
        else:
            text = 'ok' if got == native else 'DIFFERENT'
            bad += text != 'ok'
        line.append(text)
    table.append(line)
table.insert(0, ['feature'] + columns)
widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
for number, line in enumerate(table):
    print('| ' + ' | '.join(text.ljust(width) for text, width in zip(line, widths)) + ' |')
    if number == 0:
        print('|' + '|'.join('-' * (width + 2) for width in widths) + '|')
sys.exit(bad > 0)
