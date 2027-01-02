#!/usr/bin/env python3
"""Summarizes the results of evaluate.sh.

    collect.py DIRECTORY [--logs WORK]   # DIRECTORY has the files cudasw.csv, lammps.csv, ...

Writes summary.csv: for each experiment, case and path, the median of the time, its least and greatest value, and the
overhead: median over that of native execution, less one. Fails if a result is not that of native execution; for GROMACS
and AutoDock-GPU, whose native runs differ from each other, if the energies are too far from the native ones. With --logs it also writes
phases.csv, from what CUDASW++, LAMMPS and GROMACS print about themselves.
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict
from statistics import median

FIELDS = ['case', 'path', 'round', 'seconds', 'digest', 'host_joules', 'gpu_joules', 'gpu_seconds']
# What the programs say about their own phases. LAMMPS: as its GPU package adds them up.
PHASES = {'cudasw': [('transfer', r'transfer DB to GPUs\): ([\d.e-]+)s'), ('computation', r'Scan time: ([\d.e-]+) s')],
          'lammps': [('transfer', r'Data Transfer: +([\d.]+) s'), ('computation', r'Force calc: +([\d.]+) s'),
                     ('neighbors', r'Neighbor build: +([\d.]+) s'), ('loop', r'Loop time of ([\d.]+)')],
          'gromacs': [('step_ms', r'Performance: +[\d.]+ +[\d.]+ +([\d.]+)')]}
# GROMACS: what evaluate.sh takes from its log, and how far it may be from the median of the native runs, as a part of it.
# Threads add in any order, so that the first step differs in the last digits and the atoms take other ways afterwards: of the
# rest of the run only averages can be compared. That of the pressure changes too much to say anything. The first pressure is
# a small difference of large terms, and its limit is in bar: five standard deviations of 20 native starts, see
# data/gromacs-starts.csv.
ENERGIES = [('first potential energy', 2e-5, 0), ('first conserved energy', 2e-5, 0), ('first temperature', 2e-5, 0),
            ('first pressure', 0, 0.07), ('potential energy', 1e-3, 0), ('conserved energy', 1e-4, 0), ('temperature', 2e-3, 0)]
# AutoDock-GPU as its authors build it: also there the threads add in any order. The limits are five standard deviations of 10
# native runs, see data/autodock-native.csv, in kcal/mol; for the best energies, printed with two digits, at least 0.05.
DOCKINGS = {'3ce3-long': [('best energy', 0, 0.05), ('average energy', 0, 0.021)],
            'screen': [('best energy of 1stp', 0, 0.074), ('average energy of 1stp', 0, 0.037),
                       ('best energy of 3ce3', 0, 0.05), ('average energy of 3ce3', 0, 0.007)]}
# Quantities compared within a limit: a part of the native value, or an absolute one. All other results must be equal.
LIMITS = {('gromacs', case): ENERGIES for case in ('adh-gpu', 'adh-cpu', 'water-gpu', 'water-cpu')}
LIMITS.update({('autodock', case): limits for case, limits in DOCKINGS.items()})


def write(path, header, rows):
    with open(path, 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([header] + rows)
    print('%s: %d rows' % (path, len(rows)))


def far(result, native, limits):
    """The quantities of a run that are too far from the median of the native ones."""
    native = [[float(v) for v in r['digest'].split()] for r in native if r['digest'] != 'failed']
    if result == 'failed' or not native:
        return ['failed, or no native run']
    return ['%s %s, native %g' % (name, found, value) for (name, part, least), found, value in
            zip(limits, result.split(), map(median, zip(*native))) if not abs(float(found) - value) <= part * abs(value) + least]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directory')
    parser.add_argument('--logs')
    args = parser.parse_args()
    rows, wrong = [], 0
    for experiment in ('cudasw', 'lammps', 'blast', 'mcx', 'gromacs', 'autodock', 'wacomm', 'hashcat', 'shared', 'idle'):
        path = os.path.join(args.directory, experiment + '.csv')
        if not os.path.exists(path):
            continue
        runs = defaultdict(list)
        with open(path) as f:
            for row in csv.DictReader(f, FIELDS):
                runs[row['case'], row['path']].append(row)
        for (case, where), group in runs.items():
            native = runs.get((case, 'native'), [])
            expected = {r['digest'] for r in native or group}
            different = [r for r in group if r['digest'] not in expected or r['digest'] == 'failed']
            found = sorted({r['digest'] for r in group} | expected) if len(expected) != 1 or different else []
            if (experiment, case) in LIMITS:
                found = [f for r in group for f in far(r['digest'], native, LIMITS[experiment, case])]
            if found:
                print('%s %s %s: results differ: %s' % (experiment, case, where, found))
                wrong += 1
            seconds = [float(r['seconds']) for r in group]
            overhead = 100 * (median(seconds) / median(float(r['seconds']) for r in native) - 1) if native else None
            joules = ['%.0f' % median(float(r[field]) for r in group) for field in ('host_joules', 'gpu_joules')]
            rows.append([experiment, case, where, len(group)] + ['%.3f' % f(seconds) for f in (median, min, max)] +
                        ['' if overhead is None else '%.1f' % overhead] + joules)
    write(os.path.join(args.directory, 'summary.csv'),
          ['experiment', 'case', 'path', 'runs', 'median_s', 'least_s', 'greatest_s', 'overhead_percent', 'host_J',
           'gpu_J'], rows)
    if args.logs:
        found = defaultdict(list)
        for experiment, phases in PHASES.items():
            for log in glob.glob(os.path.join(args.logs, experiment + '.*.log')):
                _, case, where = os.path.basename(log).split('.')[:3]
                with open(log, errors='replace') as f:
                    text = f.read()
                for name, pattern in phases:
                    values = [float(v) for v in re.findall(pattern, text)]
                    if values:
                        found[experiment, case, where, name].append(sum(values))
        write(os.path.join(args.directory, 'phases.csv'), ['experiment', 'case', 'path', 'phase', 'median_s'],
              [list(k) + ['%.4f' % median(v)] for k, v in sorted(found.items())])
    sys.exit(wrong > 0)


if __name__ == '__main__':
    main()
