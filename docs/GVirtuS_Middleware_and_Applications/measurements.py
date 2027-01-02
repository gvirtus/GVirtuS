#!/usr/bin/env python3
"""The numbers of the paper, from the measurements of the repository: no number of a chart or a table is written by hand.

    measurements.py DIRECTORY    # writes numbers.tex (macros) and the .dat files of the charts

It reads the data of examples/ and docs/data. If a measurement that the paper needs is missing, it fails.
"""
import csv
import os
import sys
from collections import defaultdict
from statistics import median

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
APPLICATIONS = 'examples/applications/data/'
RUN = ['case', 'path', 'round', 'seconds', 'digest', 'host', 'gpu', 'gpus']
PATHS = ['native', 'fdr', 'ipoib', 'eth']  # fdr: RDMA on InfiniBand FDR; ipoib: TCP/IP on the same adapters
WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
QUERIES = [144, 189, 222, 375, 464, 567, 657, 729, 850, 1000, 1500, 2005, 2504, 3005, 3564, 4061, 4548, 4743, 5147, 5478]


def table(path, fields=None):
    with open(os.path.join(ROOT, path), newline='') as f:
        return list(csv.DictReader(f, fields))


def runs(name):
    groups = defaultdict(list)
    for r in table(APPLICATIONS + name + '.csv', RUN):
        groups[r['case'], r['path']].append(r)
    return groups


def seconds(group, field='seconds'):
    return median(float(r[field]) for r in group)


def signed(value, digits=1):
    text = '%.*f' % (digits, value)
    return text[1:] if text.strip('-0.') == '' and text[0] == '-' else text.replace('-', '$-$')


def over(value, native):
    return 100 * (value / native - 1)


def thousands(n):
    return '{:,}'.format(n).replace(',', '\\,')


class Paper:
    def __init__(self, out):
        self.out, self.macros = out, {}

    def macro(self, name, value):
        assert name.isalpha() and name not in self.macros, name
        self.macros[name] = str(value)

    def data(self, name, header, rows, separator=' '):
        with open(os.path.join(self.out, name + '.dat'), 'w') as f:
            f.writelines(separator.join(str(v) for v in row) + '\n' for row in [header] + rows)

    def finish(self):
        with open(os.path.join(self.out, 'numbers.tex'), 'w') as f:
            f.write('% Written by measurements.py: do not edit.\n')
            f.writelines('\\newcommand{\\%s}{%s}\n' % m for m in self.macros.items())


def queries(paper, name, groups, cases, label):
    """A program with many queries: a line of the chart for each, and the sum of their medians."""
    rows = []
    for i, c in enumerate(cases):
        t = [seconds(groups[c, p]) for p in PATHS]
        rows.append([i, label(c)] + ['%.3f' % v for v in t] + ['%.1f' % over(v, t[0]) for v in t[1:]])
    paper.data(name, ['i', 'label'] + PATHS + ['o' + p for p in PATHS[1:]], rows)
    return {p: sum(seconds(groups[c, p]) for c in cases) for p in PATHS}


def applications(paper):
    data = {n: runs(n) for n in ('cudasw', 'blast', 'lammps', 'mcx', 'gromacs', 'autodock', 'wacomm', 'hashcat', 'shared')}
    total = {'cudasw': queries(paper, 'cudasw', data['cudasw'], [str(i) for i in range(20)], lambda c: QUERIES[int(c)]),
             'blast': queries(paper, 'blast', data['blast'], ['2'] + [str(i) for i in range(100, 1500, 100)], str)}
    for name, t in total.items():
        for p in PATHS[1:]:
            paper.macro(name + 'all' + p, signed(over(t[p], t['native'])))

    def case(name, c):
        return {p: seconds(data[name][c, p]) for p in PATHS}

    listed = [('CUDASW++, 20 queries', '', total['cudasw']), ('GPU-BLAST, 15 queries', '', total['blast']),
              ('LAMMPS', 'in.eam', case('lammps', 'eam')), ('LAMMPS', 'in.lj', case('lammps', 'lj')),
              ('MCX', 'cube60', case('mcx', 'cube60')), ('MCX', 'skinvessel', case('mcx', 'skinvessel')),
              ('MCX', 'spherebox', case('mcx', 'spherebox')),
              ('GROMACS', 'adh-gpu', case('gromacs', 'adh-gpu')), ('GROMACS', 'adh-cpu', case('gromacs', 'adh-cpu')),
              ('GROMACS', 'water-gpu', case('gromacs', 'water-gpu')), ('GROMACS', 'water-cpu', case('gromacs', 'water-cpu')),
              ('AutoDock-GPU', '1stp-exact', case('autodock', '1stp-exact')),
              ('AutoDock-GPU', '3ce3-exact', case('autodock', '3ce3-exact')),
              ('AutoDock-GPU', '3ce3-long', case('autodock', '3ce3-long')),
              ('AutoDock-GPU', 'screen', case('autodock', 'screen')),
              ('WaComM++', '10000', case('wacomm', '10000')), ('WaComM++', '1000000', case('wacomm', '1000000')),
              ('hashcat', 'md5', case('hashcat', 'md5')), ('hashcat', 'sha256', case('hashcat', 'sha256')),
              ('hashcat', 'sha512crypt', case('hashcat', 'sha512crypt'))]
    lines, chart = [], []
    for i, (program, c, t) in enumerate(listed):
        size = {'10000': '10\\,000 particles', '1000000': '1\\,000\\,000 particles'}.get(c)
        name = program if not c else '%s, %s' % (program, size) if size else '%s \\texttt{%s}' % (program, c)
        lines.append(' & '.join([name, '%.2f' % t['native']] + ['%.2f & %s' % (t[p], signed(over(t[p], t['native'])))
                                                              for p in PATHS[1:]]))
        chart.append([len(listed) - 1 - i, '{' + name.replace('\\,', '\\,') + '}', '%.3f' % over(t['fdr'], t['native']),
                      '%.3f' % over(t['ipoib'], t['native'])])
    paper.macro('applicationrows', '%\n' + '\\\\\n'.join(lines))
    paper.macro('applicationcases', len(listed))
    paper.data('applications', ['i', 'label', 'fdr', 'ipoib'], chart, ';')
    # Runs through GVirtuS: 'before' is an earlier version of it. The native ones are the reference.
    count = {p: sum(len(g) for d in data.values() for (_, path), g in d.items() if path == p) for p in PATHS + ['before']}
    paper.macro('remoteruns', thousands(sum(n for p, n in count.items() if p != 'native')))
    paper.macro('olderruns', count['before'])
    for c, short in (('md5', 'md'), ('sha256', 'sha'), ('sha512crypt', 'crypt')):
        t = case('hashcat', c)
        for p in ('fdr', 'ipoib', 'eth'):
            paper.macro('hashcat' + short + p, signed(over(t[p], t['native'])))

    rows = []
    for i, c in enumerate(['eam', 'lj']):
        t = case('lammps', c)
        rows.append([i, 'in.' + c] + ['%.3f' % t[p] for p in PATHS] + ['%.1f' % over(t[p], t['native']) for p in PATHS[1:]])
        for p in ('fdr', 'before'):
            paper.macro(c + p, signed(over(seconds(data['lammps'][c, p]), t['native'])))
    paper.data('lammps', ['i', 'label'] + PATHS + ['o' + p for p in PATHS[1:]], rows)

    rows = []
    for i, c in enumerate(['adh-gpu', 'adh-cpu', 'water-gpu', 'water-cpu']):
        native = seconds(data['gromacs'][c, 'native'])
        rows.append([i, c] + ['%.1f' % over(seconds(data['gromacs'][c, p]), native) for p in ('before', 'fdr', 'ipoib')])
        for p in ('fdr', 'eth'):
            paper.macro('gromacs' + c.replace('-', '') + p, signed(over(seconds(data['gromacs'][c, p]), native)))
    paper.data('gromacs', ['i', 'label', 'before', 'fdr', 'ipoib'], rows)
    for c in ('cube60', 'skinvessel', 'spherebox'):
        for p in ('before', 'fdr', 'eth'):
            paper.macro('mcx' + c.replace('60', '') + p,
                        signed(over(seconds(data['mcx'][c, p]), seconds(data['mcx'][c, 'native']))))

    phases = {(r['experiment'], r['case'], r['path'], r['phase']): float(r['median_s'])
              for r in table(APPLICATIONS + 'phases.csv')}
    paper.data('phases', ['i', 'label', 'comp', 'transfer', 'fdr', 'eth'],
               [[i, q] + ['%.4f' % phases['cudasw', str(i), p, x] for p, x in (
                   ('native', 'computation'), ('native', 'transfer'), ('fdr', 'transfer'), ('eth', 'transfer'))]
                for i, q in enumerate(QUERIES)])
    for p in ('native', 'fdr', 'eth'):
        paper.macro('swtransfer' + p, '%.0f' % (1000 * median(phases['cudasw', str(i), p, 'transfer'] for i in range(20))))
    for p in ('native', 'fdr'):
        paper.macro('ljtransfer' + p, '%.1f' % phases['lammps', 'lj', p, 'transfer'])
    for name, c in (('cudasw', '0'), ('blast', '2')):
        counts = {len(g) for g in data[name].values()}
        assert len(counts) == 1, name
        paper.macro('runs' + name, counts.pop())
    paper.macro('runsshared', len(data['shared']['1', 'fdr']))
    energy(paper, data)
    shared(paper, data['shared'])


def energy(paper, data):
    idle = [(float(r['host']) / float(r['seconds']), float(r['gpu']) / float(r['gpus'])) for r in runs('idle')['30', 'fdr']]
    paper.macro('idlehost', '%.0f' % median(x[0] for x in idle))
    paper.macro('idlegpu', '%.0f' % median(x[1] for x in idle))
    for name, groups, cases in (('sw', data['cudasw'], [str(k) for k in range(20)]), ('lj', data['lammps'], ['lj'])):
        for p in ('native', 'fdr'):
            s, host, gpu, gpus = (sum(seconds(groups[c, p], f) for c in cases) for f in ('seconds', 'host', 'gpu', 'gpus'))
            paper.macro(name + p + 'time', '%.1f' % s)
            paper.macro(name + p + 'hostw', '%.0f' % (host / s))
            paper.macro(name + p + 'hostj', '%.0f' % host)
            paper.macro(name + p + 'gpuw', '%.0f' % (gpu / gpus))
            paper.macro(name + p + 'gpuj', '%.0f' % gpu)
            if p == 'native':
                # The counter of the GPU is read before and after the run: how much longer that is, for each run, and the part
                # of the energy that it explains if the GPU does nothing in the meantime.
                paper.macro(name + 'window', '%.1f' % ((gpus - s) / len(cases)))
                paper.macro(name + 'excess', '%.0f' % (100 * float(paper.macros['idlegpu']) * (gpus - s) / (gpu - float(paper.macros['idlegpu']) * (gpus - s))))


def shared(paper, groups):
    one = {p: seconds(groups['1', p]) for p in ('native', 'fdr')}
    rows = []
    for i, n in enumerate((1, 2, 4)):
        t = {p: seconds(groups[str(n), p]) for p in one}
        rows.append([i, n] + ['%.2f' % v for v in (n * one['native'], t['native'], n * one['fdr'], t['fdr'])])
    paper.data('shared', ['i', 'label', 'seqnative', 'native', 'seqfdr', 'fdr'], rows)
    paper.macro('sharedfdrfour', '%.1f' % t['fdr'])
    paper.macro('sharedseqfdrfour', '%.1f' % (4 * one['fdr']))
    for p in one:
        paper.macro('sharedgain' + p + 'four', '%.1f' % (4 * one[p] / t[p]))


def copies(paper):
    bandwidth = defaultdict(list)
    for path, _, content, _, up, down, _ in csv.reader(open(os.path.join(ROOT, APPLICATIONS, 'bandwidth.csv'))):
        bandwidth[path, content].append((float(up), float(down)))
    shown = ['before', 'fdr', 'ipoib', 'eth', 'native']
    for d, name in enumerate(('up', 'down')):
        rows = []
        for i, (content, label) in enumerate((('lj-x.bin', 'positions'), ('lj-force.bin', 'forces'), ('random', 'random'))):
            v = {p: median(x[d] for x in bandwidth[p, content]) for p in shown}
            rows.append([i, label] + ['%.3f' % v[p] for p in shown])
            if label != 'forces':
                for p in ('before', 'fdr'):
                    paper.macro('copy' + name + label + p, '%.2f' % v[p])
        paper.data('copies-' + name, ['i', 'label'] + shown, rows)


def calls(paper):
    v100 = {(r['path'], r['metric'], int(r['size'])): float(r['value']) for r in table('docs/data/performance.csv')
            if r['system'] == 'Tesla V100, CUDA 12.8' and (r['path'] == 'native' or r['security'] == 'authenticate' and r['lanes'] == 'yes')}
    rows = []
    for path, name in (('native', 'Native'), ('TCP on the same machine', 'Same machine, TCP'), ('RDMA over InfiniBand', 'InfiniBand, RDMA'),
                       ('UCX over InfiniBand', 'InfiniBand, UCX'), ('TCP over InfiniBand', 'InfiniBand, TCP/IP'),
                       ('TCP over gigabit Ethernet', 'Gigabit Ethernet')):
        v = [v100[path, m, s] for m, s in (('query', 0), ('launch_sync', 0), ('launch_burst_1000', 0),
                                          ('h2d_pinned', 256 << 20), ('d2h_pinned', 256 << 20))]
        rows.append(' & '.join([name] + ['%.1f' % x for x in v[:3]] + ['%.2f' % x for x in v[3:]]))
    paper.macro('callrows', '%\n' + '\\\\\n'.join(rows))


def openacc(paper):
    groups = defaultdict(list)
    for case, path, _, _, s, _ in csv.reader(open(os.path.join(ROOT, 'examples/openacc/data/runs.csv'))):
        groups[case, path].append(float(s))
    rows = []
    for case, name in (('mw_test', 'miniWeather, $100\\times50$'), ('mw_big', 'miniWeather, $2048\\times1024$'),
                       ('pot3d_validation', 'POT3D, \\texttt{validation}'), ('pot3d_small', 'POT3D, \\texttt{small}')):
        native, remote = median(groups[case, 'native']), median(groups[case, 'remote'])
        rows.append('%s & %s & %s & %s' % (name, *('%.*f' % (1 if native > 100 else 3, v) for v in (native, remote)),
                                         signed(over(remote, native))))
    paper.macro('openaccrows', '%\n' + '\\\\\n'.join(rows))


def language(paper):
    train = {r['path']: r for r in table('examples/llm/data/training.csv')}
    token = {(r['path'], r['batch'], r['mode']): r for r in table('examples/llm/data/inference.csv')}
    assert all(r['same_tokens_as_native'] == 'yes' for r in token.values())
    rows = []
    for p, name in (('native', 'Native'), ('local', 'Same node, TCP'), ('ib', 'InfiniBand, RDMA'), ('ucx', 'InfiniBand, UCX'),
                    ('ipoib', 'InfiniBand, TCP/IP'), ('ib-enc', 'InfiniBand, RDMA, encrypted'), ('eth', 'Gigabit Ethernet')):
        rows.append(' & '.join([name, '%.3f' % float(train[p]['step_s'])] + ['%.2f' % float(token[p, b, m]['token_ms']) for b, m in (
            ('1', 'graph'), ('32', 'graph'), ('1', 'eager'), ('32', 'eager'))]))
    paper.macro('languagerows', '%\n' + '\\\\\n'.join(rows))
    steps = {(r['kind'], r['world']): float(r['step_s']) for r in table('examples/llm/data/distributed.csv') if r['program'] == 'train'}
    for n in ('2', '4'):
        paper.macro('ddp' + WORDS[int(n)], '%.0f' % over(steps['gvirtus-gloo', n], steps['native-gloo', n]))
    for b in ('1', '32'):
        slower = [over(float(token[p, b, 'graph']['token_ms']), float(token['native', b, 'graph']['token_ms'])) for p in ('ib', 'eth')]
        paper.macro('graph' + {'1': 'one', '32': 'many'}[b] + 'fdr', signed(slower[0]))
        paper.macro('graph' + {'1': 'one', '32': 'many'}[b] + 'eth', signed(slower[1]))


def ollama(paper):
    found = defaultdict(list)
    for r in table('examples/ollama/data/runs.csv'):
        found[r['client'], r['gpu'], r['path'], r['variant'], r['model'].split(':')[1], r['workload']].append(r)

    def value(client, gpu, path, variant, model, workload='chat', field='tokens_per_s'):
        group = found.get((client, gpu, path, variant, model, workload))
        return median(float(r[field]) for r in group) if group else None

    plain, sampling = 'plain', 'gpu sampling'
    shown = [('2 $\\times$ Xeon Gold 5218, no GPU', 'cluster', 'none', 'cpu', plain, None),
             ('Tesla V100, native', 'cluster', 'V100', 'native', plain, None),
             ('\\quad GVirtuS, InfiniBand', 'cluster', 'V100', 'ib', plain, plain),
             ('\\quad GVirtuS, \\GbE{}', 'cluster', 'V100', 'eth', plain, plain),
             ('\\quad GVirtuS, \\GbE{}, tokens chosen by the GPU', 'cluster', 'V100', 'eth', sampling, sampling),
             ('Ryzen 9 9900X, no GPU', 'workstation2', 'none', 'cpu', plain, None),
             ('RTX 4080 SUPER, native', 'workstation1', 'RTX4080', 'native', plain, None),
             ('\\quad GVirtuS, \\GbE{}', 'workstation2', 'RTX4080', 'lan', plain, plain),
             ('\\quad GVirtuS, \\GbE{}, tokens chosen by the GPU', 'workstation2', 'RTX4080', 'lan', sampling, sampling)]
    home = {'V100': 'cluster', 'RTX4080': 'workstation1'}
    rows = []
    for name, client, gpu, path, variant, reference in shown:
        cells = []
        for model in ('1.5b', '7b', '32b'):
            v = value(client, gpu, path, variant, model)
            cell = '--' if v is None else '%.*f' % (v < 20, v)
            if v is not None and reference:
                cell += ' (%.0f\\%%)' % (100 * v / value(home[gpu], gpu, 'native', reference, model))
            cells.append(cell)
        v = value(client, gpu, path, variant, '7b', 'document', 'first_token_ms')
        rows.append(' & '.join([name] + cells + [thousands(round(v))]))
    paper.macro('ollamarows', '%\n' + '\\\\\n'.join(rows))
    cpu, remote = value('workstation2', 'none', 'cpu', plain, '7b'), value('workstation2', 'RTX4080', 'lan', sampling, '7b')
    paper.macro('chatcpu', '%.1f' % cpu), paper.macro('chatremote', '%.0f' % remote), paper.macro('chatgain', '%.0f' % (remote / cpu))


def several(paper):
    found = {(r['experiment'], r['what'].split()[0], r['path'], int(r['gpus'])): float(r['median'])
             for r in table('examples/multigpu/data/summary.csv')}
    for program in ('jacobi', 'nbody'):
        one = found['single', program, 'native', 1]
        rows = [[n] + ['%.3f' % (one / found[k, program, p, n]) for k, p in (('mpi', 'native'), ('all', 'ib all'), ('all', 'eth all'))]
                for n in range(1, 6)]
        paper.data(program, ['gpus', 'mpi', 'ib', 'eth'], rows)
        paper.macro(program + 'five', '%.1f' % float(rows[-1][2])), paper.macro(program + 'mpifive', '%.1f' % float(rows[-1][1]))
    single = [over(found['single', p, 'ib each', n], found['single', p, 'native', n]) for p in ('jacobi', 'nbody') for n in (1, 2, 3)]
    paper.macro('singleleast', '%.0f' % min(single)), paper.macro('singlemost', '%.0f' % max(single))
    rows = [[i, n] + ['%.2f' % found['throughput', 'programs', p, n] for p in ('native first', 'native byhand', 'ib bond', 'ib pool')]
            for i, n in enumerate((1, 3, 6))]
    paper.data('throughput', ['i', 'programs', 'first', 'byhand', 'bond', 'pool'], rows)
    for name, v in zip(('first', 'byhand', 'bond', 'pool'), rows[-1][2:]):
        paper.macro('six' + name, '%.1f' % float(v))


def correctness(paper):
    samples = table('docs/data/samples.csv')
    for name, f in (('least', min), ('most', max)):
        paper.macro('samples' + name, f(int(r['pass']) for r in samples))
    paper.macro('samplesfailed', max(int(r['fails_with_gvirtus']) for r in samples))
    functions = defaultdict(int)
    for r in table('docs/data/functions.csv'):
        assert int(r['differs']) == 0, r
        functions[r['cuda'], r['gpu']] += int(r['functions']) - int(r['not_exported']) - int(r['not_called'])
    paper.macro('functionsleast', thousands(min(functions.values()))), paper.macro('functionsmost', thousands(max(functions.values())))


def write(out):
    os.makedirs(out, exist_ok=True)
    paper = Paper(out)
    for part in (applications, copies, calls, openacc, language, ollama, several, correctness):
        part(paper)
    paper.finish()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    write(sys.argv[1])
