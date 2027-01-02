#!/usr/bin/env python3
"""Turns the records of the runs (raw/<experiment>/*.json) into the tables of this directory, and prints the
tables of the documentation in Markdown.

    python3 collect.py            # writes *.csv, prints the tables

Each measure is the median of the rounds; the tables in CSV also have the least and the greatest value.
"""
import csv
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'raw')

PATHS = [('native', 'Native'), ('local', 'Same node, TCP'), ('ib', 'InfiniBand, RDMA'),
         ('ib-base', 'InfiniBand, RDMA, before'), ('ucx', 'InfiniBand, UCX'), ('ipoib', 'InfiniBand, TCP'),
         ('ib-enc', 'InfiniBand, RDMA, encrypted'), ('eth', 'Gigabit Ethernet')]
NAMES = dict(PATHS)
DISTRIBUTED = [('native-nccl', 'Native, NCCL'), ('native-gloo', 'Native, Gloo'), ('gvirtus-gloo', 'GVirtuS, Gloo')]


def records(experiment):
    out = []
    for path in sorted(glob.glob(os.path.join(RAW, experiment, '*.json'))):
        with open(path) as f:
            r = json.load(f)
        r['file'] = os.path.basename(path)
        out.append(r)
    return out


def spread(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None, None, None
    return statistics.median(values), values[0], values[-1]


def write(name, header, rows):
    with open(os.path.join(HERE, name), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        for row in rows:
            w.writerow([('%.6g' % x) if isinstance(x, float) else x for x in row])


def single():
    """One GPU: training, loading and generation on each path; the tokens compared with native execution."""
    runs = records('single')
    train = [r for r in runs if r['program'] == 'train']
    gen = [r for r in runs if r['program'] == 'generate']
    rows = []
    for key, name in PATHS:
        rs = [r for r in train if r['label'] == key]
        if not rs:
            continue
        step = spread([r['step']['median'] for r in rs])
        rows.append([key, name, len(rs)] + list(step) + [spread([r['tokens_per_second'] for r in rs])[0],
                                                        spread([r['startup'] for r in rs])[0],
                                                        spread([r['build'] for r in rs])[0],
                                                        spread([r['validation_loss'] for r in rs])[0],
                                                        max(r['peak_memory'] for r in rs) / 2 ** 30])
    write('training.csv', ['path', 'name', 'runs', 'step_s', 'step_min_s', 'step_max_s', 'tokens_per_s',
                           'startup_s', 'build_s', 'validation_loss', 'peak_memory_gib'], rows)

    native = {}
    for r in gen:
        if r['label'] == 'native':
            for x in r['results']:
                native.setdefault((x['batch'], x['mode']), set()).add(x['digest'])
    inf, load = [], []
    for key, name in PATHS:
        rs = [r for r in gen if r['label'] == key]
        if not rs:
            continue
        load.append([key, name, len(rs)] + list(spread([r['copy_gbps'] for r in rs])) +
                    [spread([r['copy'] for r in rs])[0], spread([r['read'] for r in rs])[0],
                     spread([r['startup'] for r in rs])[0]])
        cases = sorted({(x['batch'], x['mode']) for r in rs for x in r['results']})
        for batch, mode in cases:
            xs = [x for r in rs for x in r['results'] if (x['batch'], x['mode']) == (batch, mode)]
            same = all(x['digest'] in native.get((batch, mode), ()) for x in xs)
            token = spread([x['token']['median'] * 1e3 for x in xs])
            inf.append([key, name, batch, mode, len(xs), spread([x['first_token']['median'] * 1e3 for x in xs])[0]]
                       + list(token) + [spread([x['tokens_per_second'] for x in xs])[0],
                                        spread([x['decode_tokens_per_second'] for x in xs])[0],
                                        'yes' if same else 'NO'])
    write('loading.csv', ['path', 'name', 'runs', 'copy_gbps', 'copy_min_gbps', 'copy_max_gbps', 'copy_s', 'read_s',
                          'startup_s'], load)
    write('inference.csv', ['path', 'name', 'batch', 'mode', 'runs', 'first_token_ms', 'token_ms', 'token_min_ms',
                            'token_max_ms', 'tokens_per_s', 'decode_tokens_per_s', 'same_tokens_as_native'], inf)
    return rows, load, inf


def distributed():
    runs = records('distributed')
    rows = []
    for r in runs:
        config, _, round_ = r['label'].rpartition('.')
        kind, _, shape = config.rpartition('-')
        nodes, per = (int(x) for x in shape.split('x'))
        r.update(kind=kind, nodes=nodes, per=per)
    for program in ('train', 'generate'):
        for kind, name in DISTRIBUTED:
            for world in (1, 2, 4):
                rs = [r for r in runs if r['program'] == program and r['kind'] == kind and r['world'] == world]
                if not rs:
                    continue
                shape = '%dx%d' % (rs[0]['nodes'], rs[0]['per'])
                if program == 'train':
                    rows.append([program, kind, name, world, shape, len(rs), '', ''] +
                                list(spread([r['slowest_rank_step'] for r in rs])) +
                                [spread([r['tokens_per_step'] / r['slowest_rank_step'] for r in rs])[0],
                                 spread([r['validation_loss'] for r in rs])[0], ''])
                else:
                    for batch, mode in sorted({(x['batch'], x['mode']) for r in rs for x in r['results']}):
                        xs = [x for r in rs for x in r['results'] if (x['batch'], x['mode']) == (batch, mode)]
                        # The same prompts go to the same rank: its tokens must be those of native Gloo.
                        native = {tuple(x['digests']) for r in runs if r['program'] == program and
                                  r['kind'] == 'native-gloo' and r['world'] == world
                                  for x in r['results'] if (x['batch'], x['mode']) == (batch, mode)}
                        same = '' if not native or kind == 'native-gloo' else \
                            'yes' if {tuple(x['digests']) for x in xs} == native else 'NO'
                        rows.append([program, kind, name, world, shape, len(xs), batch, mode, '', '', '',
                                     spread([x['run_tokens_per_second'] for x in xs])[0], '', same])
    write('distributed.csv', ['program', 'kind', 'name', 'world', 'nodes_x_gpus', 'runs', 'batch', 'mode', 'step_s',
                              'step_min_s', 'step_max_s', 'tokens_per_s', 'validation_loss', 'same_tokens_as_native'], rows)
    return rows


def long():
    runs = {r['label']: r for r in records('long')}
    if len(runs) < 2:
        return []
    names = sorted(runs)
    rows = [[i] + [runs[n]['losses'][i] for n in names] for i in range(min(len(runs[n]['losses']) for n in names))]
    write('loss.csv', ['step'] + names, rows)
    return rows


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join('---' if i == 0 else '---:' for i in range(len(header))) + ' |']
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out)


def main():
    train, load, inf = single()
    base = {r[0]: r for r in train}.get('native')
    print('## Training, one GPU\n')
    print(table(['Path', 'Step', 'Tokens/s', 'Of native', 'Validation loss'],
                [[r[1], '%.3f s' % r[3], '%.0f' % r[6], '%+.1f%%' % (100 * (r[3] / base[3] - 1)) if base else '',
                  '%.3f' % r[9]] for r in train]))
    nload = {r[0]: r for r in load}.get('native')
    print('\n## Loading the weights\n')
    print(table(['Path', 'Copy to the GPU', 'GB/s', 'Startup'],
                [[r[1], '%.2f s' % r[6], '%.2f' % r[3], '%.2f s' % r[8]] for r in load]))
    print('\n## Generation, time per token (ms)\n')
    cases = sorted({(r[2], r[3]) for r in inf})
    header = ['Path'] + ['%s, batch %d' % (m, b) for b, m in cases] + ['Same tokens']
    rows = []
    for key, name in PATHS:
        rs = {(r[2], r[3]): r for r in inf if r[0] == key}
        if rs:
            rows.append([name] + ['%.2f' % rs[c][6] if c in rs else '' for c in cases] +
                        ['yes' if all(r[11] == 'yes' for r in rs.values()) else 'NO'])
    print(table(header, rows))
    d = distributed()
    if d:
        print('\n## Distributed\n')
        print(table(['Program', 'Setup', 'Processes', 'Batch', 'Mode', 'Step', 'Tokens/s', 'Validation loss',
                     'Same tokens'],
                    [[r[0], r[2], '%d (%s)' % (r[3], r[4]), r[6], r[7], '%.3f s' % r[8] if r[8] != '' else '',
                      '%.0f' % r[11], '%.3f' % r[12] if r[12] != '' else '', r[13]] for r in d]))
    long()


if __name__ == '__main__':
    main()
