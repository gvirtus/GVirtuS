#!/usr/bin/env python3
"""Draws the charts of the performance and evaluation chapters from the measures in docs/data."""
import csv
import math
import os

from diagrams import INK, SOFT, SURFACE, Drawing

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
GRID = '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
V100, LARGE = 'Tesla V100, CUDA 12.8', 268435456
PATHS = [('native', 'Native', BLUE), ('TCP on the same machine', 'Same machine, TCP', ORANGE),
         ('RDMA over InfiniBand', 'InfiniBand, RDMA', AQUA), ('TCP over InfiniBand', 'InfiniBand, TCP', YELLOW),
         ('TCP over gigabit Ethernet', 'Gigabit Ethernet', MAGENTA)]
UCX = ('UCX over InfiniBand', 'InfiniBand, UCX')


def read(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def measure(rows, path, metric, size=None, security='authenticate', lanes='yes', system=V100):
    """The median, or None if it was not measured."""
    for r in rows:
        if r['system'] == system and r['path'] == path and r['metric'] == metric and (
                size is None or int(r['size']) == size) and (
                path == 'native' or (r['security'] == security and r['lanes'] == lanes)):
            return float(r['value'])
    return None


def staged(rows, path, metric, copies):
    """From the older experiment on overlapped copies, with one connection."""
    return next(float(r['value']) for r in rows if (r['path'], r['metric'], r['copies'], r['security'], int(r['size'])) == (
        path, metric, copies, 'authenticate', LARGE))


class Chart(Drawing):
    def legend(self, x, y, entries, line=False):
        for name, color in entries:
            if line:
                self.body.append('<path d="M%g %g h18" stroke="%s" stroke-width="2"/><circle cx="%g" cy="%g" r="4" fill="%s"/>' % (
                    x, y - 4, color, x + 9, y - 4, color))
            else:
                self.body.append('<rect x="%g" y="%g" width="12" height="12" rx="3" fill="%s"/>' % (x + 3, y - 10, color))
            self.text(x + 24, y, name, 12, INK)
            x += 42 + 6.7 * len(name)

    def bar(self, x, y, length, thickness, color):
        """Horizontal, rounded only at the data end."""
        r = min(4, length / 2)
        self.body.append('<path d="M%g %g h%g q%g 0 %g %g v%g q0 %g %g %g h%g z" fill="%s"/>' % (
            x, y, length - r, r, r, r, thickness - 2 * r, r, -r, r, -(length - r), color))

    def grid(self, x, top, bottom, label):
        self.body.append('<path d="M%g %g V%g" stroke="%s" stroke-width="1"/>' % (x, top, bottom, GRID))
        self.text(x, bottom + 16, label, 11, SOFT, 'middle')


def grouped(name, title, groups, series, values, unit, ticks, form, width=900, left=190):
    """Horizontal bars: one group for each entry, one bar for each series."""
    thick, gap, space = 16, 2, 20
    height = 74 + len(groups) * (len(series) * (thick + gap) + space) + 34
    d = Chart(width, height, title)
    d.text(16, 24, title, 15, INK, bold=True)
    d.legend(16, 48, series)
    top, bottom, right = 64, height - 36, width - 80
    scale = (right - left) / ticks[-1]
    for t in ticks:
        d.grid(left + t * scale, top, bottom, '%g' % t)
    d.text(right, height - 4, unit, 11, SOFT, 'end')
    y = top + space / 2
    for g, row in zip(groups, values):
        d.text(left - 10, y + len(series) * (thick + gap) / 2 + 4, g, 12, INK, 'end')
        for (_, color), v in zip(series, row):
            if v is None:
                d.text(left + 6, y + 12, 'not measured', 11, SOFT)
            else:
                d.bar(left, y, max(v * scale, 2), thick, color)
                d.text(left + max(v * scale, 2) + 6, y + 12, form % v, 11, INK)
            y += thick + gap
        y += space
    d.save(name)


def stacked(name, title, groups, series, values, unit, width=900, left=230, least=0.045):
    """One bar for each group, divided among the series; values are counts, lengths are parts of the total."""
    thick, step = 20, 34
    height = 74 + len(groups) * step + 40
    d = Chart(width, height, title)
    d.text(16, 24, title, 15, INK, bold=True)
    d.legend(16, 48, series)
    top, bottom, span = 64, height - 36, width - left - 90
    for t in range(0, 101, 25):
        d.grid(left + span * t / 100, top, bottom, '%d%%' % t)
    d.text(width - 90, height - 4, unit, 11, SOFT, 'end')
    for i, (g, row) in enumerate(zip(groups, values)):
        y, x, total = top + 8 + i * step, left, sum(row)
        d.text(left - 10, y + 14, g, 12, INK, 'end')
        for (_, color), v in zip(series, row):
            if v:
                w = span * v / total
                d.body.append('<rect x="%.1f" y="%g" width="%.1f" height="%g" fill="%s"/>' % (x, y, max(w - 2, 1), thick, color))
                if v / total >= least:
                    d.text(x + (w - 2) / 2, y + 14, '%d' % v, 11, INK, 'middle')
                x += w
        d.text(left + span + 8, y + 14, '{:,}'.format(total).replace(',', ' '), 11, INK)
    d.save(name)


def columns(name, title, rows, unit, width=900, height=300):
    """One column for each year, with its value above."""
    d = Chart(width, height, title)
    d.text(16, 24, title, 15, INK, bold=True)
    bottom, tall, most = height - 46, height - 110, max(v for _, v in rows)
    step = (width - 60) / len(rows)
    d.body.append('<path d="M30 %g H%g" stroke="%s"/>' % (bottom, width - 30, GRID))
    for i, (label, v) in enumerate(rows):
        x, h = 30 + i * step + step * 0.2, tall * v / most
        if v:
            r = min(4, h / 2)
            d.body.append('<path d="M%.1f %g v%.1f q0 %g %g %g h%.1f q%g 0 %g %g v%.1f z" fill="%s"/>' % (
                x, bottom, -(h - r), -r, r, -r, step * 0.6 - 2 * r, r, r, r, h - r, BLUE))
            d.text(x + step * 0.3, bottom - h - 6, str(v), 11, INK, 'middle')
        d.text(x + step * 0.3, bottom + 16, label, 11, SOFT, 'middle')
    d.text(width - 30, height - 8, unit, 11, SOFT, 'end')
    d.save(name)


def applications():
    """Times of whole programs with the GPU in another node, as multiples of the native ones."""
    with open(os.path.join(DATA, '..', '..', 'examples', 'applications', 'data', 'summary.csv')) as f:
        times = {(r['experiment'], r['case'], r['path']): float(r['median_s']) for r in csv.DictReader(f)}
    cases = [('CUDASW++', 'cudasw', None), ('GPU-BLAST', 'blast', None), ('LAMMPS in.eam', 'lammps', 'eam'),
             ('LAMMPS in.lj', 'lammps', 'lj'), ('MCX skinvessel', 'mcx', 'skinvessel'), ('MCX spherebox', 'mcx', 'spherebox'),
             ('GROMACS adh, GPU steps', 'gromacs', 'adh-gpu'), ('GROMACS water, GPU steps', 'gromacs', 'water-gpu'),
             ('AutoDock-GPU, 20 ligands', 'autodock', 'screen'), ('WaComM++, 10 000 per hour', 'wacomm', '10000'),
             ('hashcat, MD5', 'hashcat', 'md5')]

    def time(experiment, case, path):
        return sum(v for (e, c, p), v in times.items() if (e, p) == (experiment, path) and case in (None, c))
    grouped('applications.svg', 'Time of whole applications on a remote Tesla V100, native = 1', [n for n, _, _ in cases],
            [('InfiniBand, RDMA', AQUA), ('InfiniBand, TCP', YELLOW)],
            [[time(e, c, p) / time(e, c, 'native') for p in ('fdr', 'ipoib')] for _, e, c in cases],
            'multiple of the native time', [0, 0.5, 1, 1.5, 2], '%.2f', left=230)


def bandwidth(rows):
    d = Chart(1000, 430, 'Bandwidth of copies by size')
    d.text(16, 24, 'Bandwidth of copies by size, pinned memory', 15, INK, bold=True)
    d.legend(16, 48, [(n, c) for _, n, c in PATHS], line=True)
    sizes = [4096 * 4 ** i for i in range(9)]
    sizes = [s for s in sizes if any(r['metric'] == 'h2d_pinned' and int(r['size']) == s for r in rows)]
    top, bottom = 90, 380
    y_of = lambda v: bottom - v / 14 * (bottom - top)
    for x0, metric, name in ((50, 'h2d_pinned', 'Host to device'), (550, 'd2h_pinned', 'Device to host')):
        x_of = lambda s: x0 + 10 + math.log(s / sizes[0]) / math.log(sizes[-1] / sizes[0]) * 400
        d.text(x0, 76, name + ', GB/s', 12, SOFT)
        for v in range(0, 15, 2):
            d.body.append('<path d="M%g %g h420" stroke="%s" stroke-width="1"/>' % (x0, y_of(v), GRID))
            d.text(x0 - 8, y_of(v) + 4, str(v), 11, SOFT, 'end')
        for s in sizes:
            d.text(x_of(s), bottom + 18, '%d KiB' % (s / 1024) if s < 1 << 20 else '%d MiB' % (s >> 20), 10, SOFT, 'middle')
        for path, _, color in PATHS:
            points = [(x_of(s), y_of(measure(rows, path, metric, s))) for s in sizes]
            d.body.append('<path d="M%s" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round"/>' % (
                ' L'.join('%.1f %.1f' % p for p in points), color))
            for x, y in points:
                d.body.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (x, y, color, SURFACE))
        d.text(x0 + 210, bottom + 38, 'size of the copy', 11, SOFT, 'middle')
    d.save('bandwidth.svg')


def main():
    rows = read('performance.csv')
    bandwidth(rows)
    both = [('To the device', BLUE), ('To the host', ORANGE)]
    copies = ('h2d_pinned', 'd2h_pinned')
    connections = PATHS[1:3] + [UCX] + PATHS[3:]
    names = ['Native'] + [c[1] for c in connections]
    paths = ['native'] + [c[0] for c in connections]
    grouped('latency.svg', 'Time of a call that waits, Tesla V100', names, [('Query', BLUE), ('Launch and wait', ORANGE)],
            [[measure(rows, p, m) for m in ('query', 'launch_sync')] for p in paths], 'microseconds',
            [0, 50, 100, 150, 200, 250], '%.0f')
    grouped('connections.svg', 'Copies of 256 MiB, Tesla V100, by connection', names, both,
            [[measure(rows, p, m, LARGE) for m in copies] for p in paths], 'GB/s', range(0, 15, 2), '%.2f')
    local = [(s, p, n + ', ' + k) for s, k in (('RTX 4080 SUPER, CUDA 13.2', 'RTX 4080'), ('RTX PRO 6000, CUDA 13.5', 'RTX PRO 6000'))
             for p, n in (('native', 'Native'), ('TCP on the same machine', 'Same machine'), ('Docker container', 'Container'),
                          ('KVM guest', 'Virtual machine'))]
    values = [[measure(rows, p, m, 67108864, 'none' if 'PRO' in s else 'authenticate', system=s) for m in copies] for s, p, _ in local]
    kept = [(n, v) for (_, _, n), v in zip(local, values) if v[0] is not None]
    grouped('local.svg', 'Copies of 64 MiB where client and server are on one machine', [n for n, _ in kept], both,
            [v for _, v in kept], 'GB/s', range(0, 61, 10), '%.1f', left=230)
    remote = connections[:4]
    grouped('lanes-effect.svg', 'One connection and parallel lanes, authenticated, 256 MiB, Tesla V100',
            [n + t for _, n, *_ in remote for t in (', to device', ', to host')],
            [('One connection', BLUE), ('Lanes', ORANGE)],
            [[measure(rows, p, m, LARGE, lanes=w) for w in ('no', 'yes')] for p, *_ in remote for m in copies],
            'GB/s', range(0, 15, 2), '%.2f', left=230)
    grouped('security-cost.svg', 'Authentication and encryption, host to device, 256 MiB, Tesla V100',
            [c[1] for c in connections], [('Authenticate', BLUE), ('Encrypt', ORANGE), ('Encrypt, one connection', AQUA)],
            [[measure(rows, c[0], 'h2d_pinned', LARGE, s, w) for s, w in (
                ('authenticate', 'yes'), ('encrypt', 'yes'), ('encrypt', 'no'))] for c in connections],
            'GB/s', range(0, 15, 2), '%.2f')
    old = read('overhead-v100.csv')
    chosen = ['TCP on the same machine', 'InfiniBand RDMA', 'TCP over InfiniBand']
    grouped('overlap.svg', 'Effect of overlapping the network and the bus, one connection, 256 MiB',
            [n + t for n in chosen for t in (', to device', ', to host')],
            [('One after the other', BLUE), ('Overlapped', ORANGE)],
            [[staged(old, p, m, c) for c in ('staged', 'overlapped')] for p in chosen for m in copies],
            'GB/s', range(0, 8), '%.2f', left=240)
    programs = {}
    for r in read('frameworks.csv'):
        programs.setdefault((r['system'], r['framework'], r['program']), {})[r['path']] = float(r['seconds'])
    for system, where, paths in (
            (V100, 'Tesla V100', [('native', 'Native', BLUE), ('RDMA over InfiniBand', 'InfiniBand, RDMA', AQUA),
                                  ('TCP over gigabit Ethernet', 'Gigabit Ethernet', MAGENTA)]),
            ('RTX 4080 SUPER', 'RTX 4080 SUPER', [('native', 'Native', BLUE), ('TCP on the same machine', 'Same machine, TCP', ORANGE)])):
        for framework in ('PyTorch', 'TensorFlow'):
            chosen = [(p, v) for (s, f, p), v in programs.items() if (s, f) == (system, framework) and v['native'] >= 0.1]
            most = math.ceil(max(max(v.values()) for _, v in chosen))
            grouped('%s-%s.svg' % (framework.lower(), 'v100' if system == V100 else 'rtx4080'), '%s programs, %s' % (framework, where),
                    [p for p, _ in chosen], [(n, c) for _, n, c in paths], [[v[p] for p, _, _ in paths] for _, v in chosen],
                    'seconds', range(0, most + 1), '%.2f')
    applications()
    wrappers = {r['library']: r for r in read('coverage.csv') if r['cuda'] == '12.8'}
    wrappers['npp'] = {k: sum(int(r[k]) for n, r in wrappers.items() if n.startswith('npp'))
                       for k in ('generated', 'handwritten', 'undocumented')}
    shown = [('Runtime', 'cudart'), ('Driver', 'cuda'), ('NVML', 'nvml'), ('cuBLAS', 'cublas'), ('cuBLASLt', 'cublasLt'), ('cuDNN', 'cudnn'),
             ('cuFFT', 'cufft'), ('cuRAND', 'curand'), ('cuSOLVER', 'cusolver'), ('cuSPARSE', 'cusparse'), ('NPP', 'npp'), ('nvJPEG', 'nvjpeg')]
    stacked('coverage.svg', 'Exported functions of each library, CUDA 12.8', [n for n, _ in shown],
            [('Generated', BLUE), ('Written by hand', ORANGE), ('Not declared in the headers', '#c9c9c9')],
            [[int(wrappers[k][c]) for c in ('generated', 'handwritten', 'undocumented')] for _, k in shown], 'part of the exported functions; total at the right')
    samples = read('samples.csv')
    stacked('samples.svg', 'Samples of the CUDA toolkit, compared with native execution', [r['configuration'] for r in samples],
            [('Same output', BLUE), ('Differs, explained', ORANGE), ('Fails natively too', '#c9c9c9'), ('Fails with GVirtuS', MAGENTA)],
            [[int(r[c]) for c in ('pass', 'differs', 'fails_natively', 'fails_with_gvirtus')] for r in samples],
            'part of the samples; total at the right', left=260, least=0.02)
    copy = {(r['path'], r['direction'], r['mib'], r['content'], r['version']): float(r['first_ms']) for r in read('first-copy.csv')}
    chosen = [(n + ', %s MiB' % m, p, m) for p, n in (('fdr', 'InfiniBand, RDMA'), ('ipoib', 'InfiniBand, TCP')) for m in ('32', '128')]
    grouped('first-copy.svg', 'First large copy of a process, device to host, Tesla V100', [n for n, _, _ in chosen],
            [('Before', BLUE), ('Now', ORANGE)], [[copy[p, 'down', m, 'random', v] for v in ('21815d5', 'this')] for _, p, m in chosen],
            'milliseconds', [0, 25, 50, 75, 100, 125], '%.1f', left=200)
    columns('activity.svg', 'Commits for each year', [(r['year'], int(r['commits'])) for r in read('activity.csv')],
            'commits reachable from the development branch, 2 January 2027')


if __name__ == '__main__':
    main()
