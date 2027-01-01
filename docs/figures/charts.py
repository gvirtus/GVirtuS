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


if __name__ == '__main__':
    main()
