#!/usr/bin/env python3
"""Draws the charts of the evaluation from the measures in docs/data."""
import csv
import math
import os

from diagrams import INK, SOFT, SURFACE, Drawing

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
GRID = '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
PATHS = [('native', 'Native', BLUE), ('TCP on the same machine', 'Same machine', ORANGE), ('InfiniBand RDMA', 'InfiniBand RDMA', AQUA),
         ('TCP over InfiniBand', 'TCP over InfiniBand', YELLOW), ('TCP over gigabit Ethernet', 'Gigabit Ethernet', MAGENTA)]


def read(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def measure(rows, path, metric, size=None, security='authenticate', copies='overlapped'):
    for r in rows:
        if r['path'] == path and r['metric'] == metric and (size is None or int(r['size']) == size) and (
                path == 'native' or (r['security'] == security and r['copies'] == copies)):
            return float(r['value'])
    raise KeyError((path, metric, size, security, copies))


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
    rows = read('overhead-v100.csv')
    bandwidth(rows)
    names = [n for _, n, _ in PATHS]
    grouped('latency.svg', 'Time of a call that waits', names, [('Query', BLUE), ('Launch and wait', ORANGE)],
            [[measure(rows, p, m) for m in ('query', 'launch_sync')] for p, _, _ in PATHS], 'microseconds', [0, 50, 100, 150, 200, 250], '%.0f')
    remote, large = PATHS[1:], 268435456
    grouped('security-cost.svg', 'Bandwidth with authentication and with encryption, host to device, 256 MiB',
            [n for _, n, _ in remote], [('Authenticate', BLUE), ('Encrypt', ORANGE)],
            [[measure(rows, p, 'h2d_pinned', large, s) for s in ('authenticate', 'encrypt')] for p, _, _ in remote],
            'GB/s', range(0, 8), '%.2f')
    grouped('overlap.svg', 'Effect of overlapping the network and the bus, authenticated, 256 MiB',
            [n + ', ' + t for _, n, _ in PATHS[1:4] for t in ('to device', 'to host')],
            [('One after the other', BLUE), ('Overlapped', ORANGE)],
            [[measure(rows, p, m, large, copies=c) for c in ('staged', 'overlapped')]
             for p, _, _ in PATHS[1:4] for m in ('h2d_pinned', 'd2h_pinned')], 'GB/s', range(0, 8), '%.2f', left=240)
    programs = read('frameworks-v100.csv')
    for framework, ticks in (('PyTorch', range(0, 6)), ('TensorFlow', range(0, 8))):
        chosen = [r for r in programs if r['framework'] == framework and float(r['native']) >= 0.03]
        number = lambda v: float(v) if v else None
        grouped(framework.lower() + '.svg', framework + ' programs', [r['program'] for r in chosen],
                [('Native', BLUE), ('InfiniBand RDMA', ORANGE), ('Gigabit Ethernet', AQUA)],
                [[number(r[k]) for k in ('native', 'infiniband', 'ethernet')] for r in chosen], 'seconds', ticks, '%.2f')


if __name__ == '__main__':
    main()
