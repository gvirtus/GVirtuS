#!/usr/bin/env python3
"""Draws terminal sessions recorded in docs/data/capture-*.txt as SVG files."""
import glob
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))

for path in sorted(glob.glob(os.path.join(HERE, '..', 'data', 'capture-*.txt'))):
    name = os.path.basename(path)[len('capture-'):-len('.txt')]
    with open(path) as f:
        lines = f.read().rstrip('\n').split('\n')
    width = max(60, max(len(line) for line in lines)) * 7.83 + 40
    height = len(lines) * 17 + 62
    text = ''.join('<text x="20" y="%d" fill="%s" xml:space="preserve" textLength="%g">%s</text>\n' % (
        58 + 17 * i, '#7ee2a8' if line.startswith('$ ') else '#e8e8e8', len(line) * 7.83, escape(line))
        for i, line in enumerate(lines) if line)
    with open(os.path.join(HERE, name + '.svg'), 'w') as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" role="img" font-size="13" '
                'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"><title>Terminal: %s</title>'
                '<rect width="100%%" height="100%%" rx="10" fill="#1d1f21"/>'
                '<circle cx="22" cy="20" r="6" fill="#ff5f57"/><circle cx="42" cy="20" r="6" fill="#febc2e"/>'
                '<circle cx="62" cy="20" r="6" fill="#28c840"/>\n%s</svg>\n' % (width, height, name, text))
