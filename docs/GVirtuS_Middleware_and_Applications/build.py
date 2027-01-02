#!/usr/bin/env python3
"""Makes docs/GVirtuS_Middleware_and_Applications.pdf from this directory.

    build.py            # writes data/ from the measurements, and the PDF if its sources have changed
    build.py --force    # makes the PDF again in any case
    build.py --check    # changes nothing: fails if data/ or the PDF are older than their sources

The PDF contains a digest of the sources that made it, so that two versions of TeX, whose files differ, do not replace each
other's work. It needs Python 3 and latexmk with pdfLaTeX.
"""
import filecmp
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

import measurements

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = HERE + '.pdf'
DATA = os.path.join(HERE, 'data')
BUILD = os.path.join(HERE, 'build')


def digest(data):
    h = hashlib.sha256()
    sources = [os.path.join(HERE, name) for name in ('main.tex', 'references.bib')]
    for path in sources + sorted(glob.glob(os.path.join(data, '*'))):
        with open(path, 'rb') as f:
            content = f.read()
        h.update(b'%s %d\n' % (os.path.basename(path).encode(), len(content)) + content)
    return h.hexdigest()


def made_from():
    """The digest in the PDF, or None."""
    if not os.path.exists(PDF):
        return None
    with open(PDF, 'rb') as f:
        found = re.search(rb'/Sources\s*\(([0-9a-f]{64})\)', f.read())
    return found and found.group(1).decode()


def same(a, b):
    names = [sorted(os.listdir(d)) if os.path.isdir(d) else [] for d in (a, b)]
    return names[0] == names[1] and not any(filecmp.cmpfiles(a, b, names[0], shallow=False)[1:])


def main():
    if sys.argv[1:] not in ([], ['--force'], ['--check']):
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as new:
        measurements.write(new)
        if not same(new, DATA):
            if sys.argv[1:] == ['--check']:
                sys.exit('data/ is older than the measurements: run build.py')
            shutil.rmtree(DATA, ignore_errors=True)
            shutil.copytree(new, DATA)
    wanted = digest(DATA)
    if made_from() == wanted and sys.argv[1:] != ['--force']:
        print('The PDF is up to date.')
        return
    if sys.argv[1:] == ['--check']:
        sys.exit('The PDF is older than its sources: run build.py')
    os.makedirs(BUILD, exist_ok=True)
    with open(os.path.join(BUILD, 'sources.tex'), 'w') as f:
        f.write('\\newcommand{\\sourcesdigest}{%s}\n' % wanted)
    result = subprocess.run(['latexmk', '-pdf', '-g', '-interaction=nonstopmode', '-halt-on-error', '-outdir=build', 'main.tex'],
                            cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        sys.exit(result.stdout.decode(errors='replace')[-4000:] + '\nlatexmk failed: see build/main.log')
    with open(os.path.join(BUILD, 'main.log'), errors='replace') as f:
        undefined = re.findall(r'(?:LaTeX|Package natbib) Warning: (?:Reference|Citation) .* undefined', f.read())
    if undefined:
        sys.exit('\n'.join(undefined))
    shutil.copyfile(os.path.join(BUILD, 'main.pdf'), PDF)
    if made_from() != wanted:
        sys.exit('The PDF does not contain the digest of its sources.')
    print('Written: ' + os.path.relpath(PDF))


if __name__ == '__main__':
    main()
