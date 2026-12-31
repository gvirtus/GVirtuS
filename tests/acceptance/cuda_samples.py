#!/usr/bin/env python3
"""Runs the CUDA toolkit samples natively and through GVirtuS and compares them.

  cuda_samples.py --dir BUILD --config test_args.json --native LD_PATH --client LD_PATH \
                  --backend properties.json --report report.json [--only REGEX]

Each sample runs twice natively. It passes when it succeeds through GVirtuS and
prints the same lines: those that are identical in both native runs must be equal
to the last digit, the others (times, rates, addresses, random values) must be
equal once the numbers are removed. Samples that fail natively, for example
because the GPU lacks a feature, are reported apart. Native results are kept in a
file, so that only GVirtuS is exercised when the check is repeated.
"""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time

VOLATILE = re.compile(r'0x[0-9a-fA-F]+|[-+]?\d+\.\d+(e[-+]?\d+)?|\d+')
FAILURE = re.compile(r'\bFAIL(ED|URE)?\b|Test failed|Error!|mismatch', re.I)


def executables(root):
    for directory, _, files in os.walk(root):
        if 'CMakeFiles' in directory:
            continue
        for name in files:
            path = os.path.join(directory, name)
            if not os.path.isfile(path):  # for example a socket that a sample left
                continue
            with open(path, 'rb') as f:
                magic = f.read(18)
            if os.access(path, os.X_OK) and magic[:4] == b'\x7fELF' and '.so' not in name and not name.endswith('.o'):
                yield name, path


def run(path, arguments, environment, limit):
    start = time.time()
    with tempfile.TemporaryFile() as output:
        try:
            code = subprocess.run(['./' + os.path.basename(path)] + arguments, cwd=os.path.dirname(path), env=environment, stdin=subprocess.DEVNULL,
                                  stdout=output, stderr=subprocess.STDOUT, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
        output.seek(0)
        return code, output.read().decode(errors='replace'), time.time() - start


# Timers have a coarse resolution: two native runs may print the same measurement.
MEASURE = re.compile(r'\b(m?s|msec|usec|secs?|seconds)\b|[MGT]i?(B|b|Pixels?|pixels?|Numbers|Flops?|flops)/s|time|throughput', re.I)


def shape(text):
    lines = [VOLATILE.sub('#', l).rstrip() for l in text.splitlines()]
    return [l for l in lines if l and not l.startswith('GVirtuS ')]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True)
    p.add_argument('--config')
    p.add_argument('--native', required=True)
    p.add_argument('--client', default='')
    p.add_argument('--backend', default='')
    p.add_argument('--report', default='samples.json')
    p.add_argument('--cache', help='file with the native results')
    p.add_argument('--native-only', action='store_true', help='only fill the cache, on the machine with the GPU')
    p.add_argument('--only', default='.')
    p.add_argument('--skip', default='(?!)')
    p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--jobs', type=int, default=3)
    a = p.parse_args()
    a.dir = os.path.abspath(a.dir)  # samples run in their own directory
    config = json.load(open(a.config)) if a.config else {}

    cache = json.load(open(a.cache)) if a.cache and os.path.exists(a.cache) else {}

    def native_runs(path, arguments, environment):
        key = ' '.join([os.path.relpath(path, a.dir)] + arguments)
        if key not in cache:
            first = run(path, arguments, environment, a.timeout)
            time.sleep(1.1)  # some samples seed their random numbers with the time in seconds
            cache[key] = [first, run(path, arguments, environment, a.timeout) if first[0] == 0 else first]
        return cache[key]

    def check(item):
        name, path = item
        entry = config.get(name, {})
        if entry.get('skip'):
            return name, {'result': 'skipped by the samples', 'detail': ''}
        runs = entry.get('runs') or [entry]
        outcome = {'result': 'pass', 'detail': '', 'native_seconds': 0, 'gvirtus_seconds': 0}
        for r in runs[:2]:
            arguments = [str(x) for x in r.get('args', [])]
            base = {k: v for k, v in os.environ.items() if k != 'LD_LIBRARY_PATH'}
            native = dict(base, LD_LIBRARY_PATH=a.native)
            client = dict(base, LD_LIBRARY_PATH=a.client, GVIRTUS_CONFIG=a.backend)
            (code, text, seconds), (_, again, _) = native_runs(path, arguments, native)
            outcome['native_seconds'] += round(seconds, 2)
            if code != 0:
                return name, {'result': 'fails natively', 'detail': '%s %s' % (code, ' | '.join(text.splitlines()[-2:]))[:300]}
            if a.native_only:
                continue
            code2, text2, seconds = run(path, arguments, client, a.timeout + 60)
            outcome['gvirtus_seconds'] += round(seconds, 2)
            warnings = [l for l in text2.splitlines() if l.startswith('GVirtuS ')]
            if code2 != 0 or (FAILURE.search(text2) and not FAILURE.search(text)):
                tail = warnings[:3] + text2.splitlines()[-3:]
                return name, dict(outcome, result='FAIL', detail=('exit %s: ' % code2 + ' | '.join(tail))[:600])
            stable = set(text.splitlines()) & set(again.splitlines())
            wrong = [l for l in text.splitlines() if l in stable and not MEASURE.search(l) and l not in set(text2.splitlines())]
            if wrong:
                outcome.update(result='differs', detail=' | '.join('native: ' + l for l in wrong[:3])[:400])
                continue
            one, two = shape(text), shape(text2)
            if sorted(set(one)) != sorted(set(two)):
                extra = [l for l in two if l not in one][:2] + ['native: ' + l for l in one if l not in two][:2]
                outcome.update(result='differs', detail=' | '.join(extra)[:400])
        return name, outcome

    items = [i for i in sorted(executables(a.dir)) if re.search(a.only, i[0]) and not re.search(a.skip, i[0])]
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        results = dict(pool.map(check, items))
    if a.cache:
        json.dump(cache, open(a.cache, 'w'))
    json.dump(results, open(a.report, 'w'), indent=1)
    counts = {}
    for name, r in results.items():
        counts[r['result']] = counts.get(r['result'], 0) + 1
        if r['result'] not in ('pass',):
            print('%-15s %-34s %s' % (r['result'], name, r['detail'][:330]))
    print(counts)
    return any(r['result'] == 'FAIL' for r in results.values())


if __name__ == '__main__':
    sys.exit(main())
