#!/usr/bin/env python3
"""Run the memory-form case matrix on the compute pipe and check it."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / 'mem_matrix.tsv'
RUNNER = HERE / 'build' / 'lgpu-gpu'

COLS = ['op', 'uo12', 'size', 'd3', 'offen', 'idxen', 'step', 'vk8', 'vk8val',
        'data', 'dstep', 'smap', 'read', 'lanes', 'lanes2', 'mem', 'tex', 'mod']


def rows():
    out = []
    for n, line in enumerate(TABLE.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        f = line.split('\t')
        if len(f) != len(COLS):
            sys.exit('%s:%d: %d fields, expected %d' % (TABLE.name, n, len(f), len(COLS)))
        out.append((n, dict(zip(COLS, f))))
    return out


def command(row, timeout):
    if row['op'].startswith('load.v.tex') or row['op'].startswith('store.v.tex'):
        # Image rows reuse three columns with image meanings: size is the y
        # coordinate, d3 the image height and vk8val the channel mask.
        args = ['op=' + row['op'], 'off=' + row['uo12'], 'idxen=1', 'step=1',
                'ty=' + row['size'], 'th=' + row['d3'],
                'tdmask=' + row['vk8val'],
                'tlod=' + str(int(row['data'], 0))]
        if row['tex'] != '-':
            parts = row['tex'].split(',')
            args += ['tdfmt=' + parts[0], 'tnfmt=' + parts[1]]
            if len(parts) > 2 and parts[2]:
                args += ['ttiling=' + parts[2]]
        return ['csp', 'memp', '0', str(timeout)] + args
    args = ['op=' + row['op'], 'off=' + row['uo12'], 'size=' + row['size'],
            'offen=' + row['offen'], 'idxen=' + row['idxen'], 'step=' + row['step'],
            'd3=' + row['d3'],
            'data=' + row['data'], 'dstep=' + row['dstep'], 'smap=' + row['smap'],
            'read=' + row['read']]
    if row['mod'] != '-':
        args += ['bl1=1']
    if int(row['vk8'], 0):
        args += ['vk8=' + row['vk8'], 'vk8val=' + row['vk8val']]
    return ['csp', 'memp', '0', str(timeout)] + args


def words(text):
    return [int(w, 16) for w in text.split()]


def parse(stdout):
    mem, lanes, lanes2 = None, None, None
    for line in stdout.splitlines():
        if line.startswith('  mem:'):
            mem = words(line[len('  mem:'):])
        elif line.startswith('  lanes:'):
            lanes = words(line[len('  lanes:'):])
        elif line.startswith('  lanes2:'):
            lanes2 = words(line[len('  lanes2:'):])
    return mem, lanes, lanes2


def expect_lanes(spec):
    if spec.strip() == '-':
        return None
    return [None if w == '-' else int(w, 16) for w in spec.split(',')]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--timeout', type=int, default=8000)
    ap.add_argument('--only', default=None, help='substring the op must contain')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if not RUNNER.exists():
        print('mem_matrix: %s missing; build it first' % RUNNER)
        return 2
    entries = rows()
    if args.only:
        entries = [e for e in entries if args.only in e[1]['op']]
    env = dict(os.environ, LGPU_DRM_API='v2')
    bad = 0
    for n, row in entries:
        cmd = command(row, args.timeout)
        if args.dry_run:
            print('%s:%d %s' % (TABLE.name, n, ' '.join(cmd)))
            continue
        run = subprocess.run([str(RUNNER)] + cmd, capture_output=True, text=True, env=env)
        mem, lanes, lanes2 = parse(run.stdout)
        fails = []
        if run.returncode != 0:
            fails.append('exit %d %s' % (run.returncode, run.stderr.strip()[:120]))
        want = expect_lanes(row['lanes'])
        if want is not None:
            if lanes is None:
                fails.append('no lane record')
            else:
                for i, w in enumerate(want):
                    if w is not None and (i >= len(lanes) or lanes[i] != w):
                        fails.append('lane %d want 0x%08x got %s'
                                     % (i, w, '0x%08x' % lanes[i] if i < len(lanes) else 'none'))
        want2 = expect_lanes(row['lanes2'])
        if want2 is not None:
            if lanes2 is None:
                fails.append('no second lane record')
            else:
                for i, w in enumerate(want2):
                    if w is not None and (i >= len(lanes2) or lanes2[i] != w):
                        fails.append('lane2 %d want 0x%08x got %s'
                                     % (i, w, '0x%08x' % lanes2[i] if i < len(lanes2) else 'none'))
        if row['mem'].strip() != '-':
            if mem is None:
                fails.append('no memory record')
            else:
                base = int(row['read'], 0)
                for pair in row['mem'].split(','):
                    off_s, val_s = pair.split(':')
                    idx = (int(off_s, 0) - base) // 4
                    val = int(val_s, 0)
                    got = mem[idx] if 0 <= idx < len(mem) else None
                    if got != val:
                        fails.append('mem +0x%x want 0x%08x got %s'
                                     % (int(off_s, 0), val,
                                        '0x%08x' % got if got is not None else 'none'))
        name = '%s off=0x%x size=0x%x idxen=%s step=%s vk8=%s' % (
            row['op'], int(row['uo12'], 0), int(row['size'], 0), row['idxen'],
            row['step'], row['vk8'])
        if fails:
            bad += 1
            print('FAIL %s' % name)
            for f in fails:
                print('     %s' % f)
        else:
            print('ok   %s' % name)
    total = len(entries)
    if args.dry_run:
        print('%d rows, commands built' % total)
        return 0
    print('%d rows, %d fail' % (total, bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())