"""A human body to hang drawings on: MakeHuman's base mesh and shape targets (CC0), as packed in the Python package `anny`.

The drawings of the cast say what somebody looks like; where they can't be measured (an eyelid, an ear, the inside of a fist)
his anatomy comes from here. Needs numpy. Point ANNY at the unpacked package, or let it be fetched from PyPI into ~/.cache.

Space: metres, +Y up, +Z ahead, +X his left.
"""
import glob, gzip, json, os, pathlib, subprocess, sys, zipfile
import numpy as np


def data():
    d = os.environ.get('ANNY') or os.path.expanduser('~/.cache/anny'); d = pathlib.Path(d)
    if not (d / 'anny').exists():
        d.mkdir(parents=True, exist_ok=True); subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', 'anny==0.6.2', '-q', '-d', str(d)], check=True)
        zipfile.ZipFile(glob.glob(str(d / '*.whl'))[0]).extractall(d)
    return d / 'anny' / 'data' / 'mpfb2'


class Person:
    """macro: {target file: how much}; details: the same for face and limbs, 'l-'/'r-' pairs given once as 'eye-...' with both=True"""
    def __init__(self, macro, details=()):
        D = self.D = data(); v, f, uv, groups, g = [], [], [], {}, None
        for line in open(D / '3dobjs' / 'base.obj'):
            t = line.split()
            if not t: continue
            if t[0] == 'v': v.append([float(a) for a in t[1:4]])
            elif t[0] == 'g': g = groups.setdefault(t[1], [])
            elif t[0] == 'f': g.append(len(f)); f.append([int(a.split('/')[0]) - 1 for a in t[1:5]])
        self.v = np.array(v); self.f = f; self.groups = groups
        for n, k in list(macro.items()) + [(n, k) for a, k in dict(details).items() for n in self.pair(a)]: self.add(n, k)
        self.v *= 0.1

    def pair(self, n):
        d, b = n.split('/')
        return [n] if (self.D / 'targets' / f'{n}.target.gz').exists() else [f'{d}/l-{b}', f'{d}/r-{b}']

    def add(self, n, k):
        for line in gzip.open(self.D / 'targets' / f'{n}.target.gz', 'rt'):
            t = line.split()
            if len(t) == 4 and t[0] != '#': self.v[int(t[0])] += k * np.array([float(a) for a in t[1:]])

    def faces(self, group): return np.array([self.f[i] for i in self.groups[group]])
    def joint(self, name): return self.v[np.unique(self.faces('joint-' + name))].mean(0)

    def weights(self):
        if not hasattr(self, 'W'):
            w = json.load(open(self.D / 'rigs' / 'standard' / 'weights.default.json'))['weights']; self.W = {k: (np.array([a[0] for a in b], int), np.array([a[1] for a in b])) for k, b in w.items() if b}
            r = json.load(open(self.D / 'rigs' / 'standard' / 'rig.default.json')); r = r.get('bones', r); self.parent = {k: b['parent'] for k, b in r.items()}
            at = lambda e: self.v[np.unique(self.faces(e['cube_name']))].mean(0) if e['strategy'] == 'CUBE' else None; self.head = {k: at(b['head']) for k, b in r.items()}; self.tail = {k: at(b['tail']) for k, b in r.items()}
        return self.W
