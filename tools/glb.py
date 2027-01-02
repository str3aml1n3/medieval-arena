"""A small glTF writer for the builders in this folder."""
import json, struct
import numpy as np


class Glb:
    """glTF, written by hand: a few plain nodes and meshes"""
    def __init__(self): self.bin = b''; self.j = dict(asset=dict(version='2.0', generator='medieval-arena tools/glb.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], buffers=[], extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'])

    def acc(self, a, kind, norm=False, target=34962):
        ct = {'float32': 5126, 'uint8': 5121, 'int8': 5120, 'uint16': 5123, 'uint32': 5125}[a.dtype.name]; self.bin += b'\0' * (-len(self.bin) % 4); raw = a.tobytes(); self.j['bufferViews'].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw), target=target) | ({'byteStride': a.strides[0]} if target == 34962 else {})); self.bin += raw; d = dict(bufferView=len(self.j['bufferViews']) - 1, componentType=ct, count=len(a), type=kind)
        if norm: d['normalized'] = True
        if kind == 'VEC3' and ct == 5126: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        self.j['accessors'].append(d); return len(self.j['accessors']) - 1

    def mesh(self, name, p, n, f, uv=None, ji=None, jw=None):
        n8 = np.zeros((len(n), 4), np.int8); n8[:, :3] = np.round(n * 127); A = dict(POSITION=self.acc(p.astype(np.float32), 'VEC3'), NORMAL=self.acc(n8, 'VEC3', True))
        if uv is not None: A['TEXCOORD_0'] = self.acc(np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16), 'VEC2', True)
        if ji is not None: z = np.zeros((len(ji), 1)); A['_JOINT'] = self.acc(np.hstack([ji, z]).astype(np.uint8), 'VEC4'); A['_WEIGHT'] = self.acc(np.round(np.hstack([jw, z]) * 255).astype(np.uint8), 'VEC4', True)
        self.j['meshes'].append(dict(name=name, primitives=[dict(attributes=A, indices=self.acc(f.reshape(-1).astype(np.uint16 if f.max() < 65535 else np.uint32), 'SCALAR', target=34963))])); return len(self.j['meshes']) - 1

    def node(self, name, parent=None, **k): self.j['nodes'].append(dict(name=name, **k)); i = len(self.j['nodes']) - 1; (self.j['scenes'][0]['nodes'] if parent is None else self.j['nodes'][parent].setdefault('children', [])).append(i); return i

    def save(self, path):
        self.j['buffers'] = [dict(byteLength=len(self.bin))]; js = json.dumps(self.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); b = self.bin + b'\0' * (-len(self.bin) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(b)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(b), 0x004E4942) + b)
