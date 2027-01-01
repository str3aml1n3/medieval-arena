// Lighter versions of the characters for VR, used when they stand further off:  node tools/build_lods.mjs
// (needs `npm install meshoptimizer` somewhere Node finds it). Run it again after any change to a file in models/.
//
// Each version is only a shorter list of triangles over the model's own vertices, so skinning, textures and cloth work
// unchanged. They all go into models/lods.bin; models/lods.json says where each begins. A mesh is known by its numbers of
// triangles and vertices, so lists left over from an older model are never used by mistake: that model is just drawn whole.
import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module'; import { pathToFileURL } from 'node:url';
const ROOT = path.resolve(path.dirname(process.argv[1]), '..'), MODELS = path.join(ROOT, 'models');
const { MeshoptSimplifier: S } = await import(pathToFileURL(createRequire(path.join(process.cwd(), 'x.js')).resolve('meshoptimizer')).href).then(m => m.MeshoptSimplifier ? m : m.default);
await S.ready;
const LEVELS = [[0.45, 0.004], [0.16, 0.012], [0.06, 0.03]]; // [share of the triangles to aim for, most it may move a surface (share of the model's size)]
const TYPES = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }, SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
function accessor(j, bin, i) {
  const a = j.accessors[i], v = j.bufferViews[a.bufferView], T = TYPES[a.componentType], n = SIZE[a.type], step = v.byteStride || n * T.BYTES_PER_ELEMENT, out = new T(a.count * n);
  for (let k = 0; k < a.count; k++) { const o = (v.byteOffset || 0) + (a.byteOffset || 0) + k * step; out.set(new T(bin.slice(o, o + n * T.BYTES_PER_ELEMENT).buffer), k * n); }
  return out;
}
const parts = [], index = {}, twice = new Set(); let at = 0;
// (not the arms in VR: they are always close, and the left one is the right one turned inside out)
for (const f of fs.readdirSync(MODELS).filter(f => f.endsWith('.glb') && f !== 'vr-arms.glb').sort()) {
  const b = fs.readFileSync(path.join(MODELS, f)), len = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + len)), bin = new Uint8Array(b.subarray(28 + len));
  for (const m of j.meshes) for (const p of m.primitives) {
    const idx = Uint32Array.from(accessor(j, bin, p.indices)), pos = Float32Array.from(accessor(j, bin, p.attributes.POSITION)), key = `${idx.length / 3}:${pos.length / 3}`;
    if (idx.length / 3 < 3000) continue;
    if (twice.has(key) || index[key]) { twice.add(key); delete index[key]; console.log(f, m.name, key, 'shares its numbers with another mesh: left whole'); continue; }
    index[key] = [];
    for (const [share, err] of LEVELS) {
      const [out, e] = S.simplify(idx, pos, 3, Math.floor(idx.length / 3 * share) * 3, err, []);
      const u16 = Uint16Array.from(out); parts.push(Buffer.from(u16.buffer)); index[key].push([at, out.length]); at += out.length;
      console.log(f, m.name, key, '->', out.length / 3, 'error', e.toFixed(4));
    }
    if (pos.length / 3 > 65535) throw new Error('more than 65535 vertices');
  }
}
fs.writeFileSync(path.join(MODELS, 'lods.bin'), Buffer.concat(parts)); fs.writeFileSync(path.join(MODELS, 'lods.json'), JSON.stringify(index) + '\n');
console.log((at * 2 / 1e6).toFixed(2), 'MB');
