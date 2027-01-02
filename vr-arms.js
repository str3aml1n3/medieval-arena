// The player's own hands and forearms in a headset (tools/vr_arms.py -> models/vr-arms.glb, from the pictures in art/vr-arms).
//
// The hand is one skinned mesh on the 25 joints WebXR tracks plus a forearm. Tracked bare hands drive the joints directly; with
// controllers the fingers take a pose: closed round a handle, hooked on a string, held up, or at ease and following the buttons.
// The forearm with its sleeve hangs on the wrist and points at where the elbow must be, guessed from the head.
// Axes of a right arm at rest: fingers -Y, elbow +Y, thumb -Z, back of the hand +X, as in WebXR's grip space. Left = mirrored in X.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const V3 = THREE.Vector3, Q4 = THREE.Quaternion, M4 = THREE.Matrix4;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), smooth = t => (t = clamp(t, 0, 1)) * t * (3 - 2 * t);
const FINGERS = ['index', 'middle', 'ring', 'pinky'], PARTS = ['metacarpal', 'phalanx-proximal', 'phalanx-intermediate', 'phalanx-distal', 'tip'];
const THUMB = ['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip'];
export const JOINTS = ['wrist', ...THUMB, ...FINGERS.flatMap(f => PARTS.map(p => `${f}-finger-${p}`))];
const PARENT = {}; for (const c of [THUMB, ...FINGERS.map(f => PARTS.map(p => `${f}-finger-${p}`))]) c.forEach((n, i) => { PARENT[n] = i ? c[i - 1] : 'wrist'; });

// How far each finger is bent at its three joints (index to little finger), how far it stands off to the side, and the thumb
// (three angles at its root, one at each joint). The fist was fitted to a handle 31 mm thick that lies just short of the knuckles.
const pose = (f, thumb, side = [0, 0, 0, 0]) => ({ f, thumb, side });
const POSES = {
  fist: pose([[1.19, 1.53, 0.95], [1.31, 1.37, 1.11], [1.26, 1.37, 0.96], [0.97, 1.36, 0.8]], [-0.3, 0.22, 0.9, -0.32, -1.2]),
  ease: pose([[0.3, 0.38, 0.22], [0.42, 0.5, 0.28], [0.52, 0.58, 0.32], [0.58, 0.6, 0.34]], [0, 0.08, 0.25, -0.15, -0.25]),
  string: pose([[0.55, 1.42, 0.75], [0.6, 1.42, 0.75], [0.62, 1.4, 0.75], [0.95, 1.35, 0.8]], [-0.05, 0.25, 0.5, -0.45, -0.5]),
  open: pose([[-0.06, 0.1, 0.06], [-0.02, 0.1, 0.06], [0.0, 0.12, 0.08], [0.02, 0.16, 0.1]], [0, -0.1, -0.1, 0, 0], [0.07, 0.01, -0.05, -0.12]),
};
const AXIS = { x: 0.0055, y: -0.0235, tilt: 0.262, z: 0.01 }; // where the handle lies in the closed hand, and how the hand leans on it
const TILT = 0.2;                                             // the band on the sleeve: its middle, turned this far from the thumb's side towards the palm
const CUFF = { Sword: 0.014, Archer: 0.036, Wizard: 0.015 };  // and how far it starts from the sleeve's edge: between rim and strap, below the cord, along the quilting
const ELBOW = { upper: 0.3, fore: 0.27, bend: 0.85 };         // lengths (m); how far a wrist gives way

export async function loadArms({ std, mirrored, anisotropy = 4 }) {
  const loader = new THREE.TextureLoader(), T = {};
  const NAMES = ['hand-color', 'hand-normal', 'sword-color', 'sword-normal', 'sword-metal', 'archer-color', 'archer-normal', 'wizard-color', 'wizard-normal'];
  const [g] = await Promise.all([new GLTFLoader().loadAsync('models/vr-arms.glb'), ...NAMES.map(async n => {
    const t = T[n] = await loader.loadAsync(`textures/vr-${n}.jpg`); t.flipY = false; t.anisotropy = anisotropy; if (n.endsWith('color')) t.colorSpace = THREE.SRGBColorSpace;
  })]);
  const geo = n => g.scene.getObjectByName(n).geometry, rest = {}, right = {}, left = {};
  for (const n of JOINTS) { const o = g.scene.getObjectByName(n); rest[n] = { p: o.position.clone(), q: o.quaternion.clone() }; }
  for (const n of ['Hand', 'Sword', 'Archer', 'Wizard']) { right[n] = geo(n); left[n] = mirror(right[n]); }
  const look = (n, rough, k, extra = {}) => side => { // a mirrored arm has its texture the other way round, so its dents flip with it
    return std(n === 'wizard' ? 0xb4bac8 : 0xffffff, rough, 0, { map: T[`${n}-color`], normalMap: T[`${n}-normal`], normalScale: new THREE.Vector2(side * k, k), ...extra });
  };
  const mats = side => ({ Hand: look('hand', 0.62, 0.9, { envMapIntensity: 0.7 })(side), Archer: look('archer', 0.74, 1)(side), Wizard: look('wizard', 0.88, 1)(side),
    Sword: mirrored(look('sword', 1, 1, { metalness: 1, metalnessMap: T['sword-metal'], roughnessMap: T['sword-metal'] })(side)) });
  return { rest, side: { right: { geo: right, mat: mats(1) }, left: { geo: left, mat: mats(-1) } } };
}
function mirror(g) {
  const o = g.clone(), I = o.index.array;
  for (const n of ['position', 'normal']) { const a = o.attributes[n].array; for (let i = 0; i < a.length; i += 3) a[i] = -a[i]; }
  for (let i = 0; i < I.length; i += 3) { const k = I[i]; I[i] = I[i + 1]; I[i + 1] = k; }
  return o;
}
const SLEEVE = { swordsman: 'Sword', archer: 'Archer', wizard: 'Wizard' };
const SKIN = { swordsman: 0xffffff, archer: 0xfff3ea, wizard: 0xf3e6e0 };

export class Arm {
  constructor(kit, side) {
    const k = side === 'left' ? -1 : 1, set = kit.side[side], g = this.group = new THREE.Group(); this.k = k; this.side = side; this.mat = set.mat; g.visible = false; g.name = `VRArm-${side}`;
    const flip = { p: new V3(k, 1, 1), q: q => k < 0 ? new Q4(q.x, -q.y, -q.z, q.w) : q.clone() };
    this.rest = {}; for (const n of JOINTS) this.rest[n] = { p: kit.rest[n].p.clone().multiply(flip.p), q: flip.q(kit.rest[n].q) };
    this.local = {}; // each joint as seen from the one before it
    for (const n in PARENT) { const a = this.rest[PARENT[n]], b = this.rest[n], i = a.q.clone().invert(); this.local[n] = { p: b.p.clone().sub(a.p).applyQuaternion(i), q: i.multiply(b.q) }; }
    this.bones = {}; const bones = [], inv = [], one = new V3(1, 1, 1);
    for (const n of [...JOINTS, 'forearm']) {
      const b = this.bones[n] = new THREE.Bone(), r = n === 'forearm' ? { p: this.rest.wrist.p, q: new Q4() } : this.rest[n]; b.name = n; g.add(b); bones.push(b); inv.push(new M4().compose(r.p, r.q, one).invert()); b.position.copy(r.p); b.quaternion.copy(r.q);
    }
    this.hand = new THREE.SkinnedMesh(this.weights(set.geo.Hand), set.mat.Hand); this.hand.frustumCulled = false; g.add(this.hand); this.hand.bind(new THREE.Skeleton(bones, inv), new M4());
    this.sleeves = {};
    for (const n of ['Sword', 'Archer', 'Wizard']) { const m = this.sleeves[n] = new THREE.Mesh(set.geo[n], set.mat[n]); m.position.copy(this.rest.wrist.p).negate(); m.frustumCulled = false; this.bones.forearm.add(m); }
    g.traverse(o => { if (o.isMesh) o.receiveShadow = true; });
    this.toHand = this.rest.wrist.q.clone().invert(); this.now = { f: POSES.ease.f.map(a => [...a]), thumb: [...POSES.ease.thumb], side: [0, 0, 0, 0] };
    this.swing = new Q4(); this.fresh = true;
  }
  // the skin over the wrist goes over from the hand to the forearm, so that it bends and doesn't break
  weights(geo) {
    const P = geo.attributes.position, J = geo.attributes.skinIndex, W = geo.attributes.skinWeight, j = new Uint8Array(P.count * 4), w = new Float32Array(P.count * 4), F = JOINTS.length;
    for (let i = 0; i < P.count; i++) {
      const t = smooth((P.getY(i) - 0.042) / 0.028), a = [0, 1, 2, 3].map(c => [J.getComponent(i, c), W.getComponent(i, c) * (1 - t)]); if (t > 0) a[3] = [F, t];
      const s = a.reduce((x, y) => x + y[1], 0); a.forEach(([b, v], c) => { j[i * 4 + c] = b; w[i * 4 + c] = v / s; });
    }
    const g = geo.clone(); g.setAttribute('skinIndex', new THREE.BufferAttribute(j, 4)); g.setAttribute('skinWeight', new THREE.BufferAttribute(w, 4)); return g;
  }
  dress(who) { const s = SLEEVE[who] || 'Sword'; for (const n in this.sleeves) this.sleeves[n].visible = n === s; this.mat.Hand.color.setHex(SKIN[who] ?? 0xffffff); }

  // Lays a band of `mat` round the sleeve near the cuff, like a trim, over the side of the forearm the player sees; null takes
  // it off. It follows the sleeve it lies on. Its texture runs from left to right as the player sees it.
  inlay(mat) {
    const on = this.bands ||= {};
    for (const n in this.sleeves) {
      const s = this.sleeves[n], want = !!mat && s.visible; if (want && !on[n]) { on[n] = new THREE.Mesh(this.band(s, CUFF[n]), mat); on[n].receiveShadow = true; on[n].frustumCulled = false; this.bones.forearm.add(on[n]); }
      if (on[n]) on[n].visible = want;
    }
  }
  band(sleeve, at) {
    const NU = 28, NV = 4, ARC = 2.5, WIDE = 0.019, LIFT = 0.0009, k = this.k, geo = sleeve.geometry, off = sleeve.position; geo.computeBoundingBox();
    const from = geo.boundingBox.min.y + off.y + at, probe = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })), ray = new THREE.Raycaster();
    const dir = i => { const a = TILT + (i / NU - 0.5) * ARC * -k; return new V3(-Math.sin(a) * k, 0, -Math.cos(a)); }; // angle 0: the thumb's side, more = towards the palm
    const R = []; for (let i = 0; i <= NU; i++) for (let j = 0; j <= NV; j++) {
      const d = dir(i); ray.set(new V3(0, from + WIDE * j / NV, 0).addScaledVector(d, 0.2).sub(off), d.clone().negate()); const h = ray.intersectObject(probe)[0]; R.push(h && h.distance < 0.19 ? 0.2 - h.distance : 0.045);
    }
    const at2 = (i, j) => R[clamp(i, 0, NU) * (NV + 1) + clamp(j, 0, NV)], pos = [], uv = [], idx = [];
    for (let i = 0; i <= NU; i++) for (let j = 0; j <= NV; j++) {
      const r = Math.max(at2(i, j), (at2(i - 1, j) + at2(i + 1, j) + at2(i, j - 1) + at2(i, j + 1)) / 4) + LIFT, d = dir(i); // never inside the sleeve
      pos.push(d.x * r, from + WIDE * j / NV, d.z * r); uv.push(i / NU, 1 - j / NV);
      if (i < NU && j < NV) { const a = i * (NV + 1) + j, b = a + NV + 1; idx.push(a, a + 1, b, b, a + 1, b + 1); }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
  }

  // a tracked hand: `joints` as three.js hands them out. Without turns of their own (simulated ones) these follow from the places.
  track(joints) {
    const at = n => joints[n] && joints[n].visible !== false ? joints[n] : null; if (!at('wrist')) return false;
    const real = at('wrist').matrixAutoUpdate === false, up = A.set(0, 0, 0);
    if (!real) { const w = at('wrist').position, i = at('index-finger-phalanx-proximal'), p = at('pinky-finger-phalanx-proximal'); if (!i || !p) return false; up.crossVectors(B.subVectors(i.position, w), C.subVectors(p.position, w)).normalize().multiplyScalar(-this.k); }
    for (const n of JOINTS) {
      const j = at(n), b = this.bones[n]; if (!j) { const r = this.local[n], q = this.bones[PARENT[n]]; if (q) this.chain(b, q, r); continue; }
      if (real) { j.matrix.decompose(b.position, b.quaternion, S); continue; }
      b.position.copy(j.position); const next = n === 'wrist' ? 'middle-finger-phalanx-proximal' : Object.keys(PARENT).find(x => PARENT[x] === n), o = next && at(next);
      if (o) { const z = B.subVectors(j.position, o.position).normalize(), x = C.crossVectors(up, z).normalize(); b.quaternion.setFromRotationMatrix(M.makeBasis(x, D.crossVectors(z, x), z)); } else if (PARENT[n]) b.quaternion.copy(this.bones[PARENT[n]].quaternion);
    }
    return true;
  }
  chain(b, parent, r, e) { b.position.copy(r.p).applyQuaternion(parent.quaternion).add(parent.position); b.quaternion.copy(parent.quaternion).multiply(r.q); if (e) b.quaternion.multiply(e); }

  // round a controller: `pos` and `quat` of its grip, `handle` the middle of what the hand closes on in the grip's space
  hold(pos, quat, handle, name, buttons, dt) {
    const k = this.k, want = POSES[name] || POSES.ease, now = this.now, s = this.fresh ? 1 : 1 - Math.exp(-20 * Math.max(dt, 1 / 120)), free = name === 'ease';
    const to = (v, t) => v + (t - v) * s;
    FINGERS.forEach((_, i) => { // the trigger bends the index finger, the grip button the others
      const c = free ? clamp(i ? buttons.grip : buttons.trigger, 0, 1) * 0.92 : 0; for (let j = 0; j < 3; j++) now.f[i][j] = to(now.f[i][j], want.f[i][j] + (POSES.fist.f[i][j] - want.f[i][j]) * c); now.side[i] = to(now.side[i], want.side[i] * (1 - c));
    });
    for (let j = 0; j < 5; j++) now.thumb[j] = to(now.thumb[j], want.thumb[j]);
    // the hand as it lies round the handle
    Qa.setFromAxisAngle(X, AXIS.tilt); A.set(AXIS.x * k, AXIS.y, 0); const w = this.bones.wrist, r = this.rest.wrist;
    Qb.copy(quat).multiply(Qa); w.position.copy(r.p).applyQuaternion(Qa).sub(A).add(B.set(handle.x, handle.y, AXIS.z)).applyQuaternion(quat).add(pos); w.quaternion.copy(Qb).multiply(r.q);
    FINGERS.forEach((f, i) => { let p = w; PARTS.forEach((part, j) => {
      const n = `${f}-finger-${part}`, b = this.bones[n]; this.chain(b, p, this.local[n], j > 0 && j < 4 ? Qc.setFromEuler(E.set(-now.f[i][j - 1], j === 1 ? now.side[i] * k : 0, 0)) : null); p = b;
    }); });
    let p = w; const t = now.thumb; THUMB.forEach((n, j) => { const b = this.bones[n]; this.chain(b, p, this.local[n], j === 0 ? Qc.setFromEuler(E.set(t[0], t[1] * k, t[2] * k)) : j < 3 ? Qc.setFromEuler(E.set(t[2 + j], 0, 0)) : null); p = b; });
    return true;
  }
  // points the forearm at the elbow: two bones from a shoulder under the head, the elbow hanging down and a little outwards
  reach(head, yaw, dt) {
    const w = this.bones.wrist, f = this.bones.forearm, k = this.k, hq = Qa.copy(w.quaternion).multiply(this.toHand), along = D.set(0, 1, 0).applyQuaternion(hq); // from the hand towards the forearm
    const sh = A.set(0.17 * k, -0.24, 0.04).applyAxisAngle(Y, yaw).add(head), to = B.subVectors(w.position, sh), len = Math.max(to.length(), 1e-3), d = clamp(len, 0.12, ELBOW.upper + ELBOW.fore - 0.004); to.divideScalar(len);
    const a = (ELBOW.upper ** 2 - ELBOW.fore ** 2 + d * d) / (2 * d), h = Math.sqrt(Math.max(ELBOW.upper ** 2 - a * a, 0));
    const pole = C.set(0.45 * k, -1, 0.25).applyAxisAngle(Y, yaw); pole.addScaledVector(to, -pole.dot(to)).normalize();
    const el = sh.addScaledVector(to, a * len / d).addScaledVector(pole, h), dir = el.sub(w.position).normalize();
    Qb.setFromUnitVectors(along, dir); const turn = 2 * Math.acos(clamp(Math.abs(Qb.w), 0, 1)); if (turn > ELBOW.bend) Qb.slerp(Qc.identity(), 1 - ELBOW.bend / turn); // a wrist only gives so far
    // kept in the hand's own space, so that it follows a swing at once and only settles slowly
    Qb.premultiply(Qc.copy(hq).invert()).multiply(hq); if (this.fresh) this.swing.copy(Qb); else this.swing.slerp(Qb, 1 - Math.exp(-14 * Math.max(dt, 1 / 120)));
    f.position.copy(w.position); f.quaternion.copy(hq).multiply(this.swing); this.fresh = false;
  }
}
const A = new V3(), B = new V3(), C = new V3(), D = new V3(), S = new V3(), X = new V3(1, 0, 0), Y = new V3(0, 1, 0), Qa = new Q4(), Qb = new Q4(), Qc = new Q4(), M = new M4(), E = new THREE.Euler();
