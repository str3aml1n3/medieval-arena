// The archer and the wizard: their models, what they carry, how they hold it, and what they shoot.
//
// Their bodies are built like the swordsman's (tools/build_cast.py -> models/<who>.glb, same joints), so they walk, fall and
// breathe with his poses. What differs lives here. They fight through the same strikes, chains and controls as he does:
// SWINGS entries with a `shot` let something fly at the moment his blade would land.
//
// Their hands are led, not posed: `hold` says where each fist goes and how what it holds is turned (in the fighter's own
// frame: +Z ahead, +X his left), and a two-bone solver bends the arms to get there. So the string stays in the archer's
// fingers and the arrow points at what it will hit.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const V3 = THREE.Vector3, Q4 = THREE.Quaternion;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), lerp = (a, b, t) => a + (b - a) * t, smooth = t => (t = clamp(t, 0, 1)) * t * (3 - 2 * t);
const rand = (a, b) => a + Math.random() * (b - a);
const mix = (a, b, t) => a.map((v, i) => lerp(v, b[i], t));
const grips = (a, b, t) => ({ at: mix(a.at, b.at, t), dir: mix(a.dir, b.dir, t), up: mix(a.up, b.up, t), pole: mix(a.pole, b.pole, t) });

// ---- shapes
// a tube along a path: at(u) gives the middle, width and thickness there, for u from 0 to 1
function tube(at, rings = 24, sides = 8) {
  const pos = [], uv = [], idx = [], P = [], T = new V3(), X = new V3(), Y = new V3();
  for (let i = 0; i <= rings; i++) P.push(at(i / rings));
  for (let i = 0; i <= rings; i++) {
    const a = P[Math.max(0, i - 1)].p, b = P[Math.min(rings, i + 1)].p, { p, w, t = w } = P[i];
    T.subVectors(b, a).normalize(); X.set(1, 0, 0).addScaledVector(T, -T.x).normalize(); Y.crossVectors(T, X);
    for (let k = 0; k <= sides; k++) { const c = Math.cos(k / sides * 2 * Math.PI) * w, s = Math.sin(k / sides * 2 * Math.PI) * t; pos.push(p.x + X.x * c + Y.x * s, p.y + X.y * c + Y.y * s, p.z + X.z * c + Y.z * s); uv.push(k / sides, i / rings); }
  }
  for (let i = 0; i < rings; i++) for (let k = 0; k < sides; k++) { const a = i * (sides + 1) + k, b = a + sides + 1; idx.push(a, a + 1, b, b, a + 1, b + 1); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
// several geometries as one
function join(list) {
  const out = new THREE.BufferGeometry(), idx = []; let n = 0; const A = { position: [], normal: [], uv: [] };
  for (const g of list) { for (const k in A) A[k].push(g.attributes[k].array); const I = g.index ? g.index.array : Array.from({ length: g.attributes.position.count }, (_, i) => i); for (const i of I) idx.push(i + n); n += g.attributes.position.count; }
  for (const k in A) { const all = new Float32Array(A[k].reduce((s, a) => s + a.length, 0)); let o = 0; for (const a of A[k]) { all.set(a, o); o += a.length; } out.setAttribute(k, new THREE.BufferAttribute(all, k === 'uv' ? 2 : 3)); }
  out.setIndex(idx); return out;
}

// The bow in its own axes: the fist at the origin, the limbs along Z, the arrow leaves along -Y, the string at +Y.
const BRACE = 0.17, PULL = 0.43; // from grip to string at rest, and how much further it is drawn
const limb = (side, pull) => u => {
  const bend = lerp(0.085, 0.3, pull), z = lerp(0.70, 0.60, pull), y = bend * Math.pow(u, 1.8) * (1 - 0.16 * smooth((u - 0.72) / 0.28)) + (1 - pull * 0.6) * 0.03 * Math.sin(Math.PI * Math.min(1, u * 1.1)) * -1;
  const body = 1 - 0.55 * u; return { p: new V3(0, y, side * (0.045 + (z - 0.045) * u)), w: 0.0165 * body + 0.002, t: 0.0125 * body + 0.002 };
};
const nockY = pull => BRACE + PULL * pull;
function strings(pull) {
  const tip = s => limb(s, pull)(0.975).p, mid = new V3(0, nockY(pull), 0);
  return join([1, -1].map(s => tube(u => ({ p: tip(s).lerp(mid, u), w: 0.0017 }), 2, 5)));
}
const morphing = f => { const g = f(0); g.morphAttributes.position = [f(1).attributes.position]; return g; };
function arrowShape(long = 0.74) { // nock at the origin, flies along -Y
  const shaft = new THREE.CylinderGeometry(0.0042, 0.0042, long, 7); shaft.translate(0, -long / 2, 0);
  const vane = k => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([0.004, -0.03, 0, 0.022, -0.035, 0, 0.022, -0.095, 0, 0.004, -0.125, 0], 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2)); g.setIndex([0, 1, 2, 0, 2, 3]); g.computeVertexNormals(); g.rotateY(k * 2 * Math.PI / 3 + 0.5); return g; };
  const head = new THREE.ConeGeometry(0.011, 0.055, 4); head.rotateX(Math.PI); head.scale(1, 1, 0.45); head.translate(0, -0.765, 0);
  return { shaft, vanes: join([0, 1, 2].map(vane)), head };
}

export function createCast(g) {
  const { std, scene, P, hero, beasts, fxAdd, fxDust, net, nz, tn, groundH, SFX } = g;
  const loader = new THREE.TextureLoader(), templates = {}, still = new V3(), tV = new V3(), tW = new V3();
  const canvas = (w, h, draw) => { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t; };
  // ---- materials, made when first needed
  let M = null;
  function materials() {
    if (M) return M;
    const grain = canvas(64, 512, (x, w, h) => { x.fillStyle = '#a58a6a'; x.fillRect(0, 0, w, h); for (let i = 0; i < 150; i++) { x.strokeStyle = `rgba(${Math.random() < 0.6 ? '40,24,12' : '214,186,146'},${rand(0.08, 0.3)})`; x.lineWidth = rand(0.5, 2.2); const a = rand(0, w), y = rand(-80, h); x.beginPath(); x.moveTo(a, y); x.bezierCurveTo(a + rand(-5, 5), y + 60, a + rand(-5, 5), y + 120, a + rand(-4, 4), y + rand(90, 260)); x.stroke(); } });
    grain.wrapS = grain.wrapT = THREE.RepeatWrapping; grain.anisotropy = 8;
    const glow = canvas(128, 128, (x, w) => { const r = x.createRadialGradient(w / 2, w / 2, 0, w / 2, w / 2, w / 2); r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.18, 'rgba(255,255,255,.75)'); r.addColorStop(0.45, 'rgba(255,255,255,.2)'); r.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = r; x.fillRect(0, 0, w, w); });
    const ward = canvas(512, 512, (x, w) => {
      const c = w / 2, r = x.createRadialGradient(c, c, 40, c, c, c); r.addColorStop(0, 'rgba(90,150,255,.10)'); r.addColorStop(0.8, 'rgba(90,160,255,.30)'); r.addColorStop(0.93, 'rgba(170,215,255,.6)'); r.addColorStop(1, 'rgba(90,150,255,0)');
      x.fillStyle = r; x.fillRect(0, 0, w, w); x.strokeStyle = 'rgba(205,232,255,.85)'; x.lineWidth = 3;
      for (const q of [0.9, 0.7]) { x.beginPath(); x.arc(c, c, c * q, 0, 7); x.stroke(); }
      for (const o of [0, 1]) { x.beginPath(); for (let i = 0; i <= 3; i++) { const a = (i / 3 + o / 6) * 2 * Math.PI; x[i ? 'lineTo' : 'moveTo'](c + Math.cos(a) * c * 0.7, c + Math.sin(a) * c * 0.7); } x.stroke(); }
      x.lineWidth = 4; for (let i = 0; i < 24; i++) { x.save(); x.translate(c, c); x.rotate(i / 24 * 2 * Math.PI); x.translate(0, -c * 0.8); x.beginPath(); const s = 12; x.moveTo(-s * (i % 2), -s); x.lineTo(0, s); x.moveTo(-s * 0.6, s * (i % 3 - 1) * 0.5); x.lineTo(s * 0.6, -s * 0.3); if (i % 3 === 0) { x.moveTo(s * 0.6, -s); x.lineTo(s * 0.6, s * 0.4); } x.stroke(); x.restore(); }
    });
    const add = o => new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false, fog: false, ...o });
    const sprite = (color, opacity) => new THREE.SpriteMaterial({ map: glow, color, opacity, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false, fog: false });
    const leather = (c, k = 0.85) => std(c, k, 0, g.leather() ? { normalMap: g.leather(), normalScale: new THREE.Vector2(0.8, 0.8) } : {});
    return (M = {
      yew: std(0x6e4726, 0.5, 0, { map: grain }), staff: std(0x6b4a30, 0.8, 0, { map: grain }), ash: std(0xd8bd8e, 0.7), string: std(0xd9ccb0, 0.8), leather: leather(0x5a3620), dark: leather(0x3a2416),
      vane: std(0xb9b2a0, 0.9, 0, { side: THREE.DoubleSide }), steel: std(0x9aa0a6, 0.45, 0.9, { envMapIntensity: 0.8 }), brass: std(0x8a6a38, 0.5, 0.85, { envMapIntensity: 0.6 }),
      crystal: std(0x3f7cff, 0.12, 0.1, { emissive: 0x2b62ff, emissiveIntensity: 1.5, flatShading: true }), ward: add({ map: ward, color: 0x9cc8ff }),
      halo: sprite(0x4f8cff, 0.75), boltCore: sprite(0xe4f0ff, 1), boltHalo: sprite(0x3f7dff, 0.9), fireCore: sprite(0xfff0c0, 1), fireHalo: sprite(0xff6a1c, 0.95),
      streak: add({ color: 0xffedc8, opacity: 0.16 }),
    });
  }
  const mesh = (geo, mat, parent, at = null, shadow = true) => { const m = new THREE.Mesh(geo, mat); if (at) m.position.set(...at); m.castShadow = m.receiveShadow = shadow; if (mat.transparent) m.layers.set(1); parent.add(m); return m; };
  const spriteOf = (mat, size, parent) => { const s = new THREE.Sprite(mat); s.scale.setScalar(size); s.layers.set(1); parent?.add(s); return s; };

  // ---- what they carry
  const shape = {}; // geometry is built once and shared
  function makeArrow(inQuiver = false) { // (in the quiver, only as much of it as can be seen)
    const m = materials(), s = inQuiver ? shape.stub ||= arrowShape(0.3) : shape.arrow ||= arrowShape(), o = new THREE.Group(); mesh(s.shaft, m.ash, o); mesh(s.vanes, m.vane, o, null, false); if (!inQuiver) mesh(s.head, m.steel, o); return o;
  }
  function makeBow() {
    const m = materials(), o = new THREE.Group(), nock = new THREE.Object3D(); nock.position.y = BRACE; o.add(nock);
    shape.limbs ||= morphing(pull => join([1, -1].map(s => tube(limb(s, pull), 26, 8)))); shape.string ||= morphing(strings);
    shape.grip ||= tube(u => ({ p: new V3(0, -0.004 * Math.sin(u * Math.PI), lerp(-0.075, 0.075, u)), w: 0.017 + 0.002 * Math.sin(u * Math.PI), t: 0.019 + 0.003 * Math.sin(u * Math.PI) }), 10, 10);
    shape.wrap ||= join([1, -1].flatMap(s => [0.12, 0.6].map(u => tube(v => { const q = limb(s, 0)(u + v * 0.035); return { p: q.p, w: q.w + 0.002, t: q.t + 0.002 }; }, 2, 8))));
    const bent = [mesh(shape.limbs, m.yew, o), mesh(shape.string, m.string, o)]; mesh(shape.grip, m.leather, o);
    // the limbs bend as far as the string is drawn: whoever moves the nock (the archer, or a companion's picture of him) bends the bow
    for (const b of bent) { b.frustumCulled = false; b.onBeforeRender = () => { b.morphTargetInfluences[0] = clamp((nock.position.y - BRACE) / PULL, 0, 1.05); }; }
    const arrow = makeArrow(); arrow.position.x = -0.021; nock.add(arrow); arrow.visible = false;
    return { bow: o, nock, arrow };
  }
  function makeQuiver() {
    const m = materials(), o = new THREE.Group(), s = shape.quiver ||= {
      tube: tube(u => ({ p: new V3(0, lerp(-0.34, 0.2, u), 0), w: lerp(0.043, 0.058, u), t: lerp(0.036, 0.048, u) }), 12, 14), end: new THREE.SphereGeometry(0.043, 14, 8).scale(1, 0.5, 0.85).translate(0, -0.34, 0),
      bands: join([-0.3, 0.02, 0.19].map(y => { const r = lerp(0.043, 0.058, (y + 0.34) / 0.54); return tube(u => ({ p: new V3(0, y + lerp(-0.012, 0.012, u), 0), w: r + 0.004, t: r * 0.83 + 0.004 }), 1, 14); })),
      inside: new THREE.CircleGeometry(0.055, 14).rotateX(-Math.PI / 2).scale(1, 1, 0.83).translate(0, 0.17, 0),
    };
    mesh(s.tube, m.leather, o); mesh(s.end, m.leather, o); mesh(s.bands, m.dark, o); mesh(s.inside, m.dark, o, null, false);
    [[0, 0], [0.028, 0.012], [-0.028, 0.01], [0.012, -0.022], [-0.014, -0.02], [0.002, 0.026], [0.034, -0.012]].forEach(([x, z], i) => { const a = makeArrow(true); a.position.set(x, 0.31 + (i * 0.37 % 1) * 0.045, z); a.rotation.set(z * 1.6, i * 1.9, -x * 1.6); o.add(a); });
    return o;
  }
  function makeStaff() {
    const m = materials(), o = new THREE.Group(), T = 0.72; // the crystal sits T above the fist
    shape.staff ||= join([tube(u => { const z = lerp(-1.02, 0.6, u), k = Math.sin(z * 9) * Math.sin(z * 3.3 + 1); return { p: new V3(0.007 * Math.sin(z * 5), 0.007 * Math.cos(z * 4.1), z), w: 0.0165 + 0.0035 * u + 0.0018 * k, t: 0.0165 + 0.0035 * u - 0.0015 * k }; }, 60, 9),
      ...[0, 1, 2, 3].map(i => { const a = i * Math.PI / 2 + 0.4; return tube(u => { const r = 0.012 + 0.062 * Math.sin(Math.min(1, u * 1.12) * Math.PI * 0.86), tw = a + u * 0.9; return { p: new V3(Math.cos(tw) * r, Math.sin(tw) * r, 0.58 + u * (i % 2 ? 0.25 : 0.21)), w: 0.0125 * (1 - 0.72 * u) }; }, 16, 7); })]);
    shape.bands ||= join([[-1.0, 0.021, 0.03], [0.585, 0.025, 0.014], [0.12, 0.0215, 0.007], [-0.12, 0.0215, 0.007]].map(([z, r, h]) => tube(u => ({ p: new V3(0.007 * Math.sin(z * 5), 0.007 * Math.cos(z * 4.1), z + lerp(-h, h, u)), w: r }), 1, 12)));
    shape.grip2 ||= tube(u => { const z = lerp(-0.115, 0.115, u); return { p: new V3(0.007 * Math.sin(z * 5), 0.007 * Math.cos(z * 4.1), z), w: 0.0205 }; }, 8, 10);
    shape.crystal ||= new THREE.OctahedronGeometry(0.045).scale(1, 1, 1.55).rotateZ(0.5);
    mesh(shape.staff, m.staff, o); mesh(shape.bands, m.brass, o); mesh(shape.grip2, m.dark, o); mesh(shape.crystal, m.crystal, o, [0, 0, T], false);
    const halo = spriteOf(m.halo, 0.34, o); halo.position.z = T; return { staff: o, halo, tip: T };
  }

  // ---- loading and building
  async function load(id) {
    const T = {}, tex = async n => { try { const t = await loader.loadAsync(`textures/${id}-${n}.jpg`); t.flipY = false; t.anisotropy = 8; if (n.endsWith('color')) t.colorSpace = THREE.SRGBColorSpace; T[n] = t; } catch (e) { console.warn(`${id}-${n}.jpg failed to load`, e); } };
    const [h] = await Promise.all([new GLTFLoader().loadAsync(`models/${id}.glb`), ...['', 'skin-'].flatMap(k => [tex(k + 'color'), tex(k + 'normal'), tex(k + 'metal')])]);
    templates[id] = { scene: h.scene, tex: T };
  }
  function body(id) {
    const { scene: tpl, tex } = templates[id], cloth = { off: { value: new V3() }, flut: { value: 0 }, t: { value: 0 } };
    const dress = (k, more) => { // one sheet for his clothes, one for his head, hands and hair
      const [color, normal, metal] = ['color', 'normal', 'metal'].map(n => tex[k + n]), mat = std(0xffffff, 1, metal ? 0.9 : 0, { vertexColors: true, map: color || null, roughnessMap: metal || null, metalnessMap: metal || null, envMapIntensity: 0.55, ...(normal ? { normalMap: normal, normalScale: new THREE.Vector2(1, 1) } : {}), ...more });
      g.rimHighlight(mat, 0x9fc8ff).userData.rimC.value.multiplyScalar(0.4); g.clothMotion(mat, cloth); return mat;
    };
    const clothes = dress('', { side: THREE.DoubleSide }), skin = dress('skin-');
    const model = tpl.clone(true), f = n => model.getObjectByName(n); model.traverse(o => { if (o.isMesh) o.material = o.name === 'Skin' ? skin : clothes; });
    const root = new THREE.Group(); root.rotation.order = 'YXZ'; root.add(model);
    const j = { hips: f('Hips'), spine: f('Spine'), neck: f('Neck'), lSh: f('ShoulderL'), lEl: f('ElbowL'), lHa: f('HandL'), rSh: f('ShoulderR'), rEl: f('ElbowR'), rHa: f('HandR'), lHip: f('HipL'), lKn: f('KneeL'), rHip: f('HipR'), rKn: f('KneeR') };
    g.bendBody(model, f, null); j.lAn = f('AnkleL'); j.rAn = f('AnkleR');
    return { root, j, cloth, ranged: true, grips: { l: new V3(...j.lHa.userData.grip), r: new V3(...j.rHa.userData.grip) } };
  }
  const point = (parent, x, y, z) => { const o = new THREE.Object3D(); o.position.set(x, y, z); parent.add(o); return o; };
  function buildArcher() {
    const R = body('archer'), { bow, nock, arrow } = makeBow(), quiver = makeQuiver(), sheath = new THREE.Group();
    quiver.position.set(-0.1, 0.16, -0.215); quiver.rotation.set(0.1, 0, 0.3); R.j.spine.add(quiver);
    sheath.position.set(0.035, 0.1, -0.275); sheath.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new V3(0, 0, -1), new V3(-0.86, 0.5, 0), new V3(0.5, 0.86, 0))); R.j.spine.add(sheath); sheath.add(bow);
    Object.assign(R, { sword: bow, nock, arrow, sheath, hand: R.j.lHa, grip: R.grips.l, bladeMat: { emissive: new THREE.Color() }, netParts: [nock, arrow], netSpots: [bow, nock],
      swordTip: point(bow, 0, -0.1, 0.35), swordBase: point(bow, 0, 0, -0.3), swordMid: point(bow, 0, -0.02, 0), ...KIT.archer });
    return holding(R);
  }
  function buildWizard() {
    const R = body('wizard'), { staff, halo, tip } = makeStaff(), m = materials(), ward = mesh(shape.ward ||= new THREE.CircleGeometry(0.72, 40), m.ward, R.root, [0.02, 1.16, 0.72], false);
    ward.visible = false; R.j.rHa.add(staff); staff.position.copy(R.grips.r);
    Object.assign(R, { sword: staff, halo, ward, sheath: R.j.rHa, hand: R.j.rHa, grip: R.grips.r, bladeMat: { emissive: new THREE.Color() }, netParts: [ward],
      swordTip: point(staff, 0, 0, tip), swordBase: point(staff, 0, 0, 0.2), swordMid: point(staff, 0, 0, 0.5), ...KIT.wizard });
    return holding(R);
  }

  // ---- poses and strikes of their own; what isn't here is the swordsman's
  const pose = g.pose;
  const legs = { lHip: [-0.3, 0, 0.07], lKn: [0.34, 0, 0], rHip: [0.26, 0, -0.1], rKn: [0.14, 0, 0] };
  const KIT = {
    archer: {
      weapon: 'BOW', hint: 'Trigger at the string, then pull', vrOff: true, combo: ['quick', 'quick2', 'power'], sides: ['shotL', 'shotR'], guardCost: 1.5,
      swings: {
        quick: { shot: 'arrow', aim: 'aim', times: [0.34, 0.06, 0.42], dmg: 0.85, lunge: 0 }, quick2: { shot: 'arrow', aim: 'aim', times: [0.3, 0.06, 0.42], dmg: 0.9, lunge: 0 },
        power: { shot: 'pierce', aim: 'aim', times: [0.62, 0.07, 0.6], dmg: 1.9, lunge: 0, heavy: true },
        shotL: { shot: 'arrow', aim: 'aim', times: [0.34, 0.06, 0.4], dmg: 0.8, lunge: 0, side: -1 }, shotR: { shot: 'arrow', aim: 'aim', times: [0.34, 0.06, 0.4], dmg: 0.8, lunge: 0, side: 1 },
      },
      poses: {
        atEase: pose({ hipR: [0, 0.1, 0.07], spine: [0.01, -0.06, -0.1], neck: [0.02, 0.08, 0.05], lSh: [0.06, 0, 0.2], lEl: [-0.28, 0, 0], rSh: [0.04, 0, -0.15], rEl: [-0.34, 0, 0], lHip: [0.02, 0.1, -0.05], rHip: [-0.22, -0.3, -0.19], rKn: [0.36, 0, 0], hy: -0.045 }),
        stance: pose({ hipR: [0, -0.3, 0], spine: [0.08, -0.28, 0], neck: [0.02, 0.52, 0], lSh: [-0.5, 0, 0.3], lEl: [-0.7, 0, 0], rSh: [-0.4, 0, -0.3], rEl: [-1.2, 0, 0], ...legs, hy: -0.06 }),
        aim: pose({ hipR: [0, -0.5, 0], spine: [0.0, -0.72, 0], neck: [0.02, 1.1, 0], lHip: [-0.34, 0, 0.1], lKn: [0.34, 0, 0], rHip: [0.3, 0, -0.12], rKn: [0.14, 0, 0], hy: -0.06 }),
        block: pose({ spine: [0.14, -0.15, 0], neck: [-0.04, 0.12, 0], lHip: [-0.5, 0, 0.06], lKn: [0.68, 0, 0], rHip: [0.42, 0, -0.08], rKn: [0.1, 0, 0], hy: -0.1 }),
      },
    },
    wizard: {
      weapon: 'STAFF', hint: 'Trigger: bolt · hold: fire', combo: ['bolt', 'bolt2', 'fireball'], stride: 0.68, sides: ['fanL', 'fanR'], guardCost: 1,
      swings: {
        bolt: { shot: 'bolt', aim: 'cast', from: 'castW', times: [0.3, 0.1, 0.42], dmg: 0.95, lunge: 0.25 }, bolt2: { shot: 'bolt', aim: 'cast', from: 'castL', times: [0.28, 0.1, 0.42], dmg: 1, lunge: 0.25 },
        fireball: { shot: 'fire', aim: 'slam', from: 'slamW', times: [0.66, 0.12, 0.62], dmg: 1.7, lunge: 0.35, heavy: true },
        fanL: { shot: 'shards', aim: 'castL', from: 'castW', times: [0.34, 0.12, 0.44], dmg: 0.42, lunge: 0.1 }, fanR: { shot: 'shards', aim: 'castW', from: 'castL', times: [0.34, 0.12, 0.44], dmg: 0.42, lunge: 0.1 },
      },
      poses: {
        relaxed: pose({ hy: -0.045, lSh: [0.05, 0, 0.24], lEl: [-0.3, 0, 0] }),
        atEase: pose({ hipR: [0, -0.08, -0.05], spine: [0.05, 0.05, 0.07], neck: [0.04, 0, -0.03], lSh: [0.05, 0, 0.24], lEl: [-0.42, 0, 0], rHip: [0.02, -0.1, 0.03], lHip: [-0.16, 0.26, 0.13], lKn: [0.28, 0, 0], hy: -0.04 }),
        stance: pose({ spine: [0.1, 0.16, 0], neck: [0, -0.14, 0], lSh: [-0.75, 0, 0.42], lEl: [-0.85, 0, 0], ...legs, hy: -0.07 }),
        castW: pose({ hipR: [0, -0.15, 0], spine: [-0.06, -0.5, 0], neck: [0.05, 0.58, 0], lSh: [-1.2, 0, 0.25], lEl: [-0.45, 0, 0], ...legs, hy: -0.06 }),
        castL: pose({ hipR: [0, 0.12, 0], spine: [0.0, 0.5, 0], neck: [0.02, -0.55, 0], lSh: [-0.2, 0, 0.75], lEl: [-0.9, 0, 0], ...legs, hy: -0.06 }),
        cast: pose({ hipR: [0, 0.12, 0], spine: [0.24, 0.38, 0], neck: [-0.16, -0.42, 0], lSh: [0.3, 0, 0.5], lEl: [-0.7, 0, 0], lHip: [-0.62, 0, 0.06], lKn: [0.62, 0, 0], rHip: [0.42, 0, -0.08], rKn: [0.24, 0, 0], hy: -0.14 }),
        slamW: pose({ spine: [-0.34, -0.1, 0], neck: [0.12, 0.08, 0], lHip: [-0.25, 0, 0.07], lKn: [0.2, 0, 0], rHip: [0.3, 0, -0.08], rKn: [0.2, 0, 0], hy: 0.0 }),
        slam: pose({ spine: [0.42, 0.08, 0], neck: [-0.32, -0.05, 0], lHip: [-0.85, 0, 0.06], lKn: [0.95, 0, 0], rHip: [0.55, 0, -0.08], rKn: [0.4, 0, 0], hy: -0.22 }),
        block: pose({ spine: [0.1, 0.02, 0], neck: [-0.06, 0, 0], lHip: [-0.5, 0, 0.08], lKn: [0.66, 0, 0], rHip: [0.42, 0, -0.1], rKn: [0.12, 0, 0], hy: -0.1 }),
      },
    },
  };

  // ---- leading the arms
  const mA = new THREE.Matrix4(), mB = new THREE.Matrix4(), mR = new THREE.Matrix4(), qC = new Q4(), qG = new Q4(), qS = new Q4(), qE = new Q4(), qH = new Q4(), E = new THREE.Euler();
  const a1 = new V3(), a2 = new V3(), a3 = new V3(), a4 = new V3(), sc = new V3();
  // axes of a fist that holds something upright along `up`, its knuckles towards `dir`
  function fistAxes(dir, up, q) { a1.set(...up).normalize(); a2.set(...dir).addScaledVector(a1, -a1.dot(tV.set(...dir))).normalize().negate(); a3.crossVectors(a2, a1); return q.setFromRotationMatrix(mA.makeBasis(a3, a2, a1)); }
  const frame = (to, pole, m) => { a1.copy(to).normalize(); a2.copy(pole).addScaledVector(a1, -pole.dot(a1)); if (a2.lengthSq() < 1e-6) a2.set(0, 0, 1).addScaledVector(a1, -a1.z); a2.normalize(); return m.makeBasis(a3.crossVectors(a1, a2), a1, a2); };
  function lead(R, side, goal, tp, k, dt) {
    const j = R.j, sh = j[side + 'Sh'], el = j[side + 'El'], ha = j[side + 'Ha'], mem = R.arm[side], e = mem.on ? 1 - Math.exp(-k * dt) : 1; mem.on = true;
    const e3 = v => E.set(...(v || [0, 0, 0]));
    qS.setFromEuler(e3(tp[side + 'Sh'])); qE.setFromEuler(e3(tp[side + 'El'])); qH.setFromEuler(e3(side === 'r' ? tp.rHa : null));
    const w = goal ? goal.w ?? 1 : 0;
    if (w > 0.001) {
      mR.copy(R.root.matrixWorld).invert().multiply(j.spine.matrixWorld).decompose(a4, qC, sc); // his chest in his own frame
      fistAxes(goal.dir, goal.up, qG);
      const T = tW.set(...goal.at).sub(tV.copy(R.grips[side]).applyQuaternion(qG)).sub(a4).applyQuaternion(qC.clone().invert()).sub(sh.position);
      const up = el.position.length(), low = ha.position.length(), d = clamp(T.length(), Math.abs(up - low) + 0.02, up + low - 0.004), bend = Math.PI - Math.acos(clamp((up * up + low * low - d * d) / (2 * up * low), -1, 1));
      const e2 = new Q4().setFromAxisAngle(a1.set(1, 0, 0), -bend), hand = ha.position.clone().applyQuaternion(e2).add(el.position), pole = new V3(...goal.pole).applyQuaternion(qC.clone().invert());
      frame(hand, bend > 0.03 ? el.position : a4.set(0, 0, -1), mA); frame(T, pole, mB);
      const s2 = new Q4().setFromRotationMatrix(mB.multiply(mA.transpose())), h2 = qC.clone().multiply(s2).multiply(e2).invert().multiply(qG);
      qS.slerp(s2, w); qE.slerp(e2, w); qH.slerp(h2, w);
    }
    sh.quaternion.copy(mem.sh.slerp(qS, e)); el.quaternion.copy(mem.el.slerp(qE, e)); ha.quaternion.copy(mem.ha.slerp(qH, e));
  }
  const limp = new Set(['hurt', 'down', 'dead']);
  function holding(R) {
    R.arm = {}; for (const s of ['l', 'r']) R.arm[s] = { on: false, sh: new Q4(), el: new Q4(), ha: new Q4() };
    R.w = 0; R.goal = null;
    // called at the end of applyHero: `tp` is the pose asked for, k how fast it is taken
    R.arms = (tp, k, dt, state = P.state) => {
      const want = limp.has(state) || (P.pain || 0) > 0.9 ? 0 : state === 'getup' || state === 'dodge' || state === 'jump' || state === 'land' ? 0.75 : 1;
      R.w += (want - R.w) * (1 - Math.exp(-10 * dt));
      R.root.updateMatrixWorld(true); R.hold(R, state, dt, tp, k > 1e3 ? k : state === 'attack' ? 30 : 14);
      R.j.spine.updateMatrixWorld(true);
    };
    return R;
  }
  // the shot's direction in his own frame
  const aimed = R => { const d = aimDir(R, tV); const c = Math.cos(P.yaw), s = Math.sin(P.yaw); return [d.x * c - d.z * s, d.y, d.x * s + d.z * c]; };

  // -- the archer
  const LOW = { at: [0.2, 1.1, 0.4], dir: [-0.38, -0.5, 0.8], up: [-0.5, 0.8, 0.4], pole: [0.8, -0.7, -0.3] };
  const PARRY = { at: [0.02, 1.3, 0.46], dir: [0.1, 0.1, 1], up: [-0.75, 0.65, 0.1], pole: [0.8, -0.7, 0] };
  KIT.archer.hold = (R, state, dt, tp, k) => {
    const w = R.w; let bowAt = LOW, pull = 0.02, arrow = false, right = null, rPole = [-0.8, -0.35, -0.4], onString = true;
    if (!P.drawn || P.state === 'draw') { // the bow on his back; the left hand goes up over the shoulder for it
      const reach = state === 'draw' && (P.drawn ? P.t < (P.sheathing ? 1 : 0) : true) ? smooth(P.t / 0.24) * (P.sheathing && P.t > 0.34 ? smooth(1 - (P.t - 0.34) / 0.2) : 1) : 0;
      if (!P.drawn || P.sheathing) {
        lead(R, 'l', reach > 0 ? { at: [0.2, 1.64, -0.06], dir: [-0.3, 0.3, -0.9], up: [-0.3, 0.9, 0.3], pole: [0.8, 0.5, 0.2], w: reach * w } : null, tp, k, dt); lead(R, 'r', null, tp, k, dt);
        R.nock.position.set(0, BRACE, 0); R.arrow.visible = false; return;
      }
      onString = false;
    }
    if (state === 'attack' && P.swing.shot) {
      const { w: W, a: A, r } = P.times, t = P.t, d = aimed(R), full = P.swing.heavy ? 1 : 0.86;
      const AIM = { at: [-0.1 + d[0] * 0.55, 1.545 + d[1] * 0.55, 0.06 + d[2] * 0.56], dir: d, up: [-0.16, 1, 0], pole: [0.7, -0.7, -0.1] };
      const up = t < W ? smooth(t / Math.min(0.24, W * 0.6)) : 1 - smooth((t - W - A - r * 0.3) / (r * 0.6));
      bowAt = grips(LOW, AIM, up); arrow = t < W; pull = t < W ? full * smooth((t - W * 0.22) / (W * 0.62)) + 0.02 : 0.02 + 0.09 * Math.exp(-(t - W) * 22) * Math.cos((t - W) * 130);
      rPole = mix([-0.8, -0.35, -0.4], [-1, 0.25, -0.5], up);
      if (t >= W) { // the string is gone: the hand opens back along his jaw, goes to the quiver, and sets the next arrow
        const x = (t - W) / (A + r); onString = false;
        const back = [-0.17, 1.56, -0.12], quiver = [-0.24, 1.68, -0.1]; right = { at: mix(back, quiver, smooth((x - 0.12) / 0.3)), dir: mix(d, [-0.1, 0.9, -0.5], smooth((x - 0.12) / 0.3)), up: [-0.2, 0.6, 1], pole: [-1, 0.3, -0.2] };
        if (x > 0.5) { onString = true; arrow = x > 0.56; R.reach = smooth((x - 0.5) / 0.4); } else R.reach = 0;
      } else R.reach = 1;
    } else if (state === 'block') { bowAt = PARRY; rPole = [-0.8, -0.6, 0]; R.reach = 1; } else { arrow = onString; R.reach = 1; }
    lead(R, 'l', { ...bowAt, w }, tp, k, dt);
    // the right fist to the string, wherever the bow is
    R.j.spine.updateMatrixWorld(true);
    const nock = R.nock; nock.position.set(0, nockY(pull), 0);
    if (onString && R.sword.parent === R.j.lHa) {
      tW.set(-0.014, nockY(pull) + 0.02, state === 'block' ? -0.02 : 0); R.sword.localToWorld(tW); R.root.worldToLocal(tW); const at = tW.toArray();
      const g2 = { at: right ? mix(right.at, at, R.reach) : at, dir: right ? mix(right.dir, bowAt.dir, R.reach) : bowAt.dir, up: right ? mix(right.up, bowAt.up, R.reach) : bowAt.up, pole: rPole };
      lead(R, 'r', { ...g2, w: w * (state === 'idle' && P.gaitW > 0 ? 1 - 0.15 * P.gaitW : 1) }, tp, Math.max(k, 18), dt);
    } else lead(R, 'r', right ? { ...right, w } : null, tp, k, dt);
    R.arrow.visible = arrow && w > 0.6 && state !== 'block';
  };
  // -- the wizard: the staff is always in his right hand
  const REST = { at: [-0.34, 1.06, 0.2], dir: [0, -0.2, 1], up: [-0.04, 1, 0.02], pole: [-0.5, -0.5, -0.9] };
  const READY = { at: [-0.3, 1.14, 0.34], dir: [0.1, -0.3, 1], up: [0.12, 0.95, 0.3], pole: [-0.8, -0.8, -0.4] };
  const STAFF = {
    castW: { at: [-0.4, 1.36, 0.02], dir: [0, -0.2, 1], up: [-0.1, 0.95, -0.42], pole: [-1, -0.2, -0.3] }, castL: { at: [0.06, 1.3, 0.34], dir: [0.7, -0.2, 0.7], up: [0.75, 0.75, 0.12], pole: [-0.9, -0.5, 0.2] },
    cast: { at: [-0.16, 1.38, 0.56], dir: [0, -0.5, 1], up: [0.1, 0.42, 0.9], pole: [-0.9, -0.7, 0] }, slamW: { at: [-0.14, 1.84, 0.12], dir: [0, 0.2, 1], up: [0.0, 1, -0.5], pole: [-1, 0.2, 0.4] },
    slam: { at: [-0.1, 1.2, 0.5], dir: [0, -0.8, 0.6], up: [0.02, 0.5, 0.86], pole: [-0.9, -0.6, 0] }, block: { at: [-0.14, 1.2, 0.42], dir: [0, 0, 1], up: [0.28, 1, 0.05], pole: [-0.8, -0.8, 0] },
  };
  let wardT = 0;
  KIT.wizard.hold = (R, state, dt, tp, k) => {
    let at = P.drawn ? READY : REST, two = 0, charge = 0;
    if (state === 'draw') at = grips(P.sheathing ? READY : REST, P.sheathing ? REST : READY, smooth(P.t / 0.35));
    if (state === 'attack' && P.swing.shot) {
      const { w: W, a: A, r } = P.times, t = P.t, S = P.swing, from = STAFF[S.from], to = STAFF[S.aim]; charge = t < W ? smooth(t / W) : 0;
      at = t < W ? grips(READY, from, smooth(t / (W * 0.62))) : t < W + A ? grips(from, to, smooth((t - W) / A * 1.1 + 0.1)) : grips(to, READY, smooth((t - W - A - r * 0.25) / (r * 0.7)));
      two = S.heavy ? (t < W + A ? smooth(t / (W * 0.5)) : 1 - smooth((t - W - A) / (r * 0.6))) : 0;
    } else if (state === 'block') { at = STAFF.block; two = 1; }
    const step = P.gaitW * Math.sin(P.gait), goal = { ...at, w: R.w };
    if (state === 'idle') { goal.at = [at.at[0], at.at[1] + Math.abs(step) * 0.03, at.at[2] - step * 0.05]; goal.up = [at.up[0], at.up[1], at.up[2] + step * 0.08]; }
    lead(R, 'r', goal, tp, k, dt);
    const u = tV.set(...at.up).normalize().toArray(); // the left hand on the staff below the right
    lead(R, 'l', two > 0.01 ? { at: at.at.map((v, i) => v - u[i] * (state === 'block' ? -0.26 : 0.24)), dir: at.dir, up: at.up, pole: [0.9, -0.6, 0], w: two * R.w } : null, tp, k, dt);
    // the crystal swells as he gathers a spell, and glints when the next strike of the chain is due
    const glint = R.bladeMat.emissive.r, s = 0.32 + 0.025 * Math.sin(g.time() * 2.3) + charge * (P.swing?.heavy ? 0.75 : 0.34) + glint * 0.35 + (P.drawn ? 0.08 : 0); R.halo.scale.setScalar(s);
    if (charge > 0.1 && Math.random() < dt * (P.swing.heavy ? 70 : 34)) { // sparks drawn into it
      R.swordTip.getWorldPosition(tW); tV.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).normalize().multiplyScalar(rand(0.25, 0.5)); const life = rand(0.18, 0.3);
      fxAdd.emit(tW.clone().add(tV), tV.clone().multiplyScalar(-1 / life), P.swing.heavy ? [1, 0.5, 0.16] : [0.4, 0.66, 1], rand(0.03, 0.06), life, 0, 0, 0, 1);
    }
    wardT = clamp(wardT + (state === 'block' && R.w > 0.5 ? dt / 0.14 : -dt / 0.18), 0, 1); R.ward.visible = wardT > 0.01; const b = smooth(wardT); R.ward.scale.setScalar(Math.max(0.01, b * (1 + 0.015 * Math.sin(g.time() * 7)))); R.ward.rotation.set(0, 0, g.time() * 0.5);
  };

  // ---- shooting
  const REACH = 26, CONE = 0.24;
  const centre = (e, v) => v.set(e.pos.x, groundH(e.pos.x, e.pos.z) + (e.mid ?? (e.s || 1)), e.pos.z);
  // without a lock, the shot goes to the beast nearest to where he looks, if it is within 14 degrees
  function mark() {
    const t = g.target(); if (t) return t;
    let best = null, bs = CONE;
    for (const e of beasts) {
      if (e.dead || e.state === 'wait') continue; const dx = e.pos.x - P.pos.x, dz = e.pos.z - P.pos.z, d = Math.hypot(dx, dz); if (d > REACH) continue;
      const a = Math.abs(Math.atan2(Math.sin(Math.atan2(dx, dz) - P.yaw), Math.cos(Math.atan2(dx, dz) - P.yaw))), near = a - Math.atan2(e.radius * 0.7, d); if (near < bs) { bs = near; best = e; }
    }
    return best;
  }
  const SPEED = { arrow: 36, pierce: 44, bolt: 24, fire: 17, shard: 26 };
  function aimDir(R, out) {
    const e = mark(), y = groundH(P.pos.x, P.pos.z) + P.jy + 1.45; if (!e) return out.set(Math.sin(P.yaw), 0.0, Math.cos(P.yaw));
    const d = Math.hypot(e.pos.x - P.pos.x, e.pos.z - P.pos.z), t = d / (SPEED[P.swing?.shot === 'shards' ? 'shard' : P.swing?.shot] || 30); centre(e, out); if (e.vel) { out.x += e.vel.x * t * 0.7; out.z += e.vel.z * t * 0.7; }
    out.x -= P.pos.x; out.z -= P.pos.z; out.y += (P.swing?.shot === 'arrow' ? 1.5 * t * t : 0) - y; return out.normalize();
  }
  const KINDS = {
    arrow: { r: 0.12, grav: 3 }, pierce: { r: 0.2, grav: 0.6, through: 3, glow: true }, bolt: { r: 0.24, homing: 1.6, col: [0.35, 0.6, 1] }, shard: { r: 0.18, homing: 0.6, col: [0.45, 0.72, 1] }, fire: { r: 0.3, homing: 1.1, col: [1, 0.42, 0.1], blast: 2.5 },
  };
  const flying = new THREE.Group(); flying.name = 'Shots'; scene.add(flying); const shots = [], stuck = [];
  const spare = {}; // shots that are done, kept for the next of their kind
  function picture(kind) {
    const old = spare[kind]?.pop(); if (old) return old; const m = materials();
    if (kind === 'arrow' || kind === 'pierce') {
      const o = makeArrow(); o.traverse(x => x.layers.set(1)); shape.streak ||= new THREE.PlaneGeometry(0.018, 1.5).translate(0, 0.75, 0); o.userData.streaks = [0, 1].map(i => { const s = mesh(shape.streak, m.streak, o, null, false); s.rotation.y = i * Math.PI / 2; return s; }); return o;
    }
    const o = new THREE.Group(), [core, halo, a, b] = kind === 'fire' ? [m.fireCore, m.fireHalo, 0.42, 1.25] : kind === 'bolt' ? [m.boltCore, m.boltHalo, 0.24, 0.8] : [m.boltCore, m.boltHalo, 0.15, 0.48];
    spriteOf(halo, b, o); spriteOf(core, a, o); return o;
  }
  const put = s => { s.o.removeFromParent(); (spare[s.kind] ||= []).push(s.o); };
  const audible = p => { const d = Math.hypot(p[0] - P.pos.x, p[2] - P.pos.z); return d < 16; };
  const DOWN = new V3(0, -1, 0);
  // the one way anything gets into the air: plain numbers, so that companions see it too (net.share)
  const fly = net.share('shot', (kind, p, v) => {
    if (!Object.hasOwn(KINDS, kind) || ![...p, ...v].every(Number.isFinite) || shots.length > 80) return null;
    const s = { kind, K: KINDS[kind], pos: new V3(...p), vel: new V3(...v), t: 0, mine: !net.remote, hit: new Set(), left: KINDS[kind].through || 1, o: picture(kind), from: new V3(...p) };
    s.o.position.copy(s.pos); s.o.visible = true; s.o.traverse(x => x.layers.set(g.xr() ? 0 : 1)); // (a headset draws layer 0 only)
    if (s.o.userData.streaks) for (const k of s.o.userData.streaks) k.visible = true; flying.add(s.o); shots.push(s);
    if (audible(p)) SHOTS[kind === 'pierce' ? 'bow' : kind === 'arrow' ? 'bow' : kind](kind === 'pierce');
    if (s.K.col) { fxAdd.emit(s.pos, still, s.K.col, kind === 'fire' ? 1.1 : 0.7, 0.12, 0, 0, 3, 0.8); }
    return s;
  });
  const SHOTS = {
    bow(heavy) { tn({ dur: 0.16, type: 'triangle', f0: heavy ? 210 : 260, f1: 90, gain: 0.3, attack: 0.001 }); nz({ dur: 0.05, type: 'highpass', f0: 2600, f1: 1500, gain: 0.22 }); nz({ dur: heavy ? 0.4 : 0.26, f0: 2400, f1: 900, q: 1.5, gain: heavy ? 0.2 : 0.12, delay: 0.02 }); },
    nock() { nz({ dur: 0.04, type: 'highpass', f0: 2000, f1: 1200, gain: 0.12 }); tn({ dur: 0.05, f0: 420, f1: 300, gain: 0.08, attack: 0.001 }); },
    creak(k) { nz({ dur: 0.09, f0: 500 + 400 * k, f1: 380 + 300 * k, q: 9, gain: 0.16 }); },
    set() { tn({ dur: 0.3, type: 'sine', f0: 660, f1: 990, gain: 0.07 }); },
    bolt() { tn({ dur: 0.28, type: 'sine', f0: 980, f1: 260, gain: 0.16, vib: 50, vibF: 40 }); tn({ dur: 0.2, type: 'triangle', f0: 1960, f1: 620, gain: 0.05 }); nz({ dur: 0.24, f0: 1400, f1: 3600, q: 1.4, gain: 0.13 }); },
    shard() { tn({ dur: 0.18, type: 'sine', f0: rand(1200, 1700), f1: 500, gain: 0.07 }); nz({ dur: 0.14, f0: 3000, f1: 5200, q: 2, gain: 0.06 }); },
    fire() { nz({ dur: 0.6, type: 'lowpass', f0: 500, f1: 1500, gain: 0.5, attack: 0.03 }); tn({ dur: 0.4, f0: 130, f1: 60, gain: 0.35 }); },
    thunk() { nz({ dur: 0.05, type: 'lowpass', f0: 1800, f1: 400, gain: 0.3 }); tn({ dur: 0.09, f0: 240, f1: 120, gain: 0.2, attack: 0.001 }); },
    fizz() { nz({ dur: 0.18, f0: 2600, f1: 900, q: 1.2, gain: 0.16 }); },
    boom() { nz({ dur: 0.9, type: 'lowpass', f0: 1300, f1: 70, gain: 0.95, attack: 0.002 }); tn({ dur: 0.6, f0: 105, f1: 30, gain: 0.9 }); nz({ dur: 0.5, type: 'highpass', f0: 1500, f1: 3000, gain: 0.07, delay: 0.08 }); },
  };
  SFX.ward = heavy => { [520, 786, 1310].forEach((f, i) => tn({ dur: 0.5 - i * 0.1, f0: f, f1: f * 0.94, gain: (heavy ? 0.2 : 0.14) / (i + 1), attack: 0.002, vib: 8, vibF: 14 })); tn({ dur: 0.16, f0: 140, f1: 70, gain: 0.35 }); };
  // lets a strike's shot fly from p towards d (world): only who sends it deals its damage
  function send(S, p, d, strong = 1, speed = 1) {
    const go = (kind, turn = 0) => { const c = Math.cos(turn), s = Math.sin(turn), v = [d.x * c + d.z * s, d.y, d.z * c - d.x * s].map(x => x * SPEED[kind] * speed), shot = fly(kind, p.toArray().map(x => +x.toFixed(3)), v.map(x => +x.toFixed(3))); if (shot) Object.assign(shot, { swing: S, dmg: S.dmg * strong }); };
    if (S.shot === 'shards') for (const a of [-0.17, 0, 0.17]) go('shard', a); else go(S.shot);
  }
  // his strike has come to the point where a blade would land: let fly
  function loose(R) {
    const S = P.swing; R.root.updateMatrixWorld(true); const p = new V3(), d = aimDir(R, new V3());
    if (R.nock) { R.sword.localToWorld(p.set(-0.02, -0.3, 0)); const far = tV.copy(p).sub(P.pos); if (far.length() > 2.5) p.copy(P.pos).add(tV.set(0, 1.45, 0)); } else R.swordTip.getWorldPosition(p);
    const e = mark(); if (e) { const was = d.clone(); centre(e, d); const t = d.distanceTo(p) / 30; if (e.vel) { d.x += e.vel.x * t * 0.7; d.z += e.vel.z * t * 0.7; } if (S.shot === 'arrow') d.y += 1.5 * t * t; d.sub(p); if (d.length() < 1 || d.dot(was) < 0) d.copy(was); d.normalize(); } // from where the shot really starts
    send(S, p, d, 1 + P.step * 0.12);
    if (!R.nock) g.kick(0.12); else if (S.heavy) g.kick(0.1);
  }
  function wound(s, e, dir, share = 1) {
    if (e.iframes > 0) { SFX.whiff(); return; }
    const bf = e.forward(), dx = e.pos.x - s.from.x, dz = e.pos.z - s.from.z, flank = -(bf.x * dx + bf.z * dz) / Math.max(Math.hypot(dx, dz), 1e-3) < -0.35;
    const dmg = Math.round(17 * s.dmg * share * (flank ? 1.35 : 1) * rand(0.92, 1.08));
    P.combo++; P.comboT = 2.2; if (flank) g.popText(e.pos.clone().add(new V3(0, e.tall ?? 1.9 * e.s, 0)), 'FROM BEHIND', 'timing');
    g.lightly(() => e.takeHit(dmg, new V3(dir.x, 0, dir.z).normalize(), !!s.swing.heavy, flank));
  }
  function burst(s, at) {
    const c = s.K.col; if (!c) return;
    if (s.K.blast) {
      fxAdd.emit(at, still, [1, 0.9, 0.7], 2.6, 0.12, 0, 0, 5, 1); fxAdd.emit(at, still, c, 3.2, 0.3, 0, 0, 4, 0.8); fxAdd.emit(at, still, [1, 0.6, 0.25], 0.6, 0.34, 0, 0, 13, 0.9, 0, 1);
      for (let i = 0; i < 26; i++) fxAdd.emit(at, tV.set(rand(-4, 4), rand(0, 5), rand(-4, 4)), [1, rand(0.3, 0.6), 0.1], rand(0.25, 0.6), rand(0.25, 0.6), 1, 3, 0.6, 0.8);
      for (let i = 0; i < 34; i++) fxAdd.emit(at, tV.set(rand(-7, 7), rand(1, 8), rand(-7, 7)), [1, rand(0.5, 0.8), 0.3], rand(0.03, 0.06), rand(0.3, 0.8), -11, 1.4, 0, 1, 0.04);
      for (let i = 0; i < 9; i++) fxDust.emit(a1.copy(at).add(a2.set(rand(-0.8, 0.8), rand(-0.3, 0.8), rand(-0.8, 0.8))), tV.set(rand(-1.2, 1.2), rand(0.6, 2), rand(-1.2, 1.2)), [0.2, 0.17, 0.15], rand(0.4, 0.8), rand(1, 2), 0.3, 1.4, 0.8, 0.2);
      const d = Math.hypot(at.x - P.pos.x, at.z - P.pos.z); if (d < 18) { SHOTS.boom(); g.kick(0.4 * (1 - d / 24)); } g.scorch(at.x, at.z);
    } else {
      const n = s.kind === 'bolt' ? 16 : 8; fxAdd.emit(at, still, [0.85, 0.93, 1], s.kind === 'bolt' ? 1 : 0.6, 0.1, 0, 0, 4, 0.9); fxAdd.emit(at, still, c, 0.4, 0.24, 0, 0, 8, 0.7, 0, 1);
      for (let i = 0; i < n; i++) fxAdd.emit(at, tV.set(rand(-4, 4), rand(-1, 4), rand(-4, 4)), c, rand(0.03, 0.06), rand(0.15, 0.4), -6, 2.5, 0, 1, 0.04); if (audible([at.x, 0, at.z])) SHOTS.fizz();
    }
  }
  function stickIn(s, parent) { // the arrow stays where it struck, for a while
    const o = s.o; for (const k of o.userData.streaks) k.visible = false;
    if (parent) parent.attach(o); stuck.push({ s, t: parent ? 9 : 14 }); if (stuck.length > 40) put(stuck.shift().s);
  }
  function step(s, dt) {
    const { K, pos, vel, o } = s; s.t += dt; const was = pos.clone();
    if (K.homing) { // it bends a little towards the beast it is heading for
      let best = null, bs = 0.45; const sp = vel.length(); for (const e of beasts) { if (e.dead || e.state === 'wait') continue; const a = centre(e, tV).sub(pos).angleTo(vel); if (a < bs) { bs = a; best = e; } }
      if (best) { centre(best, tV).sub(pos).normalize(); tW.copy(vel).divideScalar(sp); const a = tW.angleTo(tV); if (a > 1e-3) vel.copy(tW.lerp(tV, Math.min(1, K.homing * dt / a))).normalize().multiplyScalar(sp); }
    }
    vel.y -= (K.grav || 0) * dt; pos.addScaledVector(vel, dt); const dir = tW.copy(vel).normalize().clone();
    for (const e of beasts) {
      if (e.dead || e.state === 'wait' || s.hit.has(e)) continue;
      const c = centre(e, tV), ab = pos.clone().sub(was), u = clamp(c.clone().sub(was).dot(ab) / Math.max(1e-6, ab.lengthSq()), 0, 1), near = was.clone().addScaledVector(ab, u);
      if (Math.hypot(near.x - c.x, near.z - c.z) > e.radius * 0.85 + K.r || Math.abs(near.y - c.y) > (e.hitH ?? 0.85 * e.s) + K.r) continue;
      s.hit.add(e); const at = near.clone().addScaledVector(dir, Math.min(0.2, e.radius * 0.3));
      if (K.blast) return blast(s, near, dir);
      if (s.mine) wound(s, e, dir);
      if (K.col) { burst(s, near); return 'gone'; }
      if (--s.left <= 0) { pos.copy(at); turnArrow(o, pos, dir); stickIn(s, e.rig?.root); return 'stuck'; }
    }
    const l = Math.hypot(pos.x, pos.z), floor = pos.y < groundH(pos.x, pos.z) + 0.02, wall = l > g.ARENA_R + 0.9 || g.obstacles.some(b => Math.hypot(pos.x - b.x, pos.z - b.z) < b.r && pos.y < 1.3);
    if (floor || wall || s.t > 3) {
      if (K.blast) return blast(s, pos, dir); if (K.col) { burst(s, pos); return 'gone'; } if (s.t > 3) return 'gone';
      if (floor) pos.y = groundH(pos.x, pos.z) + 0.02; turnArrow(o, pos, dir); if (floor) g.dust(pos, 2, 0.1, 0.4); if (audible(pos.toArray())) SHOTS.thunk(); stickIn(s, null); return 'stuck';
    }
    if (K.col) {
      o.position.copy(pos); const big = s.kind === 'fire', n = big ? 3 : 1;
      for (let i = 0; i < n; i++) fxAdd.emit(tV.copy(was).lerp(pos, (i + Math.random()) / n), a1.set(rand(-0.5, 0.5), rand(-0.3, 0.7), rand(-0.5, 0.5)), big ? [1, rand(0.3, 0.55), 0.1] : K.col, big ? rand(0.25, 0.5) : rand(0.08, 0.2), rand(0.18, 0.4), big ? 1 : 0, 1, -0.4, 0.7);
    } else { turnArrow(o, pos, dir); if (K.glow) fxAdd.emit(pos, still, [1, 0.8, 0.45], 0.09, 0.22, 0, 0, -0.2, 0.7); }
    return null;
  }
  const turnArrow = (o, tip, dir) => { o.quaternion.setFromUnitVectors(DOWN, dir); o.position.copy(tip).addScaledVector(dir, -0.72); };
  function blast(s, at, dir) {
    const p = at.clone(); burst(s, p);
    if (s.mine) for (const e of [...beasts]) { if (e.dead || e.state === 'wait') continue; const d = Math.hypot(e.pos.x - p.x, e.pos.z - p.z) - e.radius; if (d > s.K.blast) continue; const away = new V3(e.pos.x - p.x, 0, e.pos.z - p.z); wound(s, e, away.lengthSq() > 0.05 ? away : dir, 1 - 0.55 * clamp(d / s.K.blast, 0, 1)); }
    return 'gone';
  }
  // ---- in a headset the weapons are in the player's own hands. Every frame vr (game.js) hands over `I`: both fists in the
  // rig's space (p, and q with +Z up along what is held and -Y out past the knuckles) with what is pressed, the pointing ray
  // and the head in the world.
  const qV = new Q4(), dirV = new V3(), posV = new V3();
  // the beast nearest to a ray, if it is within `cone` radians of it, and how far above its middle the ray passes
  let above = 0;
  function along(o, d, cone) {
    let best = null, bs = cone;
    for (const e of beasts) {
      if (e.dead || e.state === 'wait') continue; const c = centre(e, tV).sub(o), far = c.length(), s = e.s || 1; if (far > REACH + 6) continue;
      const y = clamp(d.y / Math.max(0.2, Math.hypot(d.x, d.z)) * Math.hypot(c.x, c.z) - c.y, -0.6 * s, 0.6 * s); c.y += y; // (neck or legs count as well)
      const a = c.angleTo(d) - Math.atan2(e.radius * 0.6, far); if (a < bs) { bs = a; best = e; above = y; }
    }
    return best;
  }
  // from p to where the beast `along` found will be when the shot gets there
  function lead2(e, p, kind, out) { centre(e, out).y += above; const t = out.distanceTo(p) / SPEED[kind]; if (e.vel) { out.x += e.vel.x * t * 0.7; out.z += e.vel.z * t * 0.7; } if (kind === 'arrow') out.y += 1.5 * t * t; return out.sub(p).normalize(); }
  // what a shot costs; short of breath it is a weak one
  function spend(cost, I) { if (P.st >= 4) { P.st = Math.max(0, P.st - cost); P.stDelay = 0.55; return 1; } g.winded(); I.haptic('main', 0.25, 45); return 0.4; }
  const into = (o, parent) => { if (o.parent !== parent) parent.add(o); };

  // The bow is in the other hand, the string is for the weapon hand: hold trigger or grip at the string (or pinch it), pull,
  // and let go. The arrow lies on the line between the two fists. Held at full draw for a moment, it is the heavy arrow.
  KIT.archer.vr = (R, I) => {
    const B = I.other, H = I.main, V = R.inVR ||= { string: false, cool: 0, full: 0, pull: 0, notch: 0, heavy: false }, on = P.drawn && P.state !== 'dead';
    into(R.sword, I.rig); R.sword.visible = on; R.aimAt = null; V.cool = Math.max(0, V.cool - I.dt); if (!on) { V.string = false; return; }
    B.p.addScaledVector(a1.set(0, 0, 1).applyQuaternion(B.q), 0.05); R.sword.position.copy(B.p); qV.copy(B.q); // the arrow lies on top of the fist
    const near = tV.set(0, nockY(V.pull), 0).applyQuaternion(B.q).add(B.p).distanceTo(H.p), held = H.trigger || H.grip;
    if (!V.string && held && near < 0.24 && V.cool <= 0) { V.string = true; V.full = V.notch = 0; V.heavy = false; I.haptic('main', 0.4, 30); SHOTS.nock(); }
    let pull = 0;
    if (V.string) {
      dirV.copy(B.p).sub(H.p); const d = dirV.length();
      if (d > 0.12) { // up along the bow hand's handle, the arrow from fist to fist
        dirV.divideScalar(d); a1.set(0, 0, 1).applyQuaternion(B.q).addScaledVector(dirV, -a1.dot(dirV)).normalize(); a2.copy(dirV).negate(); qV.setFromRotationMatrix(mA.makeBasis(a3.crossVectors(a2, a1), a2, a1));
      } else dirV.set(0, -1, 0).applyQuaternion(B.q);
      pull = clamp((d - BRACE) / PULL, 0, 1); const n = Math.floor(pull * 9);
      if (n !== V.notch) { if (n > V.notch) { I.haptic('main', 0.12 + 0.3 * pull, 16); if (n % 3 === 0) SHOTS.creak(pull); } V.notch = n; }
      V.full = pull > 0.9 ? V.full + I.dt : 0; const heavy = V.full > 0.5; if (heavy && !V.heavy) { I.haptic('both', 0.6, 60); SHOTS.set(); } V.heavy = heavy;
      dirV.transformDirection(I.rig.matrixWorld); posV.copy(B.p).applyMatrix4(I.rig.matrixWorld);
      const kind = heavy ? 'pierce' : 'arrow', e = pull > 0.2 ? along(posV, dirV, 0.09) : null; R.aimAt = e; // a steady hand's worth of help
      if (heavy && Math.random() < I.dt * 30) fxAdd.emit(a3.copy(posV).addScaledVector(dirV, 0.34), tV.set(rand(-0.3, 0.3), rand(-0.1, 0.5), rand(-0.3, 0.3)), [1, 0.8, 0.45], rand(0.015, 0.03), 0.25, 0, 1);
      if (!held) {
        V.string = false;
        if (pull > 0.22) {
          const from = posV.clone().addScaledVector(dirV, 0.3), S = heavy ? KIT.archer.swings.power : { shot: 'arrow', dmg: 0.95 * lerp(0.45, 1, pull) }, k = spend(heavy ? 12 : 7, I);
          send(S, from, e ? lead2(e, from, kind, dirV.clone()) : dirV.clone(), k, heavy ? 1 : lerp(0.55, 1, pull)); V.cool = 0.4; V.twang = 0.35; I.haptic('other', heavy ? 0.9 : 0.5, heavy ? 90 : 45);
        }
        pull = 0; V.heavy = false;
      }
    }
    V.twang = Math.max(0, (V.twang || 0) - I.dt); V.pull = V.string ? pull : 0.05 * Math.exp(-(0.35 - V.twang) * 18) * Math.cos(V.twang * 130) * (V.twang > 0);
    R.sword.quaternion.copy(V.string || !V.q ? qV : qV.slerpQuaternions(V.q, qV.clone(), 1 - Math.exp(-25 * I.dt))); (V.q ||= new Q4()).copy(R.sword.quaternion);
    R.nock.position.set(0, nockY(V.pull), 0); R.arrow.visible = V.cool < 0.12;
  };
  // The staff is in the weapon hand, the crystal past the thumb. A press of the trigger sends a bolt where he points, held
  // and let go a fireball, the grip three shards; a flick of the staff sends a bolt to where he looks, with bare hands too.
  // The raised free hand holds up the ward.
  KIT.wizard.vr = (R, I) => {
    const H = I.main, A = I.other, V = R.inVR ||= { cool: 0, held: 0, was: new V3(), fast: 0, grip: false, tip: new V3(), ready: false }, on = P.drawn && P.state !== 'dead';
    into(R.sword, I.rig); into(R.ward, I.rig); R.sword.visible = on; R.aimAt = null; V.cool = Math.max(0, V.cool - I.dt);
    if (on) { R.sword.position.copy(H.p); R.sword.quaternion.copy(H.q); }
    R.sword.updateWorldMatrix(true, false); R.swordTip.updateWorldMatrix(false, false); const tip = posV.setFromMatrixPosition(R.swordTip.matrixWorld);
    const local = V.tip.copy(tip); I.rig.worldToLocal(local); const speed = V.ready && I.dt > 0 ? local.distanceTo(V.was) / I.dt : 0; V.was.copy(local); V.ready = on;
    const cast2 = (S, o, d, cone, cost) => { const kind = S.shot === 'shards' ? 'shard' : S.shot, e = along(o, d, cone), to = e ? lead2(e, tip, kind, new V3()) : o.clone().addScaledVector(d, 14).sub(tip).normalize(); send(S, tip.clone(), to, spend(cost, I)); V.cool = S.heavy ? 0.7 : 0.36; V.fast = 0; I.haptic('main', S.heavy ? 0.95 : 0.5, S.heavy ? 120 : 50); };
    const S = KIT.wizard.swings;
    if (on && !I.busy) {
      R.aimAt = along(I.ray.o, I.ray.d, 0.16);
      if (H.trigger && !I.tracked) { if (V.cool <= 0 || V.held > 0) { const was = V.held; V.held += I.dt; if (was < 0.7 && V.held >= 0.7) { I.haptic('main', 0.8, 90); SHOTS.set(); } } }
      else if (V.held > 0) { if (V.held >= 0.7) cast2(S.fireball, I.ray.o, I.ray.d, 0.16, 14); else cast2(S.bolt, I.ray.o, I.ray.d, 0.16, 7); V.held = 0; }
      if (H.grip && !V.grip && V.cool <= 0 && !V.held && !I.tracked) cast2(S.fanL, I.ray.o, I.ray.d, 0.2, 9); V.grip = H.grip;
      if (!V.held && V.cool <= 0) { if (speed > 3.4 && speed < 40) V.fast = Math.max(V.fast, speed); else if (V.fast && speed < V.fast * 0.7) cast2(S.bolt, I.head, I.look, 0.42, 7); } // at the end of the flick
    } else { V.held = V.fast = 0; }
    const charge = smooth(V.held / 0.7); R.halo.scale.setScalar(0.34 + 0.025 * Math.sin(g.time() * 2.3) + 0.6 * charge);
    if (V.held > 0.15 && Math.random() < I.dt * 60) { tV.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).normalize().multiplyScalar(rand(0.15, 0.35)); fxAdd.emit(a3.copy(tip).add(tV), tV.multiplyScalar(-4), [1, 0.5, 0.16], rand(0.02, 0.04), 0.25, 0, 0, 0, 1); }
    // the ward stands a little beyond the raised hand, square to the line from his eyes
    const head = a2.copy(I.head); I.rig.worldToLocal(head); const out = dirV.copy(A.p).sub(head), flat = Math.hypot(out.x, out.z), look = a4.copy(I.look).transformDirection(mB.copy(I.rig.matrixWorld).invert());
    const up = on && !I.busy && !I.aiming && A.seen && out.y > -0.42 && flat > 0.24 && (out.x * look.x + out.z * look.z) / (flat * (Math.hypot(look.x, look.z) || 1)) > 0.35;
    const was = wardT; wardT = clamp(wardT + (up ? I.dt / 0.14 : -I.dt / 0.18), 0, 1); if (!was && wardT) I.haptic('other', 0.3, 40); R.warding = wardT > 0.6; R.ward.visible = wardT > 0.01;
    if (R.ward.visible) { out.y *= 0.4; out.normalize(); R.ward.position.copy(A.p).addScaledVector(out, 0.2); R.ward.quaternion.setFromUnitVectors(tV.set(0, 0, 1), out).multiply(qV.setFromAxisAngle(tV, g.time() * 0.5)); R.ward.scale.setScalar(Math.max(0.01, smooth(wardT) * 0.62)); }
  };
  // back to flat: what the headset hung in the hands returns to the fighter
  function leaveVR(R) { R.inVR = null; R.warding = false; R.aimAt = null; R.sword.visible = true; if (R.ward) { R.root.add(R.ward); R.ward.position.set(0.02, 1.16, 0.72); R.ward.quaternion.identity(); R.ward.visible = false; wardT = 0; } }

  function update(dt) {
    for (let i = shots.length - 1; i >= 0; i--) { const s = shots[i], n = Math.max(1, Math.ceil(dt / 0.017)); let end = null; for (let k = 0; k < n && !end; k++) end = step(s, dt / n); if (end) { shots.splice(i, 1); if (end === 'gone') put(s); } }
    for (let i = stuck.length - 1; i >= 0; i--) if ((stuck[i].t -= dt) <= 0) put(stuck.splice(i, 1)[0].s);
  }
  function clear() { for (const s of shots.splice(0)) put(s); for (const k of stuck.splice(0)) put(k.s); }

  const entry = (name, build, hp, about) => ({ name, build, hp, about });
  const list = { archer: entry('Archer', buildArcher, 85, 'Arrows from afar, light armour'), wizard: entry('Wizard', buildWizard, 75, 'Magic bolts and fire, no armour') };
  for (const id in list) {
    const C = list[id], build = C.build; C.ready = false; C.build = () => (templates[id] ? build() : g.standIn());
    C.load = () => (C.loading ||= load(id).catch(e => { console.warn(`${id} failed to load`, e); C.loading = null; throw e; }).then(() => { C.ready = true; }));
  }
  return { list, loose, update, clear, shots, mark, leaveVR };
}
