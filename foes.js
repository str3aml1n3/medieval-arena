// The goblin, the cave elf, the skeleton warrior and the floating orb: how they look, move and fight.
//
// The models are built from generated drawings (tools/foe_sheets.py, foe_shape.py, build_foe.py, build_foe_arms.py). The three
// fighters are one skinned mesh each on named joints, like the ogre; their weapons are separate and hang in their fists. What
// they can do is written as a list of moves (`moves` in each class): the game knows a light blow as 'peck' and a heavy one as
// 'lunge' (after the birds), so parrying, the warning arrows, co-op and the headset all work the same for them.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const V3 = THREE.Vector3, { clamp, lerp, damp } = THREE.MathUtils;
const rand = (a, b) => a + Math.random() * (b - a), ease = t => t * t * (3 - 2 * t);
const wrap = a => a - 2 * Math.PI * Math.round(a / (2 * Math.PI)), swell = t => Math.sin(Math.PI * clamp(t, 0, 1));
const JOINTS = ['Body', 'Chest', 'Head', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'AnkleL', 'HipR', 'KneeR', 'AnkleR'];
// what differs between the three: extra joints (numbered after the others, as in build_foe.py), what they hold, their eyes
const KITS = {
  goblin: { more: [], right: 'Cleaver', eye: [0xb88a14, 0xffb020, 0.35], glow: 0.35, pupil: true, lie: 0.13, rough: 1 },
  elf: { more: ['Braid', 'Braid2'], right: 'Dagger', left: 'Dagger', eye: [0x7a3cff, 0x7a28ff, 0.9], glow: 0.9, lie: 0.13, rough: 1 },
  skeleton: { more: ['Jaw'], right: 'Sword', shield: true, eye: [0x1fc890, 0x12e08c, 0.9], glow: 0.9, lie: 0.15, rough: 1 },
};
const mirror = P => { const m = a => [a[0], -a[1], -a[2]]; return { ...P, b: m(P.b), c: m(P.c), h: m(P.h), rs: m(P.ls), ls: m(P.rs), re: P.le, le: P.re, rw: P.lw, lw: P.rw }; };
const pose = o => ({ by: 0, b: [0, 0, 0], c: [0, 0, 0], h: [0, 0, 0], rs: [-0.3, 0, -0.3], re: -1, rw: 0.3, ls: [-0.2, 0, 0.3], le: -0.8, lw: 0.3, j: 0, lh: 0, rh: 0, kn: 0.08, ...o });

// Poses: [x, y, z] turns of the joints. b = hips, c = chest, h = head; r* = the right arm (shoulder, elbow, wrist), l* = the
// left; lh, rh = hips of the legs, kn = how far both knees are bent, by = how far the hips rise or sink, j = jaw.
const POSES = {
  goblin: {
    idle: pose({ by: -0.03, b: [0.10, 0, 0], c: [0.20, 0, 0], h: [-0.28, 0, 0], rs: [-0.35, 0, -0.38], re: -1.15, rw: 0.35, ls: [-0.25, 0, 0.42], le: -1.0, kn: 0.35 }),
    cutW: pose({ by: -0.03, b: [0, -0.2, 0], c: [-0.05, -0.55, 0], h: [0, 0.6, 0], rs: [-2.35, 0, -0.55], re: -1.1, rw: 0.2, ls: [-0.9, 0, 0.3], le: -0.9, kn: 0.4, lh: -0.25, rh: 0.2 }),
    cutS: pose({ by: -0.08, b: [0.25, 0.25, 0], c: [0.38, 0.45, 0], h: [-0.45, -0.5, 0], rs: [-0.75, 0.35, 0.12], re: -0.2, rw: 1.0, ls: [0.5, 0, 0.6], le: -0.7, kn: 0.45, lh: -0.5, rh: 0.35 }),
    backW: pose({ by: -0.05, b: [0.1, 0.25, 0], c: [0.1, 0.65, 0], h: [-0.1, -0.7, 0], rs: [-1.1, 0.75, 0.3], re: -1.5, rw: 0.5, ls: [0.2, 0, 0.5], le: -0.9, kn: 0.4, lh: -0.4, rh: 0.25 }),
    backS: pose({ by: -0.06, b: [0.15, -0.3, 0], c: [0.2, -0.6, 0], h: [-0.2, 0.7, 0], rs: [-1.2, -0.55, -0.75], re: -0.2, rw: 1.15, ls: [-0.5, 0, 0.5], le: -1.0, kn: 0.4, lh: -0.3, rh: 0.35 }),
    leapW: pose({ by: -0.17, b: [0.45, 0, 0], c: [0.3, 0, 0], h: [-0.65, 0, 0], rs: [0.55, 0, -0.6], re: -0.7, rw: 0.4, ls: [0.55, 0, 0.6], le: -0.7, kn: 1.15, lh: -0.5, rh: -0.5 }),
    leapM: pose({ by: 0.05, b: [-0.1, 0, 0], c: [-0.25, -0.2, 0], h: [0.1, 0.2, 0], rs: [-2.9, 0, -0.1], re: -0.5, rw: 0.2, ls: [-2.3, 0, 0.4], le: -0.5, kn: 1.3, lh: -0.9, rh: -0.3 }),
    leapS: pose({ by: -0.13, b: [0.45, 0.1, 0], c: [0.45, 0.2, 0], h: [-0.6, 0, 0], rs: [-0.9, 0.1, 0], re: -0.1, rw: 1.15, ls: [0.4, 0, 0.7], le: -0.5, kn: 0.8, lh: -0.7, rh: -0.1 }),
    hurt: pose({ by: -0.04, b: [-0.2, 0, 0], c: [-0.35, 0.3, 0], h: [-0.3, 0.3, 0], rs: [-0.2, 0, -0.9], re: -0.9, ls: [-1.3, 0, 0.5], le: -1.5, kn: 0.4 }),
    taunt: pose({ by: -0.04, b: [-0.05, 0, 0], c: [-0.1, 0, 0], h: [-0.25, 0, 0], rs: [-2.7, 0, -0.45], re: -0.5, rw: 0.3, ls: [-2.5, 0, 0.55], le: -0.6, kn: 0.45 }),
    hop: pose({ by: 0.02, b: [0.2, 0, 0], c: [0.25, 0, 0], h: [-0.4, 0, 0], rs: [-0.9, 0, -0.9], re: -0.9, ls: [-0.9, 0, 0.9], le: -0.9, kn: 1.1, lh: -0.7, rh: -0.4 }),
    dead: pose({ b: [0, 0, 0], c: [-0.1, 0, 0], h: [-0.4, 0.5, 0], rs: [-0.1, 0, -1.3], re: -0.3, rw: 1.4, ls: [-0.2, 0, 1.5], le: -0.3, kn: 0.12, lh: 0.14, rh: 0.24 }),
  },
  elf: {
    idle: pose({ by: -0.02, b: [0.04, -0.2, 0], c: [0.08, -0.18, 0], h: [-0.06, 0.35, 0], rs: [-0.35, 0, -0.32], re: -1.25, rw: 0.55, ls: [-0.75, 0, 0.22], le: -1.05, lw: 0.5, kn: 0.22, lh: -0.18, rh: 0.14 }),
    cutW: pose({ by: -0.04, b: [0.02, -0.35, 0], c: [0, -0.6, 0], h: [0, 0.9, 0], rs: [-1.75, -0.3, -1.1], re: -1.3, rw: 0.5, ls: [-1.0, 0, 0.15], le: -1.3, lw: 0.6, kn: 0.3, lh: -0.35, rh: 0.25 }),
    cutS: pose({ by: -0.06, b: [0.12, 0.35, 0], c: [0.2, 0.6, 0], h: [-0.15, -0.85, 0], rs: [-1.25, 0.6, 0.15], re: -0.25, rw: 1.15, ls: [0.3, 0, 0.55], le: -1.1, lw: 0.5, kn: 0.32, lh: -0.5, rh: 0.4 }),
    bothW: pose({ by: 0.02, b: [-0.1, 0, 0], c: [-0.2, 0, 0], h: [0.15, 0, 0], rs: [-2.6, 0, -0.75], re: -0.8, rw: 0.3, ls: [-2.6, 0, 0.75], le: -0.8, lw: 0.3, kn: 0.2, lh: -0.3, rh: 0.25 }),
    bothS: pose({ by: -0.10, b: [0.25, 0, 0], c: [0.35, 0, 0], h: [-0.4, 0, 0], rs: [-0.9, 0.5, 0.3], re: -0.3, rw: 1.1, ls: [-0.9, -0.5, -0.3], le: -0.3, lw: 1.1, kn: 0.45, lh: -0.55, rh: 0.4 }),
    dartW: pose({ by: -0.14, b: [0.35, 0, 0], c: [0.25, 0, 0], h: [-0.5, 0, 0], rs: [0.75, 0, -0.35], re: -1.3, rw: 1.2, ls: [0.75, 0, 0.35], le: -1.3, lw: 1.2, kn: 0.85, lh: -0.75, rh: 0.1 }),
    dartS: pose({ by: -0.12, b: [0.5, 0, 0], c: [0.25, 0, 0], h: [-0.65, 0, 0], rs: [-1.75, 0.12, 0.05], re: -0.08, rw: 1.5, ls: [-1.75, -0.12, -0.05], le: -0.08, lw: 1.5, kn: 0.3, lh: -0.95, rh: 0.7 }),
    throwW: pose({ by: 0, b: [-0.05, 0.3, 0], c: [-0.12, 0.6, 0], h: [0, -0.85, 0], rs: [-1.1, 0, -0.1], re: -1.0, rw: 0.5, ls: [-2.5, 0, 0.45], le: -1.5, lw: -0.3, kn: 0.2, lh: 0.25, rh: -0.3 }),
    throwS: pose({ by: -0.04, b: [0.12, -0.35, 0], c: [0.2, -0.55, 0], h: [-0.15, 0.8, 0], rs: [0.3, 0, -0.4], re: -1.0, rw: 0.5, ls: [-1.45, 0, 0], le: -0.1, lw: 1.2, kn: 0.28, lh: -0.45, rh: 0.35 }),
    hurt: pose({ by: -0.03, b: [-0.15, 0, 0], c: [-0.3, 0.3, 0], h: [-0.25, 0.3, 0], rs: [0.1, 0, -0.8], re: -0.8, ls: [-0.9, 0, 0.4], le: -1.5, kn: 0.3, rh: 0.25 }),
    veil: pose({ by: -0.12, b: [0.2, 0, 0], c: [0.25, 0, 0], h: [0.1, 0, 0], rs: [-1.5, 0.5, 0.35], re: -1.6, rw: 0.2, ls: [-1.5, -0.5, -0.35], le: -1.6, lw: 0.2, kn: 0.6, lh: -0.5, rh: -0.1 }),
    taunt: pose({ by: 0, b: [0, -0.2, 0], c: [-0.05, -0.1, 0], h: [0.08, 0.3, 0.1], rs: [-1.9, 0.2, -0.1], re: -1.5, rw: 0.5, ls: [0.1, 0, 0.3], le: -0.3, lw: 0.7, kn: 0.1, lh: -0.1, rh: 0.1 }),
    hop: pose({ by: 0.02, b: [0.15, 0, 0], c: [0.15, 0, 0], h: [-0.25, 0, 0], rs: [0.3, 0, -0.9], re: -0.8, ls: [-0.3, 0, 0.9], le: -0.8, kn: 0.9, lh: -0.7, rh: -0.1 }),
    dead: pose({ b: [0, 0, 0], c: [-0.05, 0, 0], h: [-0.2, 0.7, 0], rs: [-0.15, 0, -1.2], re: -0.4, rw: 1.3, ls: [-0.9, 0, 0.6], le: -1.3, lw: 1.2, kn: 0.1, lh: 0.1, rh: 0.2 }),
  },
  skeleton: {
    idle: pose({ by: -0.02, b: [0.03, 0.12, 0], c: [0.06, 0.12, 0], h: [-0.04, -0.2, 0], rs: [-0.1, 0, -0.35], re: -1.15, rw: 0.35, ls: [-0.55, -0.2, 0.3], le: -1.15, lw: 0, kn: 0.15, lh: -0.12, rh: 0.10 }),
    guard: pose({ by: -0.05, b: [0.05, -0.25, 0], c: [0.12, -0.2, 0], h: [-0.1, 0.4, 0], rs: [0.1, 0, -0.45], re: -1.45, rw: 0.5, ls: [-0.95, -0.35, 0.05], le: -0.85, lw: 0.15, kn: 0.3, lh: -0.3, rh: 0.2 }),
    chopW: pose({ by: 0, b: [-0.05, -0.2, 0], c: [-0.12, -0.5, 0], h: [0.05, 0.6, 0], rs: [-2.6, 0, -0.4], re: -1.15, rw: 0.35, ls: [-0.8, -0.2, 0.2], le: -1.1, kn: 0.2, lh: -0.25, rh: 0.25, j: 0.15 }),
    chopS: pose({ by: -0.07, b: [0.2, 0.25, 0], c: [0.32, 0.4, 0], h: [-0.35, -0.5, 0], rs: [-0.95, 0.3, 0.05], re: -0.12, rw: 1.05, ls: [0.2, 0, 0.55], le: -1.0, kn: 0.35, lh: -0.5, rh: 0.35, j: 0.3 }),
    sweepW: pose({ by: -0.03, b: [0.05, 0.3, 0], c: [0.08, 0.6, 0], h: [0, -0.8, 0], rs: [-1.2, 0.8, 0.3], re: -1.4, rw: 0.7, ls: [-0.1, 0, 0.6], le: -1.0, kn: 0.28, lh: -0.35, rh: 0.25, j: 0.1 }),
    sweepS: pose({ by: -0.05, b: [0.1, -0.35, 0], c: [0.15, -0.65, 0], h: [-0.1, 0.85, 0], rs: [-1.3, -0.5, -0.85], re: -0.12, rw: 1.2, ls: [-0.6, 0, 0.4], le: -1.2, kn: 0.3, lh: -0.3, rh: 0.35, j: 0.25 }),
    overW: pose({ by: 0.01, b: [-0.15, 0, 0], c: [-0.3, -0.1, 0], h: [0.25, 0, 0], rs: [-2.95, 0, -0.1], re: -0.9, rw: 0.1, ls: [-2.3, 0, 0.35], le: -1.0, kn: 0.15, lh: -0.35, rh: 0.3, j: 0.45 }),
    overS: pose({ by: -0.13, b: [0.38, 0.05, 0], c: [0.5, 0.1, 0], h: [-0.55, 0, 0], rs: [-0.8, 0.1, 0], re: -0.05, rw: 1.15, ls: [0.35, 0, 0.6], le: -0.9, kn: 0.55, lh: -0.75, rh: 0.4, j: 0.5 }),
    bashW: pose({ by: -0.06, b: [0.05, 0.3, 0], c: [0.05, 0.45, 0], h: [0, -0.65, 0], rs: [0.2, 0, -0.5], re: -1.2, ls: [-0.3, -0.1, 0.25], le: -1.9, lw: 0.1, kn: 0.4, lh: 0.2, rh: -0.35 }),
    bashS: pose({ by: -0.06, b: [0.2, -0.25, 0], c: [0.18, -0.4, 0], h: [-0.25, 0.55, 0], rs: [0.5, 0, -0.6], re: -1.0, ls: [-1.45, -0.05, 0], le: -0.3, lw: 0.1, kn: 0.35, lh: -0.55, rh: 0.35 }),
    hurt: pose({ by: -0.03, b: [-0.15, 0.1, 0], c: [-0.28, 0.3, 0], h: [-0.35, 0.2, 0.15], rs: [0.2, 0, -0.8], re: -0.6, rw: 0.6, ls: [0.1, 0, 0.85], le: -0.7, kn: 0.25, rh: 0.25, j: 0.4 }),
    taunt: pose({ by: 0, b: [-0.03, 0, 0], c: [-0.1, 0, 0], h: [-0.15, 0, 0], rs: [-2.6, 0, -0.35], re: -0.4, rw: 0.3, ls: [-0.9, -0.3, 0.1], le: -1.1, kn: 0.12, j: 0.45 }),
    hop: pose({ by: -0.04, b: [0.05, 0, 0], c: [0.1, 0, 0], h: [-0.1, 0, 0], ls: [-1.0, -0.35, 0.05], le: -0.9, kn: 0.5, lh: -0.5, rh: 0.1 }),
    fold: pose({ by: -0.62, b: [0.35, 0.2, 0.15], c: [0.7, 0.2, 0], h: [0.2, 0.5, 0.3], rs: [-0.5, 0, -0.75], re: -0.25, rw: 1.2, ls: [-0.6, 0, 0.9], le: -0.3, kn: 2.3, lh: -0.15, rh: -0.35, j: 0.6 }),
    dead: pose({ by: -0.88, b: [1.52, 0.1, 0.12], c: [0.06, 0.15, 0], h: [0.2, 0.5, 0.3], rs: [-0.35, 0, -1.25], re: -0.5, rw: 1.5, ls: [-0.75, 0, 1.0], le: -0.9, kn: 0.1, lh: 0.03, rh: -0.08, j: 0.6, free: 1 }),
  },
};
POSES.elf.cut2W = mirror(POSES.elf.cutW); POSES.elf.cut2S = mirror(POSES.elf.cutS);

// Moves: from what distance it is begun, the warning (wind), the blow itself (swing: seconds, the hit from `at` on), what
// follows (rec), how far and how wide it reaches, its damage, and how fast it carries the fighter forwards.
const MOVES = {
  goblin: {
    cut: { from: 1.75, wind: 0.40, swing: 0.16, at: 0.05, rec: 0.42, reach: 1.7, arc: 0.95, dmg: 7, go: 3.2, W: 'cutW', S: 'cutS', then: 'back', odds: 0.45 },
    back: { from: 1.75, wind: 0.24, swing: 0.15, at: 0.05, rec: 0.5, reach: 1.7, arc: 1.1, dmg: 6, go: 2.6, W: 'backW', S: 'backS' },
    leap: { heavy: true, from: 5.2, wind: 0.62, swing: 0.5, at: 0.24, rec: 0.85, reach: 1.35, arc: 1.0, dmg: 13, go: 8.4, W: 'leapW', M: 'leapM', S: 'leapS', high: 0.48 },
  },
  elf: {
    cut: { from: 2.0, wind: 0.36, swing: 0.13, at: 0.04, rec: 0.3, reach: 1.95, arc: 1.0, dmg: 8, go: 4, W: 'cutW', S: 'cutS', then: 'cut2', odds: 0.85 },
    cut2: { from: 2.0, wind: 0.26, swing: 0.13, at: 0.04, rec: 0.32, reach: 1.95, arc: 1.0, dmg: 8, go: 4, W: 'cut2W', S: 'cut2S', then: 'both', odds: 0.5 },
    both: { from: 2.0, wind: 0.42, swing: 0.16, at: 0.05, rec: 0.62, reach: 2.0, arc: 0.9, dmg: 13, go: 4.5, W: 'bothW', S: 'bothS' },
    dart: { heavy: true, from: 6.5, wind: 0.6, swing: 0.42, at: 0.02, rec: 0.8, reach: 1.45, arc: 0.9, dmg: 18, go: 12, W: 'dartW', S: 'dartS' },
    throw: { from: 11, wind: 0.5, swing: 0.16, at: 0.06, rec: 0.45, dmg: 9, go: 0, W: 'throwW', S: 'throwS', shot: 'blade' },
  },
  skeleton: {
    chop: { from: 2.25, wind: 0.55, swing: 0.18, at: 0.07, rec: 0.5, reach: 2.35, arc: 0.85, dmg: 13, go: 2.8, W: 'chopW', S: 'chopS', then: 'sweep', odds: 0.5 },
    sweep: { from: 2.25, wind: 0.34, swing: 0.18, at: 0.05, rec: 0.6, reach: 2.35, arc: 1.25, dmg: 11, go: 2.2, W: 'sweepW', S: 'sweepS' },
    over: { heavy: true, from: 2.9, wind: 0.85, swing: 0.24, at: 0.13, rec: 1.0, reach: 2.6, arc: 0.6, dmg: 22, go: 4.6, W: 'overW', S: 'overS' },
    bash: { from: 1.9, wind: 0.34, swing: 0.16, at: 0.05, rec: 0.4, reach: 1.75, arc: 0.9, dmg: 8, go: 5, W: 'bashW', S: 'bashS', then: 'chop', odds: 0.45 },
  },
};

export function createFoes(g) {
  const { Beast, scene, P, beasts, obstacles, ARENA_R, PRESSING, fxAdd, fxDust, fxNorm, net, nz, tn, voice, groundH, SFX, std, rimHighlight, mirrored, skinGeometry, hitPlayer, eachPlayer, popText, sparks, impact, dust, bloodBurst, addPool, Marks, squash, jolt } = g;
  const T = {}, tV = new V3(), tW = new V3(), still = new V3();   // T: the loaded models
  const texture = async (loader, name, colour) => { try { const t = await loader.loadAsync(`textures/${name}.jpg`); t.flipY = false; t.anisotropy = 8; if (colour) t.colorSpace = THREE.SRGBColorSpace; return t; } catch (e) { console.warn(name, 'failed to load', e); return null; } };

  // ------------------------------------------------------------------ models
  async function load() {
    const loader = new THREE.TextureLoader(), glb = n => new GLTFLoader().loadAsync(`models/${n}.glb`), skins = (n, kinds = ['color', 'normal', 'rough']) => Promise.all(kinds.map(k => texture(loader, `${n}-${k}`, k === 'color' || k === 'glow')));
    const one = async (who, fn) => { try { T[who] = await fn(); for (const t of T[who].maps) if (t) g.ready(t); } catch (e) { console.warn(who, 'failed to load, a plain stand-in takes its place', e); } };
    await Promise.all([
      ...Object.keys(KITS).map(who => one(who, async () => {
        const [{ scene: model }, maps] = await Promise.all([glb(who), skins(who)]), skin = model.getObjectByName('Skin'), names = [...JOINTS, ...KITS[who].more], bones = names.map(n => model.getObjectByName(n));
        for (const b of bones) b.rotation.z = b.userData.bind || 0; // as drawn: arms held a little away from the body
        model.updateMatrixWorld(true); const inverses = bones.map(b => b.matrixWorld.clone().invert()), geometry = skinGeometry(skin.geometry);
        for (const b of bones) b.rotation.z = 0; skin.removeFromParent();
        return { model, geometry, inverses, names, maps, grip: new V3(...model.getObjectByName('HandL').userData.grip) };
      })),
      one('arms', async () => { const [{ scene: m }, maps] = await Promise.all([glb('foe-arms'), skins('foe-arms')]); return { maps, shape: n => m.getObjectByName(n)?.geometry }; }),
      one('orb', async () => { const [{ scene: m }, maps] = await Promise.all([glb('orb'), skins('orb', ['color', 'glow'])]); return { maps, stone: m.getObjectByName('Stone').geometry, eye: m.getObjectByName('Eye') }; }),
    ]);
  }
  const painted = (maps, metal = 1) => rimHighlight(std(0xffffff, 1, maps[2] ? metal : 0, { map: maps[0], roughnessMap: maps[2], metalnessMap: maps[2], envMapIntensity: 0.9, ...(maps[1] ? { normalMap: maps[1], normalScale: new THREE.Vector2(1, 1) } : {}) }));
  const mesh = (geo, mat, parent, p = [0, 0, 0], shadow = true) => { const m = new THREE.Mesh(geo, mat); m.position.set(...p); m.castShadow = shadow; m.receiveShadow = shadow; parent.add(m); return m; };
  const tall = { goblin: 1.25, elf: 1.74, skeleton: 1.88 };
  // plain stand-ins from rounded blocks, on the same joints, for when a model can't be fetched
  function standIn(who) {
    const model = new THREE.Group(), J = {}, h = tall[who] / 1.8, col = { goblin: 0x6c7a3c, elf: 0x5b4a78, skeleton: 0xcabf98 }[who], skin = rimHighlight(std(col, 0.8)), cloth = std({ goblin: 0x4a3020, elf: 0x241c30, skeleton: 0x5a2a22 }[who], 0.9);
    const at = { Body: [null, 0, 0.98, 0], Chest: ['Body', 0, 0.2, 0], Head: ['Chest', 0, 0.36, 0], ShoulderL: ['Chest', 0.17, 0.24, 0], ElbowL: ['ShoulderL', 0, -0.28, 0], HandL: ['ElbowL', 0, -0.26, 0], HipL: ['Body', 0.1, -0.06, 0], KneeL: ['HipL', 0, -0.42, 0], AnkleL: ['KneeL', 0, -0.41, 0], Braid: ['Head', 0, 0, -0.1], Braid2: ['Braid', 0, -0.15, 0], Jaw: ['Head', 0, 0.06, 0.03] };
    for (const n of [...JOINTS, ...KITS[who].more]) { const r = /R$/.test(n), [p, x, y, z] = at[r ? n.replace(/R$/, 'L') : n], o = J[n] = new THREE.Group(); o.name = n; o.position.set((r ? -x : x) * h, y * h, z * h); (p ? J[r && p.endsWith('L') ? p.replace(/L$/, 'R') : p] : model).add(o); }
    const cap = (a, b) => new THREE.CapsuleGeometry(a * h, b * h, 4, 10), ball = r => new THREE.SphereGeometry(r * h, 14, 10), eye = std(KITS[who].eye[0], 0.3, 0, { emissive: KITS[who].eye[1], emissiveIntensity: 1 });
    mesh(cap(0.16, 0.2), cloth, J.Chest, [0, 0.1 * h, 0]); mesh(cap(0.15, 0.16), cloth, J.Body); mesh(ball(0.13), skin, J.Head, [0, 0.14 * h, 0.03 * h]);
    for (const q of 'LR') { mesh(ball(0.02), eye, J.Head, [(q === 'L' ? 0.045 : -0.045) * h, 0.16 * h, 0.145 * h]); mesh(cap(0.05, 0.2), skin, J['Shoulder' + q], [0, -0.13 * h, 0]); mesh(cap(0.04, 0.18), skin, J['Elbow' + q], [0, -0.12 * h, 0]); mesh(ball(0.05), skin, J['Hand' + q], [0, -0.06 * h, 0]); mesh(cap(0.07, 0.3), cloth, J['Hip' + q], [0, -0.2 * h, 0]); mesh(cap(0.05, 0.3), skin, J['Knee' + q], [0, -0.2 * h, 0]); mesh(ball(0.06), cloth, J['Ankle' + q], [0, -0.02 * h, 0.05 * h]); }
    return { model, M: { skin, eye } };
  }
  const steel = std(0x8d9096, 0.45, 0.9); let arms = null; const armsMat = () => arms ||= mirrored(painted(T.arms.maps)); // one for all weapons
  function buildFighter(who, scale) {
    const K = KITS[who], t = T[who], root = new THREE.Group(), { model, M } = t ? { model: t.model.clone(true), M: null } : standIn(who), f = n => model.getObjectByName(n), r = { root, model, M }; root.add(model);
    if (t) {
      const [c, e, i] = K.eye; r.M = { skin: painted(t.maps), eye: std(c, 0.25, 0, { emissive: e, emissiveIntensity: i }) };
      const skin = r.skin = new THREE.SkinnedMesh(t.geometry, r.M.skin); skin.castShadow = skin.receiveShadow = true; skin.frustumCulled = false; model.add(skin); skin.bind(new THREE.Skeleton(t.names.map(f), t.inverses), new THREE.Matrix4());
      f('Eyes').material = r.M.eye; if (f('Pupils')) f('Pupils').material = std(0x050403, 0.25);
    }
    const grip = t ? t.grip : new V3(0, -0.06, 0), A = T.arms;
    const hold = (name, hand, side) => { const geo = A?.shape(name), m = geo ? mesh(geo, armsMat(), hand) : mesh(name === 'Shield' ? new THREE.CylinderGeometry(0.3, 0.3, 0.03, 20).rotateX(Math.PI / 2) : new THREE.BoxGeometry(0.012, 0.045, name === 'Sword' ? 0.85 : 0.36).translate(0, 0, name === 'Sword' ? 0.4 : 0.16), steel, hand); m.position.set(grip.x * side, grip.y, 0); return m; };
    r.right = hold(K.right, f('HandR'), -1); if (K.left) r.left = hold(K.left, f('HandL'), 1);
    if (K.shield) { const s = r.shield = hold('Shield', f('HandL'), 1); s.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new V3(0, 0, 1), new V3(-1, 0, 0), new V3(0, -1, 0))); s.position.y -= 0.03; } // its grip lies in his fist, its face past his knuckles
    Object.assign(r, { body: f('Body'), chest: f('Chest'), head: f('Head'), jaw: f('Jaw'), braid: f('Braid'), braid2: f('Braid2'), lSh: f('ShoulderL'), lEl: f('ElbowL'), lHa: f('HandL'), rSh: f('ShoulderR'), rEl: f('ElbowR'), rHa: f('HandR'), lHip: f('HipL'), lKn: f('KneeL'), lAn: f('AnkleL'), rHip: f('HipR'), rKn: f('KneeR'), rAn: f('AnkleR') });
    const down = t ? t.model.getObjectByName('AnkleL').getWorldPosition(new V3()).y : 0.09; r.hips = r.body.position.y; r.headAt = r.head.position.clone();
    root.scale.setScalar(scale); r.flashMats = [r.M.skin]; r.glow = K.glow; r.flash = 0.5; r.lie = K.lie; r.onBack = who !== 'skeleton'; r.crumple = who === 'skeleton'; r.plant = true; r.rim = 0.5; r.sole = [new V3(0, -down, 0.12 * tall[who] / 1.8), new V3(0, -down, -0.06 * tall[who] / 1.8)];
    return r;
  }

  // ------------------------------------------------------------------ sounds
  Object.assign(SFX, {
    // a goblin: a nasal snigger, a yelp, a shriek as he leaps
    cackle(p = 1) { for (let i = 0, n = 4; i < n; i++) voice({ dur: 0.13, pitch: [330 * p * (1 - i * 0.05), 400 * p * (1 - i * 0.05), 300 * p], amp: [0, 0.9, 0.5, 0], vowels: ['ae', 'e', 'ae'], creak: [0.5, 0.35, 0.6], breath: [0.4, 0.3, 0.5], effort: 0.7, gain: 0.16, delay: i * rand(0.12, 0.16) }); },
    yelp(p = 1) { voice({ dur: 0.24, pitch: [420 * p, 560 * p, 380 * p], amp: [0, 1, 0.6, 0], vowels: ['ae', 'e', 'a'], creak: [0.2, 0.1, 0.5], breath: [0.4, 0.2, 0.5], effort: 0.9, gain: 0.24 }); },
    shriek(p = 1) { voice({ dur: 0.55, pitch: [300 * p, 520 * p, 600 * p, 470 * p], amp: [0, 0.8, 1, 0.5, 0], vowels: ['e', 'ae', 'a', 'a'], creak: [0.5, 0.3, 0.35, 0.6], breath: [0.4, 0.2, 0.25, 0.5], effort: 1, gain: 0.24 }); },
    // the elf: short, sharp breaths of effort, a cry, a whisper of shadow
    hiss(p = 1) { voice({ dur: 0.24, pitch: [250 * p, 315 * p, 240 * p], amp: [0, 0.9, 0.4, 0], vowels: ['a', 'ae', 'uh'], creak: [0, 0, 0.3], breath: [0.9, 0.35, 0.7], effort: 0.65, gain: 0.24 }); },
    elfCry(p = 1, long = false) { voice({ dur: long ? 1.1 : 0.4, pitch: long ? [330 * p, 450 * p, 420 * p, 300 * p, 210 * p] : [300 * p, 390 * p, 280 * p], amp: [0, 1, 0.8, 0.3, 0], vowels: ['a', 'a', 'uh'], creak: [0, 0, 0.3], breath: [0.5, 0.2, 0.5], effort: 0.8, gain: 0.26 }); },
    veil() { nz({ dur: 0.55, type: 'lowpass', f0: 2600, f1: 180, gain: 0.3, attack: 0.04 }); tn({ dur: 0.5, type: 'sine', f0: 420, f1: 70, gain: 0.2, vib: 30, vibF: 9 }); },
    flick() { nz({ dur: 0.18, f0: 2600, f1: 5200, q: 3, gain: 0.2 }); },
    // the skeleton: bones knocking together, his jaw, a dry breath, and his board stopping a blow
    rattle(k = 1) { for (let i = 0, t = 0; i < 4 + 7 * k; i++, t += rand(0.02, 0.07)) { const f = rand(700, 2100); tn({ dur: 0.04, type: 'triangle', f0: f, f1: f * 0.8, gain: 0.07 * Math.min(1.4, k), attack: 0.001, delay: t }); nz({ dur: 0.02, f0: f * 1.6, f1: f, q: 5, gain: 0.12, delay: t }); } },
    dryGasp(p = 1) { voice({ dur: 0.7, pitch: [72 * p, 84 * p, 60 * p], amp: [0, 0.5, 0.35, 0], vowels: ['o', 'a', 'uh'], creak: [0.95, 0.9, 0.95], breath: [1.3, 1.1, 1.2], effort: 0.4, gain: 0.34 }); this.rattle(0.3); },
    wood(heavy) { tn({ dur: 0.16, f0: 190, f1: 95, gain: heavy ? 0.6 : 0.42, attack: 0.001 }); nz({ dur: 0.06, type: 'lowpass', f0: 2200, f1: 500, gain: 0.45 }); [520, 1180].forEach((f, i) => tn({ dur: 0.18, f0: f, f1: f * 0.96, gain: 0.07 / (i + 1), attack: 0.002 })); },
    bones() { this.rattle(2); tn({ dur: 0.3, f0: 110, f1: 45, gain: 0.5 }); },
    // the orb: a hum that climbs as it gathers a bolt, the bolt, a chime when struck, and glass and stone when it bursts
    charge(dur = 0.8) { tn({ dur, type: 'sine', f0: 190, f1: 760, gain: 0.16, attack: 0.1, vib: 12, vibF: 17 }); tn({ dur, type: 'triangle', f0: 382, f1: 1530, gain: 0.05, attack: 0.15 }); },
    orbBolt() { tn({ dur: 0.3, type: 'sine', f0: 1250, f1: 240, gain: 0.2, vib: 60, vibF: 38 }); nz({ dur: 0.22, f0: 3200, f1: 900, q: 1.5, gain: 0.16 }); },
    chime(p = 1) { [610, 1240, 2290].forEach((f, i) => tn({ dur: 0.5 - i * 0.12, f0: f * p, f1: f * p * 0.97, gain: 0.12 / (i + 1), attack: 0.002, vib: 10, vibF: 13 })); tn({ dur: 0.1, f0: 230, f1: 120, gain: 0.3 }); },
    shatter() { for (let i = 0; i < 14; i++) tn({ dur: 0.16, f0: rand(1400, 4200), f1: rand(900, 1500), gain: 0.05, attack: 0.001, delay: rand(0, 0.3) }); nz({ dur: 0.5, type: 'highpass', f0: 3000, f1: 1200, gain: 0.25 }); tn({ dur: 0.5, f0: 180, f1: 36, gain: 0.6 }); },
  });

  // ------------------------------------------------------------------ what flies: the orb's bolt, a bolt thrown back, the elf's knife
  const shots = [], spare = {}, flying = new THREE.Group(); flying.name = 'foe shots'; scene.add(flying);
  const SHOT = { bolt: { r: 0.28, col: [0.3, 0.62, 1], life: 4 }, back: { r: 0.3, col: [0.75, 0.9, 1], life: 3 }, blade: { r: 0.22, col: [0.62, 0.34, 1], life: 2.5 } };
  let glowMap = null; const glowing = (color, opacity) => { if (!glowMap) { const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d'), q = x.createRadialGradient(32, 32, 0, 32, 32, 32); q.addColorStop(0, 'rgba(255,255,255,1)'); q.addColorStop(0.25, 'rgba(255,255,255,.6)'); q.addColorStop(0.55, 'rgba(255,255,255,.16)'); q.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = q; x.fillRect(0, 0, 64, 64); glowMap = new THREE.CanvasTexture(c); } return new THREE.SpriteMaterial({ map: glowMap, color, opacity, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }); };
  const glowMats = {}; const sprite = (key, color, opacity, size, parent) => { const s = new THREE.Sprite(glowMats[key] ||= glowing(color, opacity)); s.scale.setScalar(size); parent.add(s); return s; };
  function picture(kind) {
    const o = spare[kind]?.pop(); if (o) return o; const n = new THREE.Group();
    if (kind === 'blade') { const geo = T.arms?.shape('Dagger'); n.userData.spin = new THREE.Group(); n.add(n.userData.spin); mesh(geo || new THREE.BoxGeometry(0.01, 0.04, 0.4), geo ? armsMat() : steel, n.userData.spin, [0, 0, -0.1], false); sprite('violet', 0x8a4cff, 0.5, 0.4, n); }
    else { sprite(kind + 'Halo', kind === 'back' ? 0xbfe0ff : 0x2f86ff, 0.95, 0.75, n); sprite('core', 0xf0f8ff, 1, 0.26, n); }
    return n;
  }
  const near = p => Math.hypot(p.x - P.pos.x, p.z - P.pos.z) < 20;
  // the one way anything of theirs gets into the air: plain numbers, so that companions see it too. Only where the enemies are
  // run (alone, or on the host) does it hurt anybody.
  const fly = net.share('foeShot', (kind, p, v) => {
    if (!Object.hasOwn(SHOT, kind) || ![...p, ...v].every(Number.isFinite) || shots.length > 60) return null;
    const s = { kind, K: SHOT[kind], pos: new V3(...p), vel: new V3(...v), t: 0, mine: !net.remote, o: picture(kind) };
    s.o.position.copy(s.pos); s.o.traverse(x => x.layers.set(g.xr() ? 0 : 1)); flying.add(s.o); shots.push(s);
    if (near(s.pos)) kind === 'blade' ? SFX.flick() : SFX.orbBolt(); fxAdd.emit(s.pos, still, s.K.col, 0.8, 0.14, 0, 0, 3, 0.8); return s;
  });
  const round3 = a => a.map(x => +x.toFixed(3));
  function shoot(by, kind, from, dir, speed, dmg, target = null) { const s = fly(kind, round3(from.toArray()), round3(dir.clone().multiplyScalar(speed).toArray())); if (s) Object.assign(s, { by, dmg, target }); return s; }
  const burst = net.share('foeBurst', (kind, x, y, z) => {
    const K = SHOT[kind]; if (!K) return; const at = tW.set(x, y, z); fxAdd.emit(at, still, [0.9, 0.96, 1], 0.9, 0.1, 0, 0, 4, 0.9); fxAdd.emit(at, still, K.col, 0.4, 0.24, 0, 0, 7, 0.7, 0, 1);
    for (let i = 0; i < 14; i++) fxAdd.emit(at, tV.set(rand(-4, 4), rand(-1, 4), rand(-4, 4)), K.col, rand(0.03, 0.06), rand(0.15, 0.4), -6, 2.5, 0, 1, 0.04);
  });
  function update(dt) {
    for (let i = shots.length - 1; i >= 0; i--) {
      const s = shots[i], { K, pos, vel, o } = s, was = tW.copy(pos).clone(); s.t += dt; pos.addScaledVector(vel, dt); o.position.copy(pos); let gone = s.t > K.life;
      if (o.userData.spin) { o.rotation.y = Math.atan2(vel.x, vel.z); o.userData.spin.rotation.x += dt * 24; }
      if (Math.random() < dt * 90) fxAdd.emit(tV.copy(was).lerp(pos, Math.random()), still, K.col, rand(0.06, 0.16), rand(0.15, 0.32), 0, 1, -0.4, 0.6);
      const ab = pos.clone().sub(was), close = (x, y, z) => { const u = clamp(tV.set(x, y, z).sub(was).dot(ab) / Math.max(1e-6, ab.lengthSq()), 0, 1); return tV.copy(was).addScaledVector(ab, u); };
      if (s.mine && !gone) {
        if (s.target) { const e = s.target; if (!e.dead && e.state !== 'wait') { const y = groundH(e.pos.x, e.pos.z) + e.mid, q = close(e.pos.x, y, e.pos.z); vel.lerp(tV.set(e.pos.x, y, e.pos.z).sub(pos).normalize().multiplyScalar(vel.length()), Math.min(1, dt * 10)); if (Math.hypot(pos.x - e.pos.x, pos.z - e.pos.z) < 0.6 && Math.abs(pos.y - y) < 0.7 && q) { gone = 'hit'; e.takeHit(s.dmg, new V3(vel.x, 0, vel.z).normalize(), true, false); } } }
        else eachPlayer(() => {
          if (gone || P.state === 'dead') return; const y = groundH(P.pos.x, P.pos.z) + (P.jy || 0) + (P.state === 'down' ? 0.3 : 1.15), q = close(P.pos.x, y, P.pos.z);
          if (Math.hypot(q.x - P.pos.x, q.z - P.pos.z) > 0.3 + K.r || Math.abs(q.y - y) > 0.7) return;
          s.by.afar = true; try { if (hitPlayer(s.by, s.dmg, false)) gone = 'hit'; } finally { s.by.afar = false; } // (false: he slipped past it)
        });
      }
      const l = Math.hypot(pos.x, pos.z); if (!gone && (pos.y < groundH(pos.x, pos.z) + 0.03 || l > ARENA_R + 0.8 || obstacles.some(b => Math.hypot(pos.x - b.x, pos.z - b.z) < b.r && pos.y < 1.3))) gone = 'wall';
      if (gone) { if (gone !== true) s.mine ? burst(s.kind, ...round3(pos.toArray())) : 0; o.removeFromParent(); (spare[s.kind] ||= []).push(o); shots.splice(i, 1); }
      else if (!s.mine && s.t > 0.05) { const a = net.bodies?.() || []; if (Math.hypot(pos.x - P.pos.x, pos.z - P.pos.z) < 0.35 || a.some(b => Math.hypot(pos.x - b.position.x, pos.z - b.position.z) < 0.3)) { o.removeFromParent(); (spare[s.kind] ||= []).push(o); shots.splice(i, 1); } } // on a companion's screen it ends where it meets somebody
    }
  }
  const clear = () => { for (const s of shots) { s.o.removeFromParent(); (spare[s.kind] ||= []).push(s.o); } shots.length = 0; };

  // ------------------------------------------------------------------ the three fighters
  // One fighter's mind, for all three: come in, circle, close in, strike from the list of moves, pull back. What sets them
  // apart is in their numbers (`K`) and the few methods each class has of its own.
  class Fighter extends Beast {
    constructor(level = 1, x = 0, delay = 0) {
      super(level, x, delay); const K = this.constructor.K;
      this.maxHp = Math.round(K.hp * (1 + 0.16 * (level - 1))); this.hp = this.ghostHp = this.maxHp; this.radius = K.radius * this.s; this.act = ''; this.was = ''; this.pitch = rand(0.92, 1.08); this.mid = K.mid * this.s; this.hitH = K.mid * 0.9 * this.s; this.tall = K.tall * this.s;
      this.skill = Math.min(K.wits + 0.25, K.wits + 0.04 * (level - 1)); this.afar = false; this.topples = K.who !== 'goblin'; this.cool = rand(2, 5); this.hopT = 0.45;
    }
    build() { const K = this.constructor.K; this.who = K.who; this.name = K.name; this.pal = g.palette; this.s = rand(0.96, 1.05); this.rig = buildFighter(K.who, this.s); this.hitR = K.hitR; }
    track() { const e = (this.rig.lAn.matrixWorld.elements[13] < this.rig.rAn.matrixWorld.elements[13] ? this.rig.lAn : this.rig.rAn).matrixWorld.elements; Marks.scuff(e[12], e[14], this.yaw, 0.28 * this.s); }
    get moves() { return MOVES[this.who]; }
    begin(act) { this.act = act; const m = this.moves[act]; this.pw = m.wind / Math.sqrt(this.aggr); this.setState(m.heavy ? 'lungeWind' : 'peckWind'); this.onBegin?.(m); }
    onBlocked(heavy) {
      if (this.afar || Math.hypot(P.pos.x - this.pos.x, P.pos.z - this.pos.z) > 3.4) return; // that was his thrown knife
      this.setState('stagger'); this.stagDur = heavy ? 0.85 : 0.5; this.stagRoll = rand(-0.2, 0.2); this.vel.copy(this.forward()).multiplyScalar(heavy ? -4 : -2.4);
    }
    die(dir) { super.die(dir); this.vel.copy(dir).multiplyScalar(this.constructor.K.flung); }
    decide(dist) {
      let pressing = 0, heavy = false; for (const e of beasts) if (e !== this && !e.dead && PRESSING.has(e.state)) { pressing++; heavy ||= e.state === 'lungeWind' || e.state === 'lunge' || e.state === 'rushWind' || e.state === 'rush'; }
      if (pressing >= g.pack + net.extra) { this.think = this.t + rand(0.25, 0.7); return; }
      this.pick(dist, heavy);
    }
    struck(m) { // the blow is in the air: whoever stands in its way
      eachPlayer(() => {
        const x = P.pos.x - this.pos.x, z = P.pos.z - this.pos.z; if (this.hitDone && this.hitWho === P || P.state === 'dead' || Math.hypot(x, z) > m.reach * Math.max(1, this.s) || Math.abs(wrap(Math.atan2(x, z) - this.yaw)) > m.arc) return;
        this.hitDone = true; if (hitPlayer(this, Math.round(m.dmg * this.dmgMul * rand(0.9, 1.1)), !!m.heavy) && this.state === 'lunge' && !m.high) this.vel.multiplyScalar(0.3);
      });
    }
    update(dt) {
      this.t += dt; this.iframes = Math.max(0, this.iframes - dt); this.flash = Math.max(0, this.flash - dt); this.cool -= dt;
      const K = this.constructor.K, dx = P.pos.x - this.pos.x, dz = P.pos.z - this.pos.z, dist = Math.hypot(dx, dz), yawP = Math.atan2(dx, dz), dirP = new V3(dx, 0, dz).divideScalar(Math.max(dist, 1e-3)), side = new V3(-dirP.z, 0, dirP.x), fwd = this.forward().clone(), want = new V3(), pDead = P.state === 'dead', m = this.moves[this.act];
      let face = yawP, faceK = K.turn, velK = 8;
      // it sees a swing coming and springs aside, now and then
      if ((this.state === 'circle' || this.state === 'approach') && P.state === 'attack' && P.t < P.times.w && this.reacted !== P.swingId && dist < 3.2) {
        this.reacted = P.swingId; if (Math.abs(wrap(Math.atan2(-dx, -dz) - P.yaw)) < 0.9 && Math.random() < this.skill) this.evade(dirP, side);
      }
      switch (this.state) {
        case 'wait': face = 0; if (this.t > 0) this.setState('enter'); break;
        case 'enter': want.copy(fwd).multiplyScalar(K.run); face = this.pos.z < -16 ? 0 : yawP; if (this.pos.z > -13 || this.t > 4) { this.setState('circle'); this.think = rand(0.5, 1.4); this.cry('enter'); } break;
        case 'circle': {
          const ring = K.ring + Math.sin(g.time() * 0.9 + this.seed) * 0.6; want.copy(dirP).multiplyScalar((dist - ring) * 1.6).addScaledVector(side, this.cdir * K.walk * 0.8); if (want.length() > K.walk) want.setLength(dist > ring + 3 ? K.run : K.walk);
          if (Math.random() < dt * 0.35) this.cdir = -this.cdir; if (pDead) { this.setState('taunt'); this.cry('taunt'); break; } if (this.t > this.think) this.decide(dist); break;
        }
        case 'approach': {
          const at = this.moves[this.act] || this.moves[K.first]; want.copy(dirP).multiplyScalar(K.run * Math.min(1.2, this.aggr));
          if (dist < at.from && Math.abs(wrap(yawP - this.yaw)) < 0.7) this.begin(this.act || K.first); else if (this.t > 3 || pDead) { this.setState('circle'); this.think = rand(0.3, 0.9); } break;
        }
        case 'peckWind': case 'lungeWind': faceK = this.t < this.pw * 0.8 ? 11 : 3; velK = 10; if (this.act === 'leap') want.copy(dirP).multiplyScalar(-0.8); else if (dist > (m.reach || 9) * 0.8) want.copy(fwd).multiplyScalar(K.walk * 0.7);
          if (this.t >= this.pw) { this.setState(m.heavy ? 'lunge' : 'peck'); this.lungeDir.copy(fwd); this.hitWho = null; m.shot ? 0 : m.heavy && K.who === 'skeleton' ? SFX.sweep() : SFX.flick(); } break;
        case 'peck': case 'lunge': faceK = m.heavy ? 0.4 : 2; velK = 22; want.copy(this.lungeDir).multiplyScalar(m.go * (this.t < m.swing ? 1 : 0) * (this.hitDone && !m.high ? 0.2 : 1));
          if (m.high) want.multiplyScalar(clamp((dist - 0.5) / 2.2, 0.25, 1)); // the leap comes down in front of him, not behind
          if (this.t >= m.at && !this.hitDone) { if (m.shot) { this.hitDone = true; this.loose(m, dirP, dist); } else this.struck(m); }
          if ((this.state === 'peck' || this.state === 'lunge') && this.t >= m.swing) { if (m.high) { SFX.stomp(0.7); dust(this.pos, 8, 0.5, 1.1); } if (m.then && !pDead && dist < 2.9 && Math.random() < m.odds * Math.min(1.2, this.aggr)) this.begin(m.then); else this.setState(m.heavy ? 'lungeRec' : 'peckRec'); } break;
        case 'peckRec': case 'lungeRec': faceK = 2; velK = 7; if (this.t >= m.rec) { this.setState(Math.random() < K.shy ? 'backoff' : 'circle'); this.think = rand(0.5, 1.5) / this.aggr; this.act = ''; this.cdir = Math.random() < 0.5 ? 1 : -1; } break;
        case 'backoff': want.copy(dirP).multiplyScalar(-K.run * 0.8).addScaledVector(side, this.cdir * 1.4); if (this.t > 0.75) { this.setState('circle'); this.think = rand(0.4, 1.2); if (Math.random() < 0.4) this.cry('taunt'); } break;
        case 'stagger': faceK = 1; velK = 5; if (this.t >= this.stagDur) { this.setState('circle'); this.think = rand(0.2, 0.9); this.act = ''; } break;
        case 'hop': faceK = 9; velK = 3; if (this.t > this.hopT) { this.act = ''; if (Math.random() < 0.45 && dist < 3.5) { this.setState('approach'); } else { this.setState('circle'); this.think = rand(0.2, 0.8); } } break;
        case 'taunt': want.copy(dirP).multiplyScalar((dist - 2.6) * 0.6); if (want.length() > 1.4) want.setLength(1.4); if (!pDead) this.setState('circle'); else if (this.t > 2.6) { this.t = 0; this.cry('taunt'); } break;
        case 'dead': faceK = 0; velK = 3; this.deadT += dt; if (!this.fell && this.deadT >= 0.55) { this.fell = true; this.land(); } break;
        default: this.special?.(dt, { dist, dirP, side, want, pDead }); faceK = 8;
      }
      this.move(dt, want, face, faceK, velK); this.animate(dt, dist, yawP);
    }
    land() { SFX.thud(); dust(this.pos, 16, 0.8, 1.3); addPool(this.pos.x, this.pos.z, 0.85 * this.s); }
    evade(dirP, side) { const q = Math.random() < 0.5 ? 1 : -1; this.setState('hop'); this.iframes = 0.3; this.vel.copy(side).multiplyScalar(q * 4.2).addScaledVector(dirP, -4.6); this.cry('dodge'); dust(this.pos, 5, 0.4, 0.9); }
    animate(dt, dist, yawP) {
      const R = this.rig, st = this.state, t = this.t, O = POSES[this.who], K = this.constructor.K, m = this.moves[this.act], alive = st !== 'dead', speed = Math.hypot(this.vel.x, this.vel.z) / this.s, rest = this.standing?.() || O.idle;
      if (st !== this.was) { this.onState?.(st, this.was); this.was = st; }
      let A = rest, B = rest, u = 0, k = 12, high = 0;
      if (m && (st === 'peckWind' || st === 'lungeWind')) { B = O[m.W]; u = ease(clamp(t / (this.pw * 0.7), 0, 1)); k = 18; }
      else if (m && (st === 'peck' || st === 'lunge')) { const q = clamp(t / m.swing, 0, 1); k = 42; if (m.M) { [A, B] = q < 0.45 ? [O[m.W], O[m.M]] : [O[m.M], O[m.S]]; u = ease(q < 0.45 ? q / 0.45 : clamp((q - 0.5) / 0.35, 0, 1)); } else { A = O[m.W]; B = O[m.S]; u = ease(clamp(q * 1.25, 0, 1)); } high = m.high ? swell(q) * m.high : 0; }
      else if (m && (st === 'peckRec' || st === 'lungeRec')) { A = O[m.S]; u = ease(clamp((t / m.rec - 0.35) / 0.65, 0, 1)); k = 14; }
      else if (st === 'stagger') { A = O.hurt; u = ease(clamp(t / this.stagDur * 1.6 - 0.6, 0, 1)); k = 20; } else if (st === 'hop') { B = O.hop; u = swell(t / this.hopT); k = 20; high = swell(t / this.hopT) * K.spring; }
      else if (st === 'taunt') { B = O.taunt; u = clamp(Math.min(t * 3, (2.4 - t) * 3), 0, 1); } else if (!alive) { A = B = R.crumple && this.deadT < 0.26 ? O.fold : O.dead; k = R.crumple ? 11 : 6; } else if (O[st]) { A = B = O[st]; }
      const mix = (a, b) => a + (b - a) * u, m3 = (n, i) => mix(A[n][i], B[n][i]); let by = mix(A.by, B.by), lh = mix(A.lh, B.lh), rh = mix(A.rh, B.rh), lk = mix(A.kn, B.kn), rk = lk, swing = 0, bz = 0;
      const striding = speed > 0.2 && alive && !high && st !== 'stagger' && st !== 'peck' && st !== 'lunge';
      if (striding) {
        const amp = clamp(speed / K.run, 0, 1.15), back = this.vel.x * Math.sin(this.yaw) + this.vel.z * Math.cos(this.yaw) < -0.3 ? -1 : 1; this.gait += dt * back * (2.5 + speed * K.pace); const s = Math.sin(this.gait), c = Math.cos(this.gait);
        lh = lerp(lh, 0, amp) + s * 0.7 * amp; rh = lerp(rh, 0, amp) - s * 0.7 * amp; lk += (Math.max(0, c) + Math.max(0, -s) * 0.45 + 0.15) * amp; rk += (Math.max(0, -c) + Math.max(0, s) * 0.45 + 0.15) * amp; by += (Math.abs(c) * 0.05 - 0.03) * amp; bz = c * 0.04 * amp; swing = s * 0.3 * amp;
        const sg = Math.sign(s); if (sg !== this.lastSg) { this.lastSg = sg; if (dist < 14) { SFX.step(false); this.onStep?.(dist); } if (speed > 3) dust(this.pos, 1, 0.3, 0.6); this.track(); }
      }
      const br = alive ? Math.sin(g.time() * K.breath + this.seed) : 0, look = alive && st !== 'peck' && st !== 'lunge' ? clamp(wrap(yawP - this.yaw), -0.9, 0.9) : 0, to = (o, x, y, z) => { o.rotation.x = damp(o.rotation.x, x, k, dt); o.rotation.y = damp(o.rotation.y, y, k, dt); o.rotation.z = damp(o.rotation.z, z, k, dt); }, lean = striding ? clamp(speed / K.run, 0, 1) * 0.12 : 0;
      const bx = m3('b', 0) + lean; R.body.position.y = damp(R.body.position.y, R.hips + (by + high / this.s), high ? 60 : k, dt); to(R.body, bx, m3('b', 1), m3('b', 2) + bz); to(R.chest, m3('c', 0) + br * 0.02, m3('c', 1) - swing * 0.3, m3('c', 2) - bz * 0.7); to(R.head, m3('h', 0) - lean - br * 0.01, m3('h', 1) + look * 0.7, m3('h', 2));
      to(R.rSh, m3('rs', 0) - swing * 0.6, m3('rs', 1), m3('rs', 2) - br * 0.02); R.rEl.rotation.x = damp(R.rEl.rotation.x, mix(A.re, B.re), k, dt); R.rHa.rotation.x = damp(R.rHa.rotation.x, mix(A.rw, B.rw), k, dt);
      to(R.lSh, m3('ls', 0) + swing * (this.shielded ? 0.15 : 0.6), m3('ls', 1), m3('ls', 2) + br * 0.02); R.lEl.rotation.x = damp(R.lEl.rotation.x, mix(A.le, B.le), k, dt); R.lHa.rotation.x = damp(R.lHa.rotation.x, mix(A.lw, B.lw), k, dt);
      const yw = m3('b', 1) * 0.8, under = A.free ? 0 : bx * 0.9; to(R.lHip, lh - lk * 0.5 - under, -yw, -bz + 0.02); to(R.rHip, rh - rk * 0.5 - under, -yw, -bz - 0.02); // the legs stay under him however he leans R.lKn.rotation.x = damp(R.lKn.rotation.x, lk, k, dt); R.rKn.rotation.x = damp(R.rKn.rotation.x, rk, k, dt);
      for (const q of 'lr') R[q + 'An'].rotation.x = alive ? -(R[q + 'Hip'].rotation.x + R[q + 'Kn'].rotation.x + R.body.rotation.x) * 0.9 : 0.5;
      if (R.jaw) R.jaw.rotation.x = damp(R.jaw.rotation.x, mix(A.j, B.j) + (this.chatter > 0 ? Math.abs(Math.sin(g.time() * 34)) * 0.16 : 0), 20, dt); this.chatter = Math.max(0, (this.chatter || 0) - dt);
      this._air = high > 0.02; this.extra?.(dt, { alive, speed, yawP }); this.settle(dt);
    }
  }

  // Small, quick and cowardly: one quick cut or two, then away again. His leap is the one to step back from.
  class Goblin extends Fighter {
    static K = { who: 'goblin', name: 'GOBLIN', hp: 72, radius: 0.4, mid: 0.72, tall: 1.55, ring: 3.9, walk: 3.0, run: 5.0, turn: 9, first: 'cut', shy: 0.7, wits: 0.1, spring: 0.2, pace: 2.4, breath: 3.2, flung: 6, hitR: [0.34, 0.26, 0.32, 0.34] };
    pick(dist, heavy) { if (!heavy && dist > 2.6 && dist < 5.4 && Math.random() < 0.42 * this.aggr) { this.begin('leap'); } else { this.act = 'cut'; this.setState('approach'); } }
    onBegin(m) { if (m.heavy) SFX.shriek(this.pitch); else if (Math.random() < 0.3) SFX.yelp(this.pitch * 0.9); }
    cry(why) { if (why === 'enter' || why === 'taunt') SFX.cackle(this.pitch); else if (why === 'die') SFX.shriek(this.pitch * 0.85); else if (why !== 'dodge' || Math.random() < 0.5) SFX.yelp(this.pitch * 1.1); }
    bleed(at, dir, heavy) { bloodBurst(at, dir, heavy ? 22 : 13); }
  }

  // Tall, quiet and fast: chains of cuts with two daggers, a dart from afar, a thrown knife, and now and then she is gone in a
  // puff of shadow and stands behind you. She waits a moment there: turn round and parry.
  class CaveElf extends Fighter {
    static K = { who: 'elf', name: 'CAVE ELF', hp: 150, radius: 0.42, mid: 1.05, tall: 2.1, ring: 4.6, walk: 2.9, run: 5.2, turn: 10, first: 'cut', shy: 0.5, wits: 0.3, spring: 0.14, pace: 1.7, breath: 1.9, flung: 3.5, hitR: [0.38, 0.24, 0.40, 0.55] };
    pick(dist, heavy) {
      const r = Math.random(); if (this.cool < 0 && this.level > 0 && dist < 8 && r < 0.45) { this.cool = rand(7, 11) / this.aggr; this.act = ''; this.setState('veil'); this.iframes = 0.75; SFX.veil(); return; }
      if (!heavy && dist > 3.2 && dist < 6.6 && r < 0.75) this.begin('dart'); else if (dist > 4 && r > 0.72) this.begin('throw'); else { this.act = 'cut'; this.setState('approach'); }
    }
    special(dt, { dirP }) { // 'veil': sinks into her own shadow, and steps out of it behind him
      if (this.t > 0.36 && !this.hitDone) {
        this.hitDone = true; const a = P.yaw + Math.PI + rand(-0.5, 0.5), p = tV.set(P.pos.x + Math.sin(a) * 2.5, 0, P.pos.z + Math.cos(a) * 2.5), l = Math.hypot(p.x, p.z), far = ARENA_R - 1; if (l > far) p.multiplyScalar(far / l); g.keepOut(p, this.radius); this.pos.set(p.x, 0, p.z); this.vel.set(0, 0, 0); this.yaw = Math.atan2(P.pos.x - p.x, P.pos.z - p.z); SFX.hiss(this.pitch * 0.9);
      }
      if (this.t > 0.85) { this.begin('both'); this.pw = 0.6 / Math.sqrt(this.aggr); }
    }
    evade(dirP, side) { super.evade(dirP, side); this.vel.addScaledVector(dirP, -1.5); }
    loose(m, dirP, dist) { const from = this.rig.lHa.getWorldPosition(new V3()); if (from.distanceTo(this.pos) > 3) from.set(this.pos.x, groundH(this.pos.x, this.pos.z) + 1.5, this.pos.z); const lead = Math.min(0.5, dist / 15) * 0.6, to = new V3(P.pos.x + P.vel.x * lead, groundH(P.pos.x, P.pos.z) + 1.15, P.pos.z + P.vel.z * lead); shoot(this, 'blade', from, to.sub(from).normalize(), 15, Math.round(m.dmg * this.dmgMul)); }
    onBegin(m) { if (m.heavy || Math.random() < 0.6) SFX.hiss(this.pitch); }
    cry(why) { if (why === 'die') SFX.elfCry(this.pitch, true); else if (why === 'hurt') SFX.elfCry(this.pitch); else if (why !== 'dodge' || Math.random() < 0.5) SFX.hiss(this.pitch * 1.05); }
    bleed(at, dir, heavy) { bloodBurst(at, dir, heavy ? 30 : 17); }
    onState(st, was) { if (st === 'veil') this.smoke(); }
    smoke() { const y = groundH(this.pos.x, this.pos.z); for (let i = 0; i < 22; i++) fxNorm.emit(tV.set(this.pos.x + rand(-0.35, 0.35), y + rand(0.1, 1.7), this.pos.z + rand(-0.35, 0.35)), tW.set(rand(-1, 1), rand(0.2, 1.4), rand(-1, 1)), [0.07, 0.03, 0.13], rand(0.35, 0.7), rand(0.5, 0.95), 0.2, 2, 0.8, 0.75); for (let i = 0; i < 10; i++) fxAdd.emit(tV.set(this.pos.x, y + rand(0.3, 1.6), this.pos.z), tW.set(rand(-2, 2), rand(0, 2), rand(-2, 2)), [0.5, 0.2, 1], rand(0.03, 0.07), rand(0.3, 0.6), 0, 2, 0, 1); }
    extra(dt, { alive, speed }) {
      const R = this.rig, gone = this.state === 'veil' && this.t > 0.14 && this.t < 0.52; if (this._gone && !gone) this.smoke(); this._gone = gone; R.root.visible = !gone;
      if (!R.braid) return; // her braid trails her turns and runs
      const turn = clamp(wrap(this.yaw - (this._yaw ?? this.yaw)) / Math.max(dt, 1e-3), -8, 8); this._yaw = this.yaw; const B = this._braid ||= { x: 0, z: 0, vx: 0, vz: 0 }, h = Math.min(dt, 0.02), wx = alive ? -clamp(speed * 0.09, 0, 0.55) - R.head.rotation.x * 0.5 - R.chest.rotation.x * 0.6 - R.body.rotation.x * 0.6 : 0, wz = alive ? clamp(turn * 0.12, -0.6, 0.6) : 0.3;
      B.vx += ((-wx - B.x) * 90 - B.vx * 7) * h; B.x += B.vx * h; B.vz += ((wz - B.z) * 90 - B.vz * 7) * h; B.z += B.vz * h; R.braid.rotation.set(clamp(B.x, -0.25, 0.9), 0, B.z); R.braid2.rotation.set(clamp(B.x * 0.7, -0.15, 0.8), 0, B.z * 0.8);
    }
  }

  // An old soldier who never stopped: he keeps his shield up and lets light cuts glance off it. Get round him, hit him in his own
  // strikes, or break the shield down with a heavy blow.
  class Skeleton extends Fighter {
    static K = { who: 'skeleton', name: 'SKELETON WARRIOR', hp: 140, radius: 0.46, mid: 1.1, tall: 2.25, ring: 3.6, walk: 1.9, run: 3.4, turn: 5.5, first: 'chop', shy: 0.25, wits: 0, spring: 0.05, pace: 2.0, breath: 1.1, flung: 1.2, hitR: [0.40, 0.25, 0.42, 0.6] };
    constructor(...a) { super(...a); this.guard = 3; this.shielded = true; this.chatter = 0; }
    get covered() { return this.state === 'circle' || this.state === 'approach' || this.state === 'backoff'; }
    standing() { return this.covered && P.state !== 'dead' ? POSES.skeleton.guard : null; }
    pick(dist, heavy) { const r = Math.random(); this.act = !heavy && r < 0.3 ? 'over' : r < 0.5 ? 'bash' : 'chop'; this.setState('approach'); }
    evade() {}                                                  // he doesn't dodge, he has a shield
    takeHit(dmg, dir, heavy, flank = false) {
      const f = this.forward(), front = -(f.x * dir.x + f.z * dir.z) > 0.25;
      if (!this.dead && this.covered && front && !flank) {
        const at = this.pos.clone().add(tV.set(0, 1.2 * this.s, 0)).addScaledVector(dir, -0.55); this.lastHit = g.time(); squash(this, 0.07); this.guard -= heavy ? 3 : 1;
        if (this.guard > 0) { const through = Math.max(1, Math.round(dmg * 0.15)); this.hp = Math.max(1, this.hp - through); SFX.wood(heavy); sparks(at, 8); impact(at, dir, 0.4, [0.9, 0.8, 0.6]); popText(at, 'BLOCKED', 'block'); jolt({ hit: 0.05, shake: 0.18 }); this.vel.addScaledVector(dir, 2.2); if (Math.random() < 0.5 && this.state !== 'backoff') this.think = Math.min(this.think, this.t + 0.15); return; }
        this.guard = 3; SFX.wood(true); SFX.rattle(1); sparks(at, 18); popText(at, 'SHIELD BROKEN', 'crit'); super.takeHit(dmg, dir, true, flank); if (!this.dead) { this.setState('stagger'); this.stagDur = 1.15; } return;
      }
      const busy = this.state === 'lunge' || this.state === 'peck'; super.takeHit(dmg, dir, heavy, flank); if (!this.dead) { if (this.state === 'hop' || busy && !heavy && !flank) { this.setState('stagger'); this.stagDur = 0.3; } }
    }
    onBegin(m) { if (m.heavy) SFX.dryGasp(this.pitch); else SFX.rattle(0.4); this.chatter = 0.3; }
    cry(why) { if (why === 'enter' || why === 'taunt') { SFX.dryGasp(this.pitch); this.chatter = 0.9; } else if (why === 'die') SFX.bones(); else SFX.rattle(0.8); }
    onStep(dist) { if (Math.random() < 0.35 && dist < 9) tn({ dur: 0.03, type: 'triangle', f0: rand(800, 1700), f1: 700, gain: 0.035, attack: 0.001 }); }
    bleed(at, dir, heavy) { // chips of bone and old dust
      for (let i = 0; i < (heavy ? 16 : 9); i++) fxNorm.emit(at, tV.set(dir.x * rand(1, 4) + rand(-1.5, 1.5), rand(0.6, 3.4), dir.z * rand(1, 4) + rand(-1.5, 1.5)), [0.62, 0.55, 0.4].map(c => c * rand(0.7, 1.1)), rand(0.03, 0.07), rand(0.5, 1.0), -11, 0.5, 0, 1);
      for (let i = 0; i < 5; i++) fxDust.emit(at, tV.set(rand(-0.8, 0.8), rand(0, 0.8), rand(-0.8, 0.8)), [0.5, 0.45, 0.36], rand(0.2, 0.4), rand(0.4, 0.8), 0, 2, 0.8, 0.25);
    }
    land() { SFX.rattle(1.4); dust(this.pos, 20, 0.7, 1.2); }
    extra(dt, { alive }) { // killed, he folds up, his shield drops flat and his head comes off and rolls away
      const R = this.rig, S = R.shield; if (alive) return; const t = this.deadT;
      if (S.parent !== R.root) { R.root.updateWorldMatrix(true, true); R.root.attach(S); this._drop = { p: S.position.clone(), q: S.quaternion.clone(), to: new V3(S.position.x + 0.35, 0.05, S.position.z + 0.1), flat: new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2 + 0.06, 0.05, 1)) }; }
      const d = clamp(t / 0.5, 0, 1), D = this._drop; S.position.lerpVectors(D.p, D.to, d); S.position.y = lerp(D.p.y, D.to.y, d * d) + 0.05 * swell((t - 0.5) / 0.25); S.quaternion.slerpQuaternions(D.q, D.flat, d * d);
      const q = this._roll ||= { dir: this.seed % 2 > 1 ? 1 : -1 }, f = clamp(t / 0.5, 0, 1), roll = clamp(t / 1.5, 0, 1), y = Math.max(0.11, 1.5 - 5.5 * t * t) + (t > 0.5 && t < 0.85 ? 0.12 * swell((t - 0.5) / 0.35) : 0);
      if (f > 0) { const out = ease(roll); R.root.updateWorldMatrix(true, true); tV.set(q.dir * 0.55 * out, y - 0.1, 0.25 + 0.75 * out).applyMatrix4(R.model.matrixWorld); R.chest.worldToLocal(tV); R.head.position.lerp(tV, clamp(t * 6, 0, 1)); R.head.rotation.x = 2.6 * out; R.head.rotation.z = q.dir * 2.2 * out; }
    }
  }

  // ------------------------------------------------------------------ the floating orb
  // It keeps its distance, drifts from side to side and shoots: the eye follows you, flares, and a blue bolt comes. Step aside,
  // or parry it, and it flies back at the orb. It can't take much once you reach it.
  const ORB = { wind: 0.85, gap: 0.3, rec: 0.7 };
  function buildOrb(scale) {
    const root = new THREE.Group(), body = new THREE.Group(), eye = new THREE.Group(), t = T.orb; root.add(body); body.add(eye); body.position.y = 1.55;
    const paint = t ? { map: t.maps[0], emissiveMap: t.maps[1], emissive: 0xffffff, emissiveIntensity: 1.2, envMapIntensity: 0.9 } : { emissive: 0x1040a0, emissiveIntensity: 0.6 }, M = { skin: rimHighlight(std(t ? 0xffffff : 0x1b3a78, 0.38, 0, paint), 0x58a8ff), eye: std(t ? 0xffffff : 0x9fe0ff, 0.16, 0, t ? { ...paint, emissiveIntensity: 0.9 } : { emissive: 0x3fb0ff, emissiveIntensity: 1 }) };
    mesh(t ? t.stone : new THREE.IcosahedronGeometry(0.165, 3), M.skin, body); if (t) eye.position.copy(t.eye.position); else eye.position.z = 0.09; mesh(t ? t.eye.geometry : new THREE.SphereGeometry(0.09, 16, 12), M.eye, eye, [0, 0, 0], false);
    const halo = sprite('orbHalo', 0x2f7cff, 0.5, 1.1, body); root.scale.setScalar(scale);
    return { root, body, head: eye, eye, halo, M, lAn: body, rAn: body, flashMats: [M.skin], glow: 0.9, flash: 0.7, rim: 0.8 };
  }
  class Orb extends Beast {
    constructor(level = 1, x = 0, delay = 0) {
      super(level, x, delay); this.maxHp = Math.round(46 * (1 + 0.16 * (level - 1))); this.hp = this.ghostHp = this.maxHp; this.radius = 0.34 * this.s; this.tall = 2.05; this.mid = 1.55; this.hitH = 0.3; this.skill = 0; this.shots = 1; this.afar = false; this.was = ''; this.lift = 0; this.topples = false; this.spin = 0;
    }
    build() { this.name = 'FLOATING ORB'; this.pal = g.palette; this.s = rand(0.97, 1.08); this.rig = buildOrb(this.s); this.hitR = [0.26, 0.2, 0.2, 1.5]; }
    bleed(at) { for (let i = 0; i < 14; i++) fxAdd.emit(at, tV.set(rand(-4, 4), rand(-1, 4), rand(-4, 4)), [0.35, 0.7, 1], rand(0.03, 0.07), rand(0.2, 0.5), -7, 1.8, 0, 1, 0.04); }
    cry(why) { if (why === 'die') SFX.shatter(); else SFX.chime(this.pitch); }
    track() {}
    takeHit(dmg, dir, heavy, flank = false) { if (this.dead) return; super.takeHit(dmg, dir, heavy, flank); if (!this.dead) { this.setState('stagger'); this.stagDur = heavy ? 0.9 : 0.6; this.vel.copy(dir).multiplyScalar(heavy ? 8 : 5.5); } }
    // a parried bolt goes back where it came from
    onBlocked() { const from = new V3(P.pos.x, groundH(P.pos.x, P.pos.z) + 1.25, P.pos.z), to = new V3(this.pos.x, groundH(this.pos.x, this.pos.z) + this.mid, this.pos.z).sub(from); if (to.length() > 1 && !this.dead) { shoot(this, 'back', from.addScaledVector(to.clone().normalize(), 0.5), to.normalize(), 14, 24, this); } }
    fire() {
      const h = groundH(this.pos.x, this.pos.z) + this.mid, from = new V3(this.pos.x, h, this.pos.z).addScaledVector(this.forward(), 0.28), d = Math.hypot(P.pos.x - from.x, P.pos.z - from.z), lead = Math.min(0.8, d / 10.5) * (this.level > 3 ? 0.7 : 0.35);
      shoot(this, 'bolt', from, new V3(P.pos.x + P.vel.x * lead, groundH(P.pos.x, P.pos.z) + 1.15, P.pos.z + P.vel.z * lead).sub(from).normalize(), 10.5, Math.round(9 * this.dmgMul * rand(0.9, 1.1)));
    }
    update(dt) {
      this.t += dt; this.iframes = Math.max(0, this.iframes - dt); this.flash = Math.max(0, this.flash - dt);
      const dx = P.pos.x - this.pos.x, dz = P.pos.z - this.pos.z, dist = Math.hypot(dx, dz), yawP = Math.atan2(dx, dz), dirP = new V3(dx, 0, dz).divideScalar(Math.max(dist, 1e-3)), side = new V3(-dirP.z, 0, dirP.x), want = new V3(), pDead = P.state === 'dead'; let face = yawP, faceK = 7, velK = 2.6;
      const drift = k => want.copy(dirP).multiplyScalar(clamp((dist - 6.5) * 0.9, -2.6, 3)).addScaledVector(side, this.cdir * 1.9 * k);
      switch (this.state) {
        case 'wait': face = 0; if (this.t > 0) this.setState('enter'); break;
        case 'enter': want.set(0, 0, 3.8); face = this.pos.z < -16 ? 0 : yawP; if (this.pos.z > -12.5 || this.t > 4) { this.setState('circle'); this.think = rand(0.6, 1.6); SFX.chime(this.pitch * 0.7); } break;
        case 'circle': case 'taunt': drift(1); if (Math.random() < dt * 0.3) this.cdir = -this.cdir; if (this.t > this.think && !pDead && dist < 13) {
          let busy = 0; for (const e of beasts) if (e !== this && !e.dead && PRESSING.has(e.state)) busy++; if (busy >= g.pack + 1 + net.extra) { this.think = this.t + rand(0.3, 0.7); break; }
          this.shots = this.level > 4 ? 3 : this.level > 2 ? 2 : 1; this.pw = ORB.wind / Math.sqrt(this.aggr); this.setState('peckWind'); SFX.charge(this.pw); } break;
        case 'peckWind': drift(0.25); faceK = 10; if (this.t >= this.pw) { this.setState('peck'); this.hitDone = true; this.fire(); this.vel.addScaledVector(dirP, -2.2); } break;
        case 'peck': drift(0.2); if (this.t > ORB.gap) { if (--this.shots > 0 && !pDead) { this.t = 0; this.fire(); this.vel.addScaledVector(dirP, -1.2); } else this.setState('peckRec'); } break;
        case 'peckRec': drift(0.5); if (this.t > ORB.rec) { this.setState('circle'); this.think = rand(1.1, 2.4) / this.aggr; if (Math.random() < 0.5) this.cdir = -this.cdir; } break;
        case 'stagger': faceK = 0.5; velK = 3; if (this.t > this.stagDur) { this.setState('circle'); this.think = rand(0.5, 1.2); } break;
        case 'dead': faceK = 0; velK = 2; this.deadT += dt; if (!this.fell && this.deadT > 0.55) { this.fell = true; this.burstOpen(); } break;
        default: this.setState('circle'); this.think = 0.6;
      }
      this.vel.x = damp(this.vel.x, want.x, velK, dt); this.vel.z = damp(this.vel.z, want.z, velK, dt); this.pos.addScaledVector(this.vel, dt); if (faceK) this.yaw += wrap(face - this.yaw) * (1 - Math.exp(-faceK * dt));
      if (this.state !== 'wait' && this.state !== 'enter') { const l = Math.hypot(this.pos.x, this.pos.z), most = ARENA_R - 0.8; if (l > most) { this.pos.multiplyScalar(most / l); this.cdir = -this.cdir; } g.keepOut(this.pos, this.radius); }
      this.animate(dt, dist, yawP);
    }
    burstOpen() { orbBurst(...round3([this.pos.x, groundH(this.pos.x, this.pos.z) + 0.3, this.pos.z])); SFX.shatter(); }
    animate(dt, dist, yawP) {
      const R = this.rig, st = this.state, t = this.t, time = g.time(), lvl = Math.hypot(P.pos.x - this.pos.x, P.pos.z - this.pos.z), wind = st === 'peckWind' ? clamp(t / this.pw, 0, 1) : 0; if (st === 'dead') { R.root.visible = this.deadT < 0.56; }
      const bob = Math.sin(time * 1.9 + this.seed) * 0.09 + Math.sin(time * 3.1 + this.seed * 2) * 0.03, fall = st === 'dead' ? Math.min(1.3, 4.6 * this.deadT ** 2) : 0, y = (1.55 + bob - fall) / this.s; R.body.position.y = damp(R.body.position.y, y, st === 'dead' ? 60 : 9, dt); this.mid = R.body.position.y * this.s;
      const fx = Math.sin(this.yaw), fz = Math.cos(this.yaw), ahead = this.vel.x * fx + this.vel.z * fz, aside = this.vel.x * fz - this.vel.z * fx, shaken = st === 'stagger' ? Math.sin(t * 30) * 0.5 * Math.exp(-t * 5) : 0; this.spin += st === 'dead' ? dt * 9 : 0;
      R.body.rotation.x = damp(R.body.rotation.x, clamp(ahead * 0.06, -0.35, 0.35) + shaken + this.spin, 9, dt); R.body.rotation.z = damp(R.body.rotation.z, clamp(-aside * 0.1, -0.4, 0.4) + shaken, 9, dt);
      const jitter = st === 'peckWind' ? rand(-0.03, 0.03) * wind : 0; R.eye.rotation.y = damp(R.eye.rotation.y, clamp(wrap(yawP - this.yaw), -0.5, 0.5) + jitter + Math.sin(time * 0.7 + this.seed) * 0.05, 14, dt); R.eye.rotation.x = damp(R.eye.rotation.x, clamp(Math.atan2(this.mid - 1.5, Math.max(0.5, lvl)), -0.4, 0.4) + jitter, 14, dt);
      R.halo.scale.setScalar(st === 'dead' ? 0.9 : 1.0 + 0.06 * Math.sin(time * 4 + this.seed) + wind * 0.9); R.M.skin.emissiveIntensity = (st === 'stagger' ? 0.5 : 1.2) + wind * 2.2;
      if (wind > 0.1 && Math.random() < dt * 60) { const e = R.eye.getWorldPosition(tW), life = rand(0.18, 0.3); tV.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).normalize().multiplyScalar(rand(0.25, 0.5)); fxAdd.emit(e.clone().add(tV), tV.multiplyScalar(-1 / life), [0.4, 0.72, 1], rand(0.03, 0.06), life, 0, 0, 0, 1); }
      const keep = st === 'dead'; if (keep) { R.root.position.copy(this.pos); R.root.position.y = groundH(this.pos.x, this.pos.z); R.root.rotation.y = this.yaw; } else this.settle(dt);
    }
  }
  const orbBurst = net.share('orbBurst', (x, y, z) => {
    const at = new V3(x, y, z); fxAdd.emit(at, still, [0.85, 0.94, 1], 2, 0.12, 0, 0, 5, 1); fxAdd.emit(at, still, [0.25, 0.55, 1], 1.4, 0.4, 0, 0, 4, 0.8); fxAdd.emit(at, still, [0.35, 0.7, 1], 0.5, 0.35, 0, 0, 10, 0.8, 0, 1);
    for (let i = 0; i < 34; i++) fxAdd.emit(at, tV.set(rand(-5, 5), rand(1, 6), rand(-5, 5)), [0.3, rand(0.55, 0.85), 1], rand(0.03, 0.07), rand(0.3, 0.8), -10, 1.3, 0, 1, 0.04);
    for (let i = 0; i < 20; i++) fxNorm.emit(at, tV.set(rand(-3, 3), rand(1, 4.5), rand(-3, 3)), [0.05, 0.10, 0.22], rand(0.05, 0.12), rand(0.8, 1.5), -11, 0.4, 0, 1); Marks.scuff(x, z, rand(0, 6), 0.9);
  });

  // for the first frames: one of each, so that every shader is ready before the first round
  const warm = () => { const all = [new Goblin(), new CaveElf(), new Skeleton(), new Orb()]; all.forEach((e, i) => { e.pos.set(i - 4, 0, 1); e.rig.root.position.set(i - 4, 0, 1); }); const s = ['bolt', 'back', 'blade'].map(k => { const o = picture(k); o.position.set(3, 1, 0); scene.add(o); return [k, o]; }); return () => { for (const e of all) e.dispose(); for (const [k, o] of s) { o.removeFromParent(); (spare[k] ||= []).push(o); } }; };
  return { load, warm, update, clear, classes: { goblin: Goblin, elf: CaveElf, skeleton: Skeleton, orb: Orb }, shots };
}
