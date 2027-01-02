// Co-op over the internet: up to four players in one arena, browser to browser (WebRTC, through PeerJS).
//
// One player hosts. The host's game runs the enemies and the rounds; everybody runs their own hero. Thirty times a second a
// guest sends how he stands, and the host sends everyone how all the players and enemies stand. What is received is played
// back a moment late (Timeline), so that movement stays smooth and a beast's strike lands when you see it land.
//
// Nothing here knows the swordsman or the Thornbeak:
// - a player is his character's id (P.char, built by CHARACTERS[id].build()) and the turn of every joint in rig.j
// - an enemy is its type (ENEMIES) with its constructor arguments and a random seed, then all its plain fields
// See docs/GAME.md, "Co-op".
import * as THREE from 'three';

const V3 = THREE.Vector3, Q4 = THREE.Quaternion;
const PROTOCOL = 2, MAX_PLAYERS = 4, RATE = 30, PREFIX = 'medieval-arena-', LETTERS = 'ABCDEFGHJKLMNPQRSTUVWXYZ';
const PARTY_COLORS = ['#f0d08a', '#8fc7ff', '#a8e08a', '#f0a0c8'];
const r3 = v => Math.round(v * 1e3) / 1e3, num = (v, d = 0) => (Number.isFinite(v) ? v : d);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), lerp = (a, b, t) => a + (b - a) * t;
const wrap = a => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
const arr = v => [r3(v.x), r3(v.y), r3(v.z)], qarr = q => [r3(q.x), r3(q.y), r3(q.z), r3(q.w)];
const nums = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
const cleanName = s => String(s ?? '').replace(/[^\p{L}\p{N} _.'-]/gu, '').trim().slice(0, 14);
export const cleanCode = s => String(s ?? '').toUpperCase().replace(/[^A-Z]/g, '').slice(0, 5);

// What arrives from another machine, kept with the sender's clock and played back a little late. The delay follows the
// connection: short on a steady one, longer when packets come in bunches.
class Timeline {
  constructor() { this.snaps = []; this.off = Infinity; this.jitter = 0.02; this.delay = 0.08; this.view = -Infinity; this.silent = 0; }
  push(t, data) {
    if (!Number.isFinite(t)) return;
    const now = performance.now() / 1000, d = now - t;
    this.silent = 0; this.off = Math.min(d, this.off + 0.0005);
    this.jitter = Math.max(d - this.off, this.jitter * 0.99);
    this.snaps.push({ t, data });
    if (this.snaps.length > 300) this.snaps.splice(0, 100);
  }
  // moves the clock on; true once there is something to show
  advance(dt) {
    this.silent += dt; // counted in our own frames: if this machine hangs for a while, that's not the other's silence
    this.delay += (clamp(0.04 + this.jitter * 1.2, 0.05, 0.3) - this.delay) * Math.min(1, dt * 2);
    this.view = Math.max(this.view, performance.now() / 1000 - this.off - this.delay); // never backwards
    while (this.snaps.length > 1 && this.snaps[1].t <= this.view) this.snaps.shift();
    return this.snaps.length > 0;
  }
  get a() { return this.snaps[0].data; }
  get b() { return (this.snaps[1] || this.snaps[0]).data; }
  get u() { const [a, b] = this.snaps; return b ? clamp((this.view - a.t) / Math.max(1e-3, b.t - a.t), 0, 1) : 0; }
}

// ---- another player in the arena
const tA = new V3(), tB = new V3(), tC = new V3(), tD = new V3(), qA = new Q4(), qB = new Q4(), mA = new THREE.Matrix4(), mB = new THREE.Matrix4();
const ONE = new V3(1, 1, 1);
class Ally {
  constructor(net, info) {
    this.net = net; this.g = net.g; this.line = new Timeline(); this.rig = null; this.s = null;
    // stands in for P while an enemy deals with this player, or while you watch him (net.asPlayer)
    this.p = { pos: new V3(0, 0, 7), vel: new V3(), yaw: Math.PI, visYaw: 0, state: 'idle', t: 0, times: { w: 0, a: 0, r: 0 }, swingId: -1, iframes: 0, drawn: false, hp: 100, maxHp: 100, st: 100, jy: 0 };
    this.sid = -1; this.gait = 0; this.sunk = 0; this.free = new THREE.Group(); this.tag = makeTag(); this.shown = false;
    this.set(info);
  }
  set(info) { this.id = info.id; this.slot = info.slot; this.name = info.name; }
  get here() { return this.shown && this.line.silent < 4; }
  get alive() { return this.here && this.p.state !== 'dead'; }
  build(char) {
    this.dispose(); this.char = char;
    this.rig = (this.g.CHARACTERS[char] || Object.values(this.g.CHARACTERS)[0]).build();
    this.rig.root.userData.occluder = true; this.rig.root.rotation.order = 'YXZ';
    this.keys = Object.keys(this.rig.j).filter(k => this.rig.j[k]).sort();
    this.spots = anchors(this.rig, this.keys); this.parts = looseParts(this.rig);
    this.g.scene.add(this.rig.root, this.free, this.tag.sprite);
  }
  dispose() {
    if (!this.rig) return;
    this.g.scene.remove(this.rig.root, this.free, this.tag.sprite);
    this.rig.root.traverse(o => o.skeleton?.dispose()); this.trail?.mesh.removeFromParent(); this.trail = null;
    this.free.clear(); this.rig = null;
  }
  update(dt) {
    if (!this.line.advance(dt)) return;
    const a = this.line.a, b = this.line.b, u = this.line.u, p = this.p, g = this.g;
    this.shown = !!a.in; this.s = a;
    if (!this.shown) { if (this.rig) { this.rig.root.visible = this.free.visible = this.tag.sprite.visible = false; } return; }
    if (!this.rig || this.char !== a.c) { const C = g.CHARACTERS[a.c]; if (C.load && !C.ready && !C.failed) { C.load().catch(() => { C.failed = true; }); if (!this.rig) { this.shown = false; return; } } else this.build(a.c); }
    const far = Math.hypot(b.r[0] - a.r[0], b.r[2] - a.r[2]) > 3, k = far ? 0 : u, mix = (x, y) => lerp(x, y, k); // a teleport doesn't slide
    const x = mix(a.r[0], b.r[0]), y = mix(a.r[1], b.r[1]), z = mix(a.r[2], b.r[2]);
    const speed = dt > 0 ? Math.hypot(x - p.pos.x, z - p.pos.z) / dt : 0, was = p.state, hp0 = p.hp;
    p.vel.set(x - p.pos.x, 0, z - p.pos.z).divideScalar(Math.max(dt, 1e-3)).clampLength(0, 12); p.pos.set(x, 0, z);
    p.yaw = a.y + wrap(b.y - a.y) * k; p.state = a.s; p.t = a.s === b.s ? mix(a.t, b.t) : a.t; p.times.w = a.w;
    p.swingId = a.sid + (this.slot + 1) * 1e6; p.iframes = a.inv ? 0.1 : 0; p.drawn = !!a.d; p.hp = a.hp; p.maxHp = a.mh; p.jy = Math.max(0, y - g.groundH(x, z));
    const R = this.rig, root = R.root; root.visible = this.free.visible = this.tag.sprite.visible = true;
    root.position.set(x, y, z); root.rotation.set(mix(a.r[3], b.r[3]), a.r[4] + wrap(b.r[4] - a.r[4]) * k, mix(a.r[5], b.r[5]));
    this.free.position.set(x, y, z);
    if (a.vr) this.poseVR(a, b, k, dt, Math.min(speed, 8));
    else if (a.j && b.j && a.j.length === this.keys.length * 3) {
      this.keys.forEach((key, i) => { const o = R.j[key], A = a.j, B = b.j.length === A.length ? b.j : A; o.rotation.set(mix(A[i * 3], B[i * 3]), mix(A[i * 3 + 1], B[i * 3 + 1]), mix(A[i * 3 + 2], B[i * 3 + 2])); });
      if (R.j.hips) R.j.hips.position.y = mix(a.h, b.h);
    }
    this.placeParts(a, b, k);
    // what he does can be heard and seen near by
    const near = Math.hypot(x - g.P.pos.x, z - g.P.pos.z) < 14, chest = tA.set(x, y + 1.3, z);
    if (a.sid !== this.sid) { if (this.sid >= 0 && near && a.s === 'attack' && !R.ranged) g.SFX.swing(Math.min(5, a.step || 0)); this.sid = a.sid; }
    if (a.hp < hp0 - 0.5) { g.bloodBurst(chest, tB.set(-Math.sin(p.yaw), 0, -Math.cos(p.yaw)), 12); if (near && a.s !== 'dead') g.SFX.hurt?.(a.s === 'down'); }
    if (a.s === 'dead' && was !== 'dead') g.SFX.scream?.();
    if (R.swordTip && !R.ranged && (a.s === 'attack' || a.vr)) { // the blade's trail
      root.updateMatrixWorld(true); this.free.updateMatrixWorld(true); const tip = R.swordTip.getWorldPosition(tC), q = (this.tip ||= tip.clone()).distanceTo(tip) / Math.max(dt, 1e-3); this.tip.copy(tip);
      this.trail ||= new g.Trail(); if (q > 6 && q < 60) this.trail.push(R.swordBase.getWorldPosition(tD), tip);
    }
    this.trail?.update(dt);
    this.tag.set(this.name, a.hp / a.mh, PARTY_COLORS[this.slot % 4], a.s === 'dead');
    this.tag.sprite.position.set(x, y + (a.s === 'down' || a.s === 'dead' ? 0.9 : 2.2), z);
    this.tag.sprite.layers.set(g.xr() ? 0 : 1);
  }
  // the weapon, and whatever else a character lists in rig.netParts: in a hand, on the belt, or (in VR) free in space
  placeParts(a, b, k) {
    const A = a.p || [], B = b.p || [];
    this.parts.forEach((o, i) => {
      const p = A[i], q = B[i]; if (!p) return;
      const at = this.spots[p[1]] || this.free; if (o.parent !== at) at.add(o);
      o.visible = !!p[0]; const same = q && q[1] === p[1] && Math.hypot(q[2] - p[2], q[3] - p[3], q[4] - p[4]) < 2;
      o.position.set(p[2], p[3], p[4]); o.quaternion.set(p[5], p[6], p[7], p[8]);
      if (same) { o.position.lerp(tA.set(q[2], q[3], q[4]), k); o.quaternion.slerp(qA.set(q[5], q[6], q[7], q[8]), k); }
      o.quaternion.normalize();
    });
  }
  // A player in a headset only tells where his head and what he holds are. The rest of him follows: knees bend as he
  // ducks, legs walk as he moves, and the arms reach for what they hold.
  poseVR(a, b, k, dt, speed) {
    const R = this.rig, j = R.j, head = lerp(a.vr[0], b.vr[0], k), pitch = lerp(a.vr[1], b.vr[1], k), P0 = this.g.POSE.stance;
    const lying = a.s === 'down' || a.s === 'dead'; this.sunk += ((lying ? 1 : 0) - this.sunk) * Math.min(1, dt * 7);
    R.root.rotation.x = -1.45 * this.sunk; R.root.position.y += 0.12 * this.sunk;
    for (const key of ['spine', 'neck', 'lSh', 'lEl', 'rSh', 'rEl', 'rHa', 'lHip', 'lKn', 'rHip', 'rKn']) if (j[key]) j[key].rotation.set(...P0[key]);
    const duck = lying ? 0 : clamp(1.62 - head, 0, 0.55), bend = Math.acos(1 - duck / 0.85), amp = Math.min(1, speed / 4); this.gait += dt * (4 + speed * 1.7) * (amp > 0.08);
    const s = Math.sin(this.gait) * 0.6 * amp, c = Math.cos(this.gait);
    if (j.hips) { j.hips.rotation.set(0, 0, 0); j.hips.position.y = 0.94 - duck; }
    j.lHip.rotation.x = -0.12 - bend - s; j.rHip.rotation.x = 0.06 - bend + s; j.lKn.rotation.x = 0.25 + bend * 2 + Math.max(0, c) * amp; j.rKn.rotation.x = 0.2 + bend * 2 + Math.max(0, -c) * amp;
    if (j.lAn) { j.lAn.rotation.set(-j.lHip.rotation.x - j.lKn.rotation.x, 0, 0); j.rAn.rotation.set(-j.rHip.rotation.x - j.rKn.rotation.x, 0, 0); } // flat feet
    if (j.spine) j.spine.rotation.set(0.05 + duck * 0.5, 0, 0); if (j.neck) j.neck.rotation.set(clamp(-pitch - duck * 0.4, -0.7, 0.8), 0, 0);
    R.root.updateMatrixWorld(true);
    if (j.lAn && !lying) { // stand him on his lower foot
      const low = Math.min(j.lAn.matrixWorld.elements[13], j.rAn.matrixWorld.elements[13]) - 0.085 - R.root.position.y; R.root.position.y -= low; R.root.updateMatrixWorld(true);
    }
    this.parts.forEach((o, i) => {
      const p = a.p?.[i], q = b.p?.[i] || p; if (!p || p[1] !== -1 || !p[0]) return;
      const main = o === R.sword, left = (a.vr[2] === 1) === (main !== !!R.vrOff), // (a bow is held in the other hand)
        at = tA.set(...[2, 3, 4].map(n => lerp(p[n], q[n], k))).add(this.free.position);
      qA.set(p[5], p[6], p[7], p[8]).slerp(qB.set(q[5], q[6], q[7], q[8]), k).normalize();
      if (main && R.grip) at.sub(tB.copy(R.grip).applyQuaternion(qA)); // where the wrist has to be for the fist to close on the hilt
      reach(j, left ? 'l' : 'r', at, main ? qA : null);
      if (main && R.nock) { R.sword.updateWorldMatrix(true, false); reach(j, left ? 'r' : 'l', R.nock.getWorldPosition(new V3()), null); } // the other one is at the string
    });
  }
}
const looseParts = rig => [...new Set([rig.sword, rig.shield, ...(rig.netParts || [])])].filter(Boolean);
const anchors = (rig, keys) => [rig.root, rig.sheath, ...keys.map(k => rig.j[k]), ...(rig.netSpots || [])]; // what a loose part can hang on
// Bends an arm so that its hand gets to `at` (world), the elbow pointing down and a little outward.
function reach(j, side, at, turn) {
  const sh = j[side + 'Sh'], el = j[side + 'El'], ha = j[side + 'Ha']; if (!sh || !el || !ha) return;
  const up = el.position.length(), low = ha.position.length(); if (!up || !low) return;
  const par = sh.parent; par.updateWorldMatrix(true, false);
  const T = tB.copy(at).applyMatrix4(mA.copy(par.matrixWorld).invert()).sub(sh.position), d = clamp(T.length(), Math.abs(up - low) + 0.02, up + low - 0.005);
  const bend = Math.PI - Math.acos(clamp((up * up + low * low - d * d) / (2 * up * low), -1, 1));
  el.rotation.set(-bend, 0, 0);
  const frame = (to, pole, m) => { const y = to.clone().normalize(), z = pole.clone().addScaledVector(y, -pole.dot(y)); if (z.lengthSq() < 1e-6) z.set(0, 0, 1).addScaledVector(y, -y.z); z.normalize(); return m.makeBasis(tD.crossVectors(y, z).clone(), y, z); };
  const hand = ha.position.clone().applyEuler(el.rotation).add(el.position), elbow = bend > 0.03 ? el.position : tC.set(0, 0, -1);
  frame(hand, elbow, mA); frame(T, tC.set(side === 'l' ? 0.45 : -0.45, -1, -0.35), mB);
  sh.quaternion.setFromRotationMatrix(mB.multiply(mA.transpose()));
  if (turn) { el.updateWorldMatrix(true, false); el.matrixWorld.decompose(tC, qB, tD); ha.quaternion.copy(qB.invert().multiply(turn)); }
}
// his name and health over his head
function makeTag() {
  const c = document.createElement('canvas'); c.width = 256; c.height = 72; const x = c.getContext('2d'), tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, fog: false, toneMapped: false })); sprite.scale.set(0.9, 0.253, 1); sprite.renderOrder = 6;
  let key = '';
  return { sprite, set(name, hp, col, dead) {
    const w = Math.round(clamp(hp, 0, 1) * 160), k = name + w + dead; if (k === key) return; key = k;
    x.clearRect(0, 0, 256, 72); x.textAlign = 'center'; x.font = '700 28px "Alegreya Sans","Segoe UI",sans-serif'; x.lineWidth = 5; x.strokeStyle = 'rgba(0,0,0,.8)'; x.fillStyle = dead ? '#b9aa95' : col;
    const label = dead ? name + ' has fallen' : name; x.strokeText(label, 128, 32, 246); x.fillText(label, 128, 32, 246);
    if (!dead) { x.fillStyle = 'rgba(0,0,0,.75)'; x.fillRect(45, 46, 166, 14); x.fillStyle = '#c0362a'; x.fillRect(48, 49, w, 8); }
    tex.needsUpdate = true;
  } };
}

// ---- enemies: every plain field of one, and back again
// these belong to each player's own screen: how he sees a hit, what he has locked on to
const LOCAL = new Set(['flash', 'ghostHp', 'hl', 'hlv', 'lastHit', 'sq', 'sqV', 'hitDir', 'netId']);
const plain = (e, k) => k[0] !== '_' && !LOCAL.has(k) && !e._posed?.has(k);
function readFields(e) {
  const o = {};
  for (const k of Object.keys(e)) {
    if (!plain(e, k)) continue;
    const v = e[k];
    if (typeof v === 'number') { if (Number.isFinite(v)) o[k] = r3(v); } else if (typeof v === 'boolean' || typeof v === 'string') o[k] = v; else if (v?.isVector3) o[k] = arr(v);
  }
  o.$tg = e._tg || 'h';
  return o;
}
function writeFields(e, a, b, u) {
  const same = a.state === b.state, base = same ? a : b; // a new state starts at once, from its beginning
  for (const k of Object.keys(base)) {
    if (k === '$tg') { e._tg = base.$tg; continue; }
    if (!/^[a-zA-Z]\w*$/.test(k) || !plain(e, k) || k in Object.prototype) continue;
    const v = base[k], n = b[k], cur = e[k];
    if (cur?.isVector3) { if (!nums(v, 3)) continue; const p = nums(a[k], 3) ? a[k] : v, q = nums(n, 3) ? n : v, w = Math.hypot(q[0] - p[0], q[2] - p[2]) > 4 ? 1 : u; cur.set(lerp(p[0], q[0], w), lerp(p[1], q[1], w), lerp(p[2], q[2], w)); }
    else if (typeof v === 'number' && (typeof cur === 'number' || cur === undefined)) {
      const p = Number.isFinite(a[k]) ? a[k] : v, q = Number.isFinite(n) ? n : v;
      e[k] = k === 'yaw' ? p + wrap(q - p) * u : same ? lerp(p, q, u) : v;
    } else if ((typeof v === 'boolean' || typeof v === 'string') && (cur === undefined || typeof v === typeof cur)) e[k] = v;
  }
}
// The fields animate() itself moves (the gait, the swinging tail) are left to each player's own copy, or they would stutter.
// Which those are is found by watching it.
function watchAnimate(e, around) {
  const real = e.animate; e._posed = new Set();
  e.animate = function (...args) {
    const before = {}; for (const k of Object.keys(e)) { const v = e[k]; if (typeof v !== 'object' && !e._posed.has(k)) before[k] = v; }
    around?.(true); try { real.apply(e, args); } finally { around?.(false); }
    for (const k in before) if (e[k] !== before[k]) e._posed.add(k);
  };
}
// the same throws of the dice while an enemy is built, so it has the same size and build for everyone
function seeded(seed, fn) {
  const real = Math.random; let a = seed >>> 0;
  Math.random = () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  try { return fn(); } finally { Math.random = real; }
}

export function createNet() {
  const shared = new Map(), allies = new Map();
  let g = null, peer = null, mode = null, me = 'h', code = '', myName = 'Fighter', sendT = 0, nextEnemy = 1, sent = new Map(), round = null, recording = null, depth = 0, grace = 0, worker = null, status = '', busy = false, lostT = 0;
  const guests = new Map(); // host: id -> { conn, queue, full }
  let hostConn = null, hostLine = null, latest = {}, outbox = [], events = [], fromAfar = false;

  const net = {
    allies, victim: null,
    get on() { return !!mode; }, get host() { return mode === 'host'; }, get guest() { return mode === 'guest'; }, get code() { return code; }, get me() { return me; },
    get g() { return g; }, get remote() { return fromAfar; }, get size() { return 1 + (mode === 'host' ? [...guests.values()].filter(c => c.in).length : allies.size); },
    get extra() { return mode ? net.size - 1 : 0; }, get slot() { return mode ? net.mySlot || 0 : 0; }, get ping() { return hostLine?.delay; },
    attach(game) { g = game; wrapSounds(); setupScreen(); },

    // ---- for the game to call
    // A sight or sound the others should get too: const shoot = net.share('arrow', fn). fn runs here and, with the same
    // arguments (plain JSON), on everybody else's screen; net.remote is true there, so that only the shooter deals damage.
    share(name, fn) { shared.set(name, fn); return (...args) => { if (mode && !fromAfar) tell({ k: 'fx', n: name, a: args }); const r = recording; recording = null; try { return fn(...args); } finally { recording = r; } }; },
    note(name, fn, args) { shared.set(name, fn); if (recording && !fromAfar) tell({ k: 'fx', n: name, vec: 1, a: args.map(v => (v?.isVector3 ? arr(v) : typeof v === 'number' ? r3(v) : v)) }); },
    hush() { recording = null; },
    // runs fn with P standing for another player
    asPlayer(ally, fn) {
      const P = g.P, keep = {}; for (const k in ally.p) { keep[k] = P[k]; P[k] = ally.p[k]; }
      const v = net.victim; net.victim = ally; try { return fn(); } finally { net.victim = v; for (const k in keep) P[k] = keep[k]; }
    },
    eachPlayer(fn) {
      if (mode !== 'host') { fn(); return; }
      const v = net.victim; // the enemy's own target is P already; the others take their turn after him
      fn(); for (const a of allies.values()) if (a !== v && a.alive) net.asPlayer(a, fn);
      if (v) net.asMe(fn);
    },
    // the same for the host's own hero, while P stands for somebody else
    asMe(fn) {
      const P = g.P, keep = {}, mine = net.mine, v = net.victim; if (!mine) return;
      for (const k in mine) { keep[k] = P[k]; P[k] = mine[k]; }
      net.victim = null; try { if (P.state !== 'dead') fn(); } finally { net.victim = v; for (const k in keep) { mine[k] = P[k]; P[k] = keep[k]; } }
    },
    // an enemy struck another player: his own game decides whether he parried, dodged or bled
    strikeAlly(e, dmg, heavy) {
      const a = net.victim; if (!a || a.p.iframes > 0 || a.p.state === 'dead') return false;
      tell({ k: 'strike', to: a.id, e: e.netId, d: dmg, h: !!heavy, s: e.state, f: !!e.afar }); return true;
    },
    spawn(type, args, build) { // host and solo: builds an enemy and tells the others how
      const seed = (Math.random() * 2 ** 32) >>> 0, e = mode ? seeded(seed, build) : build(); if (!mode) return e;
      e.netId = nextEnemy++; const info = e._spawn = { id: e.netId, type, args, seed };
      if (net.extra) { e.maxHp = Math.round(e.maxHp * (1 + 0.55 * net.extra)); e.hp = e.ghostHp = e.maxHp; }
      hostEnemy(e); if (round) round.spawns.push(info); else tell({ k: 'spawn', ...info }); return e;
    },
    roundBegins(n) { if (mode === 'host') { sent = new Map(); round = { k: 'round', n, fresh: n === 1, spawns: [] }; tell(round); grace = 2.5; } },
    roundSays(text, sub) { if (round) { round.text = text; round.sub = sub; round = null; } },
    breather() { if (mode === 'host') tell({ k: 'between' }); },
    // in company, one fighter's fall isn't the end; true if the fight goes on
    fell() { if (!mode) return false; if ([...allies.values()].some(a => a.alive)) g.showMsg('YOU HAVE FALLEN', 'your companions fight on', 3); return true; },

    update(dt) {
      if (!mode) return;
      if (mode === 'host') {
        grace -= dt;
        for (const a of allies.values()) a.update(dt);
        if (g.game.state === 'play' && grace <= 0 && g.P.state === 'dead' && ![...allies.values()].some(a => a.alive)) { tell({ k: 'over' }); g.gameOver(); }
        for (const [id, c] of guests) if (allies.get(id)?.line.silent > 20) drop(id, c);
      } else playBack(dt);
      // the fallen rise again once the round is won
      if (g.game.state === 'between' && g.P.state === 'dead' && g.P.t > 1.2 && g.game.betweenT < 3) g.revive();
      drawParty();
    },
    // host: one enemy's turn, against whichever player it is after
    drive(e, dt) {
      const list = [...allies.values()].filter(a => a.alive), alive = g.P.state !== 'dead';
      e._tgT = (e._tgT || 0) - dt; const now = allies.get(e._tg), lost = e._tg && e._tg !== 'h' ? !now?.alive : !alive;
      if (lost || (e._tgT <= 0 && !g.PRESSING.has(e.state))) {
        e._tgT = 2.5 + Math.random() * 2; let best = 'h', bs = 1e9;
        const weigh = (id, pos) => { let s = Math.hypot(pos.x - e.pos.x, pos.z - e.pos.z); if (id === (e._tg || 'h')) s -= 1.5; for (const o of g.beasts) if (o !== e && !o.dead && (o._tg || 'h') === id) s += 3; if (s < bs) { bs = s; best = id; } };
        if (alive || !list.length) weigh('h', g.P.pos); for (const a of list) weigh(a.id, a.p.pos);
        e._tg = best;
      }
      recording = e; const t = allies.get(e._tg), P = g.P;
      try {
        if (t && e._tg !== 'h') { net.mine = {}; for (const k in t.p) net.mine[k] = P[k]; net.asPlayer(t, () => e.update(dt)); const mine = net.mine; net.mine = null; for (const k in mine) P[k] = mine[k]; } else e.update(dt);
      } finally { recording = null; }
    },
    push(separate) { for (const a of allies.values()) if (a.alive) net.asPlayer(a, separate); },
    // guest: the enemies as the host saw them a moment ago
    follow(dt) {
      if (!hostLine?.snaps.length) return;
      const a = hostLine.a.e, b = hostLine.b.e, u = hostLine.u;
      for (const e of g.beasts) {
        const x = a[e.netId] || b[e.netId], y = b[e.netId] || x; if (!x) continue;
        writeFields(e, x, y, u); e.flash = Math.max(0, e.flash - dt);
        const t = (e._tg !== me && allies.get(e._tg)?.p) || g.P, dx = t.pos.x - e.pos.x, dz = t.pos.z - e.pos.z;
        e.animate(dt, Math.hypot(dx, dz), Math.atan2(dx, dz));
      }
    },
    // the companion a fallen player watches
    bodies() { return [...allies.values()].filter(a => a.rig).map(a => a.rig.root); },
    watched() { return mode && g.P.state === 'dead' && g.P.t > 2.5 && g.game.state === 'play' ? [...allies.values()].find(a => a.alive) : null; },
    send(dt) {
      if (!mode || (sendT += dt) < 1 / RATE - 0.002) return;
      sendT = 0; const t = r3(performance.now() / 1000);
      if (mode === 'guest') { if (hostConn?.open) { put(hostConn, { k: 's', t, s: myState(), ev: outbox }); outbox = []; } return; }
      if (!guests.size) return;
      const states = { h: myState() }; for (const a of allies.values()) if (a.last) states[a.id] = a.last;
      const delta = {}, full = {};
      for (const e of g.beasts) {
        const now = full[e.netId] = readFields(e), old = sent.get(e.netId) || {}, d = {}; let n = 0;
        for (const k in now) if (Array.isArray(now[k]) ? String(now[k]) !== String(old[k]) : now[k] !== old[k]) { d[k] = now[k]; n++; }
        if (n) delta[e.netId] = d; sent.set(e.netId, now);
      }
      for (const [id, c] of guests) {
        if (!c.conn.open || !c.in) continue;
        if ((c.conn.dataChannel?.bufferedAmount || 0) > 2e5) { c.full = true; continue; } // he can't keep up: skip, and start afresh
        const others = { ...states }; delete others[id];
        put(c.conn, { k: 's', t, p: others, e: c.full ? full : delta, f: c.full ? 1 : 0, ev: c.queue }); c.queue = []; c.full = false;
      }
    },
    leave(why = '') {
      if (!mode && !busy) return; busy = false;
      const was = mode; mode = null;
      for (const c of guests.values()) { put(c.conn, { k: 'bye' }); } if (was === 'guest' && hostConn?.open) put(hostConn, { k: 'bye' });
      const p = peer; peer = null; setTimeout(() => p?.destroy(), 200); // time for the goodbye to go out
      for (const a of allies.values()) { a.dispose(); } allies.clear(); guests.clear(); hostConn = hostLine = null; latest = {}; outbox = []; events = []; code = ''; round = null; worker?.terminate(); worker = null;
      say(why); drawParty(); showLobby();
    },
    hostGame, joinGame, showLobby,
  };

  // ---- talking
  const put = (conn, msg) => { try { conn.send(msg); } catch (e) { console.warn('co-op: could not send', e); } };
  // an event for the others; the host passes it round, a guest hands it to the host
  function tell(ev, by = me) {
    if (mode === 'guest') { outbox.push(ev); return; }
    for (const [id, c] of guests) {
      if (!c.in || (ev.to && id !== ev.to) || (id === by && !ev.kill)) continue; // not back to whom it came from, except that his blow killed
      c.queue.push(ev);
    }
  }
  const anyEnemy = id => g.beasts.find(e => e.netId === id);
  function runShared(ev) { const fn = shared.get(ev.n); if (!fn || !Array.isArray(ev.a)) return; fromAfar = true; try { fn(...ev.a.map(v => (ev.vec && nums(v, 3) ? new V3(...v) : v))); } catch (e) { console.warn('co-op:', ev.n, e); } finally { fromAfar = false; } }
  function wrapSounds() {
    for (const k of Object.keys(g.SFX)) {
      const real = g.SFX[k]; if (typeof real !== 'function' || k === 'step' || k === 'crackle') continue;
      g.SFX[k] = function (...a) { // what an enemy does on the host is heard by everyone, each from where he stands
        if (recording && !depth && !fromAfar) tell({ k: 'sfx', e: recording.netId, n: k, a: a.map(v => (v === recording._pan && v !== undefined ? '@' : v)) });
        depth++; try { return real.apply(this, a); } finally { depth--; }
      };
    }
  }
  // ---- enemies on the host
  function hostEnemy(e) {
    const { takeHit, pan } = e; let was = null;
    if (pan) e.pan = () => (e._pan = pan.call(e));
    watchAnimate(e, on => { if (on) { was = recording; recording = null; } else recording = was; });
    e.takeHit = (dmg, dir, heavy = false, flank = false, by = me) => {
      if (e.dead) return; const r = recording; recording = null;
      try { takeHit.call(e, dmg, dir, heavy, flank); } finally { recording = r; }
      tell({ k: 'hit', e: e.netId, d: dmg, v: arr(dir), h: !!heavy, f: !!flank, kill: e.dead, by }, by);
      if (!e.dead && Math.random() < 0.4 && !g.PRESSING.has(e.state)) e._tg = by; // it turns on whoever hurt it
    };
  }
  // ---- and on a guest: blows are felt here at once, and counted by the host
  function guestEnemy(info) {
    const make = g.ENEMIES[info.type]; if (!make || !Object.hasOwn(g.ENEMIES, info.type) || !Array.isArray(info.args)) return;
    const e = seeded(info.seed, () => new make(...info.args)); e.netId = info.id; const { takeHit, die } = e;
    watchAnimate(e);
    const feel = fn => { // its own reaction, for show: what becomes of it is the host's to say
      const keep = {}; for (const k of Object.keys(e)) { const v = e[k]; if (typeof v !== 'object') keep[k] = v; else if (v?.isVector3 && k !== 'hitDir') keep[k] = v.clone(); }
      e.hp = 1e9; fn(); for (const k in keep) if (!LOCAL.has(k)) { if (keep[k]?.isVector3) e[k].copy(keep[k]); else e[k] = keep[k]; }
    };
    e.takeHit = (dmg, dir, heavy = false, flank = false) => { if (e.dead) return; feel(() => takeHit.call(e, dmg, dir, heavy, flank)); tell({ k: 'hit', e: e.netId, d: dmg, v: arr(dir), h: !!heavy, f: !!flank }); };
    e.onBlocked = heavy => { e._parried = performance.now(); tell({ k: 'blocked', e: e.netId, h: !!heavy }); };
    e._seen = ev => { const dir = new V3(...ev.v); g.quietly(() => { if (ev.by !== me) feel(() => takeHit.call(e, ev.d, dir, ev.h, ev.f)); if (ev.kill) die.call(e, dir); }); };
    g.beasts.push(e);
  }

  // ---- what came in
  function fromGuest(id, m) {
    const c = guests.get(id), a = allies.get(id); if (!c || !m) return;
    if (m.k === 'hello') {
      if (m.v !== PROTOCOL) { put(c.conn, { k: 'no', why: 'You have a different version of the game. Reload the page and try again.' }); return; }
      a.name = unique(cleanName(m.name) || 'Fighter', id); c.in = true; c.full = true;
      put(c.conn, { k: 'welcome', you: id, slot: a.slot }); roster();
      if (g.game.state === 'play' || g.game.state === 'between') c.queue.push({ k: 'round', n: g.game.round, fresh: true, spawns: g.beasts.map(e => e._spawn).filter(Boolean), text: 'ROUND ' + g.toRoman(g.game.round), sub: 'you join the fight' });
      if (g.game.state === 'between') c.queue.push({ k: 'between' });
      tell({ k: 'news', s: a.name + ' has joined' }, id); g.news(a.name + ' has joined');
    } else if (m.k === 's' && c.in) {
      const s = checkState(m.s, g); if (s) { a.last = s; a.line.push(m.t, s); }
      for (const ev of Array.isArray(m.ev) ? m.ev.slice(0, 60) : []) {
        if (ev.k === 'fx') { runShared(ev); tell({ k: 'fx', n: ev.n, a: ev.a }, id); continue; }
        const e = anyEnemy(ev.e); if (!e || e.dead) continue;
        if (ev.k === 'hit' && nums(ev.v, 3) && Number.isFinite(ev.d)) {
          if (e.iframes > 0) continue;
          g.quietly(() => e.takeHit(clamp(Math.round(ev.d), 0, 500), new V3(...ev.v).clampLength(0, 1), !!ev.h, !!ev.f, id));
        } else if (ev.k === 'blocked') net.asPlayer(a, () => e.onBlocked(!!ev.h));
      }
    } else if (m.k === 'bye') drop(id, c);
  }
  function fromHost(m) {
    if (!m) return;
    if (m.k === 'welcome') { me = String(m.you); net.mySlot = m.slot | 0; mode = 'guest'; busy = false; hostLine = new Timeline(); say(''); startTicker(); showLobby(); }
    else if (m.k === 'no') { net.leave(String(m.why).slice(0, 120)); }
    else if (m.k === 'bye') gone('The host has left.');
    else if (m.k === 'roster' && Array.isArray(m.list)) setRoster(m.list);
    else if (m.k === 's' && mode === 'guest') {
      const full = m.f ? {} : { ...latest }; for (const id in m.e || {}) full[id] = { ...full[id], ...m.e[id] }; latest = full;
      hostLine.push(m.t, { e: full }); for (const ev of Array.isArray(m.ev) ? m.ev : []) events.push({ t: num(m.t), ev });
      for (const id in m.p || {}) { const s = checkState(m.p[id], g); if (s) allies.get(id)?.line.push(m.t, s); }
    }
  }
  function playBack(dt) {
    for (const a of allies.values()) a.update(dt);
    lostT = hostLine.silent; if (lostT > 20) { gone('The connection to the host was lost.'); return; }
    hostLine.advance(dt);
    while (mode === 'guest' && events.length && events[0].t <= hostLine.view) { const { ev } = events.shift(); try { happen(ev); } catch (e) { console.warn('co-op:', ev.k, e); } } // each in its moment
  }
  function happen(ev) {
    const e = ev.e !== undefined ? anyEnemy(ev.e) : null;
    switch (ev.k) {
      case 'round': {
        g.followRound(ev.n | 0, !!ev.fresh); for (const s of ev.spawns || []) guestEnemy(s);
        const first = Math.min(...(ev.spawns || []).map(s => s.id)); for (const id in latest) if (+id < first) delete latest[id];
        g.announce(String(ev.text || ''), String(ev.sub || '')); showLobby(); break;
      }
      case 'spawn': guestEnemy(ev); break;
      case 'between': g.startBreather(); break;
      case 'over': if (g.game.state !== 'dead') g.gameOver(); break;
      case 'hit': if (e && nums(ev.v, 3)) e._seen(ev); break;
      case 'strike': if (e && !(performance.now() - (e._parried || -1e4) < 400)) { const s = e.state; e.state = ev.s; e.afar = !!ev.f; try { g.hitPlayer(e, num(ev.d), !!ev.h); } finally { e.state = s; e.afar = false; } } break;
      case 'sfx': if (Object.hasOwn(g.SFX, ev.n)) { const pan = e?.pan?.() ?? 0; g.SFX[ev.n](...(ev.a || []).map(v => (v === '@' ? pan : v === null ? undefined : v))); } break;
      case 'fx': runShared(ev); break;
      case 'news': g.news(String(ev.s).slice(0, 60)); break;
    }
  }
  // how I stand, for the others
  function myState() {
    const P = g.P, h = g.hero, root = h.root, keys = Object.keys(h.j).filter(k => h.j[k]).sort(), xr = g.xr(), spots = anchors(h, keys);
    const s = { c: P.char, in: g.game.state !== 'title' ? 1 : 0, y: r3(P.yaw), s: P.state, t: r3(P.t), w: r3(P.times?.w || 0), sid: P.swingId, step: P.step, hp: Math.round(P.hp), mh: P.maxHp, d: P.drawn ? 1 : 0, inv: P.iframes > 0 ? 1 : 0 };
    const ground = g.groundH(P.pos.x, P.pos.z), base = xr ? tA.set(P.pos.x, ground + P.jy, P.pos.z).clone() : null;
    s.r = xr ? [r3(base.x), r3(base.y), r3(base.z), 0, r3(P.yaw), 0] : [...arr(root.position), r3(root.rotation.x), r3(root.rotation.y), r3(root.rotation.z)];
    if (xr) { const eye = g.camWorldPos(new V3()), d = g.camera.getWorldDirection(new V3()); s.vr = [r3(eye.y - base.y), r3(Math.asin(clamp(d.y, -1, 1))), g.settings.vrHand === 'left' ? 1 : 0]; }
    else { s.j = []; for (const k of keys) { const q = h.j[k].rotation; s.j.push(r3(q.x), r3(q.y), r3(q.z)); } s.h = r3(h.j.hips?.position.y ?? 0.98); }
    s.p = looseParts(h).map(o => {
      const at = spots.indexOf(o.parent); if (at >= 0 && (!xr || h.netSpots?.includes(o.parent))) return [o.visible ? 1 : 0, at, ...arr(o.position), ...qarr(o.quaternion)];
      if (!o.parent) return [0, -1, 0, 0, 0, 0, 0, 0, 1];
      let seen = true; for (let q = o; q; q = q.parent) seen &&= q.visible; // free in space: where it is, from his feet
      o.updateWorldMatrix(true, false); o.matrixWorld.decompose(tA, qA, tB); return [seen ? 1 : 0, -1, ...arr(base ? tA.sub(base) : tA.sub(root.position)), ...qarr(qA)];
    });
    return s;
  }
  function checkState(s, g) {
    if (!s || !nums(s.r, 6) || typeof s.s !== 'string' || (s.j && !s.j.every(Number.isFinite)) || (s.vr && !nums(s.vr, 3)) || ![s.y, s.t, s.w, s.sid, s.hp, s.mh].every(Number.isFinite)) return null;
    if (s.p && !(Array.isArray(s.p) && s.p.every(p => nums(p, 9)))) return null;
    if (!Object.hasOwn(g.CHARACTERS, s.c)) s.c = Object.keys(g.CHARACTERS)[0]; if (!Number.isFinite(s.h)) s.h = 0.98; s.mh = Math.max(1, s.mh);
    return s;
  }

  // ---- who is here
  const unique = (name, id) => { const taken = [myName, ...[...allies.values()].filter(a => a.id !== id).map(a => a.name)]; let n = name; for (let i = 2; taken.includes(n); i++) n = name + ' ' + i; return n; };
  function roster() { const list = [{ id: 'h', slot: 0, name: myName }, ...[...allies.values()].filter(a => guests.get(a.id)?.in).map(a => ({ id: a.id, slot: a.slot, name: a.name }))]; for (const c of guests.values()) if (c.in) put(c.conn, { k: 'roster', list }); showLobby(); }
  function setRoster(list) {
    const ids = new Set();
    for (const p of list.slice(0, MAX_PLAYERS)) { const info = { id: String(p.id), slot: p.slot | 0, name: cleanName(p.name) || 'Fighter' }; if (info.id === me) { myName = info.name; continue; } ids.add(info.id); if (allies.has(info.id)) allies.get(info.id).set(info); else allies.set(info.id, new Ally(net, info)); }
    for (const [id, a] of allies) if (!ids.has(id)) { a.dispose(); allies.delete(id); } showLobby();
  }
  function drop(id, c) { const a = allies.get(id); guests.delete(id); allies.delete(id); a?.dispose(); setTimeout(() => c.conn.close(), 200); if (c.in && a) { tell({ k: 'news', s: a.name + ' has left' }); g.news(a.name + ' has left'); } roster(); }
  function gone(why) { net.leave(why); if (g.game.state !== 'title') g.quitToTitle(); g.openParty(); }

  // ---- connecting
  function loadPeer() { return window.Peer ? Promise.resolve() : new Promise((ok, no) => { const s = document.createElement('script'); s.src = 'vendor/peerjs.min.js'; s.onload = ok; s.onerror = () => no(new Error('load')); document.head.append(s); }); }
  function newPeer(id) { // ?peer=host:port uses another meeting server (npm "peer") instead of PeerJS's public one
    const at = new URLSearchParams(location.search).get('peer'), [host, port] = (at || '').split(':'), o = at ? { host, port: +port || 9000, path: '/', secure: host !== 'localhost' && host !== '127.0.0.1' } : {};
    return id ? new window.Peer(id, { ...o, debug: 1 }) : new window.Peer({ ...o, debug: 1 });
  }
  const WHY = { 'peer-unavailable': 'No open room with that code. Check the letters and try again.', 'browser-incompatible': 'This browser cannot connect to other players (WebRTC is missing).' };
  const why = e => WHY[e?.type] || 'Could not reach the meeting server. Check your connection and try again.';
  async function hostGame(name, tries = 0) {
    if (mode || (busy && !tries)) return; busy = true; myName = cleanName(name) || 'Fighter'; say('Opening a room…'); showLobby();
    try { await loadPeer(); } catch (e) { busy = false; say(why(e)); showLobby(); return; } if (!busy) return;
    let c = ''; for (let i = 0; i < 5; i++) c += LETTERS[Math.floor(Math.random() * LETTERS.length)];
    const p = peer = newPeer(PREFIX + c);
    p.on('open', () => { if (peer !== p || mode) return; mode = 'host'; me = 'h'; net.mySlot = 0; code = c; busy = false; sent = new Map(); say(''); startTicker(); showLobby(); });
    p.on('connection', conn => { if (peer === p) welcome(conn); });
    p.on('disconnected', () => { if (peer === p && !p.destroyed) setTimeout(() => { if (peer === p && !p.destroyed) p.reconnect(); }, 2000); }); // only needed for new guests; the fight goes on without it
    p.on('error', e => { if (peer !== p) return; if (e.type === 'unavailable-id' && !mode && tries < 5) { p.destroy(); hostGame(name, tries + 1); return; } if (!mode) { busy = false; peer = null; p.destroy(); say(why(e)); showLobby(); } else console.warn('co-op:', e.type, e.message); });
  }
  function welcome(conn) {
    if (guests.size >= MAX_PLAYERS - 1) { conn.on('open', () => { put(conn, { k: 'no', why: 'That room is full.' }); setTimeout(() => conn.close(), 500); }); return; }
    const used = new Set([...allies.values()].map(a => a.slot)); let slot = 1; while (used.has(slot)) slot++;
    const id = 'g' + net.nextGuest++, c = { conn, queue: [], full: true, in: false };
    guests.set(id, c); allies.set(id, new Ally(net, { id, slot, name: 'Fighter' }));
    conn.on('data', m => { if (guests.get(id) === c) fromGuest(id, m); });
    conn.on('close', () => { if (guests.get(id) === c) drop(id, c); }); conn.on('error', () => { if (guests.get(id) === c) drop(id, c); });
  }
  net.nextGuest = 1;
  async function joinGame(room, name) {
    if (mode || busy) return; room = cleanCode(room); if (room.length !== 5) { say('The code has five letters.'); return; }
    busy = true; myName = cleanName(name) || 'Fighter'; say('Looking for the room…'); showLobby();
    try { await loadPeer(); } catch (e) { busy = false; say(why(e)); showLobby(); return; } if (!busy) return;
    hostConn = null; const p = peer = newPeer(), fail = text => { if (peer !== p || mode) return; busy = false; peer = hostConn = null; p.destroy(); say(text); showLobby(); };
    setTimeout(() => fail('The host did not answer. One of the two networks may block direct connections.'), 20000);
    p.on('error', e => { if (!mode) fail(why(e)); });
    p.on('open', () => {
      if (peer !== p || hostConn) return; const conn = hostConn = p.connect(PREFIX + room, { reliable: true, serialization: 'json' }); code = room;
      conn.on('open', () => put(conn, { k: 'hello', v: PROTOCOL, name: myName }));
      conn.on('data', m => { if (peer === p) fromHost(m); }); conn.on('close', () => { if (peer === p) { if (mode) gone('The host has left.'); else fail('The host closed the room.'); } });
    });
  }
  // A browser stops drawing a hidden tab, and the host's tab carries everyone's fight: a worker's clock keeps it going.
  function startTicker() {
    try { worker = new Worker(URL.createObjectURL(new Blob(['setInterval(() => postMessage(0), 33)'], { type: 'text/javascript' }))); worker.onmessage = () => { if (document.hidden && mode) g.background(); }; } catch (e) { /* it only runs while shown, then */ }
  }

  // ---- the screen: the room on the title, the companions' bars in a fight
  const $ = id => document.getElementById(id);
  function say(text) { status = text; const el = $('partySay'); if (el) el.textContent = text; }
  const link = () => { const u = new URL(location.href); u.searchParams.delete('auto'); u.searchParams.set('join', code); return u.href; };
  const bars = new Map();
  function setupScreen() {
    const name = $('partyName'), room = $('partyCode'); try { name.value = cleanName(localStorage.getItem('arena-name')); } catch (e) { /* storage unavailable */ }
    const keep = () => { try { localStorage.setItem('arena-name', cleanName(name.value)); } catch (e) { /* storage unavailable */ } };
    $('partyHost').onclick = () => { keep(); g.wakeAudio(); hostGame(name.value); };
    $('partyJoin').onclick = () => { keep(); g.wakeAudio(); joinGame(room.value, name.value); };
    room.oninput = () => { room.value = cleanCode(room.value); };
    $('partyLeave').onclick = () => net.leave(); $('partyStart').onclick = g.begin;
    $('partyBack').onclick = () => { net.leave(); say(''); g.openTitle(); };
    $('partyLink').onclick = async () => {
      const url = link(), done = t => { $('partyLink').textContent = t; setTimeout(() => { $('partyLink').textContent = 'Share invite link'; }, 2500); };
      try { if (navigator.share && matchMedia('(pointer: coarse)').matches) { await navigator.share({ title: 'Medieval Arena', text: 'Fight beside me in the arena. Room ' + code, url }); return; } await navigator.clipboard.writeText(url); done('Link copied'); }
      catch (e) { if (e.name !== 'AbortError') { say(url); } }
    };
    const asked = cleanCode(new URLSearchParams(location.search).get('join')); if (asked.length === 5) { room.value = asked; net.invited = true; $('partyJoin').classList.add('main'); $('partyHost').classList.remove('main'); }
    addEventListener('pagehide', () => { if (mode) net.leave(); });
    showLobby();
  }
  function showLobby() {
    if (!g) return; const inRoom = !!mode;
    $('partyDoor').classList.toggle('hidden', inRoom || busy); $('partyRoom').classList.toggle('hidden', !inRoom); $('partyWait').classList.toggle('hidden', !busy);
    $('partyRoomCode').textContent = code; $('partyStart').classList.toggle('hidden', mode !== 'host'); $('partyBack').classList.toggle('hidden', inRoom);
    const list = $('partyList'); list.textContent = '';
    if (inRoom) for (const p of [{ slot: net.mySlot, name: myName + ' (you)' }, ...[...allies.values()].filter(a => mode === 'guest' || guests.get(a.id)?.in)].sort((a, b) => a.slot - b.slot)) { const li = document.createElement('li'); li.textContent = p.name + (p.slot === 0 ? ' · host' : ''); li.style.color = PARTY_COLORS[p.slot % 4]; list.append(li); }
    $('partyHint').textContent = mode === 'guest' ? 'Waiting for the host to enter the arena.' : allies.size ? '' : 'Give a friend the code or the link. They can also join once you are fighting.';
    $('againBtn').disabled = mode === 'guest'; $('againBtn').textContent = mode === 'guest' ? 'Waiting for the host' : 'Fight again';
    $('restartBtn').classList.toggle('hidden', mode === 'guest'); $('pauseRoom').textContent = inRoom ? `Room ${code}. The fight goes on while this menu is open.` : '';
  }
  function drawParty() {
    const box = $('partyBars'); if (!box) return;
    for (const [id, b] of bars) if (!allies.get(id)?.here) { b.el.remove(); bars.delete(id); }
    for (const a of allies.values()) {
      if (!a.here) continue; let b = bars.get(a.id);
      if (!b) { const el = document.createElement('div'), n = document.createElement('span'), t = document.createElement('i'), f = document.createElement('b'); t.append(f); el.append(n, t); box.append(el); bars.set(a.id, b = { el, n, f }); n.style.color = PARTY_COLORS[a.slot % 4]; }
      const text = a.name + (a.p.state === 'dead' ? ' (fallen)' : ''), w = Math.round(a.p.hp / a.p.maxHp * 100) + '%';
      if (b.text !== text) b.n.textContent = b.text = text; if (b.w !== w) b.f.style.width = b.w = w;
    }
  }
  return net;
}
