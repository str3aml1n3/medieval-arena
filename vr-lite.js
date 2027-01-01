// What makes the game light enough for a standalone headset (Quest). See "VR performance" in docs/GAME.md.
//
// `LITE` is on in the headset's own browser. It swaps the two costliest parts of every material's shader for cheaper ones
// that look the same: the soft shadow (17 reads of a packed shadow map → 4 hardware-filtered ones) and the sky's
// reflection (a lookup in an unfolded cube, worked out by hand → two reads of a real cube map). Shaders are built once
// at load, so this can't wait until VR is entered. Force it with ?lite=1, or off with ?lite=0.
//
// Everything else here works in VR on any machine: the town as a few meshes without what can't be seen from the arena,
// the sky and barrier painted into cube maps a tile at a time, lighter characters further off, and a picture size that
// gives way before the frame rate does.
import * as THREE from 'three';
const q = new URLSearchParams(location.search);
export const LITE = q.has('lite') ? q.get('lite') !== '0' : /OculusBrowser|\bQuest\b/.test(navigator.userAgent);

// (the sharpest filtering of slanted surfaces costs a headset a fifth of its frame; half as much is hard to tell apart)
export const easyTextures = renderer => { if (LITE) renderer.capabilities.getMaxAnisotropy = () => 2; };

const C = THREE.ShaderChunk, CUBE_UV = C.cube_uv_reflection_fragment, ENV_SIZE = 256, ENV_LEVELS = 6;
const swap = (chunk, a, b) => { if (!C[chunk].includes(a)) throw new Error(`three.js changed: ${chunk}`); C[chunk] = C[chunk].replace(a, b); };
if (LITE) {
  // torches: most of what is on screen is out of their reach, and then they needn't be worked out
  // and only metal shows a torch's glint: everything else it just lights
  const begin = C.lights_fragment_begin.split('RE_Direct( directLight, geometryPosition'); if (begin.length !== 4) throw new Error('three.js changed: lights_fragment_begin'); // torches, spots, sun and back light
  const ALL = 'RE_Direct( directLight, geometryPosition', SOFT = 'LITE_DIRECT( directLight, geometryPosition';
  C.lights_fragment_begin = `
    #if defined( STANDARD ) && defined( RE_Direct )
      #define LITE_DIRECT( l, p, n, v, c, m, r ) if ( l.visible ) { if ( metalnessFactor > 0.25 ) { RE_Direct( l, p, n, v, c, m, r ); } else r.directDiffuse += saturate( dot( n, l.direction ) ) * l.color * BRDF_Lambert( m.diffuseColor ); }
    #elif defined( RE_Direct )
      #define LITE_DIRECT( l, p, n, v, c, m, r ) if ( l.visible ) { RE_Direct( l, p, n, v, c, m, r ); }
    #endif
    ` + begin[0] + SOFT + begin[1] + ALL + begin[2] + ALL + begin[3];
  // shadows: a depth texture that the hardware compares and filters itself
  swap('shadowmap_pars_fragment', 'uniform sampler2D directionalShadowMap[ NUM_DIR_LIGHT_SHADOWS ];', `uniform highp sampler2DShadow directionalShadowMap[ NUM_DIR_LIGHT_SHADOWS ];
    float sunShadow( highp sampler2DShadow map, vec2 size, float bias, float radius, vec4 c ) {
      vec3 p = c.xyz / c.w; p.z += bias;
      if ( p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0 ) return 1.0;
      vec2 a = vec2( 0.95, 0.4 ) * radius * 0.6 / size, b = vec2( - a.y, a.x );
      return 0.25 * ( texture( map, vec3( p.xy + a, p.z ) ) + texture( map, vec3( p.xy - a, p.z ) ) + texture( map, vec3( p.xy + b, p.z ) ) + texture( map, vec3( p.xy - b, p.z ) ) );
    }`);
  swap('lights_fragment_begin', 'getShadow( directionalShadowMap[ i ]', 'sunShadow( directionalShadowMap[ i ]');
  // reflections: `envCube` below turns three.js's unfolded picture into a real cube map, one mip level per roughness
  swap('envmap_common_pars_fragment', 'uniform sampler2D envMap;', 'uniform samplerCube envMap;');
  swap('envmap_physical_pars_fragment', 'textureCubeUV( envMap, worldNormal, 1.0 )', `textureLod( envMap, worldNormal, ${ENV_LEVELS}.0 )`);
  swap('envmap_physical_pars_fragment', 'textureCubeUV( envMap, reflectVec, roughness )', `textureLod( envMap, reflectVec, roughness * ${ENV_LEVELS}.0 )`);
}

// ---- drawing into cube maps
// the six faces as OpenGL lays them out: what direction a point (x, y) of each one looks in
const FACES = [[0, 0, -1, 0, -1, 0, 1, 0, 0], [0, 0, 1, 0, -1, 0, -1, 0, 0], [1, 0, 0, 0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 0, -1, 0, -1, 0], [1, 0, 0, 0, -1, 0, 0, 0, 1], [-1, 0, 0, 0, -1, 0, 0, 0, -1]].map(a => new THREE.Matrix3().fromArray(a));
const faceVertex = name => `uniform mat3 face; varying vec3 ${name}; void main(){ ${name} = face * vec3(position.xy, 1.0); gl_Position = vec4(position.xy, 0.0, 1.0); }`;
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)), quadScene = new THREE.Scene(), quadCam = new THREE.Camera();
quad.frustumCulled = false; quadScene.add(quad); quadScene.matrixWorldAutoUpdate = false;
// draw something of our own in the middle of a frame (VR's too), and leave the renderer as it was
function aside(renderer, fn) {
  const rt = renderer.getRenderTarget(), face = renderer.getActiveCubeFace(), mip = renderer.getActiveMipmapLevel(), ac = renderer.autoClear, xr = renderer.xr.enabled, au = renderer.shadowMap.needsUpdate;
  renderer.xr.enabled = false; renderer.autoClear = false; renderer.shadowMap.needsUpdate = false;
  try { fn(); } finally { renderer.xr.enabled = xr; renderer.autoClear = ac; renderer.shadowMap.needsUpdate = au; renderer.setRenderTarget(rt, face, mip); }
}
function drawFace(renderer, rt, material, face, mip = 0, size = rt.width, tile = null) {
  rt.viewport.set(0, 0, size, size); rt.scissorTest = !!tile; if (tile) rt.scissor.set(...tile); else rt.scissor.set(0, 0, size, size);
  material.uniforms.face.value = FACES[face]; quad.material = material;
  renderer.setRenderTarget(rt, face, mip); renderer.render(quadScene, quadCam);
}

// the sky's reflection (three.js's `pmrem` texture) as a cube map, for the LITE materials
const envCubes = new Map();
export function envCube(renderer, pmrem, name) {
  if (!LITE) return pmrem;
  let rt = envCubes.get(name);
  const h = pmrem.image.height, maxMip = Math.log2(h) - 2;
  const mat = envCube.mat ||= new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, toneMapped: false, uniforms: { face: { value: null }, env: { value: null }, rough: { value: 0 } },
    vertexShader: faceVertex('vD'), fragmentShader: `#define ENVMAP_TYPE_CUBE_UV
      #define CUBEUV_TEXEL_WIDTH ${1 / (3 * Math.max(2 ** maxMip, 7 * 16))}
      #define CUBEUV_TEXEL_HEIGHT ${1 / h}
      #define CUBEUV_MAX_MIP ${maxMip}.0
      #include <common>
      ${CUBE_UV}
      uniform sampler2D env; uniform float rough; varying vec3 vD;
      void main(){ gl_FragColor = vec4(textureCubeUV(env, normalize(vD), rough).rgb, 1.0); }` });
  aside(renderer, () => {
    if (!rt) {
      rt = new THREE.WebGLCubeRenderTarget(ENV_SIZE, { type: THREE.HalfFloatType, depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter });
      renderer.setRenderTarget(rt, 0); rt.texture.generateMipmaps = false;      // the levels exist now; what is in them is ours
      rt.texture.mapping = THREE.CubeUVReflectionMapping; rt.texture.image.height = h; // so three.js takes it as it is, without unfolding it again
      envCubes.set(name, rt);
    }
    mat.uniforms.env.value = pmrem;
    for (let mip = 0; mip <= ENV_LEVELS; mip++) { mat.uniforms.rough.value = mip / ENV_LEVELS; for (let f = 0; f < 6; f++) drawFace(renderer, rt, mat, f, mip, ENV_SIZE >> mip); }
  });
  return rt.texture;
}

// ---- the sun's shadow map (LITE)
// What never moves is drawn into a map of its own, again only when the sun has moved on. The live map starts as a copy of
// that, and then only the fighters are drawn into it. (It used to draw the whole town again every third frame.)
const SHADOW = 3, STEP = Math.cos(0.12 * Math.PI / 180);
export class SunShadow {
  constructor(renderer, scene, sun, size) {
    Object.assign(this, { renderer, scene, sun, world: null, odd: false, dir: new THREE.Vector3() });
    sun.shadow.mapSize.set(size, size);
    const make = () => {
      const t = new THREE.DepthTexture(size, size, THREE.UnsignedShortType); t.compareFunction = THREE.LessEqualCompare; t.minFilter = t.magFilter = THREE.LinearFilter;
      return new THREE.WebGLRenderTarget(size, size, { depthTexture: t, format: THREE.RedFormat, generateMipmaps: false });
    };
    this.still = make(); this.live = make();
    aside(renderer, () => { for (const t of [this.still, this.live]) { renderer.setRenderTarget(t); renderer.clear(); } }); // they have to exist before the first material reads them
    sun.shadow.map = { texture: this.live.depthTexture, dispose() {} };
    this.movers = new THREE.Scene(); this.movers.matrixWorldAutoUpdate = false;
    this.cam = sun.shadow.camera; this.cam.layers.set(SHADOW); this.cam.updateProjectionMatrix();
    this.mats = new Map(); this.swapped = [];
  }
  depthMat(o) { // one per kind of mesh, or three.js has to pick its shader again at every switch
    const k = (o.isSkinnedMesh ? 1 : 0) + (o.isInstancedMesh ? 2 : 0) + (o.instanceColor ? 4 : 0) + (o.geometry.morphAttributes.position ? 8 : 0);
    if (!this.mats.has(k)) this.mats.set(k, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide, fog: false }));
    return this.mats.get(k);
  }
  setWorld(scene) { this.world = scene; this.dir.set(0, 0, 0); scene.traverse(o => o.layers.enable(SHADOW)); }
  // `isStatic` tells the town's meshes from everything else
  update(isStatic, lower) {
    if (!this.world) return;
    const r = this.renderer, sun = this.sun, d = this.now ||= new THREE.Vector3(); d.copy(sun.position).normalize();
    const moved = d.dot(this.dir) < STEP;
    if (!moved && (this.odd = !this.odd)) return;
    const gl = r.getContext(), list = this.movers.children = []; this.swapped.length = 0;
    for (const o of this.scene.children) if (o.visible && !isStatic(o) && !o.isLight && !o.isPoints && !o.isLine && !o.isSprite && !o.isCamera) {
      let any = false;
      o.traverseVisible(m => { if (m.isMesh && m.castShadow && !m.material.transparent) { any = true; m.layers.enable(SHADOW); this.swapped.push(m, m.material, m.geometry); } });
      if (any) list.push(o);
    }
    for (let i = 0; i < this.swapped.length; i += 3) { const m = this.swapped[i]; m.material = this.depthMat(m); lower?.(m); }
    aside(r, () => {
      if (moved) {
        this.dir.copy(d); sun.updateMatrixWorld(); sun.target.updateMatrixWorld(); sun.shadow.updateMatrices(sun);
        r.setRenderTarget(this.still); r.clear(false, true, false); r.render(this.world, this.cam);
      }
      r.setRenderTarget(this.live);
      const fb = t => r.properties.get(t).__webglFramebuffer, n = this.live.width;
      r.state.bindFramebuffer(gl.READ_FRAMEBUFFER, fb(this.still)); r.state.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fb(this.live));
      gl.blitFramebuffer(0, 0, n, n, 0, 0, n, n, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
      r.state.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      r.setRenderTarget(null); r.setRenderTarget(this.live);
      if (list.length) r.render(this.movers, this.cam);
    });
    for (let i = 0; i < this.swapped.length; i += 3) { this.swapped[i].material = this.swapped[i + 1]; this.swapped[i].geometry = this.swapped[i + 2]; }
  }
}

// ---- sky and barrier (VR)
// Both are costly shaders over half the view, for two eyes, at the headset's frame rate, and both change slowly. So they
// are painted into cube maps, a tile per frame, and the headset only reads those. The flash of lightning stays live.
export class SkyCubes {
  constructor(renderer, sky, dome) {
    Object.assign(this, { renderer, sky, dome, on: false, k: 0 });
    const cube = n => new THREE.WebGLCubeRenderTarget(n, { depthBuffer: false, generateMipmaps: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
    const paint = (m, name, fix) => new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, toneMapped: false, uniforms: { ...m.uniforms, face: { value: null } }, vertexShader: faceVertex(name), fragmentShader: fix(m.fragmentShader) });
    const must = (s, a, b) => { if (!s.includes(a)) throw new Error('the sky shader changed: ' + a); return s.replaceAll(a, b); };
    const S = LITE ? 1024 : 1536, B = LITE ? 512 : 1024;
    this.skyRT = cube(S); this.domeRT = cube(B);
    this.skyPaint = paint(sky.material, 'vD', s => must(s, 'gl_FragColor = vec4(c, 1.0);', 'gl_FragColor = vec4(c, cov);')); // how much cloud, for the lightning
    this.skyPaint.uniforms.flash = { value: 0 };
    this.domePaint = paint(dome.material, 'vN', s => must(s, 'discard;', '{ gl_FragColor = vec4(0.0); return; }'));
    const vertex = 'varying vec3 vD; void main(){ vD = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }', su = sky.material.uniforms;
    this.skyMat = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { map: { value: this.skyRT.texture }, flash: su.flash, flashDir: su.flashDir }, vertexShader: vertex,
      fragmentShader: `varying vec3 vD; uniform samplerCube map; uniform float flash; uniform vec3 flashDir;
        void main(){ vec4 c = textureCube(map, vD); if (flash > 0.01) c.rgb += vec3(0.55, 0.65, 1.0) * flash * pow(max(dot(normalize(vD), flashDir), 0.0), 10.0) * (0.25 + c.a * 1.4); gl_FragColor = vec4(c.rgb, 1.0); }` });
    this.domeMat = new THREE.ShaderMaterial({ side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false, uniforms: { map: { value: this.domeRT.texture } }, vertexShader: vertex,
      fragmentShader: 'varying vec3 vD; uniform samplerCube map; void main(){ gl_FragColor = vec4(textureCube(map, vD).rgb, 1.0); }' });
    this.was = [sky.material, dome.material, sky.renderOrder];
    // tiles: the faces' upper halves (and a little below the horizon), and the whole of the top
    const tiles = n => { const h = n / 2, up = Math.ceil(n * 0.58), out = []; for (const f of [0, 4, 1, 5]) for (const x of [0, h]) out.push([f, [x, 0, h, up]]); for (const x of [0, h]) for (const y of [0, h]) out.push([2, [x, y, h, h]]); return out; };
    this.skyTiles = tiles(S); this.domeTiles = tiles(B);
  }
  set(on) {
    if (on === this.on) return; this.on = on;
    this.sky.material = on ? this.skyMat : this.was[0]; this.dome.material = on ? this.domeMat : this.was[1];
    this.sky.renderOrder = on ? 1 : this.was[2]; // last of the solid things, so it is only drawn where it shows
    if (on) this.all();
  }
  all() { aside(this.renderer, () => { for (let f = 0; f < 6; f++) { drawFace(this.renderer, this.skyRT, this.skyPaint, f); drawFace(this.renderer, this.domeRT, this.domePaint, f); } }); }
  update() {
    if (!this.on) return;
    const k = this.k++, n = this.skyTiles.length;
    aside(this.renderer, () => {
      const [f, t] = this.skyTiles[k % n]; drawFace(this.renderer, this.skyRT, this.skyPaint, f, 0, this.skyRT.width, t);
      for (const j of [k * 2, k * 2 + 1]) { const [f, t] = this.domeTiles[j % n]; drawFace(this.renderer, this.domeRT, this.domePaint, f, 0, this.domeRT.width, t); }
    });
  }
}

// ---- the town (VR)
// From inside the arena most of the town's 580,000 triangles can never be seen: the far sides of roofs, whatever stands
// behind something else. So look once from places all over the arena, with every triangle drawn in a colour of its own,
// and keep those that showed up anywhere. What is left becomes one mesh per material (a few slices for the big ones).
const EYES = (() => { const e = [[0, 1.6, 0]]; for (const [r, n, y] of [[9, 6, 1.1], [14, 9, 1.9], [17.6, 16, 1.6]]) for (let i = 0; i < n; i++) { const a = (i + r % 1) / n * Math.PI * 2; e.push([Math.sin(a) * r, y, Math.cos(a) * r]); } return e; })();
const KEEP = 24, GROUP = 4, LOOK = 1024; // everything nearer than KEEP stays; neighbours are kept or dropped GROUP at a time, so no holes
export function buildWorld(renderer, scene, statics) {
  const meshes = statics.filter(o => o.parent && o.isMesh && !o.isInstancedMesh && !o.material.transparent && o.material.isMeshStandardMaterial && o.material.side !== THREE.BackSide)
    .sort((a, b) => a.material.side - b.material.side); // one-sided ones first: `look` has to treat them as such
  const solid = statics.filter(o => o.parent && o.isInstancedMesh && o.castShadow);
  let total = 0; const count = o => (o.geometry.index || o.geometry.attributes.position).count / 3;
  for (const o of meshes) { o.updateMatrixWorld(); total += count(o); }
  const pos = new Float32Array(total * 9), v = new THREE.Vector3(), start = []; let t = 0;
  for (const o of meshes) {
    start.push(t); const P = o.geometry.attributes.position, ix = o.geometry.index, n = count(o) * 3;
    for (let i = 0; i < n; i++) { v.fromBufferAttribute(P, ix ? ix.getX(i) : i).applyMatrix4(o.matrixWorld); pos.set([v.x, v.y, v.z], t * 9 + i * 3); } t += n / 3;
  }
  const seen = look(renderer, pos, total, meshes.reduce((n, o) => n + (o.material.side === THREE.FrontSide ? count(o) : 0), 0), solid);
  const near = i => { const a = i * 9; let m = 1e9; for (let k = 0; k < 9; k += 3) m = Math.min(m, Math.hypot(pos[a + k], pos[a + k + 2])); return m < KEEP; };
  // ---- by material
  const bins = new Map(), stats = { before: total, after: 0, meshes: 0 };
  meshes.forEach((o, mi) => {
    const M = o.material, n = count(o), plain = !M.vertexColors, out = [];
    for (let i = 0; i < n; i += GROUP) {
      const m = Math.min(GROUP, n - i); let keep = false;
      for (let k = 0; k < m && !keep; k++) keep = seen[start[mi] + i + k] || near(start[mi] + i + k);
      if (keep) for (let k = 0; k < m; k++) out.push(i + k);
    }
    if (!out.length) return; stats.after += out.length;
    const key = M.uuid + (o.receiveShadow ? 1 : 0); if (!bins.has(key)) bins.set(key, { M, plain, receive: o.receiveShadow, list: [], n: 0 });
    const b = bins.get(key); b.list.push([o, start[mi], out]); b.n += out.length;
  });
  const group = new THREE.Group(), N = new THREE.Vector3(), nm = new THREE.Matrix3(); group.name = 'VRWorld';
  for (const b of bins.values()) {
    const slices = b.n > 12000 ? 10 : b.n > 4000 ? 4 : 1, S = Array.from({ length: slices }, () => ({ p: [], n: [], uv: [], c: [], i: [] }));
    for (const [o, at, out] of b.list) {
      const A = o.geometry.attributes, ix = o.geometry.index; nm.getNormalMatrix(o.matrixWorld);
      let last = null, lastS = null;
      for (const tri of out) {
        const a = (at + tri) * 9, cx = pos[a] + pos[a + 3] + pos[a + 6], cz = pos[a + 2] + pos[a + 5] + pos[a + 8];
        const s = S[Math.min(slices - 1, Math.floor((Math.atan2(cx, cz) / (Math.PI * 2) + 0.5) * slices))], now = [];
        for (let k = 0; k < 3; k++) {
          const j = ix ? ix.getX(tri * 3 + k) : tri * 3 + k; N.fromBufferAttribute(A.normal, j).applyMatrix3(nm).normalize();
          const e = [pos[a + k * 3], pos[a + k * 3 + 1], pos[a + k * 3 + 2], N.x, N.y, N.z, A.uv ? A.uv.getX(j) : 0, A.uv ? A.uv.getY(j) : 0];
          // two triangles of a quad share two corners: use them again
          let id = -1; if (last && lastS === s) for (const [l, d] of last) if (d.every((x, h) => Math.abs(x - e[h]) < 1e-5)) { id = l; break; }
          if (id < 0) { id = s.p.length / 3; s.p.push(e[0], e[1], e[2]); s.n.push(e[3], e[4], e[5]); s.uv.push(e[6], e[7]); if (!b.plain) s.c.push(A.color.getX(j), A.color.getY(j), A.color.getZ(j)); }
          s.i.push(id); now.push([id, e]);
        }
        last = now; lastS = s;
      }
    }
    for (const s of S) {
      if (!s.i.length) continue;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(s.p, 3)); g.setAttribute('normal', new THREE.BufferAttribute(Int8Array.from(s.n, x => Math.round(x * 127)), 3, true)); g.setAttribute('uv', new THREE.Float32BufferAttribute(s.uv, 2));
      if (s.c.length) g.setAttribute('color', new THREE.Float32BufferAttribute(s.c, 3));
      g.setIndex(s.i); g.computeBoundingSphere();
      const m = new THREE.Mesh(g, b.M); m.receiveShadow = b.receive; m.matrixAutoUpdate = false; group.add(m); stats.meshes++;
    }
  }
  // ---- what throws shadows into the arena: positions only, backs of one-sided things as three.js does it
  const shade = new THREE.Scene(); shade.matrixWorldAutoUpdate = false;
  if (LITE) for (const two of [false, true]) {
    const p = [];
    meshes.forEach((o, mi) => { if (!o.castShadow || (o.material.side === THREE.DoubleSide) !== two) return; for (let i = start[mi] * 9, e = i + count(o) * 9; i < e; i += 9) if (Math.hypot(pos[i], pos[i + 2]) < 75) for (let k = 0; k < 9; k++) p.push(pos[i + k]); });
    const Q = 90 / 32767, g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(Int16Array.from(p, x => Math.round(Math.max(-90, Math.min(90, x)) / Q)), 3));
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ colorWrite: false, side: two ? THREE.DoubleSide : THREE.BackSide, fog: false })); m.scale.setScalar(Q); m.frustumCulled = false; m.updateMatrixWorld(); shade.add(m);
  }
  if (LITE) for (const o of solid) { const m = new THREE.InstancedMesh(o.geometry, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.BackSide, fog: false }), o.count); m.instanceMatrix = o.instanceMatrix; m.frustumCulled = false; shade.add(m); }
  if (LITE) for (const o of statics) if (o.parent && o.isMesh && o.castShadow && o.material.side === THREE.BackSide) { const m = new THREE.Mesh(o.geometry, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.FrontSide, fog: false })); m.matrixAutoUpdate = false; m.matrixWorld.copy(o.matrixWorld); shade.add(m); }
  group.visible = false; scene.add(group);
  return { group, shade, stats, replaces: meshes, on: false, set(on) { if (on === this.on) return; this.on = on; group.visible = on; for (const o of meshes) o.visible = !on; } };
}
// which triangles can be seen from anywhere in the arena
function look(renderer, pos, total, oneSided, solid) {
  const seen = new Uint8Array(total), gl = renderer.getContext();
  const A = new THREE.BufferAttribute(pos, 3), parts = [[0, oneSided, THREE.FrontSide], [oneSided, total - oneSided, THREE.DoubleSide]];
  const paint = side => new THREE.ShaderMaterial({ side, toneMapped: false, glslVersion: THREE.GLSL3,
    vertexShader: 'flat out int id; void main(){ id = gl_VertexID / 3 + 1; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'flat in int id; out vec4 c; void main(){ c = vec4(float(id & 255), float((id >> 8) & 255), float((id >> 16) & 255), 255.0) / 255.0; }' });
  const black = new THREE.MeshBasicMaterial({ color: 0, fog: false, toneMapped: false }), S = new THREE.Scene(), made = [];
  for (const [from, n, side] of parts) { const g = new THREE.BufferGeometry(); g.setAttribute('position', A); g.setDrawRange(from * 3, n * 3); const m = new THREE.Mesh(g, paint(side)); m.frustumCulled = false; S.add(m); made.push(m); }
  for (const o of solid) { const k = new THREE.InstancedMesh(o.geometry, black, o.count); k.instanceMatrix = o.instanceMatrix; k.frustumCulled = false; S.add(k); }
  const rt = new THREE.WebGLRenderTarget(LOOK, LOOK, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }), cam = new THREE.PerspectiveCamera(90, 1, 0.1, 400), px = new Uint32Array(LOOK * LOOK), bytes = new Uint8Array(px.buffer);
  const cc = renderer.getClearColor(new THREE.Color()), ca = renderer.getClearAlpha();
  aside(renderer, () => {
    renderer.setClearColor(0, 0);
    EYES.forEach(([x, y, z], e) => {
      for (let f = 0; f < 4; f++) {
        cam.position.set(x, y, z); cam.rotation.set(0.42, (f + (e % 3) / 3) * Math.PI / 2, 0, 'YXZ'); // a little up: the ground in the arena is kept anyway
        renderer.setRenderTarget(rt); renderer.clear(); renderer.render(S, cam);
        gl.readPixels(0, 0, LOOK, LOOK, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
        for (let i = 0, last = 0; i < px.length; i++) { const c = px[i]; if (c !== last) { last = c; const id = c & 0xffffff; if (id) seen[id - 1] = 1; } }
      }
    });
    renderer.setClearColor(cc, ca);
  });
  rt.dispose(); black.dispose(); for (const m of made) { m.geometry.dispose(); m.material.dispose(); }
  return seen;
}

// ---- lighter characters further off (VR): models/lods.bin, made by tools/build_lods.mjs
let lods = null;
export async function loadLods() {
  if (lods) return;
  try {
    const [index, bin] = await Promise.all([fetch('models/lods.json').then(r => r.ok ? r.json() : Promise.reject(r.status)), fetch('models/lods.bin').then(r => r.ok ? r.arrayBuffer() : Promise.reject(r.status))]);
    const all = new Uint16Array(bin); lods = {};
    for (const [k, l] of Object.entries(index)) lods[k] = l.map(([at, n]) => new THREE.BufferAttribute(all.slice(at, at + n), 1));
  } catch (e) { console.warn('models/lods failed to load, every character is drawn whole', e); }
}
const lighter = new WeakMap(); // geometry → its lighter versions, over the same vertices
function versions(g) {
  let v = lighter.get(g);
  if (v === undefined) {
    const l = lods && g.index && lods[`${g.index.count / 3}:${g.attributes.position.count}`];
    v = l ? [g, ...l.map(ix => { const n = new THREE.BufferGeometry(); n.attributes = g.attributes; n.morphAttributes = g.morphAttributes; n.morphTargetsRelative = g.morphTargetsRelative; n.boundingSphere = g.boundingSphere; n.boundingBox = g.boundingBox; n.userData = g.userData; n.setIndex(ix); return n; })] : null;
    lighter.set(g, v); if (v) for (const n of v) lighter.set(n, v);
  }
  return v;
}
export function setLevel(mesh, level) { const v = versions(mesh.geometry); if (v) mesh.geometry = v[Math.min(level, v.length - 1)]; }
export const levelAt = d => d < 2.6 ? 0 : d < 6 ? 1 : d < 13 ? 2 : 3;

// ---- the order things are drawn in (VR): by shader first, since every switch costs the headset's slow processor more than
// the draw itself (three.js sends all the lights again), then by material, then near to far
export function sortByShader(renderer, on) {
  const pid = m => renderer.properties.get(m).currentProgram?.id ?? 0;
  renderer.setOpaqueSort(on ? (a, b) => a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder || (a.material === b.material ? a.z - b.z : pid(a.material) - pid(b.material) || a.material.id - b.material.id) || a.id - b.id : null);
}

// ---- a picture size that gives way before the frame rate does (VR)
// The browser may draw each eye into a smaller part of its picture (requestViewportScale). Late frames shrink it a step at
// a time; a good while without any lets it grow back, and after a step up that didn't hold it waits longer.
export class VRScale {
  constructor() { this.scale = 1; this.reset(); }
  reset() { this.n = this.late = 0; this.last = 0; this.good = 0; this.wait = 6; this.settle = 3; this.fps = 0; this.t0 = 0; }
  async start(session, lite) {
    this.scale = 1; this.reset(); this.rate = session.frameRate || 72;
    const r = session.supportedFrameRates; // 72 steady pictures a second look far better than 90 that keep dropping to 45
    if (lite && r && [...r].includes(72) && session.updateTargetFrameRate) try { await session.updateTargetFrameRate(72); this.rate = 72; } catch (e) { /* it keeps its own */ }
  }
  frame(now, xrFrame, refSpace) {
    if (this.last) { const ms = now - this.last; if (ms < 250) { this.n++; if (ms > 1500 / this.rate) this.late++; } }
    this.last = now; if (!this.t0) this.t0 = now;
    if (now - this.t0 > 1000) {
      const share = this.n ? this.late / this.n : 0; this.fps = this.n * 1000 / (now - this.t0);
      if (this.settle > 0) this.settle--; // the first seconds of a session always stutter
      else if (share > 0.12 && this.scale > 0.6) {
        if (this.grew) this.wait = Math.min(90, this.wait * 2); // that was one step too many: back, and wait longer before the next try
        this.scale = Math.max(0.6, this.scale - (this.grew ? 0.05 : share > 0.5 ? 0.15 : 0.08)); this.good = 0; this.grew = false;
      }
      else if (share < 0.02) { if (++this.good >= this.wait && this.scale < 1) { this.scale = Math.min(1, this.scale + 0.05); this.good = 0; this.grew = true; } }
      else this.good = 0;
      this.n = this.late = 0; this.t0 = now;
    }
    const pose = xrFrame && refSpace && xrFrame.getViewerPose(refSpace);
    if (pose) for (const v of pose.views) v.requestViewportScale?.(this.scale);
  }
}
