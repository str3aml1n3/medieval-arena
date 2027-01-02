// Medieval Arena — an original third-person arena duel.
// Geometry, textures and sounds are generated procedurally at runtime, except the models and the hero's and the Thornbeak's textures.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { LITE, easyTextures, envCube, SunShadow, SkyCubes, buildWorld, loadLods, setLevel, levelAt, sortByShader, VRScale } from './vr-lite.js'; // first: it changes shaders
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { BUILD } from './version.js';
import { createNet } from './net.js';
import { createFoes } from './foes.js';
import { createCast } from './characters.js';
import { loadArms, Arm } from './vr-arms.js';
import { makeUi, fontsReady, SIZE as UI_SIZE } from './vr-ui.js';
const net = createNet(); // co-op (net.js); it gets hold of the game at the end of this file

// The world is the same on every visit: while it's being built (the ground, the clutter, the town, its houses' types,
// roofs, plaster and sizes, the mountains), Math.random is a seeded generator. Combat randomness is restored once the
// town stands (see preload). TOWN_SEED picks the town; ?seed=N in the URL tries another one.
const TOWN_SEED = +(new URLSearchParams(location.search).get('seed') || 7);
const realRandom = Math.random;
Math.random = (() => { let a = TOWN_SEED >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })(); // mulberry32
// Anything new built among the seeded parts goes through this: even making a mesh draws random numbers (its id), and one
// draw more or fewer would rearrange the town.
const unseeded = fn => { const seeded = Math.random; Math.random = realRandom; try { return fn(); } finally { Math.random = seeded; } };
const V3 = THREE.Vector3;
// Specular occlusion (approximate). The sky reflection (the environment map) reaches every surface, even where sun and
// torches don't, and that is what makes dull things look lacquered and lit up: shadowed stone, the hero's leather,
// feathers. Here a non-metal's sky reflection fades with how much direct light actually reaches the point (its direct
// diffuse light divided by its albedo), down to a third in full shadow. Metals keep more of theirs.
THREE.ShaderChunk.lights_fragment_end += `
#if defined( STANDARD ) && defined( RE_IndirectSpecular )
{
  float soDirect = dot( reflectedLight.directDiffuse, vec3( 0.299, 0.587, 0.114 ) );
  float soAlbedo = max( dot( material.diffuseColor, vec3( 0.299, 0.587, 0.114 ) ), 0.02 );
  float so = mix( 0.33, 1.0, clamp( soDirect / soAlbedo / 1.8, 0.0, 1.0 ) );
  reflectedLight.indirectSpecular *= mix( so, 1.0, clamp( metalnessFactor, 0.0, 1.0 ) * 0.55 );
}
#endif
`;
// Colour grading, in the tone-mapping step itself, so it costs no extra pass: the filmic curve, then richer colour (less
// where a colour is already strong, so the red hood and the fire don't clip), cool shadows and warm highlights.
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace('vec3 CustomToneMapping( vec3 color ) { return color; }', `
vec3 CustomToneMapping( vec3 color ) {
  vec3 c = ACESFilmicToneMapping( color );
  float l = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ), chroma = max( c.r, max( c.g, c.b ) ) - min( c.r, min( c.g, c.b ) );
  c = mix( vec3( l ), c, 1.24 - 0.28 * chroma );
  c *= mix( vec3( 0.95, 1.0, 1.1 ), vec3( 1.04, 1.01, 0.94 ), smoothstep( 0.0, 0.45, l ) );
  return clamp( c, 0.0, 1.0 );
}`);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const rand = (a, b) => a + Math.random() * (b - a);
const angWrap = a => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };
const damp = (a, b, k, dt) => lerp(a, b, 1 - Math.exp(-k * dt));
const dampAng = (a, b, k, dt) => a + angWrap(b - a) * (1 - Math.exp(-k * dt));
const ease = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
const yawTo = (from, to) => Math.atan2(to.x - from.x, to.z - from.z);
const ARENA_R = 17.2;
const STAND_TIERS = [[20.3, 5.0], [21.7, 6.2]];

// ============================================================ renderer / scene
// phones and tablets: touch controls, and a lighter start (lower resolution, smaller shadow map); the resolution then
// adapts to the frame rate on every device (see `adaptResolution`)
const TOUCH = matchMedia('(pointer: coarse)').matches && navigator.maxTouchPoints > 0;
const renderer = new THREE.WebGLRenderer({ antialias: !TOUCH, powerPreference: 'high-performance' }); // on dual-GPU laptops, ask for the fast one
const MAX_PR = Math.min(devicePixelRatio, 1.5); // 2× screens would shade 78 % more pixels for little visible gain
let pixelRatio = MAX_PR;
renderer.setPixelRatio(pixelRatio);
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap; // with a radius (see `sun`): softer edges than PCFSoft, for fewer texture reads
renderer.toneMapping = THREE.CustomToneMapping; // filmic, then graded (above)
renderer.toneMappingExposure = 0.9;
easyTextures(renderer);
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local-floor');
renderer.xr.setFoveation?.(1);
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x8e9296, 0.0058);
const camera = new THREE.PerspectiveCamera(58, innerWidth / innerHeight, 0.1, 400);
camera.position.set(0, 4, 14);
const tmpCamW = new V3();
let xrActive = false;
function camWorldPos(out = tmpCamW) { return xrActive ? camera.getWorldPosition(out) : out.copy(camera.position); }

// three.js keeps the vertical field of view fixed, so a tall, narrow (portrait) screen would see only a sliver of the
// arena: widen the vertical view until the horizontal one is at least ~64°
function fitFov() {
  const a = innerWidth / innerHeight;
  camera.fov = a >= 1 ? 58 : Math.min(88, 2 * Math.atan(Math.tan(32 * Math.PI / 180) / a) * 180 / Math.PI);
}
fitFov(); camera.updateProjectionMatrix();
addEventListener('resize', () => {
  if (renderer.xr.isPresenting || xrActive) return;
  camera.aspect = innerWidth / innerHeight; fitFov(); camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  for (const p of particleSystems) p.mat.uniforms.scale.value = pointScale();
});

function std(color, rough = 0.85, metal = 0, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal, ...extra });
}
// physical material — clearcoat / sheen give the cold specular glint under the daylight env map
function phys(color, rough = 0.5, metal = 0, extra = {}) {
  return new THREE.MeshPhysicalMaterial({ color, roughness: rough, metalness: metal, ...extra });
}
function mesh(geo, mat, parent, pos = [0, 0, 0], rot = [0, 0, 0], scl = null) {
  const m = new THREE.Mesh(geo, mat);
  m.position.set(...pos); m.rotation.set(...rot);
  if (scl) m.scale.set(...scl);
  m.castShadow = true; m.receiveShadow = true;
  parent.add(m); return m;
}
const UP = new V3(0, 1, 0);
function orient(m, dir) { m.quaternion.setFromUnitVectors(UP, dir.clone().normalize()); return m; }
const sphere = (r, w = 14, h = 10) => new THREE.SphereGeometry(r, w, h);
const cone = (r, h, s = 7) => new THREE.ConeGeometry(r, h, s);
const capsule = (r, l) => new THREE.CapsuleGeometry(r, l, 4, 10);

function canvasTex(size, draw, rep = 1) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d'); draw(g, size);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(rep, rep);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

// ============================================================ sky + lights
// Value noise as a texture. Sampling it at texel centres with a smoothstep-warped fraction gives exactly the classic
// value noise, in one fetch instead of four sin() hashes. R holds G shifted by (37,17), so a single fetch also yields
// the next Z layer for 3D noise.
const noiseTex = (() => {
  const N = 256, g = new Uint8Array(N * N), d = new Uint8Array(N * N * 4);
  for (let i = 0; i < g.length; i++) g[i] = Math.random() * 256;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = (y * N + x) * 4;
    d[i] = g[((y + 17) % N) * N + ((x + 37) % N)]; d[i + 1] = g[y * N + x]; d[i + 2] = 0; d[i + 3] = 255;
  }
  const t = new THREE.DataTexture(d, N, N, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = t.minFilter = THREE.LinearFilter; t.generateMipmaps = false; t.needsUpdate = true; return t;
})();
const SUN_DIR = new V3(0.38, 0.8, 0.46).normalize();
// A brooding, hazy sky: warped, drifting cumulus lit from the sun side with dark bellies, thin cirrus above,
// a soft sun halo burning through the haze, and lightning that flickers inside the clouds.
const sky = new THREE.Mesh(new THREE.SphereGeometry(300, 48, 24), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, fog: false,
  uniforms: { sunDir: { value: SUN_DIR }, time: { value: 0 }, flash: { value: 0 }, flashDir: { value: new V3(0, 1, 0) }, noiseTex: { value: noiseTex }, overcast: { value: 0 },
    dayK: { value: 1 }, duskK: { value: 0 }, moonDir: { value: new V3(0, 1, 0) } },
  vertexShader: `varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
  fragmentShader: `varying vec3 vD; uniform vec3 sunDir; uniform float time; uniform float flash; uniform vec3 flashDir; uniform float overcast;
    uniform float dayK; uniform float duskK; uniform vec3 moonDir;
    uniform sampler2D noiseTex;
    float hash3(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
    float noise(vec2 p){ vec2 i = floor(p), f = fract(p); vec2 u = f*f*(3.0-2.0*f);
      return texture2D(noiseTex, (i + u + 0.5) / 256.0).g; }
    float fbm(vec2 p){ float v = 0.0, a = 0.5; mat2 r = mat2(0.8,-0.6,0.6,0.8); for (int i = 0; i < 5; i++){ v += a*noise(p); p = r*p*2.03; a *= 0.5; } return v; } // 5 octaves: the 6th was finer than a pixel at the sky's distance
    void main(){
      vec3 d = normalize(vD); float h = d.y;
      // overcast (weather): the sky greys over, the sun is buried, the clouds close up into a low, dark lid
      float oc = overcast;
      vec3 zen = mix(vec3(0.07,0.24,0.56), vec3(0.22,0.25,0.29), oc), mid = mix(vec3(0.26,0.50,0.78), vec3(0.34,0.37,0.41), oc), hor = mix(vec3(0.76,0.78,0.76), vec3(0.46,0.49,0.52), oc);
      vec3 c = mix(hor, mid, smoothstep(0.0, 0.22, h));
      c = mix(c, zen, smoothstep(0.18, 0.95, h));
      c = mix(c, vec3(0.30,0.31,0.28), smoothstep(0.0, -0.15, h));
      float s = max(dot(d, sunDir), 0.0) * smoothstep(-0.06, 0.04, sunDir.y); // no sun glow once it has set
      vec3 sunCol = mix(vec3(1.0,0.86,0.66), vec3(1.0,0.55,0.28), duskK);   // reddens low on the horizon
      c += sunCol * (pow(s, 5.0) * 0.18 + pow(s, 48.0) * 0.35) * (1.0 - oc * 0.85);
      float cov = 0.0;
      if (h > -0.03) {
        vec2 uv = d.xz / (h + 0.13) * 1.15;
        vec2 w = vec2(time * 0.006, time * 0.0025);
        vec2 q = uv + w + 0.55 * vec2(fbm(uv * 0.7 - w), fbm(uv * 0.7 + 3.1 + w)); // domain warp → billowing shapes
        float n = fbm(q);
        cov = smoothstep(0.40 - 0.3 * oc, 0.74 - 0.22 * oc, n) * smoothstep(-0.03, 0.18, h);
        float n2 = fbm(q + normalize(sunDir.xz + 1e-4) * 0.09);                   // one step toward the sun
        float lit = clamp((n - n2) * 4.0 + 0.45, 0.0, 1.0);
        vec3 belly = mix(vec3(0.42,0.48,0.60), vec3(0.12,0.13,0.14), oc), top = mix(vec3(1.0,0.97,0.91), vec3(0.42,0.44,0.46), oc);
        vec3 cc = mix(belly, top, lit * 0.75 + smoothstep(0.75, 0.4, n) * 0.25);
        cc += sunCol * pow(s, 10.0) * (1.0 - smoothstep(0.5, 0.8, n)) * 0.9 * (1.0 - oc); // silver lining near the sun
        cc = mix(cc, hor, smoothstep(0.25, 0.0, h) * 0.55);                      // distant clouds melt into the haze
        c = mix(c, cc, cov * 0.94);
        float ci = fbm(vec2(uv.x * 0.6, uv.y * 2.4) + w * 2.0);                  // high cirrus streaks
        c = mix(c, vec3(0.80,0.80,0.80), smoothstep(0.55, 0.9, ci) * 0.18 * (1.0 - cov) * smoothstep(0.05, 0.4, h));
        // dusk and dawn: cloud undersides catch the low sun
        c += vec3(0.55,0.22,0.06) * duskK * cov * (0.3 + lit * 0.7) * (1.0 - oc * 0.7) * smoothstep(-0.2, 0.6, dot(normalize(d.xz + 1e-4), normalize(sunDir.xz + 1e-4)));
      }
      c = mix(c, hor * 1.04, exp(-max(h, 0.0) * 10.0) * 0.55);                    // thick haze on the horizon
      c += sunCol * pow(s, 1400.0) * 5.0 * (1.0 - cov * 0.9) * (1.0 - oc);
      // golden hour: the horizon toward the sun burns orange
      float toSun = pow(max(dot(normalize(vec3(d.x, 0.0, d.z) + 1e-4), normalize(vec3(sunDir.x, 0.0, sunDir.z) + 1e-4)), 0.0), 3.0);
      c = mix(c, c * vec3(1.45, 0.82, 0.55) + vec3(0.16, 0.05, 0.0) * toSun, duskK * exp(-max(h, 0.0) * 4.0) * (0.5 + 0.5 * toSun) * (1.0 - oc * 0.6));
      // night: the whole sky goes dark blue, then stars and the moon come out where the clouds part
      c *= mix(vec3(0.05, 0.065, 0.11), vec3(1.0), dayK);
      float clear = (1.0 - cov) * (1.0 - oc) * (1.0 - dayK) * smoothstep(0.04, 0.3, h);
      vec3 sd = d * 420.0; float st = hash3(floor(sd));
      c += vec3(0.85, 0.9, 1.0) * step(0.9965, st) * (0.5 + 0.5 * sin(time * (2.0 + st * 7.0) + st * 60.0)) * clear * 1.2;
      float m = max(dot(d, moonDir), 0.0);
      c += vec3(0.9, 0.93, 1.0) * (smoothstep(0.99975, 0.99985, m) * 1.4 + pow(m, 60.0) * 0.08) * (1.0 - dayK) * (1.0 - cov * 0.85);
      // lightning lights the clouds from inside (after the night darkening: a flash is just as bright at night)
      if (h > -0.03) c += vec3(0.55,0.65,1.0) * flash * pow(max(dot(d, flashDir), 0.0), 10.0) * (0.25 + cov * 1.4);
      gl_FragColor = vec4(c, 1.0);
    }`
}));
scene.add(sky); const skyU = sky.material.uniforms; // (in VR it wears another material: SkyCubes)

// ---- the barrier: a vast dome of force over the town, mostly invisible — a living, veined membrane that streams
// and breathes, glows where it meets the land, and crackles with arcs of lightning that send ripples across it
const barrier = (() => {
  const R = 150, HITS = 6;
  const geo = new THREE.SphereGeometry(R, 96, 40);
  const hits = Array.from({ length: HITS }, () => new THREE.Vector4(0, 1, 0, 99));
  // A living membrane rather than a grid: warped, drifting noise grows branching veins and soft cells,
  // light pulses stream along the veins, the whole skin slowly breathes, and it only shows in drifting patches.
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, fog: false,
    uniforms: { time: { value: 0 }, hits: { value: hits }, noiseTex: { value: noiseTex }, agit: { value: 0 } },
    vertexShader: `varying vec3 vN; void main(){ vN = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: `varying vec3 vN; uniform float time; uniform float agit; uniform vec4 hits[${HITS}];
      float hash(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
      vec3 hash3(vec3 p){ return vec3(hash(p), hash(p + 31.7), hash(p + 71.3)); }
      uniform sampler2D noiseTex;
      float noise(vec3 x){ vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
        vec2 rg = texture2D(noiseTex, (i.xy + vec2(37.0, 17.0) * i.z + f.xy + 0.5) / 256.0).yx;
        return mix(rg.x, rg.y, f.z); }
      float fbm(vec3 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 4; i++){ v += a * noise(p); p = p * 2.03 + vec3(1.7, 9.2, 3.1); a *= 0.5; } return v; }
      float fbm2(vec3 p){ return (noise(p) * 0.5 + noise(p * 2.03 + vec3(1.7, 9.2, 3.1)) * 0.25) / 0.75; } // for the slow, broad warp
      // soft cell walls: distance to the nearest two jittered seeds (smooth, like a membrane of cells)
      // (searching the 2×2×2 cells on the near side of the point, not all 27: the far ones almost never hold a nearest seed)
      float cells(vec3 p, float t){ vec3 i = floor(p), f = fract(p), s = step(0.5, f) - 1.0; float d1 = 8.0, d2 = 8.0;
        for (int x = 0; x <= 1; x++) for (int y = 0; y <= 1; y++) for (int z = 0; z <= 1; z++) {
          vec3 g = vec3(x, y, z) + s, o = hash3(i + g); o = 0.5 + 0.4 * sin(t * 0.4 + 6.2831 * o);
          float d = length(g + o - f); if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d; }
        return d2 - d1; }
      void main(){
        vec3 n = normalize(vN); float t = time;
        if (n.y < -0.03) discard;
        vec3 p = n * 4.0;
        // the skin only surfaces in a few drifting patches; they swell, fade and wander so it is never visible everywhere
        float pn = fbm(p * 0.38 + vec3(t * 0.02, -t * 0.03, t * 0.015)) + 0.12 * sin(t * 0.21 + n.x * 3.0);
        // agit (0 clear sky .. 1 storm): calm, faint and patchy under a clear sky; in rain it surfaces widely and seethes
        float veil = smoothstep(0.6 - 0.14 * agit, 0.76 - 0.12 * agit, pn);
        float base = exp(-max(n.y, 0.0) * 8.0) * smoothstep(0.45, 0.7, pn + 0.08); // thickest where it sinks into the land, also in patches
        float vis = veil * 0.45 + base * 0.55;
        // most of the dome is invisible most of the time: skip all the expensive vein work there unless a strike is near
        float struck = 0.0;
        for (int i = 0; i < ${HITS}; i++) { float age = hits[i].w; if (age < 2.2 && dot(n, hits[i].xyz) > cos(age * 0.3 + 0.3)) struck = 1.0; } // the ring and glow are spent beyond this
        if (vis < 0.003 && struck < 0.5) discard;
        // domain warp that slowly evolves → everything streams and curls
        vec3 w = vec3(fbm2(p * 0.7 + vec3(0.0, t * 0.035, 0.0)), fbm2(p * 0.7 + vec3(5.2, 1.3, t * 0.03)), fbm2(p * 0.7 + vec3(t * 0.03, 7.7, 2.1)));
        vec3 q = p + (w - 0.5) * 3.2;
        // branching veins: ridges of two noise octaves, thin and bright where they cross
        float v1 = 1.0 - abs(noise(q * 1.6) * 2.0 - 1.0);
        float v2 = 1.0 - abs(noise(q * 3.4 + 4.0) * 2.0 - 1.0);
        float veins = pow(v1, 14.0) + pow(v2, 22.0) * 0.55 * smoothstep(0.6, 1.0, v1 + 0.4);
        // light pulsing along the veins, like blood or sap moving through them
        float flow = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(dot(q, vec3(1.3, 2.1, 0.7)) * 2.2 - t * 1.6), 3.0);
        float memb = 0.0;                                                     // faint walls of the cells (a 27-cell search,
        if (vis > 0.03 || struck > 0.5) memb = smoothstep(0.16, 0.0, cells(q * 1.1, t)) * 0.35; // so only where they can show)
        float breathe = 0.75 + 0.25 * sin(t * 0.55 + w.x * 4.0);
        float I = ((veins * flow + memb) * vis * breathe + (veil * 0.02 + base * 0.045) * breathe) * (0.55 + 0.9 * agit);
        for (int i = 0; i < ${HITS}; i++) {
          float age = hits[i].w; if (age > 2.2) continue;
          float d = acos(clamp(dot(n, hits[i].xyz), -1.0, 1.0)) + (w.y - 0.5) * 0.04; // wobbly, not a perfect circle
          float ring = exp(-pow((d - age * 0.3) * 22.0, 2.0)) * exp(-age * 1.5);
          float lit = exp(-d * 9.0) * exp(-age * 1.2);                                 // veins near the strike light up
          float core = exp(-d * 28.0) * exp(-age * 5.0);
          I += ring * (0.12 + veins * 1.8 + memb * 1.5) + lit * (veins * 2.2 + memb) + core * 0.8;
        }
        I *= smoothstep(-0.03, 0.02, n.y);
        vec3 col = mix(vec3(0.35, 0.62, 1.0), vec3(0.62, 0.42, 1.0), smoothstep(0.35, 0.65, w.z)); // drifts between cyan and violet
        gl_FragColor = vec4(col * I + vec3(0.85, 0.9, 1.0) * I * I * 0.35, 1.0);
      }`,
  });
  const dome = new THREE.Mesh(geo, mat); dome.frustumCulled = false; dome.renderOrder = -1; scene.add(dome);

  // lightning arcs: jagged random walks along the dome surface, drawn as a bright core with two offset glows
  const MAXP = 90, arcs = [];
  const arcMat = (op) => new THREE.LineBasicMaterial({ color: 0xcfe2ff, transparent: true, opacity: op, blending: THREE.AdditiveBlending, depthWrite: false, fog: false });
  for (let i = 0; i < 5; i++) {
    const layers = [1, 0.35, 0.35].map((op, k) => {
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAXP * 2 * 3), 3));
      const l = new THREE.LineSegments(g, arcMat(op)); l.frustumCulled = false; l.visible = false; scene.add(l); return l;
    });
    arcs.push({ layers, life: 0, max: 0, seed: 0 });
  }
  let nextArc = 1.5, hitIdx = 0, ownT = 0;
  const tmp = new V3(), t1 = new V3(), t2 = new V3();
  function walk(out, start, dir, steps, jag) {
    const p = start.clone(); let d = dir.clone();
    for (let i = 0; i < steps && out.length < MAXP; i++) {
      t1.crossVectors(p, d).normalize();
      d.addScaledVector(t1, rand(-jag, jag)).addScaledVector(p, -d.dot(p)).normalize(); // stay tangent to the sphere
      const q = p.clone().addScaledVector(d, rand(0.012, 0.03)).normalize();
      if (q.y < 0.02) break;
      out.push([p.clone(), q.clone()]); p.copy(q);
      if (Math.random() < 0.08 && steps - i > 4) walk(out, p, d.clone().addScaledVector(t1, rand(-1.2, 1.2)).normalize(), (steps - i) * 0.5 | 0, jag);
    }
  }
  function spawn() {
    const a = arcs.find(x => x.life <= 0); if (!a) return;
    // most strikes land where the player is looking (as medieval-sim does), so they aren't wasted behind the camera
    let theta = rand(0, Math.PI * 2), y = Math.random() < 0.4 ? rand(0.03, 0.2) : rand(0.2, 0.9);
    if (Math.random() < 0.75) {
      camera.getWorldDirection(t2);
      theta = Math.atan2(t2.z, t2.x) + rand(-0.6, 0.6); y = clamp(Math.max(t2.y, 0) + rand(0.02, 0.4), 0.03, 0.9);
    }
    const start = new V3(Math.cos(theta) * Math.sqrt(1 - y * y), y, Math.sin(theta) * Math.sqrt(1 - y * y));
    const dir = tmp.set(rand(-1, 1), rand(-1, 1), rand(-1, 1)).addScaledVector(start, -tmp.dot(start)).normalize().clone();
    const segs = []; walk(segs, start, dir, rand(22, 50) | 0, 0.55); // curling, root-like tendrils of lightning
    t1.crossVectors(start, dir).normalize(); t2.copy(dir);
    a.layers.forEach((l, k) => {
      const off = k === 0 ? 0 : (k === 1 ? 0.35 : -0.35), arr = l.geometry.attributes.position.array;
      segs.forEach(([p, q], i) => {
        for (const [j, v] of [[0, p], [1, q]]) { const o = (i * 2 + j) * 3; arr[o] = v.x * R + t1.x * off; arr[o + 1] = v.y * R + t1.y * off + (k ? off * 0.5 : 0); arr[o + 2] = v.z * R + t1.z * off; }
      });
      l.geometry.setDrawRange(0, segs.length * 2); l.geometry.attributes.position.needsUpdate = true; l.visible = true;
    });
    a.max = a.life = rand(0.18, 0.55); a.seed = rand(0, 100);
    hits[hitIdx].set(start.x, start.y, start.z, 0); hitIdx = (hitIdx + 1) % HITS;
    skyU.flash.value = Math.max(skyU.flash.value, rand(0.4, 1));
    skyU.flashDir.value.copy(start);
    // the crackle comes from the strike's side: pan it by where it is relative to the camera
    camera.getWorldDirection(t2); const camRight = tmp.set(-t2.z, 0, t2.x).normalize();
    SFX.zap(Math.min(1, 0.6 + y), clamp(start.x * camRight.x + start.z * camRight.z, -1, 1) * 0.8);
  }
  return {
    spawn, dome,
    update(dt, time) {
      // its own clock runs faster as the weather worsens, so the veins stream and breathe faster without jumping
      const ag = Weather.agitation; mat.uniforms.agit.value = ag; ownT += dt * (0.6 + 2.2 * ag); mat.uniforms.time.value = ownT;
      for (const h of hits) h.w += dt;
      nextArc -= dt;
      if (nextArc <= 0) { // rare under a clear sky, frequent (often in bursts) in a storm
        spawn(); if (Math.random() < 0.15 + 0.45 * ag) spawn();
        nextArc = lerp(rand(4, 11), rand(0.4, 1.8), ag);
      }
      for (const a of arcs) {
        if (a.life <= 0) continue;
        a.life -= dt;
        const f = a.life > 0 ? (0.4 + 0.6 * Math.abs(Math.sin(time * 70 + a.seed))) * Math.min(1, a.life / a.max * 3) : 0;
        a.layers.forEach((l, k) => { l.material.opacity = f * (k ? 0.35 : 1); l.visible = a.life > 0; });
      }
      const fl = skyU.flash;
      fl.value = Math.max(0, fl.value - dt * 5) * (0.7 + 0.3 * Math.random());
    },
  };
})();
let rebakeEnv = () => {};
const envCubeOf = (tex, name) => unseeded(() => envCube(renderer, tex, name));
// Bare steel is only what it mirrors, and a sky all round it reads as grey paint. `mirrored` materials get a picture of the
// arena as well: dark palisade and roofs along the horizon, sunlit ground below, the same sky above.
const mirrors = new Set(); let arenaEnv = null;
const mirrored = m => { mirrors.add(m); m.envMap = arenaEnv; return m; };
// bake the sky into an environment map so every glossy surface picks up cold sky reflections
{
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene(); envScene.add(new THREE.Mesh(sky.geometry, sky.material));
  let envRT = pmrem.fromScene(envScene, 0, 0.1, 1000), arenaRT = null;
  scene.environment = envCubeOf(envRT.texture, 'sky');
  const tones = [], arenaScene = unseeded(() => {
    const S = new THREE.Scene(), tone = (geo, r, g, b) => { const m = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false, fog: false }), o = new THREE.Mesh(geo, m); tones.push([m, r, g, b]); S.add(o); return o; };
    S.add(new THREE.Mesh(sky.geometry, sky.material));
    tone(new THREE.CircleGeometry(60, 32).rotateX(-Math.PI / 2), 0.15, 0.137, 0.127).position.y = -1.3;
    tone(new THREE.CylinderGeometry(15, 15, 3.6, 40, 1, true), 0.075, 0.05, 0.034).position.y = 0.5;
    for (let i = 0; i < 15; i++) { // the houses behind it, tall and low, with gaps of sky between them
      const a = i / 15 * 6.283, h = 5 + 4.5 * Math.abs(Math.sin(i * 2.3)), o = tone(new THREE.BoxGeometry(5.2, h, 3), 0.13 + 0.1 * (i % 3), 0.1 + 0.08 * (i % 3), 0.08 + 0.055 * (i % 3));
      o.position.set(Math.sin(a) * 21, h / 2 - 1, Math.cos(a) * 21); o.rotation.y = a;
    }
    return S;
  });
  const bakeArena = () => {
    const k = (0.3 * sun.intensity + 0.3 * hemi.intensity) * (0.22 + 0.78 * Daylight.st.day);
    for (const [m, r, g, b] of tones) m.color.setRGB(r * k, g * k, b * k);
    const rt = pmrem.fromScene(arenaScene, 0, 0.1, 1000); arenaRT?.dispose(); arenaRT = rt; arenaEnv = envCubeOf(rt.texture, 'arena');
    for (const m of mirrors) m.envMap = arenaEnv;
  };
  // the reflections are a picture of the sky: when it clouds over, take a new one (a few times per change of weather),
  // or wet ground in the rain would still mirror a blue sky
  rebakeEnv = () => {
    const fl = skyU.flash.value; skyU.flash.value = 0;
    const rt = pmrem.fromScene(envScene, 0, 0.1, 1000); bakeArena(); skyU.flash.value = fl;
    scene.environment = envCubeOf(rt.texture, 'sky'); envRT.dispose(); envRT = rt;
  };
}

const hemi = new THREE.HemisphereLight(0xcfe0ff, 0x6a5a40, 0.55);
scene.add(hemi);
const sun = new THREE.DirectionalLight(0xffeccc, 2.75);
sun.position.copy(SUN_DIR).multiplyScalar(60);
sun.castShadow = true;
sun.shadow.mapSize.set(TOUCH ? 1024 : 2048, TOUCH ? 1024 : 2048);
Object.assign(sun.shadow.camera, { left: -26, right: 26, top: 26, bottom: -26, near: 1, far: 140 });
sun.shadow.radius = 2.2; sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03;
const sunShadow = LITE ? unseeded(() => new SunShadow(renderer, scene, sun, 1536)) : null;
scene.add(sun);
const coldFill = new THREE.DirectionalLight(0x9cc0ff, 1.1); // cold back light → steely rim glints
coldFill.position.set(-35, 20, -40);
scene.add(coldFill);

// ============================================================ arena
// ---- terrain: one height function shared by rendering and gameplay (feet, blood, pebbles follow it)
// Value noise (smooth, irregular) for the ground. Sums of sines made regular ridges and stripes, read as waves.
const NOISE_P = new Uint8Array(512);
{ const p = [...Array(256).keys()]; for (let i = 255; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [p[i], p[j]] = [p[j], p[i]]; } for (let i = 0; i < 512; i++) NOISE_P[i] = p[i & 255]; }
function noise2(x, y) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi, X = xi & 255, Y = yi & 255;
  const v = (a, b) => NOISE_P[NOISE_P[a] + b] / 255;
  const u = xf * xf * (3 - 2 * xf), w = yf * yf * (3 - 2 * yf);
  return lerp(lerp(v(X, Y), v(X + 1, Y), u), lerp(v(X, Y + 1), v(X + 1, Y + 1), u), w);
}
function fbm2(x, y, oct = 3) { let s = 0, a = 0.5, n = 0; for (let i = 0; i < oct; i++) { s += a * noise2(x, y); n += a; x = x * 2.03 + 17.1; y = y * 2.03 - 9.7; a *= 0.5; } return s / n; }
function groundH(x, z) {
  const r = Math.hypot(x, z);
  const h = (fbm2(x * 0.32 + 50, z * 0.32 + 50, 3) - 0.5) * 0.16; // gentle, uneven bumps and hollows
  if (r < 19.5) return h + Math.max(0, r - 15.5) ** 2 * 0.03; // earth banked up against the stockade
  const far = clamp((r - 58) / 40, 0, 1); // the town stays gentle, hills roll beyond the city wall
  return h * 3 + (fbm2(x * 0.06 + 3, z * 0.06 - 8, 2) - 0.5) * 0.5
    + far * (2.0 * Math.sin(x * 0.031 + 0.7) * Math.cos(z * 0.027 - 1.1) + 1.3 * Math.sin(x * 0.067 - z * 0.052) + 2.2);
}
// generated albedo + normal map pair from one tileable height field
function groundMaps(size, o) {
  const hc = document.createElement('canvas'); hc.width = hc.height = size;
  const g = hc.getContext('2d');
  g.fillStyle = '#808080'; g.fillRect(0, 0, size, size);
  const k = size / 512;
  const wrap = fn => { for (const ox of [-size, 0, size]) for (const oy of [-size, 0, size]) fn(ox, oy); };
  for (let i = 0; i < o.blobs; i++) {
    const x = rand(0, size), y = rand(0, size), r = rand(o.blobR[0], o.blobR[1]) * k, v = Math.random() < 0.5 ? 255 : 0, a = rand(0.08, 0.22);
    wrap((ox, oy) => {
      const gr = g.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, r);
      gr.addColorStop(0, `rgba(${v},${v},${v},${a})`); gr.addColorStop(1, `rgba(${v},${v},${v},0)`);
      g.fillStyle = gr; g.fillRect(x + ox - r, y + oy - r, r * 2, r * 2);
    });
  }
  for (let i = 0; i < (o.ripples || 0); i++) { // shallow ripples in the sand
    const y0 = rand(0, size), ph = rand(0, 6);
    g.strokeStyle = `rgba(255,255,255,${rand(0.04, 0.1)})`; g.lineWidth = rand(2, 5) * k;
    g.beginPath(); for (let x = 0; x <= size; x += 8) g.lineTo(x, y0 + Math.sin((x / size) * Math.PI * 2 * 3 + ph) * 14 * k); g.stroke();
  }
  for (let i = 0; i < o.stones; i++) {
    const x = rand(0, size), y = rand(0, size), rx = rand(1.5, 5) * k, ry = rx * rand(0.5, 1), rot = rand(0, 3), a = rand(0.5, 0.8);
    wrap((ox, oy) => {
      g.fillStyle = 'rgba(0,0,0,.35)'; g.beginPath(); g.ellipse(x + ox + 1, y + oy + 1, rx * 1.25, ry * 1.25, rot, 0, 7); g.fill();
      g.fillStyle = `rgba(255,255,255,${a})`; g.beginPath(); g.ellipse(x + ox, y + oy, rx, ry, rot, 0, 7); g.fill();
    });
  }
  const grains = o.grains * (size * size) / 262144;
  for (let i = 0; i < grains; i++) {
    const v = Math.random() < 0.5 ? 255 : 0;
    g.fillStyle = `rgba(${v},${v},${v},${rand(0.1, 0.35)})`;
    if (o.blades) g.fillRect(rand(0, size), rand(0, size), 1, rand(2, 6) * k); else g.fillRect(rand(0, size), rand(0, size), rand(1, 2), rand(1, 2));
  }
  const H = g.getImageData(0, 0, size, size).data;
  const cc = document.createElement('canvas'), nc = document.createElement('canvas');
  cc.width = cc.height = nc.width = nc.height = size;
  const cimg = cc.getContext('2d').createImageData(size, size), nimg = nc.getContext('2d').createImageData(size, size);
  const h = (x, y) => H[((((y % size) + size) % size) * size + (((x % size) + size) % size)) * 4] / 255;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = (y * size + x) * 4, t = clamp((h(x, y) - 0.5) * o.contrast + 0.5, 0, 1), n = Math.random() * 0.06 - 0.03;
    for (let c = 0; c < 3; c++) cimg.data[i + c] = clamp(lerp(o.dark[c], o.light[c], t) * (1 + n), 0, 255);
    cimg.data[i + 3] = 255;
    let nx = -(h(x + 1, y) - h(x - 1, y)) * o.strength, ny = (h(x, y + 1) - h(x, y - 1)) * o.strength, nz = 1;
    const l = Math.hypot(nx, ny, nz); nx /= l; ny /= l; nz /= l;
    nimg.data[i] = (nx * 0.5 + 0.5) * 255; nimg.data[i + 1] = (ny * 0.5 + 0.5) * 255; nimg.data[i + 2] = (nz * 0.5 + 0.5) * 255; nimg.data[i + 3] = 255;
  }
  cc.getContext('2d').putImageData(cimg, 0, 0); nc.getContext('2d').putImageData(nimg, 0, 0);
  const mk = (c, srgb) => {
    const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(o.repeat, o.repeat); t.anisotropy = 8;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t;
  };
  return { map: mk(cc, true), normalMap: mk(nc, false) };
}
// displace a flat ring onto the terrain and bake large-scale colour variation into vertex colours
function terrainMesh(geo, maps, tint) {
  geo.rotateX(-Math.PI / 2);
  const p = geo.attributes.position, col = new Float32Array(p.count * 3);
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), z = p.getZ(i);
    p.setY(i, groundH(x, z));
    const c = tint(x, z);
    col[i * 3] = c[0]; col[i * 3 + 1] = c[1]; col[i * 3 + 2] = c[2];
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.computeVertexNormals();
  const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map: maps.map, normalMap: maps.normalMap, normalScale: new THREE.Vector2(1.2, 1.2), vertexColors: true, roughness: 0.95 }));
  m.receiveShadow = true; scene.add(m); return m;
}
// large-scale variation across the ground (irregular patches, no stripes): roughly 0..1
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const macro = (x, z, s) => clamp((fbm2(x * 0.2 * s + 7.3, z * 0.2 * s - 3.1, 3) - 0.5) * 2.1 + 0.5, 0, 1);
// The arena floor: grey-brown packed earth, not yellow sand. Over it lie patches of grey gravel, worn tracks (a ring
// trodden round the middle by fighters circling each other, and a path in from the gate), and soggy, mossy green patches
// where grass still clings on, mostly out of the way near the stockade. One function, so the grass tufts can find them.
function arenaPatches(x, z) {
  const r = Math.hypot(x, z), a = Math.atan2(x, z);
  const gravel = clamp((macro(x * 0.9 + 31, z * 0.9 - 7, 1.1) - 0.6) * 3.2, 0, 1);
  const green = clamp((macro(x * 0.55 - 19, z * 0.55 + 23, 0.9) - 0.6) * 3.4, 0, 1) * clamp((r - 6) / 6, 0, 1);
  const ring = Math.exp(-((r - 10.5 + 0.7 * Math.sin(a * 3 + 1) + 0.4 * Math.sin(a * 7)) ** 2) / 1.6);
  const path = z < 0 ? Math.exp(-((x + 0.9 * Math.sin(z * 0.35)) ** 2) / 1.2) * clamp((-z - 2) / 4, 0, 1) : 0;
  return { gravel, green: green * (1 - Math.max(ring, path)), track: Math.max(ring, path) };
}
const sandMaps = groundMaps(1024, { blobs: 260, blobR: [6, 46], ripples: 0, stones: 160, grains: 9000, strength: 3.2, contrast: 1.45, dark: [80, 66, 52], light: [166, 144, 118], repeat: 7 });
const sandFloor = terrainMesh(new THREE.RingGeometry(0.001, 19.4, 150, 56), sandMaps, (x, z) => {
  const m = macro(x, z, 1), r = Math.hypot(x, z), P0 = arenaPatches(x, z);
  const mud = clamp((macro(x * 1.7 + 11, z * 1.7 - 4, 1.3) - 0.58) * 3.2, 0, 1) * 0.45;  // churned, darker mud
  const grime = clamp((r - 12.5) / 4, 0, 1) * 0.2 + smoothstep(16.6, 18.3, r) * 0.22;      // trodden filth and mud along the wall (the same dirt that creeps up it)
  const v = (0.76 + m * 0.26) * (1 - mud - grime) * (1 - P0.track * 0.22);               // tracks: packed down, darker
  let c = [v * 0.98, v * 0.95, v * 0.9];                                                 // grey-brown earth
  const gr = P0.gravel * 0.75; c = c.map((k, i) => lerp(k, v * [0.92, 0.92, 0.93][i] * 1.08, gr)); // grey gravel
  const gn = P0.green * 0.85; c = c.map((k, i) => lerp(k, v * [0.50, 0.72, 0.30][i], gn));       // muddy green
  return c;
});
sandFloor.material.envMapIntensity = 0.45; // dull earth: the cold sky shouldn't sheen across it
// Wet ground (rain): wetness isn't even. Two octaves of world-space noise make a wetness mask; as the ground soaks, the
// hollows go first (dark and glossy, almost like standing water) while bumps stay damp and matte, and the wet area
// grows the longer it rains. `uWet` is the weather's soak level (0 dry .. 1 soaked).
const groundWet = { value: 0 };
// Contact shadows (ambient occlusion where a body stands on the ground): the open sky reaches the earth less close to a
// boot, a claw or a belly. Worked out in the ground's shader from where the fighters are, so it needs no extra pass, and
// it holds in the shade and at night, when the sun's own shadow is gone. Each entry is x, z, radius, strength.
const CONTACTS = TOUCH || LITE ? 5 : 15, contacts = Array.from({ length: CONTACTS }, () => new THREE.Vector4(0, 0, 1, 0));
function wetGround(mat, scale = 1, persist = 0, arena = false) {
  mat.customProgramCacheKey = () => 'ground' + scale + persist + arena; // each ground has its own constants
  mat.onBeforeCompile = sh => {
    sh.uniforms.uContact = { value: contacts };
    sh.uniforms.uWet = groundWet; sh.uniforms.uNoiseW = { value: noiseTex };
    sh.vertexShader = 'varying vec3 vWetPos;\n' + sh.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\n  vWetPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    sh.fragmentShader = `uniform float uWet; uniform sampler2D uNoiseW; varying vec3 vWetPos; uniform vec4 uContact[${CONTACTS}];\n` + sh.fragmentShader
      .replace('#include <color_fragment>', `#include <color_fragment>
        float wn = texture2D(uNoiseW, vWetPos.xz * ${(0.0016 * scale).toFixed(5)}).g * 0.62 + texture2D(uNoiseW, vWetPos.xz * ${(0.0062 * scale).toFixed(5)} + 0.37).g * 0.38;
        float wetM = smoothstep(0.74 - 0.36 * uWet, 0.86 - 0.34 * uWet, wn) * smoothstep(0.02, 0.25, uWet);
        wetM = max(wetM, smoothstep(0.8, 0.88, wn) * ${persist.toFixed(2)});  // the deepest hollows never quite dry out
        // procedural colour: broad drifts of warm ochre and cool clay, with finer mottling inside them, so it never reads flat
        float hueN = texture2D(uNoiseW, vWetPos.xz * 0.0011 + 0.61).g, mott = texture2D(uNoiseW, vWetPos.xz * 0.0137 + 0.2).g;
        diffuseColor.rgb *= mix(vec3(0.88, 0.95, 1.05), vec3(1.12, 1.0, 0.86), smoothstep(0.25, 0.75, hueN * 0.7 + mott * 0.3)) * (0.9 + 0.2 * mott);
        diffuseColor.rgb *= 1.0 - 0.14 * uWet - 0.3 * wetM;
        ${arena ? `float ao = 1.0;
        for (int i = 0; i < ${CONTACTS}; i++) { vec2 q = (vWetPos.xz - uContact[i].xy) / uContact[i].z; ao *= 1.0 - uContact[i].w * exp(-dot(q, q) * 2.2); }
        diffuseColor.rgb *= mix(vec3(0.10, 0.09, 0.13), vec3(1.0), ao);` : ''}`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        normal = normalize(mix(normal, normalize(vNormal), wetM * 0.85)); // standing water lies flat over the pebbles`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(roughnessFactor * (1.0 - 0.12 * uWet), 0.14, wetM);`);
  };
}
wetGround(sandFloor.material, 1, 0.8, true);
const grassMaps = groundMaps(512, { blobs: 220, blobR: [6, 50], stones: 30, grains: 22000, blades: true, strength: 2.4, contrast: 1.4, dark: [38, 54, 24], light: [98, 122, 58], repeat: 70 });
const grassFloor = terrainMesh(new THREE.RingGeometry(19.0, 260, 120, 60), grassMaps, (x, z) => {
  const m = macro(x, z, 0.35), d = macro(x + 40, z - 17, 0.9), r = Math.hypot(x, z);
  const worn = Math.exp(-((r - 22) ** 2) / 8) * 0.5 + (Math.abs(x) < 4 && z < -18 ? 0.5 : 0); // trampled ring + road edge
  const dry = clamp(d * 0.6 + worn, 0, 1), b = 0.85 + m * 0.3;
  return [lerp(0.8, 1.25, dry) * b, lerp(1, 0.92, dry) * b, 0.83 * b];
});
wetGround(grassFloor.material, 0.6);
// loose pebbles on the sand
{
  const n = TOUCH ? 90 : 170, peb = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(1, 0), std(0xffffff, 0.75, 0, { envMapIntensity: 0.5 }), n);
  const d = new THREE.Object3D(), c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    const a = rand(0, 6.28), r = Math.sqrt(Math.random()) * 17.8, x = Math.sin(a) * r, z = Math.cos(a) * r, s = rand(0.03, 0.085);
    d.position.set(x, groundH(x, z) + s * 0.1, z); d.rotation.set(rand(0, 3), rand(0, 3), rand(0, 3)); d.scale.set(s, s * rand(0.4, 0.7), s * rand(0.7, 1.1));
    d.updateMatrix(); peb.setMatrixAt(i, d.matrix);
    const v = rand(0.28, 0.5); peb.setColorAt(i, c.setRGB(v * 0.95, v * 0.85, v * 0.7));
  }
  peb.receiveShadow = true; scene.add(peb); // too small to need a shadow of their own
}
// grass tufts around the outside of the stockade: each tuft is a clump of thin, curved, tapering blades (dark at the
// root, sun-bleached at the tip) that sway in the wind. The sway is done in the vertex shader, so it costs nothing on
// the CPU; the tufts skip the depth pre-pass, since the pre-pass would draw them unswayed.
const grassWind = { value: 0 };
{
  const BLADES = 7, SEG = 2, pos = [], col = [], nor = [], idx = [];
  for (let b = 0; b < BLADES; b++) {
    const th = rand(0, 6.28), lean = rand(0.25, 0.9), h = rand(0.22, 0.58), w = rand(0.018, 0.03);
    const r0 = rand(0, 0.07), ox = Math.cos(th) * r0, oz = Math.sin(th) * r0;
    const dx = Math.cos(th), dz = Math.sin(th), px = -dz, pz = dx; // lean direction, and across the blade
    const tipTone = rand(0.85, 1.15), dry = Math.random() < 0.25;
    const base = pos.length / 3;
    for (let s = 0; s <= SEG; s++) {
      const t = s / SEG, y = h * t * (1 - 0.18 * t * lean), out = lean * h * t * t * 0.8, ww = w * (1 - t) + 0.002;
      for (const side of [-1, 1]) {
        pos.push(ox + dx * out + px * ww * side, y, oz + dz * out + pz * ww * side);
        const k = (0.35 + 0.65 * t) * tipTone; // dark at the root, light at the tip
        col.push(k * (dry ? 1.25 : 1), k * (dry ? 1.1 : 1), k * (dry ? 0.7 : 1));
        const n = new V3(dx * 0.35, 1, dz * 0.35).normalize(); // lit like the ground it grows from, not like a card
        nor.push(n.x, n.y, n.z);
      }
      if (s < SEG) { const a = base + s * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.setIndex(idx);
  const mat = std(0xffffff, 0.88, 0, { vertexColors: true, side: THREE.DoubleSide, envMapIntensity: 0.35 });
  mat.userData.noPrepass = true;
  mat.onBeforeCompile = sh => {
    sh.uniforms.uWind = grassWind; sh.uniforms.uContact = { value: contacts };
    sh.vertexShader = `uniform float uWind; uniform vec4 uContact[${CONTACTS}];\n` + sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
      vec4 gw = instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
      float gust = 0.6 + 0.4 * sin(uWind * 0.37 + gw.x * 0.05 + gw.z * 0.04);
      float sway = (sin(uWind * 1.9 + gw.x * 0.45 + gw.z * 0.31) * 0.6 + sin(uWind * 3.7 + gw.z * 0.8) * 0.25) * gust;
      float bend = transformed.y * transformed.y * 0.9;
      transformed.x += sway * bend; transformed.z += sway * bend * 0.5; transformed.y -= abs(sway) * bend * 0.15;
      for (int i = 0; i < 5; i++) { // whoever walks through parts the grass
        vec2 q = gw.xz - uContact[i].xy; float qd = length(q), push = uContact[i].w * (1.0 - smoothstep(0.2, 1.1, qd));
        vec3 away = vec3(q.x, 0.0, q.y) / max(qd, 0.05) * mat3(instanceMatrix) / max(dot(instanceMatrix[0], instanceMatrix[0]), 0.01);
        transformed.xz += away.xz * push * transformed.y * 0.9; transformed.y *= 1.0 - 0.45 * push; }`);
  };
  const n = TOUCH ? 450 : 900, tuft = new THREE.InstancedMesh(geo, mat, n);
  const d = new THREE.Object3D(), c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    // thicker against the stockade, thinning out into the town
    const a = rand(0, 6.28), r = 19.6 + Math.pow(Math.random(), 1.8) * 24, x = Math.sin(a) * r, z = Math.cos(a) * r, s = rand(0.7, 1.5);
    d.position.set(x, groundH(x, z) - 0.01, z); d.rotation.set(rand(-0.08, 0.08), rand(0, 6.28), rand(-0.08, 0.08)); d.scale.set(s, s * rand(0.8, 1.2), s);
    d.updateMatrix(); tuft.setMatrixAt(i, d.matrix); tuft.setColorAt(i, c.setHSL(rand(0.2, 0.29), rand(0.42, 0.6), rand(0.2, 0.3)));
  }
  tuft.receiveShadow = true; scene.add(tuft);
  // sparse, short, darker tufts in the muddy green patches on the arena floor
  const spots = [];
  for (let i = 0; i < 6000 && spots.length < (TOUCH ? 90 : 170); i++) {
    const a = rand(0, 6.28), r = Math.sqrt(Math.random()) * 17.6, x = Math.sin(a) * r, z = Math.cos(a) * r;
    if (Math.random() < arenaPatches(x, z).green * 0.9) spots.push([x, z]);
  }
  const inner = new THREE.InstancedMesh(geo, mat, spots.length);
  spots.forEach(([x, z], i) => {
    const s = rand(0.35, 0.75);
    d.position.set(x, groundH(x, z) - 0.005, z); d.rotation.set(0, rand(0, 6.28), 0); d.scale.set(s, s * rand(0.6, 1), s);
    d.updateMatrix(); inner.setMatrixAt(i, d.matrix); inner.setColorAt(i, c.setHSL(rand(0.2, 0.28), rand(0.45, 0.65), rand(0.17, 0.26)));
  });
  inner.receiveShadow = true; scene.add(inner);
}

// ---- weathering: soot streaks from the top, damp creeping up from the bottom, blotches and grit
function weather(g, s, o = {}) {
  const tint = o.tint || '22,16,10';
  for (let i = 0; i < (o.streaks ?? 30); i++) {
    const x = rand(0, s), w = rand(2, 9), l = rand(s * 0.1, s * (o.streakLen ?? 0.6));
    const gr = g.createLinearGradient(0, 0, 0, l);
    gr.addColorStop(0, `rgba(${tint},${rand(0.06, o.streakA ?? 0.22)})`); gr.addColorStop(1, `rgba(${tint},0)`);
    g.fillStyle = gr; g.fillRect(x, 0, w, l);
  }
  if (o.damp !== 0) {
    const b = g.createLinearGradient(0, s * (1 - (o.damp ?? 0.3)), 0, s);
    b.addColorStop(0, `rgba(${tint},0)`); b.addColorStop(1, `rgba(${tint},${o.dampA ?? 0.4})`);
    g.fillStyle = b; g.fillRect(0, 0, s, s);
  }
  for (let i = 0; i < (o.blotches ?? 20); i++) {
    const x = rand(0, s), y = rand(0, s), r = rand(6, 30) * s / 256;
    const c = Math.random() < (o.moss ?? 0) ? '48,58,24' : Math.random() < 0.5 ? tint : '70,52,30';
    const gr = g.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, `rgba(${c},${rand(0.1, 0.3)})`); gr.addColorStop(1, `rgba(${c},0)`);
    g.fillStyle = gr; g.fillRect(x - r, y - r, r * 2, r * 2);
  }
  for (let i = 0; i < (o.grit ?? 2500) * s * s / 65536; i++) {
    g.fillStyle = `rgba(${Math.random() < 0.6 ? '0,0,0' : '255,240,220'},${rand(0.03, 0.12)})`;
    g.fillRect(rand(0, s), rand(0, s), rand(1, 2.5), rand(1, 2.5));
  }
}
// a canvas colour map that doubles as its own bump map — dark seams and cracks read as recessed
// the faint, cold specular tint that stone, slate and wet surfaces glint with in the sun
const COLD_SPEC = new THREE.Color(0xbcd2ff);
const STONE_SPEC = new THREE.Color(0xdfe5ec); // only a hint of cold in dry stone's sheen; a blue cast reads as plastic
function surfMat(tex, rough = 0.92, bump = 2, metal = 0, extra = {}) {
  return std(0xffffff, rough, metal, { map: tex, bumpMap: tex, bumpScale: bump, ...extra });
}

const woodTex = canvasTex(256, (g, s) => {
  g.fillStyle = '#3a2a1c'; g.fillRect(0, 0, s, s);
  for (let i = 0; i < 420; i++) {
    const x = Math.random() * s;
    g.strokeStyle = Math.random() < 0.6 ? `rgba(12,7,3,${rand(.1, .35)})` : `rgba(120,112,98,${rand(.04, .16)})`; // dark grain, sun-silvered grain
    g.lineWidth = rand(0.5, 3);
    g.beginPath(); g.moveTo(x, 0); g.bezierCurveTo(x + rand(-6, 6), s * 0.33, x + rand(-6, 6), s * 0.66, x + rand(-4, 4), s); g.stroke();
  }
  for (let i = 0; i < 10; i++) { // knots
    const x = Math.random() * s, y = Math.random() * s;
    g.fillStyle = 'rgba(14,8,3,.6)'; g.beginPath(); g.ellipse(x, y, rand(3, 6), rand(6, 12), 0, 0, 7); g.fill();
  }
  for (let i = 0; i < 14; i++) { const x = rand(0, s), y = rand(0, s); g.fillStyle = 'rgba(5,3,1,.7)'; g.fillRect(x, y, 1.5, rand(15, 60)); } // splits
  weather(g, s, { streaks: 14, damp: 0.35, dampA: 0.5, blotches: 14, moss: 0.3, grit: 1500 });
});
const logMat = surfMat(woodTex, 0.95, 2.5, 0, { color: new THREE.Color(1.45, 1.3, 1.12) }); // over 1: brighter than its texture
// Where a wall meets the ground (the palisade, stone, plank walls): environmental blending instead of a hard seam. In
// the material's own shader, the arena's earth creeps up the bottom of the wall with a ragged, noisy edge (mud
// splashed and trodden against it), the surface turns matte there, and the normals bend toward the ground's normal, so
// the base of the wall takes the light like the floor does and the lighting break between them disappears. Real-time,
// so it works with the moving sun and costs a couple of texture reads.
// `matte` takes the glancing-angle shine (the Fresnel reflection) off a surface that should look dry and rough: old stone.
function groundBlend(mat, base = 0.12, height = 0.85, matte = false) {
  mat.onBeforeCompile = sh => {
    sh.uniforms.uGbNoise = { value: noiseTex };
    sh.vertexShader = 'varying vec3 vGbPos;\n' + sh.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
      #ifdef USE_INSTANCING
        vGbPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
      #else
        vGbPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
      #endif`);
    sh.fragmentShader = 'uniform sampler2D uGbNoise; varying vec3 vGbPos;\n' + sh.fragmentShader
      .replace('#include <color_fragment>', `#include <color_fragment>
        float gbJ = texture2D(uGbNoise, vGbPos.xz * 0.9 + vGbPos.y * 0.15).g * 0.6 + texture2D(uGbNoise, vGbPos.xz * 3.1).g * 0.4;
        float gb = 1.0 - smoothstep(0.0, 1.0, (vGbPos.y - ${base.toFixed(2)}) / ${height.toFixed(2)} + (gbJ - 0.5) * 0.7);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.075, 0.06, 0.045) * (0.75 + 0.5 * gbJ), gb * 0.85); // dark, wet mud`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(${matte ? 'max(roughnessFactor, 0.8)' : 'roughnessFactor'}, 1.0, gb);`)
      .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>${matte ? '\n        material.specularColor *= 0.35; material.specularF90 = 0.08;' : ''}`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        normal = normalize(mix(normal, normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz), gb * 0.22));`);
  };
  mat.customProgramCacheKey = () => 'gb' + base + height + matte;
  return mat;
}
groundBlend(logMat);
const darkWood = surfMat(woodTex, 0.93, 2.5, 0, { color: 0x8a7a6a });
const darkWoodI = darkWood.clone(); // the same wood for the instanced beams: a material shared by instanced and plain meshes makes three.js re-pick its shader on every switch

// rough, pitted rust for every bit of old iron
const rustTex = canvasTex(128, (g, s) => {
  g.fillStyle = '#3a2216'; g.fillRect(0, 0, s, s);
  const cols = ['122,58,26', '92,44,20', '140,80,36', '38,26,20', '90,70,56', '60,30,16'];
  for (let i = 0; i < 500; i++) {
    const x = rand(0, s), y = rand(0, s), r = rand(1, 9);
    const gr = g.createRadialGradient(x, y, 0, x, y, r), c = cols[(Math.random() * cols.length) | 0];
    gr.addColorStop(0, `rgba(${c},${rand(0.3, 0.8)})`); gr.addColorStop(1, `rgba(${c},0)`);
    g.fillStyle = gr; g.fillRect(x - r, y - r, r * 2, r * 2);
  }
  for (let i = 0; i < 900; i++) { g.fillStyle = `rgba(10,6,4,${rand(.2, .6)})`; g.fillRect(rand(0, s), rand(0, s), rand(0.8, 2), rand(0.8, 2)); } // pits
});
const rustM = surfMat(rustTex, 0.88, 3, 0.3);

// ---- texture-set helpers: a height field becomes a normal map; a grey canvas becomes a roughness map
function heightToNormal(H, size, strength) {
  const nc = document.createElement('canvas'); nc.width = nc.height = size;
  const img = nc.getContext('2d').createImageData(size, size), d = img.data;
  const h = (x, y) => H[((((y % size) + size) % size) * size + (((x % size) + size) % size)) * 4] / 255;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let nx = -(h(x + 1, y) - h(x - 1, y)) * strength, ny = (h(x, y + 1) - h(x, y - 1)) * strength, nz = 1;
    const l = Math.hypot(nx, ny, nz), i = (y * size + x) * 4;
    d[i] = (nx / l * 0.5 + 0.5) * 255; d[i + 1] = (ny / l * 0.5 + 0.5) * 255; d[i + 2] = (nz / l * 0.5 + 0.5) * 255; d[i + 3] = 255;
  }
  nc.getContext('2d').putImageData(img, 0, 0); return nc;
}
function dataTex(canvas, like) {
  const t = new THREE.CanvasTexture(canvas); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
  if (like) t.repeat.copy(like.repeat); return t;
}
// For a tiled colour texture (roof tiles): luminance stands in for height, dark gaps are matte,
// the faces of the tiles get a varied, slightly glossy finish.
function deriveMaps(tex, faceRough, strength = 6) {
  const src = tex.image, size = src.width, C = src.getContext('2d').getImageData(0, 0, size, size).data;
  const hc = document.createElement('canvas'), rc = document.createElement('canvas'); hc.width = hc.height = rc.width = rc.height = size;
  const hi = hc.getContext('2d').createImageData(size, size), ri = rc.getContext('2d').createImageData(size, size);
  for (let i = 0; i < C.length; i += 4) {
    const lum = (C[i] * 0.3 + C[i + 1] * 0.59 + C[i + 2] * 0.11) / 255;
    hi.data[i] = hi.data[i + 1] = hi.data[i + 2] = Math.min(255, lum * 600); hi.data[i + 3] = 255;
    const r = lum < 0.07 ? 0.97 : clamp(faceRough + (0.2 - lum) * 0.9 + (Math.random() - 0.5) * 0.1 + (C[i + 1] > C[i] + 4 ? 0.25 : 0), 0.15, 1);
    ri.data[i] = ri.data[i + 1] = ri.data[i + 2] = r * 255; ri.data[i + 3] = 255;
  }
  hc.getContext('2d').putImageData(hi, 0, 0); rc.getContext('2d').putImageData(ri, 0, 0);
  const g = hc.getContext('2d'); g.filter = 'blur(1px)'; g.drawImage(hc, 0, 0); g.filter = 'none';
  return { normalMap: dataTex(heightToNormal(g.getImageData(0, 0, size, size).data, size, strength), tex), roughnessMap: dataTex(rc, tex) };
}

// dark, mossy, soot-streaked masonry — shared by the arena wall and the town.
// Built as a matched set: colour, a height field (→ normal map: sunken mortar, bevelled block edges, chips)
// and a roughness map (dead-matte mortar, each block its own sheen, slick wet streaks, matte moss).
const stoneMaps = (() => {
  const s = 512, rows = 8, rh = s / rows;
  const mk = () => { const c = document.createElement('canvas'); c.width = c.height = s; return [c, c.getContext('2d')]; };
  const [cc, g] = mk(), [hc, hg] = mk(), [rc, rg] = mk();
  g.fillStyle = '#24211d'; g.fillRect(0, 0, s, s);
  hg.fillStyle = 'rgb(30,30,30)'; hg.fillRect(0, 0, s, s);
  rg.fillStyle = 'rgb(248,248,248)'; rg.fillRect(0, 0, s, s);
  for (let r = 0; r < rows; r++) {
    const ws = []; let tot = 0; while (tot < s - 40) { const w = rand(48, 92); ws.push(w); tot += w; }
    const k = s / tot, off = rand(0, s); let x = 0;
    for (const w0 of ws) {
      const w = w0 * k, y = r * rh;
      const v = rand(50, 82) | 0, warm = rand(0, 10) | 0, hv = rand(160, 215) | 0, rv = rand(0.42, 0.78);
      for (const ox of [0, -s]) {
        const X = ((x + off) % s) + ox;
        g.fillStyle = `rgb(${v + warm + 4},${v},${v - 10 - warm})`; g.fillRect(X + 3, y + 3, w - 5, rh - 5);
        const gr = g.createLinearGradient(0, y, 0, y + rh); gr.addColorStop(0, 'rgba(255,245,230,.08)'); gr.addColorStop(1, 'rgba(0,0,0,.28)');
        g.fillStyle = gr; g.fillRect(X + 3, y + 3, w - 5, rh - 5);
        // height: a raised face with softened, bevelled arrises
        hg.fillStyle = `rgb(${hv * 0.7 | 0},${hv * 0.7 | 0},${hv * 0.7 | 0})`; hg.fillRect(X + 3, y + 3, w - 5, rh - 5);
        hg.fillStyle = `rgb(${hv},${hv},${hv})`; hg.fillRect(X + 7, y + 7, w - 13, rh - 13);
        rg.fillStyle = `rgb(${rv * 255 | 0},${rv * 255 | 0},${rv * 255 | 0})`; rg.fillRect(X + 3, y + 3, w - 5, rh - 5);
        for (let c = 0; c < 4; c++) { // chipped edges: dark in colour, sunken in height, rough
          const cx = X + rand(6, w - 6), cy = y + (Math.random() < 0.5 ? rand(3, 8) : rh - rand(3, 8)), cr = rand(2, 6);
          g.fillStyle = 'rgba(20,18,15,.45)'; g.beginPath(); g.arc(cx, cy, cr, 0, 7); g.fill();
          hg.fillStyle = 'rgba(40,40,40,.85)'; hg.beginPath(); hg.arc(cx, cy, cr, 0, 7); hg.fill();
          rg.fillStyle = 'rgba(240,240,240,.9)'; rg.beginPath(); rg.arc(cx, cy, cr, 0, 7); rg.fill();
        }
        for (let c = 0; c < 18; c++) { // pitting and tool marks on the faces
          const px = X + rand(6, w - 6), py = y + rand(6, rh - 6), pr = rand(0.8, 2.5), dv = rand(-35, 25);
          hg.fillStyle = `rgba(${dv < 0 ? '0,0,0' : '255,255,255'},${Math.abs(dv) / 100})`; hg.beginPath(); hg.arc(px, py, pr, 0, 7); hg.fill();
        }
      }
      x += w;
    }
  }
  weather(g, s, { streaks: 34, streakA: 0.3, damp: 0.4, dampA: 0.45, blotches: 46, moss: 0.55, grit: 3000 });
  hg.filter = 'blur(1.2px)'; hg.drawImage(hc, 0, 0); hg.filter = 'none';
  // roughness follows the weathering: dark, wet streaks are slick, moss and grime are matte
  const C = g.getImageData(0, 0, s, s).data, R = rg.getImageData(0, 0, s, s), Hd = hg.getImageData(0, 0, s, s).data;
  for (let i = 0; i < C.length; i += 4) {
    if (Hd[i] < 60) continue; // mortar stays dead matte
    const lum = (C[i] * 0.3 + C[i + 1] * 0.59 + C[i + 2] * 0.11) / 255, moss = C[i + 1] > C[i] + 3 ? 0.3 : 0;
    const r = clamp(R.data[i] / 255 - (0.26 - lum) * 1.4 + moss + (Math.random() - 0.5) * 0.08, 0.34, 1) * 255; // damp, not glassy
    R.data[i] = R.data[i + 1] = R.data[i + 2] = r;
  }
  rg.putImageData(R, 0, 0);
  const map = dataTex(cc); map.colorSpace = THREE.SRGBColorSpace;
  return { map, normalMap: dataTex(heightToNormal(Hd, s, 7)), roughnessMap: dataTex(rc) };
})();
// (MeshStandard, not Physical: stone and roofs cover much of the screen, and the physical shader's specular tint was
// barely visible after the reflection pass; dimmer reflections stand in for the lower specular intensity)
const stoneM = std(0xffffff, 1, 0, { ...stoneMaps, color: new THREE.Color(1.5, 1.42, 1.32), normalScale: new THREE.Vector2(1.3, 1.3), envMapIntensity: 0.32 });
stoneM.userData.world = 3.5;
groundBlend(stoneM, 0.1, 0.7, true);

// worn steel: brushed grain, fine bright scratches, dull smudges and pits — a roughness texture so reflections
// on the hero's armour break up across the surface instead of sliding over it like a mirror
const metalRough = (() => {
  const s = 256, c = document.createElement('canvas'); c.width = c.height = s; const g = c.getContext('2d');
  g.fillStyle = 'rgb(115,115,115)'; g.fillRect(0, 0, s, s);
  for (let i = 0; i < 260; i++) { const y = rand(0, s), v = Math.random() < 0.5 ? '0,0,0' : '255,255,255'; g.fillStyle = `rgba(${v},${rand(0.03, 0.09)})`; g.fillRect(0, y, s, rand(0.5, 1.5)); } // brushing
  for (let i = 0; i < 40; i++) { // smudges and handling marks: rougher
    const x = rand(0, s), y = rand(0, s), r = rand(8, 34), gr = g.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, `rgba(255,255,255,${rand(0.1, 0.3)})`); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(x - r, y - r, r * 2, r * 2);
  }
  for (let i = 0; i < 90; i++) { // scratches: burnished, so smoother
    g.strokeStyle = `rgba(0,0,0,${rand(0.25, 0.6)})`; g.lineWidth = rand(0.5, 1.2);
    const x = rand(0, s), y = rand(0, s), a = rand(0, Math.PI), l = rand(10, 60);
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke();
  }
  for (let i = 0; i < 500; i++) { g.fillStyle = `rgba(255,255,255,${rand(0.2, 0.5)})`; g.fillRect(rand(0, s), rand(0, s), rand(1, 2.2), rand(1, 2.2)); } // pits
  return dataTex(c);
})();

// ---- a used arena floor: puddles in the hollows, old stains, arrows stuck in the sand and the palisade, straw
{
  const blot = (col, n, soft) => { // irregular, soft-edged splotch with alpha
    const s = 256, c = document.createElement('canvas'); c.width = c.height = s; const g = c.getContext('2d');
    for (let i = 0; i < n; i++) {
      const a = rand(0, 6.28), d = Math.pow(Math.random(), 0.7) * s * 0.3, x = s / 2 + Math.cos(a) * d, y = s / 2 + Math.sin(a) * d, r = rand(10, 46) * (1 - d / (s * 0.5));
      const gr = g.createRadialGradient(x, y, 0, x, y, r); gr.addColorStop(0, `rgba(${col},${rand(0.25, 0.55)})`); gr.addColorStop(soft, `rgba(${col},${rand(0.1, 0.3)})`); gr.addColorStop(1, `rgba(${col},0)`);
      g.fillStyle = gr; g.fillRect(x - r, y - r, r * 2, r * 2);
    }
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
  };
  const drape = (x, z, R, lift) => { // a ground-hugging disc
    const geo = new THREE.RingGeometry(0, R, 40, 8); geo.rotateX(-Math.PI / 2);
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) p.setY(i, groundH(x + p.getX(i), z + p.getZ(i)) + lift);
    geo.computeVertexNormals(); return geo;
  };
  const layers = new Map(); // stains sharing a texture are merged into a single mesh
  const decal = (geo, tex, rough, x, z, order) => {
    const uv = geo.attributes.uv, q = rand(0, 6.28), cs = Math.cos(q), sn = Math.sin(q); // spin the stain, not the draped disc
    for (let i = 0; i < uv.count; i++) { const u = uv.getX(i) - 0.5, v = uv.getY(i) - 0.5; uv.setXY(i, 0.5 + u * cs - v * sn, 0.5 + u * sn + v * cs); }
    geo.translate(x, 0, z);
    if (!layers.has(tex)) layers.set(tex, { rough, order, geos: [] });
    layers.get(tex).geos.push(geo);
  };
  const flushDecals = () => {
    for (const [tex, { rough, order, geos }] of layers) {
      const m = new THREE.Mesh(mergeGeometries(geos), std(0xffffff, rough, 0, { map: tex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1 - order, polygonOffsetUnits: -1 }));
      m.receiveShadow = true; m.renderOrder = order; scene.add(m);
    }
  };
  // (the old fixed puddles are gone: standing water now comes from the same patchy wetness as the rain, see wetGround,
  // with a few deep hollows that never quite dry out)
  const mudTex = blot('38,30,20', 30, 0.5), oldBlood = blot('48,12,8', 26, 0.35);
  for (let i = 0; i < 9; i++) { const a = rand(0, 6.28), r = rand(2, 15), x = Math.sin(a) * r, z = Math.cos(a) * r; decal(drape(x, z, rand(1.2, 2.6), 0.005), mudTex, 0.85, x, z, 0); }
  for (let i = 0; i < 10; i++) { const a = rand(0, 6.28), r = rand(1, 14), x = Math.sin(a) * r, z = Math.cos(a) * r; decal(drape(x, z, rand(0.4, 1.0), 0.007), oldBlood, 0.6, x, z, 2); }
  flushDecals();

  // arrows from earlier bouts: stuck in the sand, lying broken, and buried in the palisade logs
  const arrows = new THREE.Group();
  const shaftM = surfMat(woodTex, 0.85, 1, 0, { color: 0xc0a888 }), fletchM = std(0x9a9284, 0.95, 0, { side: THREE.DoubleSide });
  const shaftG = new THREE.CylinderGeometry(0.0055, 0.0055, 1, 5), headG = new THREE.ConeGeometry(0.011, 0.055, 4), vaneG = new THREE.PlaneGeometry(0.022, 0.12);
  function arrow(tip, dir, len = 0.72, fletched = true, head = true) {
    const g = new THREE.Group(); g.position.copy(tip); g.quaternion.setFromUnitVectors(UP, dir.clone().normalize()); arrows.add(g);
    mesh(shaftG, shaftM, g, [0, -len / 2 - 0.045, 0], [0, 0, 0], [1, len - 0.09, 1]);
    if (head) mesh(headG, rustM, g, [0, -0.0275, 0]);
    if (fletched) for (let k = 0; k < 3; k++) { const q = k * 2.094; mesh(vaneG, fletchM, g, [Math.sin(q) * 0.012, -len + 0.09, Math.cos(q) * 0.012], [0, q, 0]); }
  }
  const STONE = [[0.85, 1.8], [-1.8, -0.85]];
  for (let i = 0; i < 16; i++) { // stuck in the sand, tails up
    const a = rand(0, 6.28), r = Math.sqrt(Math.random()) * 16, x = Math.sin(a) * r, z = Math.cos(a) * r;
    const dir = new V3(rand(-0.7, 0.7), -1, rand(-0.7, 0.7)).normalize(), depth = rand(0.1, 0.25);
    arrow(new V3(x, groundH(x, z), z).addScaledVector(dir, depth), dir, rand(0.6, 0.75), Math.random() < 0.8);
  }
  for (let i = 0; i < 10; i++) { // lying flat, some snapped
    const a = rand(0, 6.28), r = Math.sqrt(Math.random()) * 16.5, x = Math.sin(a) * r, z = Math.cos(a) * r, q = rand(0, 6.28);
    const broken = Math.random() < 0.45, dir = new V3(Math.cos(q), 0.03, Math.sin(q));
    arrow(new V3(x, groundH(x, z) + 0.008, z), dir, broken ? rand(0.25, 0.45) : 0.72, !broken);
    if (broken) arrow(new V3(x - Math.cos(q) * rand(0.5, 1), groundH(x, z) + 0.008, z - Math.sin(q) * rand(0.5, 1)), new V3(Math.cos(q + rand(-1, 1)), 0.03, Math.sin(q + rand(-1, 1))), rand(0.25, 0.4), true, false);
  }
  for (let i = 0; i < 12; i++) { // buried in the palisade
    const a = rand(0, 6.28);
    if (Math.abs(angWrap(a - Math.PI)) < 0.3 || STONE.some(([lo, hi]) => angWrap(a) >= lo - 0.05 && angWrap(a) <= hi + 0.05)) continue;
    const dir = new V3(Math.sin(a) + rand(-0.25, 0.25), rand(-0.25, 0.15), Math.cos(a) + rand(-0.25, 0.25)).normalize();
    arrow(new V3(Math.sin(a) * 18.42, rand(1.0, 4.0), Math.cos(a) * 18.42), dir, 0.72, true);
  }
  bakeStatic(arrows);

  // loose straw trodden into the sand, thicker near the walls and the gate
  const n = TOUCH ? 220 : 420, straw = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.012, 0.2), std(0xffffff, 0.95, 0, { side: THREE.DoubleSide }), n);
  const d = new THREE.Object3D(), c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    const a = rand(0, 6.28), r = Math.random() < 0.6 ? rand(13, 17.6) : Math.sqrt(Math.random()) * 17, x = Math.sin(a) * r, z = Math.cos(a) * r;
    d.position.set(x, groundH(x, z) + 0.006, z); d.rotation.set(-Math.PI / 2 + rand(-0.15, 0.15), 0, rand(0, 6.28)); d.scale.set(1, rand(0.6, 1.4), 1);
    d.updateMatrix(); straw.setMatrixAt(i, d.matrix); straw.setColorAt(i, c.setHSL(rand(0.09, 0.13), rand(0.3, 0.5), rand(0.25, 0.45)));
  }
  straw.receiveShadow = true; scene.add(straw);
}

(function buildWall() {
  const R = 18.6, N = 124, GATE = 0.13;
  // two arcs of the old palisade have been rebuilt in stone, and the gate is now a stone gatehouse
  const STONE_ARCS = [[0.85, 1.8], [-1.8, -0.85]];
  const inStone = a => STONE_ARCS.some(([lo, hi]) => a >= lo && a <= hi);
  const pts = [];
  for (let i = 0; i < N; i++) {
    const a = (i / N) * Math.PI * 2;
    if (Math.abs(angWrap(a - Math.PI)) < GATE + 0.1 || inStone(angWrap(a))) continue;
    pts.push({ a, h: rand(4.2, 5.2) });
  }
  const masonry = new THREE.Group();
  const sbox = (w, h, d, a, r, y) => mesh(new THREE.BoxGeometry(w, h, d), stoneM, masonry, [Math.sin(a) * r, y, Math.cos(a) * r], [0, a, 0]);
  for (const [lo, hi] of STONE_ARCS) {
    const n = Math.ceil((hi - lo) / 0.06), step = (hi - lo) / n, H = 4.7, rr = R + 0.15;
    for (let i = 0; i < n; i++) {
      const a = lo + (i + 0.5) * step, len = 2 * rr * Math.sin(step / 2) + 0.05;
      sbox(len, H + 0.5, 0.9, a, rr, H / 2 - 0.25);                     // wall course, footing sunk into the sand bank
      sbox(len, 0.28, 1.1, a, rr, H + 0.14);                             // coping
      if (i % 2 === 0) sbox(len * 0.95, 0.75, 0.75, a, rr + 0.05, H + 0.62); // merlons
      if (i % 4 === 1) sbox(0.5, 1.4, 0.35, a, rr - 0.55, 0.45);         // squat inner buttress
    }
    for (const a of [lo, hi]) { sbox(1.3, 6, 1.3, a, R + 0.1, 2.6); sbox(1.5, 0.3, 1.5, a, R + 0.1, 5.7); } // piers where the logs meet the stone
  }
  // gatehouse: two square stone towers carrying a stone lintel and a rusted portcullis
  for (const s of [-1, 1]) {
    const a = Math.PI + s * (GATE + 0.05);
    sbox(1.9, 8.6, 1.9, a, R + 0.1, 3.8);
    sbox(2.2, 0.35, 2.2, a, R + 0.1, 8.2);
    for (const k of [-1, 1]) sbox(0.55, 0.8, 0.55, a + k * 0.03, R + 0.1, 8.75);
  }
  sbox(5.8, 1.3, 1.6, Math.PI, R + 0.1, 7.0);
  bakeStatic(masonry);
  const logs = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.27, 0.31, 1, 9), logMat, pts.length);
  const tips = new THREE.InstancedMesh(new THREE.ConeGeometry(0.27, 0.7, 9), logMat, pts.length);
  const d = new THREE.Object3D();
  pts.forEach((p, i) => {
    const r = R + rand(-0.06, 0.06);
    d.position.set(Math.sin(p.a) * r, p.h / 2, Math.cos(p.a) * r);
    d.rotation.set(rand(-0.03, 0.03), rand(0, 6), rand(-0.03, 0.03)); d.scale.set(1, p.h, 1);
    d.updateMatrix(); logs.setMatrixAt(i, d.matrix);
    d.position.y = p.h + 0.35; d.scale.set(1, 1, 1); d.updateMatrix(); tips.setMatrixAt(i, d.matrix);
  });
  for (const im of [logs, tips]) { im.castShadow = im.receiveShadow = true; scene.add(im); }

  // horizontal binding beams on the inside
  const beamGeo = new THREE.BoxGeometry(1, 0.2, 0.16);
  const beamList = [];
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length];
    const gap = angWrap(q.a - p.a);
    if (gap > 0.2 || gap < 0) continue;
    beamList.push({ a: p.a + gap / 2, len: 2 * (R - 0.35) * Math.sin(gap / 2) + 0.12 });
  }
  const beams = new THREE.InstancedMesh(beamGeo, darkWoodI, beamList.length * 2);
  let bi = 0;
  for (const b of beamList) for (const y of [1.25, 3.5]) {
    d.position.set(Math.sin(b.a) * (R - 0.38), y + rand(-0.04, 0.04), Math.cos(b.a) * (R - 0.38));
    d.rotation.set(0, b.a, 0); d.scale.set(b.len, 1, 1); d.updateMatrix(); beams.setMatrixAt(bi++, d.matrix);
  }
  beams.castShadow = beams.receiveShadow = true; scene.add(beams);

  // raised portcullis under the gatehouse lintel
  const fixtures = new THREE.Group();
  for (let i = -5; i <= 5; i++) mesh(new THREE.BoxGeometry(0.1, 2.0, 0.1), rustM, fixtures, [i * 0.42, 5.4, -R - 0.1]);
  for (const y of [4.65, 5.5]) mesh(new THREE.BoxGeometry(4.6, 0.1, 0.12), rustM, fixtures, [0, y, -R - 0.1]);
  for (let i = -5; i <= 5; i++) mesh(cone(0.07, 0.25, 4), rustM, fixtures, [i * 0.42, 4.3, -R - 0.1], [Math.PI, 0, 0]);
  // a dark pen beyond the gate
  const pen = mesh(new THREE.BoxGeometry(5, 6, 8), std(0x0d0806, 1), scene, [0, 3, -R - 4.4]);
  pen.material.side = THREE.BackSide;

  // two tiers of spectator stands behind the stockade
  for (let i = 0; i < 44; i++) {
    const a = (i / 44) * Math.PI * 2;
    if (Math.abs(angWrap(a - Math.PI)) < 0.4) continue;
    for (const [r, y] of STAND_TIERS) {
      mesh(new THREE.BoxGeometry(2.9, 0.22, 1.4), darkWood, fixtures, [Math.sin(a) * r, y, Math.cos(a) * r], [0, a, 0]);
      mesh(new THREE.BoxGeometry(0.18, y, 0.18), darkWood, fixtures, [Math.sin(a) * (r + 0.5), y / 2, Math.cos(a) * (r + 0.5)]);
    }
  }
  bakeStatic(fixtures);
})();

// ============================================================ the town, city wall and castle
function buildTown() {
  const tmp = new THREE.Group();
  const box = (w, h, d) => new THREE.BoxGeometry(w, h, d);
  const pick = a => a[(Math.random() * a.length) | 0];
  // the previous house's choices, so the next one along the street always looks different
  const look = { type: null, roof: null, plaster: null };
  const pickNot = (a, ...avoid) => { const ok = a.filter(x => !avoid.includes(x)); return pick(ok.length ? ok : a); };

  // ---- walls: three grubby plaster-and-timber variants, a daub gable fill, weathered boards
  const frameTex = (base, pattern) => canvasTex(256, (g, s) => {
    g.fillStyle = base; g.fillRect(0, 0, s, s);
    for (let i = 0; i < 40; i++) { g.fillStyle = `rgba(60,48,30,${rand(.04, .12)})`; g.beginPath(); g.arc(rand(0, s), rand(0, s), rand(8, 40), 0, 7); g.fill(); }
    for (let i = 0; i < 12; i++) { // hairline cracks and fallen patches showing the wattle
      g.strokeStyle = 'rgba(30,22,14,.5)'; g.lineWidth = 1; g.beginPath(); let x = rand(0, s), y = rand(0, s); g.moveTo(x, y);
      for (let k = 0; k < 5; k++) { x += rand(-10, 10); y += rand(4, 14); g.lineTo(x, y); } g.stroke();
    }
    for (let i = 0; i < 4; i++) { g.fillStyle = 'rgba(70,52,34,.55)'; g.beginPath(); g.ellipse(rand(20, s - 20), rand(30, s - 30), rand(4, 12), rand(3, 9), rand(0, 3), 0, 7); g.fill(); }
    const T = '#1f150d'; g.fillStyle = T; g.strokeStyle = T;
    g.fillRect(0, 0, s, 12); g.fillRect(0, s - 12, s, 12);
    for (const x of [0, s / 3, (2 * s) / 3, s]) g.fillRect(x - 7, 0, 14, s);
    g.lineWidth = 11; g.beginPath();
    if (pattern === 'cross') { g.moveTo(s / 3, s - 12); g.lineTo(2 * s / 3, 12); g.moveTo(s / 3, 12); g.lineTo(2 * s / 3, s - 12); }
    else if (pattern === 'brace') { for (const x of [0, 2 * s / 3]) { g.moveTo(x + 6, s * 0.7); g.lineTo(x + 40, s - 12); g.moveTo(x + s / 3 - 6, s * 0.7); g.lineTo(x + s / 3 - 40, s - 12); } }
    else { for (const x of [s / 6, s / 2, 5 * s / 6]) { g.moveTo(x, 12); g.lineTo(x, s - 12); } g.moveTo(0, s / 2); g.lineTo(s, s / 2); }
    g.stroke();
    for (const cx of [s / 6, (5 * s) / 6]) {
      const ww = (s / 3) * 0.45, wh = s * 0.38, wy = s * 0.45;
      g.fillStyle = T; g.fillRect(cx - ww / 2 - 6, wy - wh / 2 - 6, ww + 12, wh + 12);
      g.fillStyle = '#11161b'; g.fillRect(cx - ww / 2, wy - wh / 2, ww, wh);
      g.fillStyle = 'rgba(40,30,20,.6)'; g.fillRect(cx - 1, wy - wh / 2, 2, wh); g.fillRect(cx - ww / 2, wy - 1, ww, 2); // leading
      const st = g.createLinearGradient(0, wy + wh / 2, 0, wy + wh / 2 + 60); st.addColorStop(0, 'rgba(20,14,8,.45)'); st.addColorStop(1, 'rgba(20,14,8,0)');
      g.fillStyle = st; g.fillRect(cx - ww / 2, wy + wh / 2 + 6, ww, 60); // rain stain under the sill
    }
    weather(g, s, { streaks: 40, streakA: 0.3, damp: 0.35, dampA: 0.6, blotches: 30, moss: 0.25, grit: 3500 });
  });
  const plasterMs = [frameTex('#6c6250', 'cross'), frameTex('#625542', 'brace'), frameTex('#615e56', 'studs')].map((t, i) => surfMat(t, 0.95, 1.5, 0, { color: new THREE.Color(...[[1.75, 1.55, 1.2], [1.8, 1.32, 0.95], [1.6, 1.6, 1.55]][i]) })); // cream, ochre, limewash
  const daubTex = canvasTex(256, (g, s) => {
    g.fillStyle = '#62584a'; g.fillRect(0, 0, s, s);
    g.fillStyle = '#1f150d'; for (const x of [s * 0.25, s * 0.5, s * 0.75]) g.fillRect(x - 6, 0, 12, s); g.fillRect(0, s * 0.55, s, 10);
    weather(g, s, { streaks: 30, damp: 0.2, dampA: 0.4, blotches: 20, grit: 2500 });
  });
  const daubM = surfMat(daubTex, 0.95, 1.5, 0, { side: THREE.DoubleSide });
  const planksTex = canvasTex(256, (g, s) => {
    let x = 0;
    while (x < s) {
      const w = rand(18, 30), v = rand(48, 72) | 0;
      g.fillStyle = `rgb(${v},${v * 0.86 | 0},${v * 0.72 | 0})`; g.fillRect(x, 0, w, s);
      for (let i = 0; i < 18; i++) { g.strokeStyle = `rgba(${Math.random() < .6 ? '10,6,3' : '120,115,100'},${rand(.08, .25)})`; g.lineWidth = rand(.5, 2); const gx = x + rand(2, w - 2); g.beginPath(); g.moveTo(gx, 0); g.lineTo(gx + rand(-3, 3), s); g.stroke(); }
      g.fillStyle = '#0d0905'; g.fillRect(x + w - 2, 0, 2, s);                        // gap between boards
      for (const y of [s * 0.2, s * 0.8]) { g.fillStyle = '#2a1a10'; g.fillRect(x + w / 2 - 2, y, 4, 4); } // nail heads, rust bleeding below
      x += w;
    }
    weather(g, s, { streaks: 20, damp: 0.4, dampA: 0.55, blotches: 18, moss: 0.4, grit: 2000 });
  });
  const planksM = groundBlend(surfMat(planksTex, 0.95, 2.5, 0, { side: THREE.DoubleSide }), 0.3, 0.7); planksM.userData.world = 3;

  // ---- roofs: four coverings, each a tile texture laid out 8 across × 8 courses so the geometry can match it
  const tileTex = (draw, under) => canvasTex(512, (g, s) => {
    g.fillStyle = under; g.fillRect(0, 0, s, s);
    const tw = s / 8, bh = s / 8;
    for (let k = 0; k < 8; k++) {
      const y = s - (k + 1) * bh, off = (k % 2) * tw / 2;
      for (let i = -1; i < 9; i++) {
        const x = i * tw + off;
        draw(g, x, y, tw, bh);
        if (x + tw > s) draw(g, x - s, y, tw, bh);
      }
      const sh = g.createLinearGradient(0, y, 0, y + bh * 0.45); // shadow cast by the butt of the course above
      sh.addColorStop(0, 'rgba(0,0,0,.65)'); sh.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = sh; g.fillRect(0, y, s, bh * 0.45);
      g.fillStyle = 'rgba(0,0,0,.55)'; g.fillRect(0, y + bh - 2, s, 2);
    }
    weather(g, s, { streaks: 0, damp: 0, blotches: 40, moss: 0.6, grit: 1800 });
  });
  const clayTex = tileTex((g, x, y, w, h) => {
    const c = pick(['78,40,28', '88,46,32', '66,36,26', '56,42,34', '74,50,36', '56,52,34', '92,54,36', '46,34,28']);
    const gr = g.createLinearGradient(x, 0, x + w, 0); // curved pantile: lit crown, dark trough
    gr.addColorStop(0, `rgba(${c},1)`); gr.addColorStop(0.35, `rgb(${c.split(',').map(v => Math.min(255, +v + 16)).join(',')})`); gr.addColorStop(1, 'rgb(28,16,10)');
    g.fillStyle = gr; g.fillRect(x + 1, y, w - 2, h - 1);
    if (Math.random() < 0.3) { g.fillStyle = 'rgba(160,150,110,.35)'; for (let i = 0; i < 6; i++) g.fillRect(x + rand(0, w), y + rand(h * .4, h), rand(2, 5), rand(2, 4)); } // lichen
    if (Math.random() < 0.25) { g.fillStyle = 'rgba(18,12,8,.45)'; g.beginPath(); g.arc(x + rand(4, w - 4), y + h - 2, rand(2, 5), 0, 7); g.fill(); } // chipped edge
  }, '#160c08');
  const slateTex = tileTex((g, x, y, w, h) => {
    const v = rand(34, 56) | 0, b = Math.random() < 0.12 ? 10 : 0;
    g.fillStyle = `rgb(${v + b},${v + 2},${v + 6 - b})`; g.fillRect(x + 1.5, y, w - 3, h - 1);
    for (let i = 0; i < 4; i++) { g.strokeStyle = `rgba(255,255,255,${rand(.03, .07)})`; g.lineWidth = 1; g.beginPath(); const yy = y + rand(0, h); g.moveTo(x, yy); g.lineTo(x + w, yy + rand(-3, 3)); g.stroke(); } // cleavage
    if (Math.random() < 0.25) { g.fillStyle = 'rgba(170,165,120,.3)'; g.beginPath(); g.arc(x + rand(0, w), y + rand(h * .4, h), rand(3, 9), 0, 7); g.fill(); }
    if (Math.random() < 0.15) { g.strokeStyle = 'rgba(5,5,5,.9)'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x + rand(5, w - 5), y + h); g.lineTo(x + rand(5, w - 5), y + h * 0.3); g.stroke(); } // crack
  }, '#0b0c0d');
  const shingleTex = tileTex((g, x, y, w, h) => {
    const v = rand(46, 70) | 0;
    g.fillStyle = `rgb(${v},${v * 0.88 | 0},${v * 0.74 | 0})`; g.fillRect(x + 1.5, y, w - 3, h - 1);
    for (let i = 0; i < 7; i++) { g.strokeStyle = `rgba(${Math.random() < .5 ? '10,6,3' : '130,125,110'},${rand(.1, .3)})`; g.lineWidth = 1; const gx = x + rand(2, w - 2); g.beginPath(); g.moveTo(gx, y); g.lineTo(gx + rand(-2, 2), y + h); g.stroke(); }
    if (Math.random() < 0.15) { g.fillStyle = 'rgba(6,4,2,.9)'; g.fillRect(x + rand(4, w - 6), y + h * 0.4, 2, h * 0.6); } // split shingle
    if (Math.random() < 0.3) { g.fillStyle = 'rgba(50,62,26,.45)'; g.beginPath(); g.arc(x + rand(0, w), y + rand(0, h), rand(4, 12), 0, 7); g.fill(); } // moss
  }, '#120c07');
  const thatchTex = tileTex((g, x, y, w, h) => {
    g.fillStyle = 'rgb(66,54,34)'; g.fillRect(x, y, w, h);
    for (let i = 0; i < 140; i++) { // straw ends, combed down the slope
      const sx = x + rand(0, w), l = rand(h * 0.4, h * 1.1), v = rand(50, 118) | 0, grey = Math.random() < 0.4;
      g.strokeStyle = grey ? `rgba(${v},${v * 0.95 | 0},${v * 0.85 | 0},.7)` : `rgba(${v + 20},${v},${v * 0.55 | 0},.75)`;
      g.lineWidth = rand(0.6, 1.4); g.beginPath(); g.moveTo(sx, y + h - l); g.lineTo(sx + rand(-4, 4), y + h + rand(-3, 3)); g.stroke();
    }
  }, '#2a2214');
  // tw/course: tile size (m); lift: how far each course's butt stands proud; jit: per-tile wobble; sag: belly between eave and ridge
  const ROOF = {
    clay:    { mat: std(0xffffff, 1, 0, { map: clayTex, ...deriveMaps(clayTex, 0.72, 5), envMapIntensity: 0.36, side: THREE.DoubleSide }), tw: 0.36, course: 0.32, lift: 0.075, jit: 0.45, sag: 0.1, ridge: 0.13 },
    slate:   { mat: std(0xffffff, 1, 0, { map: slateTex, ...deriveMaps(slateTex, 0.48, 5), envMapIntensity: 0.39, side: THREE.DoubleSide }), tw: 0.38, course: 0.26, lift: 0.04, jit: 0.5, sag: 0.07, ridge: 0.09 },
    shingle: { mat: surfMat(shingleTex, 0.95, 2, 0, { side: THREE.DoubleSide }), tw: 0.24, course: 0.24, lift: 0.045, jit: 0.6, sag: 0.12, ridge: 0.1 },
    thatch:  { mat: surfMat(thatchTex, 1, 3, 0, { side: THREE.DoubleSide }), tw: 0.5, course: 0.42, lift: 0.13, jit: 0.3, sag: 0.18, ridge: 0.3, bulge: true },
  };
  const slateM = ROOF.slate.mat;

  // Lay courses of individual tiles over one or more roof planes. Each plane: eave centre O, unit X along the eave,
  // unit S up the slope, outward normal Nv, width W, slope length L. Each course steps proud of the one below it.
  function courses(R, planes) {
    const P = [], UV = [], I = [], sagA = R.sag * rand(0.3, 1.2);
    const quad = (a, b, c, d, ua, ub, va, vb) => { const i = P.length / 3; P.push(...a, ...b, ...c, ...d); UV.push(ua, va, ub, va, ub, vb, ua, vb); I.push(i, i + 1, i + 2, i, i + 2, i + 3); };
    for (const { O, X, S, Nv, W, L } of planes) {
      const nC = Math.max(2, Math.round(L / R.course)), c = L / nC, texU = R.tw * 8;
      const sag = (x, s) => -sagA * Math.sin(Math.PI * (x / W + 0.5)) * Math.sin(Math.PI * s / L);
      const at = (x, s, l) => { l += sag(x, s); return [O[0] + X[0] * x + S[0] * s + Nv[0] * l, O[1] + X[1] * x + S[1] * s + Nv[1] * l, O[2] + X[2] * x + S[2] * s + Nv[2] * l]; };
      for (let k = 0; k < nC; k++) {
        const off = (k % 2) * R.tw / 2, s0 = k * c, s1 = (k + 1) * c, v0 = (k % 8) / 8, v1 = v0 + 1 / 8;
        for (let x0 = -W / 2 - off; x0 < W / 2; x0 += R.tw) {
          const a = Math.max(x0, -W / 2), b = Math.min(x0 + R.tw, W / 2);
          if (b - a < 0.03) continue;
          const slip = Math.random() < 0.03 ? 0.4 : 1; // the odd slipped tile
          let ta = R.lift * slip * (1 + rand(-R.jit, R.jit)), tb = R.lift * slip * (1 + rand(-R.jit, R.jit));
          const ua = (a + W / 2) / texU, ub = (b + W / 2) / texU;
          if (R.bulge) { // rounded bundles (thatch): the face swells before tucking under the course above
            const sm = s0 + c * 0.45, vm = v0 + 0.45 / 8;
            quad(at(a, s0, ta * 0.55), at(b, s0, tb * 0.55), at(b, sm, tb), at(a, sm, ta), ua, ub, v0 + 0.003, vm);
            quad(at(a, sm, ta), at(b, sm, tb), at(b, s1, 0), at(a, s1, 0), ua, ub, vm, v1 - 0.003);
            ta *= 0.55; tb *= 0.55;
          } else quad(at(a, s0, ta), at(b, s0, tb), at(b, s1, 0), at(a, s1, 0), ua, ub, v0 + 0.003, v1 - 0.003); // tile face
          quad(at(a, s0, 0), at(b, s0, 0), at(b, s0, tb), at(a, s0, ta), ua, ub, v0 + 0.001, v0 + 0.004); // butt edge
        }
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2));
    g.setIndex(I); g.computeVertexNormals(); return g;
  }
  // a gable roof (ridge along local x) with a ridge cap, added to parent at y
  function gableRoof(parent, R, w, d, h, y, z = 0, rotY = 0) {
    const g = new THREE.Group(); g.position.set(0, y, z); g.rotation.y = rotY; parent.add(g);
    const d2 = d / 2, L = Math.hypot(d2, h);
    g.add(new THREE.Mesh(courses(R, [
      { O: [0, 0, d2], X: [1, 0, 0], S: [0, h / L, -d2 / L], Nv: [0, d2 / L, h / L], W: w, L },
      { O: [0, 0, -d2], X: [-1, 0, 0], S: [0, h / L, d2 / L], Nv: [0, d2 / L, -h / L], W: w, L },
    ]), R.mat));
    const rg = new THREE.CylinderGeometry(R.ridge, R.ridge, w + 0.1, 7, 1);
    const uv = rg.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * 0.4, uv.getY(i) * w / (R.tw * 8));
    rg.rotateZ(Math.PI / 2);
    mesh(rg, R.mat, g, [0, h + R.lift * 0.5, 0]);
    return g;
  }
  // a conical (or, with 4 sides, pyramidal) roof built as a lathe of stepped courses
  function coneRoof(R, r, h, sides = 24) {
    const L = Math.hypot(r, h), nC = Math.max(3, Math.round(L / R.course)), c = L / nC, pts = [], vs = [];
    const pt = (s, l) => new THREE.Vector2(Math.max(0, r * (1 - s / L) + (h / L) * l), h * s / L + (r / L) * l - h / 2);
    for (let k = 0; k < nC; k++) {
      const v0 = (k % 8) / 8, lift = R.lift * (k === nC - 1 ? 0.3 : 1);
      pts.push(pt(k * c, 0), pt(k * c, lift), pt(k * c, lift), pt((k + 1) * c, 0)); // duplicates → hard creases
      vs.push(v0 + 0.001, v0 + 0.004, v0 + 0.004, v0 + 1 / 8 - 0.003);
    }
    const g = new THREE.LatheGeometry(pts, sides), uv = g.attributes.uv, rep = Math.round(2 * Math.PI * r / (R.tw * 8)) || 1;
    for (let i = 0; i <= sides; i++) for (let j = 0; j < pts.length; j++) uv.setXY(i * pts.length + j, (i / sides) * rep, vs[j]);
    g.computeVertexNormals(); return g;
  }
  function gableEndGeo(w, d, h) {
    const x = w / 2, z = d / 2;
    const P = [-x, 0, -z, -x, 0, z, -x, h, 0, x, 0, z, x, 0, -z, x, h, 0];
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, .5, 1, 0, 0, 1, 0, .5, 1], 2));
    g.computeVertexNormals(); return g;
  }

  const glassM = std(0x0c0f12, 0.5, 0.1); // old, grimy crown glass
  const doorM = surfMat(woodTex, 0.9, 2.5, 0, { color: 0x7a6a5a });
  const beamM = surfMat(woodTex, 0.9, 2.5, 0, { color: 0x5a4a3c });
  const shutterMs = [0x4a5a46, 0x6a3a2c, 0x5a5650, 0x3e4a56].map(c => surfMat(woodTex, 0.92, 2.5, 0, { color: c }));
  const sootM = std(0x141210, 1);
  const clothM = std(0x5e1812, 0.95, 0, { side: THREE.DoubleSide });
  const hillM = std(0x48582e, 1);
  const pineM = std(0x263a22, 0.9), trunkM = std(0x3a2a1c, 0.9);

  const crenels = (parent, len, y, z, step = 2.2) => { for (let x = -len / 2 + 0.6; x < len / 2; x += step) mesh(box(1.1, 1.3, 0.9), stoneM, parent, [x, y + 0.65, z]); };
  function roundTower(parent, x, z, r, h, roofH, base = 0) {
    mesh(new THREE.CylinderGeometry(r, r * 1.08, h + 2, 20), stoneM, parent, [x, base + h / 2 - 1, z]);
    mesh(new THREE.CylinderGeometry(r * 1.15, r, 1, 20), stoneM, parent, [x, base + h + 0.5, z]);
    for (let i = 0; i < 12; i++) { const a = (i / 12) * Math.PI * 2; mesh(box(0.9, 1.2, 0.7), stoneM, parent, [x + Math.sin(a) * r * 1.08, base + h + 1.6, z + Math.cos(a) * r * 1.08], [0, a, 0]); }
    mesh(coneRoof(ROOF.slate, r * 1.25, roofH), slateM, parent, [x, base + h + 1 + roofH / 2, z]);
    for (let i = 0; i < 3; i++) { const a = rand(0, 6.28); mesh(box(0.35, 1.1, 0.2), glassM, parent, [x + Math.sin(a) * r * 1.02, base + h * rand(0.45, 0.85), z + Math.cos(a) * r * 1.02], [0, a, 0]); }
  }
  function banner(parent, x, y, z, rot) {
    mesh(new THREE.CylinderGeometry(0.08, 0.08, 4, 6), beamM, parent, [x, y + 2, z]);
    mesh(new THREE.PlaneGeometry(1.6, 1.0), clothM, parent, [x + Math.cos(rot) * 0.85, y + 3.4, z - Math.sin(rot) * 0.85], [0, rot, 0]);
  }

  // ---- house details
  function door(g, x, z, w = 1.15, h = 2.15) {
    mesh(box(w, h, 0.12), doorM, g, [x, h / 2, z]);
    for (const y of [0.4, h - 0.4]) mesh(box(w * 0.85, 0.08, 0.03), rustM, g, [x - w * 0.06, y, z + 0.075]); // strap hinges
    mesh(box(0.09, 0.09, 0.07), rustM, g, [x + w * 0.33, h * 0.48, z + 0.09]);
    mesh(box(w + 0.3, 0.2, 0.2), beamM, g, [x, h + 0.1, z + 0.02]); // lintel
  }
  function win(g, x, y, z, w, h, shutters) {
    mesh(box(w, h, 0.06), glassM, g, [x, y, z]);
    mesh(box(w + 0.2, 0.1, 0.16), beamM, g, [x, y - h / 2 - 0.05, z + 0.04]);
    if (shutters) {
      const m = pick(shutterMs);
      for (const s of [-1, 1]) if (Math.random() < 0.85) mesh(box(w * 0.5, h * 1.04, 0.05), m, g, [x + s * (w * 0.75 + 0.05), y, z + 0.05], [0, s * rand(0, 0.25), 0]);
    }
  }
  function chimney(g, x, z, top) {
    const h = top + rand(0.8, 1.6);
    mesh(box(0.8, h, 0.8), stoneM, g, [x, h / 2, z]);
    mesh(box(0.95, 0.3, 0.95), sootM, g, [x, h + 0.1, z]);
  }
  function sign(g, x, y, z) {
    mesh(box(0.06, 0.06, 1.1), rustM, g, [x, y, z + 0.55]);
    mesh(box(0.03, 0.25, 0.03), rustM, g, [x, y - 0.13, z + 0.95]);
    mesh(box(0.06, 0.6, 0.8), doorM, g, [x, y - 0.55, z + 0.7], [0, Math.PI / 2, 0]);
  }

  // timber-framed: stone ground floor, jettied plaster storeys, clay / slate / shingle roof
  function timberHouse(g) {
    const w = rand(5, 7.5), d = rand(5, 6.5), storeys = Math.random() < 0.5 ? 2 : 3, gh = 3.2, plaster = look.plaster = pickNot(plasterMs, look.plaster);
    mesh(box(w, gh + 0.8, d), stoneM, g, [0, (gh - 0.8) / 2, 0]); // plinth sinks into uneven ground
    door(g, rand(-w / 4, w / 4), d / 2 + 0.05);
    for (const sx of [-1, 1]) win(g, sx * w * 0.33, 1.9, d / 2 + 0.04, 0.7, 0.9, Math.random() < 0.6);
    let y = gh, jet = 0, fw = w, fd = d;
    for (let i = 1; i < storeys; i++) {
      jet += 0.3; fw = w + jet * 0.6; fd = d + jet;
      mesh(box(fw + 0.1, 0.22, fd + 0.1), beamM, g, [0, y + 0.11, jet / 2]);
      mesh(box(fw, 2.8, fd), plaster, g, [0, y + 0.22 + 1.4, jet / 2]);
      for (const sx of [-1, 1]) mesh(box(fw / 3 * 0.45, 1.06, 0.06), glassM, g, [sx * fw / 3, y + 0.22 + 1.54, jet / 2 + fd / 2 + 0.02]);
      for (const sx of [-0.5, 0.5]) mesh(box(0.08, 0.35, 0.04), rustM, g, [sx * fw, y + 0.11, jet / 2 + fd / 2 + 0.08]); // tie-rod anchors
      y += 3.02;
    }
    const R = ROOF[look.roof = pickNot(['clay', 'clay', 'clay', 'slate', 'shingle'], look.roof)], rh = fd * rand(0.6, 0.85);
    gableRoof(g, R, fw + 0.7, fd + 0.9, rh, y, jet / 2);
    const ends = new THREE.Mesh(gableEndGeo(fw, fd, rh * 0.94), daubM); ends.position.set(0, y, jet / 2); g.add(ends);
    if (Math.random() < 0.8) chimney(g, fw * rand(-0.35, 0.35), -fd * 0.2, y + rh * 0.6);
    if (Math.random() < 0.25) sign(g, w * 0.45, 2.9, d / 2);
  }
  // low stone cottage under a heavy, steep thatch
  function cottage(g) {
    const w = rand(5, 6.5), d = rand(4.2, 5), wh = 2.7;
    mesh(box(w, wh + 0.6, d), stoneM, g, [0, (wh - 0.6) / 2, 0]);
    door(g, rand(-w / 5, w / 5), d / 2 + 0.05, 1.0, 1.9);
    for (const sx of [-1, 1]) win(g, sx * w * 0.32, 1.55, d / 2 + 0.04, 0.55, 0.6, true);
    const rh = d * rand(0.85, 1.05);
    gableRoof(g, ROOF.thatch, w + 0.9, d + 1.5, rh + 0.25, wh - 0.2); look.roof = 'thatch'; look.plaster = null;
    const ends = new THREE.Mesh(gableEndGeo(w, d, rh * 0.95), stoneM); ends.position.set(0, wh, 0); g.add(ends);
    chimney(g, (Math.random() < 0.5 ? -1 : 1) * (w / 2 - 0.4), 0, wh + rh);
  }
  // weatherboarded house with a shingle roof, often a lean-to shed against one side
  function plankHouse(g) {
    const w = rand(5, 6.5), d = rand(4.5, 5.5), wh = Math.random() < 0.5 ? 3.4 : 5.6;
    mesh(box(w + 0.1, 1.2, d + 0.1), stoneM, g, [0, 0.1, 0]);
    mesh(box(w, wh - 0.6, d), planksM, g, [0, 0.7 + (wh - 0.6) / 2 - 0.3, 0]);
    door(g, rand(-w / 4, w / 4), d / 2 + 0.05);
    for (const sx of [-1, 1]) win(g, sx * w * 0.32, 1.9, d / 2 + 0.04, 0.6, 0.8, Math.random() < 0.7);
    if (wh > 4) for (const sx of [-1, 0, 1]) win(g, sx * w * 0.3, 4.2, d / 2 + 0.04, 0.55, 0.75, false);
    const rh = d * rand(0.55, 0.75);
    gableRoof(g, ROOF.shingle, w + 0.6, d + 0.8, rh, wh); look.roof = 'shingle'; look.plaster = null;
    const ends = new THREE.Mesh(gableEndGeo(w, d, rh * 0.94), planksM); ends.position.set(0, wh, 0); g.add(ends);
    if (Math.random() < 0.6) { // lean-to
      const sw = rand(1.8, 2.4), sd = d * 0.8, top = wh - 0.6, low = 2.0, run = sw + 0.3, L = Math.hypot(run, top - low), sx = w / 2 + sw / 2;
      mesh(box(sw, low, sd), planksM, g, [sx, low / 2, 0]);
      mesh(courses(ROOF.shingle, [{ O: [w / 2 + run, low, 0], X: [0, 0, 1], S: [-run / L, (top - low) / L, 0], Nv: [(top - low) / L, run / L, 0], W: sd + 0.4, L }]), ROOF.shingle.mat, g);
    }
    if (Math.random() < 0.5) chimney(g, -w / 2 + 0.5, -d * 0.2, wh + rh * 0.7);
  }
  // tall, narrow townhouse turning its gable to the street
  function townhouse(g) {
    const w = rand(4.2, 5.2), d = rand(6, 7.5), storeys = Math.random() < 0.5 ? 3 : 4, gh = 3.2, plaster = look.plaster = pickNot(plasterMs, look.plaster);
    mesh(box(w, gh + 0.8, d), stoneM, g, [0, (gh - 0.8) / 2, 0]);
    door(g, -w * 0.2, d / 2 + 0.05);
    win(g, w * 0.25, 1.9, d / 2 + 0.04, 0.8, 1.0, Math.random() < 0.5);
    let y = gh, jet = 0, fw = w, fd = d;
    for (let i = 1; i < storeys; i++) {
      jet += 0.25; fw = w + jet * 0.5; fd = d + jet;
      mesh(box(fw + 0.1, 0.22, fd + 0.1), beamM, g, [0, y + 0.11, jet / 2]);
      mesh(box(fw, 2.8, fd), plaster, g, [0, y + 0.22 + 1.4, jet / 2]);
      y += 3.02;
    }
    const R = ROOF[look.roof = pickNot(['slate', 'slate', 'clay'], look.roof)], rh = fw * rand(0.95, 1.25);
    gableRoof(g, R, fd + 0.6, fw + 0.6, rh, y, jet / 2, Math.PI / 2); // ridge runs front to back
    const ends = new THREE.Mesh(gableEndGeo(fd, fw, rh * 0.95), daubM); ends.position.set(0, y, jet / 2); ends.rotation.y = Math.PI / 2; g.add(ends);
    win(g, 0, y + rh * 0.35, jet / 2 + fd / 2 + 0.02, 0.6, 0.8, false); // attic window in the gable
    if (Math.random() < 0.3) sign(g, w * 0.45, 2.9, d / 2);
    chimney(g, fw / 2 - 0.4, -fd * 0.25, y + rh * 0.5);
  }

  const houseRings = []; window.__houseRings = houseRings; // (debug: the type sequence of each ring)
  // houses in rings around the arena, leaving a road open towards the castle; the inner rings are denser and taller.
  // Every ring has all four types (weighted: the inner ring is mostly tall houses, the outer mostly cottages), so the
  // 3-house gap between equal types leaves room for variety instead of a rigid pattern.
  for (const [r, n, jitter, mix] of [[27, 24, 1.5, [timberHouse, timberHouse, townhouse, townhouse, plankHouse, cottage]], [37, 30, 2, [timberHouse, townhouse, plankHouse, cottage]], [48, 36, 2.5, [timberHouse, plankHouse, cottage, cottage, townhouse]]]) {
    // the plots first, so the choice of house type can look ahead around the ring as well as back
    const plots = [];
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2 + rand(-0.04, 0.04);
      if (Math.abs(angWrap(a - Math.PI)) < 6 / r) continue;
      if (r === 37 && Math.abs(angWrap(a - 1.05)) < 0.18) continue; // bell tower plot
      plots.push(a);
    }
    // A house type comes back no sooner than 3 houses on: it may not match either of the 2 houses before it, and
    // near the end of the ring, either of the 2 after it (the ring closes on its first houses). The mix's repeats
    // still weight the choice. If a ring has too few types to satisfy that everywhere, the gap shrinks to 2 there.
    const types = [], m = plots.length;
    for (let k = 0; k < m; k++) {
      const near = [types[k - 1], types[k - 2]];
      if (k >= m - 2) near.push(types[(k + 1) % m], types[(k + 2) % m]);
      let pool = mix.filter(t => !near.includes(t));
      if (!pool.length) pool = mix.filter(t => t !== types[k - 1] && (k < m - 1 || t !== types[0]));
      types.push(pool.length ? pick(pool) : pick(mix));
    }
    plots.forEach((a, k) => {
      const rr = r + rand(-jitter, jitter);
      const g = new THREE.Group(); g.position.set(Math.sin(a) * rr, 0, Math.cos(a) * rr); g.rotation.y = a + Math.PI + rand(-0.12, 0.12); tmp.add(g);
      look.type = types[k]; types[k](g);
      g.userData.houseType = types[k].name;
    });
    houseRings.push(plots.map((a, k) => types[k].name));
  }
  // bell tower
  {
    const a = 1.05, r = 37, g = new THREE.Group(); g.position.set(Math.sin(a) * r, 0, Math.cos(a) * r); g.rotation.y = a; tmp.add(g);
    mesh(box(6, 22, 6), stoneM, g, [0, 11, 0]);
    for (const [sx, sz, ry] of [[0, 3.02, 0], [0, -3.02, 0], [3.02, 0, Math.PI / 2], [-3.02, 0, Math.PI / 2]]) mesh(box(1.4, 3, 0.1), glassM, g, [sx, 18, sz], [0, ry, 0]);
    mesh(box(7, 0.8, 7), stoneM, g, [0, 22.4, 0]);
    mesh(coneRoof(ROOF.slate, 5.2, 12, 4), slateM, g, [0, 28.8, 0], [0, Math.PI / 4, 0]);
    mesh(box(10, 9, 7), stoneM, g, [0, 4.5, -6.5]);
    const nave = new THREE.Group(); nave.position.z = -6.5; g.add(nave); gableRoof(nave, ROOF.slate, 7.6, 11, 5, 9, 0, Math.PI / 2);
  }
  // city wall with towers
  {
    const R = 62, N = 16;
    for (let i = 0; i < N; i++) {
      const a = (i / N) * Math.PI * 2, b = ((i + 1) / N) * Math.PI * 2, m = (a + b) / 2;
      roundTower(tmp, Math.sin(a) * R, Math.cos(a) * R, 3.4, 13, 7);
      if (Math.abs(angWrap(m - Math.PI)) < 0.15) continue; // the castle road passes here
      const len = 2 * R * Math.sin(Math.PI / N) - 6;
      const g = new THREE.Group(); g.position.set(Math.sin(m) * R * Math.cos(Math.PI / N), 0, Math.cos(m) * R * Math.cos(Math.PI / N)); g.rotation.y = m + Math.PI / 2; tmp.add(g);
      mesh(box(len, 11, 2.4), stoneM, g, [0, 3.5, 0]);
      crenels(g, len, 9, 0.9);
    }
  }
  // castle on a hill beyond the gate
  {
    const cx = 0, cz = -112, base = 9;
    mesh(new THREE.SphereGeometry(1, 32, 16), hillM, tmp, [cx, -4, cz], [0, 0, 0], [62, 14, 50]);
    const g = new THREE.Group(); g.position.set(cx, 0, cz); tmp.add(g);
    const W = 56, D = 40, H = 12;
    for (const [x, z, w, d] of [[0, -D / 2, W, 2.8], [-W / 2, 0, 2.8, D], [W / 2, 0, 2.8, D]]) {
      mesh(box(w, base + H, d), stoneM, g, [x, (base + H) / 2, z]);
    }
    for (const s of [-1, 1]) mesh(box(W / 2 - 5, base + H, 2.8), stoneM, g, [s * (W / 4 + 2.5), (base + H) / 2, D / 2]);
    for (const [len, x, z, ry] of [[W, 0, D / 2 + 1, 0], [W, 0, -D / 2 - 1, 0], [D, W / 2 + 1, 0, Math.PI / 2], [D, -W / 2 - 1, 0, Math.PI / 2]]) {
      const c = new THREE.Group(); c.position.set(x, 0, z); c.rotation.y = ry; g.add(c); crenels(c, len, base + H, 0);
    }
    for (const [x, z] of [[-W / 2, -D / 2], [W / 2, -D / 2], [-W / 2, D / 2], [W / 2, D / 2]]) roundTower(g, x, z, 4.4, base + 19, 10);
    for (const s of [-1, 1]) roundTower(g, s * 4.6, D / 2 + 1, 3.1, base + 16, 7);
    mesh(box(5.4, 7, 1), doorM, g, [0, base + 3.5, D / 2 + 1.6]);
    // the keep
    mesh(box(17, base + 30, 15), stoneM, g, [0, (base + 30) / 2, -5]);
    for (const [len, x, z, ry] of [[17, 0, 2.6, 0], [17, 0, -12.6, 0], [15, 8.6, -5, Math.PI / 2], [15, -8.6, -5, Math.PI / 2]]) {
      const c = new THREE.Group(); c.position.set(x, 0, z); c.rotation.y = ry; g.add(c); crenels(c, len, base + 30, 0, 2.0);
    }
    for (const [x, z] of [[-8.5, 2.5], [8.5, 2.5], [-8.5, -12.5], [8.5, -12.5]]) roundTower(g, x, z, 1.8, base + 35, 6);
    for (let i = 0; i < 4; i++) for (const s of [-1, 1]) mesh(box(0.6, 2.2, 0.1), glassM, g, [s * (2 + i * 1.6), base + 14 + (i % 2) * 7, 2.56]);
    banner(g, 0, base + 30, -5, 0); banner(g, -W / 2, base + 30, -D / 2, 0.4); banner(g, W / 2, base + 30, -D / 2, -0.4);
    // dirt road from the arena gate to the castle
    const rg = new THREE.PlaneGeometry(6, 80, 6, 120); rg.rotateX(-Math.PI / 2); rg.translate(0, 0, -58);
    const rp = rg.attributes.position; for (let i = 0; i < rp.count; i++) rp.setY(i, groundH(rp.getX(i), rp.getZ(i)) + 0.05);
    rg.computeVertexNormals();
    const road = new THREE.Mesh(rg, std(0x54432f, 1)); road.receiveShadow = true; scene.add(road);
  }
  // forest and mountains beyond the walls
  for (let i = 0; i < 140; i++) {
    const a = rand(0, Math.PI * 2), r = rand(70, 150);
    const x = Math.sin(a) * r, z = Math.cos(a) * r;
    if (Math.hypot(x, z + 112) < 62) continue;
    const s = rand(0.8, 1.5);
    const gy = groundH(x, z) - 0.3;
    mesh(new THREE.CylinderGeometry(0.3 * s, 0.4 * s, 3 * s, 6), trunkM, tmp, [x, gy + 1.5 * s, z]);
    for (let k = 0; k < 3; k++) mesh(cone((3 - k * 0.7) * s, 4 * s, 8), pineM, tmp, [x, gy + (3 + k * 2.4) * s, z]);
  }
  bakeStatic(tmp);
  // The mountains: one ring of terrain around the valley, pushed up by ridged noise into peaks, ridges and saddles
  // (sharp crests where the noise folds), with forested foothills, grey rock, and snow on the high ground that thins on
  // steep faces. Vertex colours only; the haze does the rest.
  {
    const geo = new THREE.RingGeometry(160, 255, 260, 30); geo.rotateX(-Math.PI / 2);
    const p = geo.attributes.position, col = new Float32Array(p.count * 3);
    const ridge = (x, z) => { let s = 0, a = 0.5, f = 1; for (let o = 0; o < 5; o++) { const n = 1 - Math.abs(noise2(x * f, z * f) * 2 - 1); s += a * n * n; f *= 2.1; a *= 0.5; } return s; };
    const H = new Float32Array(p.count);
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), z = p.getZ(i), r = Math.hypot(x, z);
      const rise = smoothstep(160, 200, r) * (1 - 0.25 * smoothstep(225, 255, r));            // up from the valley floor
      const range = 0.55 + 0.45 * fbm2(x * 0.006 + 11, z * 0.006 - 4, 2);                       // some stretches higher
      const h = rise * range * (ridge(x * 0.011 + 40, z * 0.011 + 40) * 105 + 6) - 4;
      H[i] = h; p.setY(i, h);
    }
    geo.computeVertexNormals();
    const nr = geo.attributes.normal;
    for (let i = 0; i < p.count; i++) {
      const h = H[i], up = nr.getY(i), x = p.getX(i), z = p.getZ(i);
      const forest = 1 - smoothstep(8, 26, h), snowLine = 46 + fbm2(x * 0.03, z * 0.03, 2) * 18;
      const snow = smoothstep(snowLine, snowLine + 10, h) * smoothstep(0.45, 0.75, up);       // snow settles on the gentler slopes
      const rock = 0.3 + fbm2(x * 0.05 + 3, z * 0.05, 2) * 0.12;
      let c = [rock * 0.95, rock * 1.0, rock * 1.08];
      c = c.map((k, j) => lerp(k, [0.13, 0.17, 0.12][j], forest));
      c = c.map((k, j) => lerp(k, [0.86, 0.89, 0.93][j], snow));
      col[i * 3] = c[0]; col[i * 3 + 1] = c[1]; col[i * 3 + 2] = c[2];
    }
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const m = new THREE.Mesh(geo, std(0xffffff, 0.95, 0, { vertexColors: true, envMapIntensity: 0.4 }));
    m.receiveShadow = false; scene.add(m);
  }
}
// merge all static geometry by material and region → few draw calls, and only for what is actually in view
function bakeStatic(group) {
  group.updateMatrixWorld(true);
  const bins = new Map();
  group.traverse(o => {
    if (!o.isMesh) return;
    let g = o.geometry.clone().applyMatrix4(o.matrixWorld);
    if (g.index) g = g.toNonIndexed();
    for (const k of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(k)) g.deleteAttribute(k);
    if (!g.attributes.uv) g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(g.attributes.position.count * 2), 2));
    const ws = o.material.userData.world;
    if (ws) {
      const p = g.attributes.position, n = g.attributes.normal, uv = g.attributes.uv;
      for (let i = 0; i < p.count; i++) {
        const ax = Math.abs(n.getX(i)), ay = Math.abs(n.getY(i)), az = Math.abs(n.getZ(i));
        let u, v;
        if (ay >= ax && ay >= az) { u = p.getX(i); v = p.getZ(i); } else if (ax >= az) { u = p.getZ(i); v = p.getY(i); } else { u = p.getX(i); v = p.getY(i); }
        uv.setXY(i, u / ws, v / ws);
      }
    }
    // region = ring around the arena × compass sector. Each region is its own mesh with a tight bounding sphere, so the
    // camera skips whatever is behind it and the shadow pass skips everything that cannot shade the arena.
    g.computeBoundingBox(); const c = g.boundingBox.getCenter(new V3()), r = Math.hypot(c.x, c.z);
    const ring = r < 24 ? 0 : r < 33 ? 1 : r < 43 ? 2 : r < 56 ? 3 : r < 80 ? 4 : 5, sectors = ring ? 8 : 6;
    const key = o.material.uuid + ':' + ring + ':' + Math.min(sectors - 1, Math.floor((Math.atan2(c.x, c.z) + Math.PI) / (Math.PI * 2) * sectors));
    if (!bins.has(key)) bins.set(key, { mat: o.material, arr: [] });
    bins.get(key).arr.push(g);
  });
  for (const { mat, arr } of bins.values()) {
    const m = new THREE.Mesh(mergeGeometries(arr), mat);
    m.castShadow = true; m.receiveShadow = true;
    scene.add(m);
  }
}


// Solid things on the arena floor: { x, z, r }. They all stand against the palisade, so each also blocks the strip
// between itself and the wall: whoever runs into one slides off sideways or inwards and can't get wedged behind it.
const obstacles = [];
function keepOut(pos, radius) {
  for (let pass = 0; pass < 3; pass++) {
    let hit = false;
    for (const o of obstacles) {
      const l = Math.hypot(o.x, o.z), ux = o.x / l, uz = o.z / l;
      const out = Math.max(0, (pos.x - o.x) * ux + (pos.z - o.z) * uz); // how far behind it, towards the wall
      const dx = pos.x - o.x - ux * out, dz = pos.z - o.z - uz * out, d = Math.hypot(dx, dz), min = o.r + radius;
      if (d >= min) continue;
      hit = true;
      // run into its side and he is eased inwards as well (not from the front), so fleeing along the wall leads round it
      if (d > 1e-4) {
        const nx = dx / d, nz = dz / d, inw = 0.9 * (min - d) * Math.abs(nx * uz - nz * ux);
        pos.x += nx * (min - d) - ux * inw; pos.z += nz * (min - d) - uz * inw;
      }
      else { pos.x -= ux * (min + out); pos.z -= uz * (min + out); } // dead centre: back into the arena
    }
    if (!hit) break;
  }
}
// props scattered around the edge
const banners = [];
(function props() {
  const fixed = new THREE.Group();
  const crateTex = canvasTex(128, (g, s) => {
    g.fillStyle = '#45311f'; g.fillRect(0, 0, s, s);
    g.strokeStyle = '#1a1008'; g.lineWidth = 8; g.strokeRect(4, 4, s - 8, s - 8);
    g.beginPath(); g.moveTo(8, 8); g.lineTo(s - 8, s - 8); g.stroke();
    for (let i = 0; i < 60; i++) { g.fillStyle = `rgba(0,0,0,${rand(.05, .15)})`; g.fillRect(rand(0, s), rand(0, s), rand(10, 40), 2); }
    weather(g, s, { streaks: 8, damp: 0.4, dampA: 0.5, blotches: 8, moss: 0.3, grit: 1500 });
  });
  const crateMat = surfMat(crateTex, 0.95, 2);
  const spots = [[0.75, 1], [0.82, 0.8], [2.3, 1.1], [-0.9, 0.9], [-2.2, 1], [-2.3, 0.75], [1.6, 0.85]];
  for (const [a, s] of spots) {
    const r = 16.9;
    mesh(new THREE.BoxGeometry(s, s, s), crateMat, fixed, [Math.sin(a) * r, s / 2, Math.cos(a) * r], [0, rand(0, 3), 0]);
    obstacles.push({ x: Math.sin(a) * r, z: Math.cos(a) * r, r: s * 0.6 }); // between the square's half side and half diagonal
  }
  const barrelMat = surfMat(woodTex, 0.9, 2.5, 0, { color: 0x9a8070 });
  for (const a of [0.55, -1.4, 2.0, -2.75]) {
    const r = 17.0;
    const b = mesh(new THREE.CylinderGeometry(0.42, 0.42, 1.1, 14), barrelMat, fixed, [Math.sin(a) * r, 0.55, Math.cos(a) * r]);
    obstacles.push({ x: Math.sin(a) * r, z: Math.cos(a) * r, r: 0.45 });
    mesh(new THREE.TorusGeometry(0.43, 0.03, 6, 18), rustM, b, [0, 0.35, 0], [Math.PI / 2, 0, 0]);
    mesh(new THREE.TorusGeometry(0.43, 0.03, 6, 18), rustM, b, [0, -0.35, 0], [Math.PI / 2, 0, 0]);
  }
  // bleached bones in the sand
  const boneMat = std(0xa89c82, 0.85);
  for (let i = 0; i < 18; i++) {
    const a = rand(0, 6.28), r = rand(4, 16);
    mesh(new THREE.CylinderGeometry(0.04, 0.05, rand(0.4, 0.9), 6), boneMat, fixed, [Math.sin(a) * r, groundH(Math.sin(a) * r, Math.cos(a) * r) + 0.03, Math.cos(a) * r], [Math.PI / 2, 0, rand(0, 3)]);
  }
  // banners
  const clothMat = std(0x8f2018, 0.97, 0, { side: THREE.DoubleSide });
  for (const a of [Math.PI + 0.55, Math.PI - 0.55, 0.0]) {
    const r = 18.0;
    mesh(new THREE.CylinderGeometry(0.06, 0.06, 7.5, 6), darkWood, fixed, [Math.sin(a) * r, 3.75, Math.cos(a) * r]);
    const cloth = mesh(new THREE.PlaneGeometry(1.1, 2.4, 4, 8), clothMat, scene, [Math.sin(a) * (r - 0.05), 5.9, Math.cos(a) * (r - 0.05)], [0, a + Math.PI, 0]);
    banners.push({ m: cloth, base: cloth.geometry.attributes.position.array.slice(), ph: rand(0, 6) });
  }
  bakeStatic(fixed);
})();

// Bunting round the stockade: ropes slung from pole to pole with rows of bright pennants. One instanced mesh, waved by the
// wind in the vertex shader (the same wind as the grass), so it is a single draw call and costs the CPU nothing.
unseeded(() => {
  const POLES = 18, PER = TOUCH ? 6 : 9, R0 = 18.05, COLS = [0xd8362a, 0xf2b632, 0x2f6fd0, 0x3f9c4a, 0xf0e6cf];
  const geo = new THREE.BufferGeometry(), W = 0.17, H = 0.52, rows = 4, pos = [], idx = [];
  for (let i = 0; i <= rows; i++) { const t = i / rows, w = W * (1 - t) + 0.004; pos.push(-w, -H * t, 0, w, -H * t, 0); if (i < rows) { const a = i * 2; idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); } }
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setIndex(idx); geo.computeVertexNormals();
  const mat = std(0xffffff, 0.9, 0, { side: THREE.DoubleSide, envMapIntensity: 0.3 }); mat.userData.noPrepass = true;
  mat.customProgramCacheKey = () => 'pennant';
  mat.onBeforeCompile = sh => {
    sh.uniforms.uWind = grassWind;
    sh.vertexShader = 'uniform float uWind;\n' + sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
      vec4 pw = instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
      float gust = 0.55 + 0.45 * sin(uWind * 0.5 + pw.x * 0.12 + pw.z * 0.09), hang = -transformed.y;
      transformed.z += hang * gust * (0.55 + 0.35 * sin(uWind * 5.2 - hang * 7.0 + pw.x * 1.7 + pw.z * 1.3));
      transformed.x += hang * gust * 0.22 * sin(uWind * 3.1 + pw.x * 2.3 - pw.z);
      transformed.y += hang * gust * 0.22;`);
  };
  const spots = [], rope = [], at = (a, y) => new V3(Math.sin(a) * R0, y, Math.cos(a) * R0);
  for (let k = 0; k < POLES; k++) {
    const a0 = (k / POLES) * Math.PI * 2, a1 = ((k + 1) / POLES) * Math.PI * 2;
    if ([a0, a1].some(a => Math.abs(angWrap(a - Math.PI)) < 0.2)) continue; // the gate stays clear
    let prev = null;
    for (let i = 0; i <= PER; i++) {
      const y = u => 5.75 - 0.75 * 4 * u * (1 - u), u = i / PER, p = at(lerp(a0, a1, u), y(u));
      if (prev) rope.push(prev, p); prev = p;
      if (i < PER) { const m = (i + 0.5) / PER, a = lerp(a0, a1, m); spots.push([at(a, y(m)), a, COLS[(k * 2 + i) % COLS.length]]); }
    }
  }
  const im = new THREE.InstancedMesh(geo, mat, spots.length), d = new THREE.Object3D(), c = new THREE.Color();
  spots.forEach(([p, a, col], i) => { d.position.copy(p); d.rotation.set(0, a + Math.PI, 0); d.updateMatrix(); im.setMatrixAt(i, d.matrix); im.setColorAt(i, c.set(col)); });
  im.receiveShadow = true; im.frustumCulled = false; scene.add(im);
  scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(rope), new THREE.LineBasicMaterial({ color: 0x2a1c10 })));
  // soft contact shadows under the crates and barrels
  const cv = document.createElement('canvas'); cv.width = cv.height = 64; const g = cv.getContext('2d'), gr = g.createRadialGradient(32, 32, 6, 32, 32, 32);
  gr.addColorStop(0, 'rgba(10,8,14,.85)'); gr.addColorStop(0.5, 'rgba(10,8,14,.5)'); gr.addColorStop(1, 'rgba(10,8,14,0)'); g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  const discs = obstacles.map(o => {
    const s = o.r * 3.4, q = new THREE.PlaneGeometry(s, s, 6, 6); q.rotateX(-Math.PI / 2); const at = q.attributes.position;
    for (let i = 0; i < at.count; i++) { const x = at.getX(i) + o.x, z = at.getZ(i) + o.z; at.setXYZ(i, x, groundH(x, z) + 0.02, z); } return q;
  });
  const ao = new THREE.Mesh(mergeGeometries(discs), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(cv), transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 }));
  scene.add(ao);
});

// ============================================================ particles
const particleSystems = [];
const pointScale = () => (innerHeight * renderer.getPixelRatio()) / (2 * Math.tan((camera.fov * Math.PI) / 360));
class Particles {
  constructor(max, additive) {
    this.max = max; this.i = 0;
    this.pos = new Float32Array(max * 3); this.col = new Float32Array(max * 3);
    this.alpha = new Float32Array(max); this.size = new Float32Array(max);
    this.vel = new Float32Array(max * 3); this.life = new Float32Array(max); this.maxLife = new Float32Array(max).fill(1);
    this.a0 = new Float32Array(max); this.grav = new Float32Array(max); this.drag = new Float32Array(max);
    this.grow = new Float32Array(max); this.flag = new Uint8Array(max);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    g.setAttribute('pcolor', new THREE.BufferAttribute(this.col, 3));
    g.setAttribute('alpha', new THREE.BufferAttribute(this.alpha, 1));
    g.setAttribute('psize', new THREE.BufferAttribute(this.size, 1));
    this.mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      uniforms: { scale: { value: pointScale() } },
      vertexShader: `attribute vec3 pcolor; attribute float alpha; attribute float psize; uniform float scale;
        varying vec3 vC; varying float vA;
        void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); gl_PointSize = psize * scale / max(0.1, -mv.z);
          gl_Position = projectionMatrix * mv; vC = pcolor; vA = alpha; }`,
      fragmentShader: `varying vec3 vC; varying float vA;
        void main(){ float r = length(gl_PointCoord - 0.5); if (r > 0.5) discard;
          gl_FragColor = vec4(vC, vA * (1.0 - smoothstep(0.1, 0.5, r))); }`
    });
    this.geo = g;
    this.points = new THREE.Points(g, this.mat); this.points.frustumCulled = false;
    scene.add(this.points); particleSystems.push(this);
  }
  emit(p, v, c, size, life, grav = -9.8, drag = 0.5, grow = 0, a = 1, flag = 0) {
    const i = this.i; this.i = (this.i + 1) % this.max; const i3 = i * 3;
    this.pos[i3] = p.x; this.pos[i3 + 1] = p.y; this.pos[i3 + 2] = p.z;
    this.vel[i3] = v.x; this.vel[i3 + 1] = v.y; this.vel[i3 + 2] = v.z;
    this.col[i3] = c[0]; this.col[i3 + 1] = c[1]; this.col[i3 + 2] = c[2];
    this.size[i] = size; this.life[i] = this.maxLife[i] = life; this.a0[i] = a; this.alpha[i] = a;
    this.grav[i] = grav; this.drag[i] = drag; this.grow[i] = grow; this.flag[i] = flag;
  }
  update(dt) {
    let alive = false;
    for (let i = 0; i < this.max; i++) {
      if (this.life[i] <= 0) continue;
      alive = true;
      this.life[i] -= dt;
      if (this.life[i] <= 0) { this.alpha[i] = 0; this.size[i] = 0; continue; }
      const i3 = i * 3, dr = Math.exp(-this.drag[i] * dt);
      this.vel[i3 + 1] += this.grav[i] * dt;
      this.vel[i3] *= dr; this.vel[i3 + 1] *= dr; this.vel[i3 + 2] *= dr;
      this.pos[i3] += this.vel[i3] * dt; this.pos[i3 + 1] += this.vel[i3 + 1] * dt; this.pos[i3 + 2] += this.vel[i3 + 2] * dt;
      const gy = this.pos[i3 + 1] < 0.6 ? groundH(this.pos[i3], this.pos[i3 + 2]) + 0.03 : -1;
      if (this.pos[i3 + 1] < gy) {
        this.pos[i3 + 1] = gy;
        if (this.flag[i] === 1) { addDecal(this.pos[i3], this.pos[i3 + 2], rand(0.05, 0.16)); this.flag[i] = 0; this.life[i] = Math.min(this.life[i], 0.15); }
        this.vel[i3 + 1] = 0; this.vel[i3] *= 0.4; this.vel[i3 + 2] *= 0.4;
      }
      const k = this.life[i] / this.maxLife[i];
      this.alpha[i] = this.a0[i] * Math.min(1, k * 1.6);
      this.size[i] = Math.max(0, this.size[i] + this.grow[i] * dt);
    }
    if (alive || this.wasAlive) for (const n of ['position', 'pcolor', 'alpha', 'psize']) this.geo.attributes[n].needsUpdate = true;
    this.wasAlive = alive;
  }
}
const fxNorm = new Particles(1000, false); // blood, feathers, rain splashes: these need the ground under them, so they stay on the CPU

// ---- GPU particles: fire, sparks, dust, smoke and impact flashes
// A particle's whole flight follows from how it was thrown, so it is written to the buffer once, when it is born, and the
// vertex shader works out where it is from its age (drag and gravity have a closed form). Nothing runs per particle on the
// CPU, and only the new ones are uploaded. Each is a camera-facing quad that can stretch along its flight, so sparks are
// streaks. Shapes: 0 a soft puff, 1 a ring (shock wave), 2 a four-pointed flash.
class GpuParticles {
  constructor(max, additive) {
    this.max = max; this.i = 0; this.t = 0; this.until = -1; this.lo = Infinity; this.hi = -1;
    const S = this.S = 20, g = this.geo = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]);
    this.data = new Float32Array(max * S); for (let i = 0; i < max; i++) this.data[i * S + 3] = -1e6;
    const b = this.buf = new THREE.InstancedInterleavedBuffer(this.data, S); b.setUsage(THREE.DynamicDrawUsage);
    ['aPos', 'aVel', 'aCol', 'aMove', 'aLook'].forEach((n, k) => g.setAttribute(n, new THREE.InterleavedBufferAttribute(b, 4, k * 4)));
    g.instanceCount = max;
    this.mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending, uniforms: { uT: { value: 0 } },
      vertexShader: `attribute vec4 aPos, aVel, aCol, aMove, aLook; uniform float uT; varying vec4 vC; varying vec2 vQ; varying float vShape;
        void main(){
          float t = uT - aPos.w, life = aVel.w;                                   // aPos: place, birth · aVel: velocity, life
          if (t < 0.0 || t >= life) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
          float d = max(aMove.w, 0.01), e = exp(-d * t); vec3 g = vec3(0.0, aMove.z / d, 0.0); // aMove: size, growth, gravity, drag
          vec3 p = aPos.xyz + g * t + (aVel.xyz - g) * (1.0 - e) / d, v = g + (aVel.xyz - g) * e;
          if (p.y < aLook.z) { p.y = aLook.z; v = vec3(0.0); }                     // aLook: stretch, shape, the ground's height
          float size = max(0.0, aMove.x + aMove.y * t);
          vec4 mv = viewMatrix * vec4(p, 1.0); vec2 vv = (viewMatrix * vec4(v, 0.0)).xy; float s = length(vv);
          vec2 al = s > 0.001 ? vv / s : vec2(0.0, 1.0);
          mv.xy += aLook.x > 0.0 ? al * position.y * (size + s * aLook.x) + vec2(al.y, -al.x) * position.x * size : position.xy * size;
          if (aLook.y > 0.5) mv.xyz *= max(0.2, 1.0 - 1.1 / length(mv.xyz)); // flashes and rings burst in front of the body that was struck
          gl_Position = projectionMatrix * mv;
          vC = vec4(aCol.rgb, aCol.a * min(1.0, (1.0 - t / life) * 1.6)); vQ = position.xy; vShape = aLook.y; }`,
      fragmentShader: `varying vec4 vC; varying vec2 vQ; varying float vShape;
        void main(){ float r = length(vQ), a;
          if (vShape < 0.5) a = 1.0 - smoothstep(0.1, 0.5, r);
          else if (vShape < 1.5) a = smoothstep(0.34, 0.46, r) * (1.0 - smoothstep(0.46, 0.5, r));
          else { vec2 q = sqrt(abs(vQ) * 2.0); a = smoothstep(0.0, 0.6, 1.0 - q.x - q.y) * 0.9 + 0.2 * (1.0 - smoothstep(0.0, 0.3, r)); }
          if (a < 0.004) discard;
          gl_FragColor = vec4(vC.rgb, vC.a * a); }`,
    });
    const m = this.mesh = new THREE.Mesh(g, this.mat); m.frustumCulled = false; m.renderOrder = 3; scene.add(m);
    m.onBeforeRender = () => { this.lo = Infinity; this.hi = -1; }; // what was new has just been uploaded
  }
  emit(p, v, c, size, life, grav = -9.8, drag = 0.5, grow = 0, a = 1, stretch = 0, shape = 0) {
    const i = this.i, D = this.data, o = i * this.S; this.i = (i + 1) % this.max;
    D[o] = p.x; D[o + 1] = p.y; D[o + 2] = p.z; D[o + 3] = this.t;
    D[o + 4] = v.x; D[o + 5] = v.y; D[o + 6] = v.z; D[o + 7] = life;
    D[o + 8] = c[0]; D[o + 9] = c[1]; D[o + 10] = c[2]; D[o + 11] = a;
    D[o + 12] = size; D[o + 13] = grow; D[o + 14] = grav; D[o + 15] = drag;
    D[o + 16] = stretch; D[o + 17] = shape; D[o + 18] = groundH(p.x, p.z) + 0.03; D[o + 19] = 0;
    this.until = Math.max(this.until, this.t + life);
    this.lo = Math.min(this.lo, i); this.hi = Math.max(this.hi, i);
    this.buf.clearUpdateRanges(); this.buf.addUpdateRange(this.lo * this.S, (this.hi - this.lo + 1) * this.S); this.buf.needsUpdate = true;
  }
  update(dt) { this.t += dt; this.mat.uniforms.uT.value = this.t; this.mesh.visible = this.t < this.until || time < 1; }
}
for (let i = 0; i < 12; i++) Math.random(); // the draws the old fire particles took, so the town stays as it was
const fxAdd = unseeded(() => new GpuParticles(1800, true));   // fire, sparks, embers, flashes
const fxDust = unseeded(() => new GpuParticles(700, false));  // dust, smoke

// ---- marks on the ground: boot prints, the birds' three-toed tracks, scuffs where feet slid or a body landed, and scorch
// marks. One instanced mesh with a small atlas (one draw call for all of them); each lies along the slope and fades with
// age, and the oldest is reused.
const Marks = unseeded(() => {
  const N = TOUCH ? 120 : 260, T = 128, c = document.createElement('canvas'); c.width = T * 4; c.height = T;
  const g = c.getContext('2d'), rnd = realRandom, el = (x, y, rx, ry, q = 0) => { g.beginPath(); g.ellipse(x, y, rx, ry, q, 0, 7); g.fill(); };
  g.fillStyle = '#fff'; g.filter = 'blur(2px)';
  el(64, 42, 20, 32); el(64, 98, 15, 17); // 0: a boot, toe up: sole and heel
  g.globalCompositeOperation = 'destination-out'; g.filter = 'blur(1px)'; for (let i = 0; i < 5; i++) g.fillRect(42, 20 + i * 11, 44, 2.5); g.globalCompositeOperation = 'source-over';
  g.filter = 'blur(2px)'; g.strokeStyle = '#fff'; g.lineCap = 'round'; // 1: three toes, a spur and claw points
  for (const [q, l] of [[-0.62, 52], [0, 64], [0.62, 52], [Math.PI, 26]]) { const x = T * 1.5, y = 84; g.lineWidth = 11; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.sin(q) * l * 0.8, y - Math.cos(q) * l * 0.8); g.stroke(); g.lineWidth = 4; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.sin(q) * l * 1.1, y - Math.cos(q) * l * 1.1); g.stroke(); }
  for (let i = 0; i < 26; i++) { const x = T * 2 + 64 + (rnd() - 0.5) * 62, y = 18 + rnd() * 40; g.strokeStyle = `rgba(255,255,255,${0.2 + rnd() * 0.6})`; g.lineWidth = 1.5 + rnd() * 5; g.beginPath(); g.moveTo(x, y); g.lineTo(x + (rnd() - 0.5) * 9, y + 25 + rnd() * 42); g.stroke(); } // 2: a scuff
  g.filter = 'none'; { const x = T * 3.5, gr = g.createRadialGradient(x, 64, 0, x, 64, 50); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.45, 'rgba(255,255,255,.85)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(T * 3, 0, T, T); // 3: a scorch, burnt outward in rays
    g.filter = 'blur(1px)'; for (let i = 0; i < 34; i++) { const q = rnd() * 6.28, l = 34 + rnd() * 26; g.strokeStyle = `rgba(255,255,255,${0.2 + rnd() * 0.5})`; g.lineWidth = 1 + rnd() * 3; g.beginPath(); g.moveTo(x + Math.cos(q) * 22, 64 + Math.sin(q) * 22); g.lineTo(x + Math.cos(q) * l, 64 + Math.sin(q) * l); g.stroke(); } }
  const tex = new THREE.CanvasTexture(c); tex.anisotropy = 4;
  const geo = new THREE.PlaneGeometry(1, 1); geo.rotateX(-Math.PI / 2); geo.rotateY(Math.PI); // the top of the picture points along +Z
  const info = new THREE.InstancedBufferAttribute(new Float32Array(N * 3).fill(-1e6), 3); geo.setAttribute('aMark', info); // tile, born, life
  const mat = new THREE.MeshLambertMaterial({ map: tex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -2 });
  const uT = { value: 0 };
  mat.onBeforeCompile = sh => {
    sh.uniforms.uT = uT;
    sh.vertexShader = 'attribute vec3 aMark; uniform float uT; varying float vMark;\n' + sh.vertexShader
      .replace('#include <uv_vertex>', '#include <uv_vertex>\n  vMapUv = vec2((uv.x + aMark.x) * 0.25, uv.y); vMark = (aMark.x > 2.5 ? 0.92 : 0.5) * (1.0 - smoothstep(0.55, 1.0, (uT - aMark.y) / max(aMark.z, 0.001)));');
    sh.fragmentShader = 'varying float vMark;\n' + sh.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\n  diffuseColor.a *= vMark; if (diffuseColor.a < 0.01) discard;');
  };
  const m = new THREE.InstancedMesh(geo, mat, N); m.frustumCulled = false; m.receiveShadow = true; m.renderOrder = 1;
  const M = new THREE.Matrix4(), q = new THREE.Quaternion(), q2 = new THREE.Quaternion(), n = new V3(), pos = new V3(), scl = new V3(), col = new THREE.Color();
  const zero = new THREE.Matrix4().makeScale(0, 0, 0); for (let i = 0; i < N; i++) { m.setMatrixAt(i, zero); m.setColorAt(i, col.set(0)); }
  scene.add(m); let at = 0;
  function add(tile, x, z, yaw, w, l, color, life) {
    if (Math.hypot(x, z) > 18) return;
    const e = 0.12; n.set(groundH(x - e, z) - groundH(x + e, z), 2 * e, groundH(x, z - e) - groundH(x, z + e)).normalize();
    q.setFromUnitVectors(UP, n).multiply(q2.setFromAxisAngle(UP, yaw));
    M.compose(pos.set(x, groundH(x, z) + 0.012, z), q, scl.set(w, 1, l));
    m.setMatrixAt(at, M); m.setColorAt(at, col.set(color)); info.setXYZ(at, tile, time, life);
    m.instanceMatrix.needsUpdate = m.instanceColor.needsUpdate = info.needsUpdate = true; at = (at + 1) % N;
  }
  return {
    boot: (x, z, yaw) => add(0, x, z, yaw, 0.17, 0.33, 0x2a1d10, 26),
    claw: (x, z, yaw, s) => add(1, x, z, yaw, 0.62 * s, 0.62 * s, 0x2a1d10, 26),
    scuff: (x, z, yaw, s = 1) => add(2, x, z, yaw, 0.7 * s, 1.15 * s, 0x33230f, 22),
    scorch: (x, z, s = 1) => add(3, x, z, realRandom() * 6.28, 2.1 * s, 2.1 * s, 0x080605, 55),
    update() { uT.value = time; },
    clear() { for (let i = 0; i < N; i++) m.setMatrixAt(i, zero); m.instanceMatrix.needsUpdate = true; },
  };
});

// Blood on the ground, matte because it soaks into the earth (a glossy one mirrored the sky and turned pale): ragged splashes with flung drops and a thin, soaked-in rim, never two quite alike. Small ones are
// flat cards; the pool under a fallen beast is a fine mesh laid over the terrain, so no hump cuts through it.
const decalGeo = new THREE.PlaneGeometry(2, 2); decalGeo.rotateX(-Math.PI / 2);
const decals = [];
for (let i = 0; i < 160; i++) {
  const m = new THREE.Mesh(decalGeo, new THREE.MeshLambertMaterial({ color: 0x3a0806, transparent: true, opacity: 0.88, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 }));
  m.visible = false; m.receiveShadow = true; scene.add(m); decals.push(m);
}
const pools = [];
{ // drawn with real randomness: the seeded sequence builds the town, and drawing from it here would rearrange that
  const seeded = Math.random; Math.random = realRandom;
  const splats = [0, 1, 2, 3].map(() => {
    const S = 256, c = document.createElement('canvas'); c.width = c.height = S;
    const g = c.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, S, S);
    const ph = [2, 3, 5, 8].map(n => [n, rand(0, 6.28), rand(0.3, 1) * 0.2 / Math.sqrt(n)]);
    const edge = a => 78 * (1 + ph.reduce((q, [n, o, k]) => q + Math.sin(a * n + o) * k, 0));
    const blob = k => { g.beginPath(); for (let i = 0; i <= 90; i++) { const a = i / 90 * Math.PI * 2, r = edge(a) * k; g.lineTo(S / 2 + Math.cos(a) * r, S / 2 + Math.sin(a) * r); } g.fill(); };
    for (const [k, v, blur] of [[1.06, 95, 7], [0.98, 190, 3], [0.82, 255, 9]]) { g.filter = `blur(${blur}px)`; g.fillStyle = `rgb(${v},${v},${v})`; blob(k); }
    g.filter = 'blur(1px)'; // drops flung off the edge
    for (let i = 0; i < 22; i++) {
      const a = rand(0, 6.28), d = Math.min(118, edge(a) * rand(1.04, 1.5)), r = rand(1, 5) * (1.3 - d / 130), v = Math.round(rand(150, 235));
      g.fillStyle = `rgb(${v},${v},${v})`; g.beginPath(); g.ellipse(S / 2 + Math.cos(a) * d, S / 2 + Math.sin(a) * d, r * rand(1, 2), r, a, 0, 7); g.fill();
    }
    const t = new THREE.CanvasTexture(c); t.anisotropy = 4; return t;
  });
  decals.forEach((m, i) => { m.material.alphaMap = splats[i % splats.length]; });
  for (let i = 0; i < 8; i++) {
    const mat = decals[i].material.clone(); mat.opacity = 0.94;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2, 24, 24), mat);
    m.userData.flat = m.geometry.attributes.position.array.slice();
    m.visible = false; m.receiveShadow = true; scene.add(m); pools.push(m);
  }
  Math.random = seeded;
}
let decalIdx = 0, poolIdx = 0;
function addDecal(x, z, s) {
  const m = decals[decalIdx]; decalIdx = (decalIdx + 1) % decals.length;
  s *= 1.6; // the splash fills about 60 % of its card
  m.position.set(x, groundH(x, z) + 0.011 + Math.random() * 0.004, z);
  m.scale.set(s, 1, s * rand(0.6, 1)); m.rotation.y = rand(0, 6.28);
  m.visible = true;
}
function addPool(x, z, s) {
  net.note('addPool', addPool, [x, z, s]);
  const m = pools[poolIdx]; poolIdx = (poolIdx + 1) % pools.length;
  const at = m.geometry.attributes.position, f = m.userData.flat, a = rand(0, 6.28), c = Math.cos(a), n = Math.sin(a);
  const w = s * 1.6, h = w * rand(0.7, 1);
  for (let i = 0; i < at.count; i++) {
    const u = f[i * 3] * w, v = f[i * 3 + 1] * h, px = u * c - v * n, pz = -(u * n + v * c);
    at.setXYZ(i, px, groundH(x + px, z + pz) + 0.02, pz);
  }
  at.needsUpdate = true; m.geometry.computeVertexNormals(); m.geometry.computeBoundingSphere();
  m.position.set(x, 0, z); m.visible = true;
}
const tmpV = new V3(), tmpV2 = new V3();
function bloodBurst(p, dir, n) {
  for (let i = 0; i < n; i++) {
    const v = tmpV.set(dir.x * rand(1, 4.5) + rand(-1.6, 1.6), rand(0.6, 3.6), dir.z * rand(1, 4.5) + rand(-1.6, 1.6));
    const s = rand(0.45, 1);
    fxNorm.emit(p, v, [0.42 * s, 0.02, 0.02], rand(0.05, 0.13), rand(0.6, 1.1), -11, 0.6, 0, 0.95, Math.random() < 0.6 ? 1 : 0);
  }
}
function sparks(p, n) {
  for (let i = 0; i < n; i++) {
    fxAdd.emit(p, tmpV.set(rand(-5, 5), rand(1, 5), rand(-5, 5)), [1.0, rand(0.6, 0.9), 0.4], rand(0.02, 0.045), rand(0.15, 0.45), -12, 1.5, 0, 1, 0.035);
  }
}
// The moment of impact: a four-pointed flash, streaks thrown along the blow, and for the big ones a ring going out
function impact(p, dir, power = 1, col = [1.0, 0.72, 0.32]) {
  const still = tmpV.set(0, 0, 0);
  fxAdd.emit(p, still, [1, 0.95, 0.82], 0.6 + 0.55 * power, 0.09 + 0.04 * power, 0, 0, 4, 0.95, 0, 2);
  fxAdd.emit(p, still, col, 0.7 + 0.5 * power, 0.12, 0, 0, 3, 0.55);
  if (power > 0.9) fxAdd.emit(p, still, col, 0.4, 0.26, 0, 0, 9 * power, 0.7, 0, 1);
  for (let i = 0, n = 8 + 12 * power | 0; i < n; i++) {
    const s = rand(3, 8) * (0.7 + 0.4 * power);
    fxAdd.emit(p, tmpV.set(dir.x * s + rand(-2.6, 2.6), rand(-0.5, 4), dir.z * s + rand(-2.6, 2.6)), [col[0], col[1] * rand(0.8, 1.1), col[2]], rand(0.025, 0.05), rand(0.12, 0.32), -9, 3, 0, 1, 0.04);
  }
}
function dust(p, n, spread = 0.5, strength = 1) {
  if (n > 2) net.note('dust', dust, [p, n, spread, strength]);
  for (let i = 0; i < n; i++) {
    tmpV2.set(p.x + rand(-spread, spread), 0.1, p.z + rand(-spread, spread));
    fxDust.emit(tmpV2, tmpV.set(rand(-1, 1) * strength, rand(0.2, 0.9) * strength, rand(-1, 1) * strength), [0.62, 0.48, 0.31], rand(0.25, 0.5), rand(0.5, 1.0), 0.15, 2.0, 0.9, 0.34 * (1 - 0.7 * groundWet.value)); // little dust off wet ground
  }
}
function feathers(p, n, col) {
  for (let i = 0; i < n; i++) {
    fxNorm.emit(p, tmpV.set(rand(-2, 2), rand(0.5, 2.5), rand(-2, 2)), col, rand(0.07, 0.12), rand(1.2, 2.2), -1.2, 2.5, 0, 0.9);
  }
}

// sword trail
class Trail {
  constructor() {
    this.N = 22; this.samples = [];
    this.posArr = new Float32Array(this.N * 2 * 3); this.aArr = new Float32Array(this.N * 2);
    const idx = [];
    for (let i = 0; i < this.N - 1; i++) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.posArr, 3));
    this.geo.setAttribute('alpha', new THREE.BufferAttribute(this.aArr, 1));
    this.geo.setIndex(idx);
    this.mesh = new THREE.Mesh(this.geo, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
      uniforms: { col: { value: new THREE.Color(1.0, 0.86, 0.66) } },
      vertexShader: `attribute float alpha; varying float vA; void main(){ vA = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
      fragmentShader: `uniform vec3 col; varying float vA; void main(){ gl_FragColor = vec4(col, vA); }`
    }));
    this.mesh.frustumCulled = false; scene.add(this.mesh);
  }
  push(b, t, strength = 1) {
    this.samples.unshift({ b: b.clone(), t: t.clone(), age: 0, s: strength });
    if (this.samples.length > this.N) this.samples.pop();
  }
  update(dt) {
    for (const s of this.samples) s.age += dt;
    while (this.samples.length && this.samples[this.samples.length - 1].age > 0.17) this.samples.pop();
    const n = this.samples.length;
    for (let i = 0; i < this.N; i++) {
      const s = this.samples[Math.min(i, n - 1)];
      const o = i * 6;
      if (!s) { this.aArr[i * 2] = this.aArr[i * 2 + 1] = 0; continue; }
      this.posArr[o] = s.b.x; this.posArr[o + 1] = s.b.y; this.posArr[o + 2] = s.b.z;
      this.posArr[o + 3] = s.t.x; this.posArr[o + 4] = s.t.y; this.posArr[o + 5] = s.t.z;
      const a = i < n ? Math.max(0, 1 - s.age / 0.17) * (1 - i / this.N) * 0.6 * s.s : 0;
      this.aArr[i * 2] = a * 0.15; this.aArr[i * 2 + 1] = a;
    }
    this.geo.setDrawRange(0, Math.max(0, n - 1) * 6);
    this.geo.attributes.position.needsUpdate = true; this.geo.attributes.alpha.needsUpdate = true;
  }
}
const trail = new Trail();

// where the ground's contact shadows lie this frame: the bodies first (the grass parts for these), then each foot
const lowFoot = (a, b) => (a.matrixWorld.elements[13] < b.matrixWorld.elements[13] ? a : b); // the one that is down
function updateContacts() {
  const foot = (i, o, r) => { const e = o.matrixWorld.elements, h = e[13] - groundH(e[12], e[14]); contacts[i].set(e[12], e[14], r, 0.8 * (1 - smoothstep(0.12 * r / 0.22, 0.6, h))); };
  const lying = P.state === 'down' || P.state === 'dead';
  contacts[0].set(P.pos.x, P.pos.z, lying ? 1.0 : 0.6, 0.5 * (1 - clamp(P.jy / 1.2, 0, 0.8)));
  const feet = CONTACTS > 5;
  if (feet) { if (hero.j.lAn && !lying) { foot(5, hero.j.lAn, 0.22); foot(6, hero.j.rAn, 0.22); } else contacts[5].w = contacts[6].w = 0; }
  for (let k = 0; k < 4; k++) {
    const e = beasts[k], R = e?.rig;
    if (!e) { contacts[1 + k].w = 0; if (feet) contacts[7 + k * 2].w = contacts[8 + k * 2].w = 0; continue; }
    const [ex, ez] = e.middle(); contacts[1 + k].set(ex, ez, 1.05 * e.s, 0.6 * (1 - clamp((R.body.position.y - 1.25) * 0.8, 0, 0.7)));
    if (feet) { if (!e.dead) { foot(7 + k * 2, R.lAn, 0.32 * e.s); foot(8 + k * 2, R.rAn, 0.32 * e.s); } else contacts[7 + k * 2].w = contacts[8 + k * 2].w = 0; }
  }
}
// Now and then the barrier grounds itself in the arena: a bolt well away from everyone, a burst of blue sparks, and a
// scorch mark that stays for a while. It hurts nobody. Every half minute or so under a clear sky, more often in a storm.
const ArenaBolt = unseeded(() => {
  const SEG = 16, pos = new Float32Array((SEG + 1) * 4 * 3), across = [], idx = [];
  for (let l = 0; l < 2; l++) for (let i = 0; i <= SEG; i++) { across.push(-1, l, 1, l); if (i < SEG) { const a = (l * (SEG + 1) + i) * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); } }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('across', new THREE.Float32BufferAttribute(across, 2)); geo.setIndex(idx);
  const mat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: { k: { value: 0 } },
    vertexShader: 'attribute vec2 across; varying vec2 vA; void main(){ vA = across; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float k; varying vec2 vA; void main(){ float e = 1.0 - abs(vA.x); gl_FragColor = vA.y < 0.5 ? vec4(0.45, 0.62, 1.0, e * e * 0.55 * k) : vec4(0.92, 0.96, 1.0, min(1.0, e * 2.0) * k); }' });
  const m = new THREE.Mesh(geo, mat); m.frustumCulled = false; m.renderOrder = 4; scene.add(m);
  let next = 18, life = 0, first = true; const LIFE = 0.34, a = new V3(), still = new V3();
  function strike(x, z) {
    const cp = camWorldPos(tmpV);
    const y0 = groundH(x, z), rx = cp.z - z, rz = x - cp.x, l = Math.hypot(rx, rz) || 1, pts = [];
    for (let i = 0; i <= SEG; i++) { const t = i / SEG, w = Math.min(1, t * 5) * 1.7; pts.push([x + rand(-w, w) + t * 9, y0 + 46 * t ** 1.3, z + rand(-w, w) - t * 6]); }
    for (let k = 0; k < 2; k++) pts.forEach(([px, py, pz], i) => { const w = k ? 0.07 : 0.6; for (const s of [0, 1]) { const o = ((k * (SEG + 1) + i) * 2 + s) * 3, q = (s ? w : -w); pos[o] = px + rx / l * q; pos[o + 1] = py; pos[o + 2] = pz + rz / l * q; } });
    geo.attributes.position.needsUpdate = true; life = LIFE;
    a.set(x, y0 + 0.15, z);
    fxAdd.emit(a, still, [0.5, 0.68, 1], 4.5, 0.3, 0, 0, 3, 0.6); fxAdd.emit(a, still, [0.6, 0.76, 1], 0.6, 0.4, 0, 0, 11, 0.8, 0, 1);
    for (let i = 0; i < 46; i++) fxAdd.emit(a, tmpV.set(rand(-6, 6), rand(1.5, 8), rand(-6, 6)), [0.55, 0.72, 1], rand(0.03, 0.06), rand(0.25, 0.7), -11, 1.6, 0, 1, 0.04);
    for (let i = 0; i < 10; i++) fxDust.emit(a, tmpV.set(rand(-0.5, 0.5), rand(0.5, 1.6), rand(-0.5, 0.5)), [0.2, 0.19, 0.2], rand(0.4, 0.7), rand(1.2, 2.4), 0.2, 1.2, 0.7, 0.35);
    Marks.scorch(x, z, rand(0.8, 1.15));
    const f = skyU; f.flash.value = 1; f.flashDir.value.set(x, 40, z).normalize();
    const d = Math.hypot(x - P.pos.x, z - P.pos.z); shake = Math.max(shake, 0.3 * clamp(1.4 - d / 16, 0.2, 1)); SFX.zap?.(1, 0); SFX.thud?.();
  }
  return {
    strike,
    update(dt) {
      m.visible = life > 0 || first; first = false;
      if (life > 0) { life -= dt; mat.uniforms.k.value = Math.max(0, life / LIFE) * (0.55 + 0.45 * Math.sin(life * 95)); }
      if (game.state !== 'play' && game.state !== 'between' || (next -= dt) > 0) return;
      next = lerp(rand(24, 42), rand(8, 15), Weather.agitation);
      camera.getWorldDirection(a); const view = Math.atan2(a.x, a.z);
      for (let i = 0; i < 12; i++) { // somewhere in view, clear of everyone and of the wall
        const q = view + rand(-0.6, 0.6), d = rand(6, 16), x = P.pos.x + Math.sin(q) * d, z = P.pos.z + Math.cos(q) * d;
        if (Math.hypot(x, z) > 15.5 || beasts.some(e => Math.hypot(e.pos.x - x, e.pos.z - z) < 4.5)) continue;
        strike(x, z); break;
      }
    },
  };
});

// ============================================================ torches
const torches = [];
(function buildTorches() {
  const angles = [0.4, 1.15, 1.95, 2.6, -0.4, -1.15, -1.95, -2.6];
  const postMat = darkWood, ironMat = rustM, torchPosts = new THREE.Group();
  angles.forEach((a, i) => {
    const r = 17.5, x = Math.sin(a) * r, z = Math.cos(a) * r;
    mesh(new THREE.CylinderGeometry(0.08, 0.1, 2.7, 7), postMat, torchPosts, [x, 1.35, z]);
    mesh(new THREE.CylinderGeometry(0.22, 0.1, 0.25, 10, 1, true), ironMat, torchPosts, [x, 2.78, z]);
    const t = { p: new V3(x, 2.95, z), acc: 0, seed: rand(0, 100), light: null };
    if (i % 2 === 0) {
      t.light = new THREE.PointLight(0xff8a3c, 10, 12, 1.7);
      t.light.position.copy(t.p).add(new V3(-x * 0.03, 0.3, -z * 0.03));
      scene.add(t.light);
    }
    torches.push(t);
  });
  bakeStatic(torchPosts);
})();
function updateTorches(dt, time) {
  for (const t of torches) {
    t.acc += dt * 46;
    while (t.acc > 1) {
      t.acc--;
      tmpV2.set(t.p.x + rand(-0.12, 0.12), t.p.y + rand(-0.05, 0.1), t.p.z + rand(-0.12, 0.12));
      const hot = Math.random();
      fxAdd.emit(tmpV2, tmpV.set(rand(-0.2, 0.2), rand(0.8, 1.8), rand(-0.2, 0.2)), [1.0, 0.35 + hot * 0.35, 0.08 + hot * 0.1], rand(0.25, 0.45), rand(0.35, 0.6), 1.5, 1.5, -0.5, 0.75);
      if (Math.random() < 0.04) fxAdd.emit(tmpV2, tmpV.set(rand(-0.6, 0.6), rand(1.5, 3), rand(-0.6, 0.6)), [1, 0.55, 0.2], 0.04, rand(1.5, 2.8), 0.4, 0.4);
      if (Math.random() < 0.08) fxDust.emit(tmpV2.setY(t.p.y + 0.5), tmpV.set(rand(-0.2, 0.2), 1.1, rand(-0.2, 0.2)), [0.12, 0.1, 0.1], 0.4, 1.6, 0.2, 0.6, 0.6, 0.25);
    }
    if (t.light) {
      const f = Math.sin(time * 11 + t.seed) * 0.5 + Math.sin(time * 23.7 + t.seed * 2) * 0.3 + Math.sin(time * 5.3 + t.seed) * 0.2;
      t.light.intensity = 10 * (0.85 + 0.15 * f) * Daylight.torch;
    }
  }
}

// ============================================================ day and night
// The sun follows the player's own clock: up at 6:00, highest at noon, down at 18:00, with a golden hour either side;
// at night the moon (opposite the sun) lights the arena faintly in blue, the stars come out and the torches carry the
// scene. ?hour=21.5 in the URL (or __game.setHour) fixes the time, for testing.
const Daylight = (() => {
  const q = new URLSearchParams(location.search);
  let fixed = q.has('hour') ? parseFloat(q.get('hour')) : null;
  const st = { hour: 12, rim: 0.5, day: 1, dusk: 0, night: 0, torch: 1, sunI: 2.75, fillI: 1.1, hemiI: 0.55, fog: new THREE.Color(0x8e9296), fogWet: new THREE.Color(0x676d71) };
  const SUN_C = new THREE.Color(0xffe6b8), DUSK_C = new THREE.Color(0xff8a48), MOON_C = new THREE.Color(0x9fb4e0);
  const HEMI_DAY = new THREE.Color(0xbcd8ff), HEMI_NIGHT = new THREE.Color(0x5670b4), GROUND_DAY = new THREE.Color(0x9a7a4c), GROUND_NIGHT = new THREE.Color(0x1c1914);
  const FOG_DAY = new THREE.Color(0x9fb8cc), FOG_NIGHT = new THREE.Color(0x141922), FOG_DUSK = new THREE.Color(0x9a7f70);
  const moon = new V3();
  function update() {
    const now = new Date();
    const h = fixed ?? now.getHours() + now.getMinutes() / 60 + now.getSeconds() / 3600;
    st.hour = h;
    const el = Math.sin((h - 6) / 12 * Math.PI) * 0.95;         // sun elevation (rad): about 54° at noon, -54° at midnight
    const az = (h / 24) * Math.PI * 2 + 0.6;
    SUN_DIR.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    moon.set(-SUN_DIR.x, Math.max(0.6, -SUN_DIR.y), -SUN_DIR.z).normalize(); // kept high, so the palisade never shades the whole floor
    st.day = smoothstep(-0.14, 0.22, SUN_DIR.y); st.night = 1 - st.day;
    st.dusk = Math.exp(-(((SUN_DIR.y - 0.04) / 0.16) ** 2));
    // one directional light: the sun while it is up, the moon after it sets (it is dim around the switch, so no pop)
    if (SUN_DIR.y > 0.0) {
      sun.position.copy(SUN_DIR).multiplyScalar(60); sun.color.copy(SUN_C).lerp(DUSK_C, st.dusk);
      st.sunI = 3.5 * smoothstep(0.0, 0.2, SUN_DIR.y);
    } else {
      sun.position.copy(moon).multiplyScalar(60); sun.color.copy(MOON_C);
      st.sunI = 1.45 * smoothstep(0.0, 0.18, -SUN_DIR.y); // a bright moon: the fight has to stay readable at night
    }
    // moonlit nights: dark, but you can still read the fight; the cold back light keeps rims on the hero and the beasts
    // twilight: the sun is on the horizon and the moon not yet up, so neither lights much; the glowing sky does, so the
    // sky light rises around the switch (without it, dawn and dusk were darker than midnight)
    const twi = Math.exp(-((SUN_DIR.y / 0.12) ** 2)), TWI_F = 1.6;
    st.fillI = 1.1 * lerp(0.5, 1, st.day) * (1 + TWI_F * 0.5 * twi); st.hemiI = 1.05 * lerp(1.15, 1, st.day) * (1 + TWI_F * twi);
    hemi.color.copy(HEMI_NIGHT).lerp(HEMI_DAY, st.day); hemi.groundColor.copy(GROUND_NIGHT).lerp(GROUND_DAY, st.day);
    st.fog.copy(FOG_NIGHT).lerp(FOG_DAY, st.day).lerp(FOG_DUSK, st.dusk * 0.55);
    st.fogWet.copy(FOG_NIGHT).lerp(new THREE.Color(0x676d71), st.day);
    st.torch = 1 + 0.9 * st.night;
    st.rim = lerp(0.16, 0.34, st.day) + 0.2 * st.dusk; // the fighters' rim light: less at night, when it already stands out against the dark
    const u = skyU; u.dayK.value = st.day; u.duskK.value = st.dusk; u.moonDir.value.copy(moon);
    let bright = 1; try { bright = settings.bright; } catch (e) { /* settings aren't loaded yet on the first call */ }
    renderer.toneMappingExposure = 1.0 * bright * (1 + 0.5 * st.night);
  }
  update();
  return { st, update, get torch() { return st.torch; }, setHour(hh) { fixed = hh; update(); } };
})();

// ============================================================ weather
// After medieval-sim's dynamic weather: dry spells and showers take turns. Clouds build up over half a minute and close
// into a grey lid, the sun is buried, the haze thickens and the light goes flat; then the rain comes, as streaks falling
// through a box that travels with the camera, splashes in the sand and a hiss over everything. The sand, stone and wood
// darken and turn slick while it rains and dry out slowly afterwards. Pause menu: Changing / Dry / Rain.
const Weather = (() => {
  const wx = { cloud: 0, rain: 0, wet: 0, want: false, t: rand(70, 160) };
  const FOG_D = 0.0058; // fog colours come from the time of day (Daylight)
  const smooth = x => x * x * (3 - 2 * x);
  // surfaces that get wet: [material, dry roughness]
  const wetMats = [stoneM, logMat, darkWood, darkWoodI].map(m => [m, m.roughness, m.color.clone()]); // the ground has its own, patchy wetness (wetGround)
  let bakedOC = 0, bakedDay = 1, bakedDusk = 0, lastWet = -1;
  const N = TOUCH ? 700 : 1500, BOX = [30, 18, 30], FALL = 14, WIND = [2.4, 1.0], LEN = 0.6;
  const SPLASH_COL = [0.62, 0.64, 0.66];
  // Static GPU rain geometry: each drop is 2 vertices sharing the same random seed, animated in the vertex shader
  const seeds = new Float32Array(N * 6), ends = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    const sx = Math.random(), sy = Math.random(), sz = Math.random(), o = i * 6;
    seeds[o] = seeds[o + 3] = sx; seeds[o + 1] = seeds[o + 4] = sy; seeds[o + 2] = seeds[o + 5] = sz;
    ends[i * 2] = 0; ends[i * 2 + 1] = 1;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(seeds, 3));
  geo.setAttribute('aEnd', new THREE.BufferAttribute(ends, 1));
  const rainU = { uCam: { value: new V3() }, uTime: { value: 0 }, uOpacity: { value: 0 }, uColor: { value: new THREE.Color(0xb2bcc4) } };
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, uniforms: rainU,
    vertexShader: `attribute float aEnd; uniform vec3 uCam; uniform float uTime;
      void main() {
        const vec3 BOX = vec3(${BOX[0].toFixed(1)}, ${BOX[1].toFixed(1)}, ${BOX[2].toFixed(1)});
        const float FALL = ${FALL.toFixed(1)}, LEN = ${LEN.toFixed(2)};
        const vec2 WIND = vec2(${WIND[0].toFixed(2)}, ${WIND[1].toFixed(2)});
        float y = mod(position.y * BOX.y - mod(uTime * FALL, BOX.y), BOX.y);
        float fallen = BOX.y - y;
        vec2 xz = uCam.xz + mod(position.xz * BOX.xz + fallen * (WIND / FALL) - uCam.xz, BOX.xz) - BOX.xz * 0.5;
        vec3 p = vec3(xz.x, uCam.y - 7.0 + y, xz.y);
        p += vec3(-WIND.x / FALL * LEN, LEN, -WIND.y / FALL * LEN) * aEnd;
        gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
      }`,
    fragmentShader: `uniform vec3 uColor; uniform float uOpacity;
      void main() {
        gl_FragColor = vec4(uColor, uOpacity);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const lines = new THREE.LineSegments(geo, mat); lines.frustumCulled = false; lines.visible = false; scene.add(lines);
  let hiss = null, patter = null, splashAcc = 0;
  function initAudio() { // two noise beds: the hiss of the drops in the air, and a duller patter on sand and wood
    if (hiss || !AC) return;
    const bed = (type, f, q, extra) => {
      const s = AC.createBufferSource(); s.buffer = noiseBuf; s.loop = true;
      const f1 = AC.createBiquadFilter(); f1.type = type; f1.frequency.value = f; f1.Q.value = q;
      const g = AC.createGain(); g.gain.value = 0;
      let n = s.connect(f1); if (extra) { const f2 = AC.createBiquadFilter(); f2.type = 'lowpass'; f2.frequency.value = extra; n = n.connect(f2); }
      n.connect(g).connect(master); s.start(0, Math.random()); return g;
    };
    hiss = bed('highpass', 1300, 0.5, 7000); patter = bed('bandpass', 520, 0.6);
  }
  function setLevel(r) {
    if (!hiss) return;
    hiss.gain.setTargetAtTime(r * 0.16, AC.currentTime, 0.4); patter.gain.setTargetAtTime(r * 0.22, AC.currentTime, 0.4);
  }
  function update(dt, time) {
    const mode = settings.weather;
    if (mode === 'dynamic') { if ((wx.t -= dt) < 0) { wx.want = !wx.want; wx.t = wx.want ? rand(60, 130) : rand(100, 220); } }
    else wx.want = mode === 'rain';
    wx.cloud = clamp(wx.cloud + (wx.want ? dt : -dt) / 28, 0, 1);
    wx.rain = smooth(clamp((wx.cloud - 0.5) / 0.5, 0, 1));
    wx.wet = clamp(wx.wet + (wx.rain > wx.wet ? (wx.rain - wx.wet) * dt / 8 : -dt / 70), 0, 1); // soaks in fast, dries slowly
    const c = smooth(wx.cloud), w = wx.wet;
    // sky, haze and light
    skyU.overcast.value = c;
    const D = Daylight.st;
    scene.fog.color.lerpColors(D.fog, D.fogWet, c); scene.fog.density = FOG_D * (1 + 0.9 * c);
    rimK.value = D.rim * (1 + 0.35 * c); sun.intensity = D.sunI * (1 - 0.62 * c); coldFill.intensity = D.fillI * (1 - 0.35 * c); hemi.intensity = D.hemiI * (1 + 0.15 * c);
    if (Math.abs(w - lastWet) > 1e-4) {
      lastWet = w;
      for (const [m, r, c] of wetMats) { m.roughness = r * (1 - 0.3 * w); m.color.copy(c).multiplyScalar(1 - 0.22 * w); } // darker from its own colour (it used to reset the dark wood's tint to white)
      groundWet.value = w;
    }
    // re-take the sky reflection when the clouds or the time of day have changed enough
    // (it takes a frame or two, so never in the middle of a charge)
    const ocStep = (TOUCH || xrActive) ? 0.35 : 0.2;
    if (!beasts.some(e => e.state === 'lungeWind' || e.state === 'lunge')) if (Math.abs(c - bakedOC) > ocStep || (c !== bakedOC && (c === 0 || c === 1)) || Math.abs(D.day - bakedDay) > 0.08 || Math.abs(D.dusk - bakedDusk) > 0.15) {
      bakedOC = c; bakedDay = D.day; bakedDusk = D.dusk; rebakeEnv();
    }
    // rain streaks: animated entirely in the vertex shader with zero CPU loop or buffer upload
    const r = wx.rain;
    lines.visible = r > 0.01;
    if (lines.visible) {
      rainU.uOpacity.value = 0.42 * r;
      rainU.uTime.value = time;
      camWorldPos(rainU.uCam.value);
      const maxDrops = xrActive ? Math.min(N, 700) : N;
      geo.setDrawRange(0, Math.floor(maxDrops * r) * 2);
      // little splashes in the sand around the hero (GPU particles: no CPU per-particle update or full-buffer upload)
      splashAcc = Math.min(splashAcc + dt * (TOUCH || xrActive ? 65 : 100) * r, 6);
      while (splashAcc > 1) {
        splashAcc--;
        const a = rand(0, 6.28), d = Math.sqrt(Math.random()) * 10, x = P.pos.x + Math.sin(a) * d, z = P.pos.z + Math.cos(a) * d;
        if (x * x + z * z > ARENA_R * ARENA_R) continue;
        fxDust.emit(tmpV2.set(x, groundH(x, z) + 0.03, z), tmpV.set(rand(-0.4, 0.4), rand(0.6, 1.3), rand(-0.4, 0.4)), SPLASH_COL, rand(0.03, 0.05), rand(0.15, 0.28), -9, 0.5, 0, 0.55);
      }
    }
    setLevel(r);
  }
  return {
    wx, update, initAudio,
    silence() { setLevel(0); },
    warm(on) { lines.visible = on; if (on) geo.setDrawRange(0, 0); else geo.setDrawRange(0, Infinity); }, // compile the rain's shader at load
    get rain() { return wx.rain; },
    get agitation() { return clamp(wx.cloud * 0.45 + wx.rain * 0.55, 0, 1); }, // how disturbed the barrier is
  };
})();

// ============================================================ night ambience: crickets
// A handful of crickets around the arena, each with its own pitch, rhythm and place in the stereo field. A chirp is a
// few very short, high pulses. They sing at night, fall silent in the rain, and stop while the game is paused.
const Ambience = (() => {
  const crickets = Array.from({ length: 5 }, (_, i) => ({ f: rand(3900, 5200), period: rand(0.55, 1.3), pulses: 2 + (Math.random() * 3 | 0), gap: rand(0.035, 0.05), pan: rand(-0.9, 0.9), vol: rand(0.5, 1), t: rand(0, 2), rest: 0 }));
  function update(dt) {
    if (!AC) return;
    const level = Daylight.st.night * (1 - Weather.rain) * (game.state === 'title' ? 0.6 : 1);
    if (level < 0.05) return;
    for (const c of crickets) {
      if ((c.t -= dt) > 0) continue;
      c.t = c.period * rand(0.85, 1.15);
      if (c.rest > 0) { c.rest--; continue; }
      if (Math.random() < 0.06) c.rest = 3 + (Math.random() * 6 | 0); // now and then one pauses for a few beats
      for (let k = 0; k < c.pulses; k++) tn({ dur: 0.02, f0: c.f, f1: c.f * 0.97, gain: 0.014 * level * c.vol, attack: 0.003, delay: k * c.gap, pan: c.pan });
    }
  }
  return { update };
})();

// ============================================================ audio (synthesized)
let AC = null, master = null, noiseBuf = null;
function initAudio() {
  if (AC) { AC.resume(); return; }
  AC = new (window.AudioContext || window.webkitAudioContext)();
  master = AC.createGain(); master.gain.value = 0.6;
  const comp = AC.createDynamicsCompressor(); master.connect(comp); comp.connect(AC.destination);
  noiseBuf = AC.createBuffer(1, AC.sampleRate * 2, AC.sampleRate);
  const d = noiseBuf.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  // wind bed
  const src = AC.createBufferSource(); src.buffer = noiseBuf; src.loop = true;
  const f = AC.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 360;
  const g = AC.createGain(); g.gain.value = 0.07;
  src.connect(f).connect(g).connect(master); src.start();
  const lfo = AC.createOscillator(); lfo.frequency.value = 0.11;
  const lg = AC.createGain(); lg.gain.value = 170; lfo.connect(lg).connect(f.frequency); lfo.start();
  master.gain.value = settings.sound;
  Music.init(AC, master);
  Weather.initAudio();
}

// ============================================================ orchestral score
// An original battle theme in D minor, written as MIDI note numbers and performed with sampled
// General MIDI instruments (FluidR3_GM soundfont, CC-BY 3.0, via gleitz/midi-js-soundfonts):
// string ensemble, pizzicato, harp, nylon-string "lute", French horn, trumpet, recorder,
// timpani, taiko war drums and toms. Samples stream in the background; the game never waits on them.
const Music = (() => {
  const SF = 'https://gleitz.github.io/midi-js-soundfonts/FluidR3_GM/';
  // name: [soundfont file, lowest midi, highest midi] — only notes the score uses get decoded
  const INST = {
    strings: ['string_ensemble_1', 28, 84], choir: ['choir_aahs', 48, 76], harp: ['orchestral_harp', 38, 86],
    lute: ['acoustic_guitar_nylon', 40, 79], pizz: ['pizzicato_strings', 26, 55], drum: ['taiko_drum', 33, 45],
    timp: ['timpani', 31, 45], horn: ['french_horn', 38, 70], recorder: ['recorder', 57, 82], bell: ['tubular_bells', 60, 72],
  };
  const ORDER = ['strings', 'choir', 'harp', 'recorder', 'drum', 'lute', 'timp', 'horn', 'pizz', 'bell'];
  const NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
  const noteName = n => NAMES[n % 12] + (Math.floor(n / 12) - 1);
  let ctx, out, layers = {}, nextT = 0, step = 0, on = true, vol = 0.8, ducked = false;
  const banks = {}; // inst -> Map(midi -> AudioBuffer)
  // Slow, dark and modal: D minor with Phrygian E-flat colour, long drones, sparse plucked voices.
  const BPM = 62, S16 = 60 / BPM / 4, LOOP = 256;
  const CH = {
    Dm: [38, 50, 57, 62, 65], Eb: [39, 51, 58, 63, 67], A: [33, 45, 57, 61, 64], Asus: [33, 45, 57, 62, 64],
    Gm: [31, 43, 58, 62, 67], Bb: [34, 46, 58, 62, 65],
    C: [36, 48, 55, 60, 64],
  };
  const PROG = [['Dm', 'Dm', 'Eb', 'Dm', 'Gm', 'Eb', 'A', 'A'], ['Gm', 'Gm', 'Bb', 'Eb', 'Dm', 'Gm', 'Asus', 'A']];
  // [beat, beats, midi] per bar — long, falling phrases
  const MEL = [[
    [[0, 2, 69], [2, 2, 65]],
    [[0, 3, 62], [3, 1, 64]],
    [[0, 2, 65], [2, 1, 63], [3, 1, 62]],
    [[0, 4, 62]],
    [[0, 2, 67], [2, 2, 70]],
    [[0, 2, 67], [2, 2, 63]],
    [[0, 2, 64], [2, 2, 61]],
    [[0, 4, 62]],
  ], [
    [[0, 4, 62]],
    [[0, 2, 67], [2, 1, 65], [3, 1, 63]],
    [[0, 3, 65], [3, 1, 62]],
    [[0, 4, 63]],
    [[0, 2, 62], [2, 2, 69]],
    [[0, 2, 70], [2, 2, 67]],
    [[0, 4, 64]],
    [[0, 2, 61], [2, 2, 57]],
  ]];
  const HARP_STEPS = [0, 6, 10]; // a slow, broken chord each bar
  const SUSTAIN = new Set(['strings', 'choir', 'horn', 'recorder']);

  function impulse() {
    const len = ctx.sampleRate * 5, b = ctx.createBuffer(2, len, ctx.sampleRate); // long, cavernous tail
    for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 2.4); }
    return b;
  }
  async function loadInst(key) {
    const [file, lo, hi] = INST[key];
    const txt = await (await fetch(SF + file + '-mp3.js')).text();
    const want = new Set(); for (let n = lo; n <= hi; n++) want.add(noteName(n));
    const map = new Map(), jobs = [];
    const re = /"([A-G]b?-?\d)":\s*"data:audio\/mp3;base64,([^"]+)"/g;
    let m;
    while ((m = re.exec(txt))) {
      if (!want.has(m[1])) continue;
      const name = m[1], b64 = m[2];
      const midi = NAMES.indexOf(name.replace(/-?\d+$/, '')) + (parseInt(name.match(/-?\d+$/)[0], 10) + 1) * 12;
      const bin = atob(b64), u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      jobs.push(ctx.decodeAudioData(u8.buffer).then(buf => map.set(midi, buf)).catch(() => {}));
    }
    await Promise.all(jobs);
    banks[key] = map;
  }
  async function loadAll(onProgress) {
    let done = 0;
    for (const k of ORDER) {
      try { await loadInst(k); } catch (e) { console.warn('music: could not load', k, e); }
      onProgress?.(++done / ORDER.length);
    }
    console.info(`music: ${Object.values(banks).filter(b => b.size).length}/${ORDER.length} instruments ready`);
  }
  function init(c, dest) {
    if (ctx) return;
    ctx = c; out = ctx.createGain(); out.gain.value = vol; out.connect(dest);
    const rev = ctx.createConvolver(); rev.buffer = impulse();
    const wet = ctx.createGain(); wet.gain.value = 0.6; rev.connect(wet).connect(out);
    for (const [k, send] of [['strings', 0.7], ['choir', 0.9], ['harp', 0.8], ['lute', 0.6], ['low', 0.4], ['brass', 0.6], ['calm', 0.8], ['perc', 0.5]]) {
      const g = ctx.createGain(); g.gain.value = 0; g.connect(out);
      const s = ctx.createGain(); s.gain.value = send; g.connect(s).connect(rev);
      layers[k] = g;
    }
    nextT = ctx.currentTime + 0.15;
    setInterval(tick, 40);
    loadAll();
  }
  // play a sampled note; picks the nearest decoded sample and repitches it
  function play(inst, layer, n, t, dur, vel, release = 0.25, attack = 0.005) {
    const bank = banks[inst]; if (!bank || !bank.size) return;
    let buf = bank.get(n), sn = n;
    if (!buf) { let best = 1e9; for (const [k, b] of bank) if (Math.abs(k - n) < best) { best = Math.abs(k - n); buf = b; sn = k; } }
    const rate = Math.pow(2, (n - sn) / 12);
    const src = ctx.createBufferSource(); src.buffer = buf; src.playbackRate.value = rate;
    // sustained instruments loop the steady middle of the sample so long drones never run out
    const sustain = SUSTAIN.has(inst) && dur > (buf.duration - 0.5) / rate;
    if (sustain) { src.loop = true; src.loopStart = 0.9; src.loopEnd = buf.duration - 0.35; }
    const g = ctx.createGain(), end = t + (sustain ? dur : Math.min(dur, buf.duration / rate));
    g.gain.setValueAtTime(0.0001, t); g.gain.linearRampToValueAtTime(vel, t + attack);
    g.gain.setValueAtTime(vel, end); g.gain.exponentialRampToValueAtTime(0.0001, end + release);
    src.connect(g).connect(layers[layer]); src.start(t); src.stop(end + release + 0.05);
  }
  // DAY: the original calm theme — drones, harp, a lone lute, the recorder's slow falling melody
  function dayScore(s, t) {
    const bar = Math.floor(s / 16), sec = bar < 8 ? 0 : 1, bi = bar % 8, p = s % 16;
    const ch = CH[PROG[sec][bi]], barLen = 16 * S16, up = ch.slice(2);
    if (p === 0) {
      // low drone: root + fifth in the basses, always present
      play('strings', 'strings', ch[0], t, barLen + 0.4, 0.34, 1.6, 0.9);
      play('strings', 'strings', ch[1], t, barLen + 0.4, 0.22, 1.6, 0.9);
      // upper strings and choir swell in slowly
      for (const n of up) play('strings', 'strings', n, t + 0.1, barLen, 0.13, 1.8, 1.4);
      for (const n of up.slice(0, 2)) play('choir', 'choir', n, t + 0.3, barLen, 0.16, 1.8, 1.6);
      if (bi === 0) play('bell', 'harp', sec ? 62 : 69, t, 4, 0.16, 3); // a distant bell at each phrase
    }
    // sparse harp: a slow broken chord, high and quiet
    const hi = HARP_STEPS.indexOf(p);
    if (hi >= 0) play('harp', 'harp', [ch[1] + 12, up[0] + 12, up[1] + 12][hi], t, 3, 0.32, 2.2);
    // a lone lute plucking in the gaps
    if ((bi % 2 === 1 && p === 8) || (bi === 3 && p === 12)) play('lute', 'lute', up[2] - 12, t, 2.5, 0.3, 1.2);
    // slow melody: recorder alone when calm, low horns join it in a fight
    for (const [beat, len, n] of MEL[sec][bi]) {
      if (beat * 4 !== p) continue;
      const d = len * 4 * S16 * 0.97;
      play('recorder', 'calm', n, t, d, 0.26, 0.9, 0.18);
      play('horn', 'brass', n - 12, t, d, 0.38, 1.0, 0.25);
    }
  }

  // NIGHT: darker and emptier. A hushed string drone, the choir breathing in and out every other bar, harp notes falling
  // slowly like drops, a far-off bell, and the recorder only now and then, an octave up and twice as slow.
  const NPROG = [['Dm', 'Bb', 'Gm', 'Dm', 'Eb', 'Bb', 'Asus', 'A'], ['Gm', 'Dm', 'Eb', 'Bb', 'Gm', 'Eb', 'Asus', 'Dm']];
  const NMEL = [[[0, 8, 74]], [], [[0, 4, 70], [4, 4, 69]], [], [[0, 8, 67]], [], [[0, 4, 69], [4, 4, 73]], []];
  function nightScore(s, t) {
    const bar = Math.floor(s / 16), sec = bar < 8 ? 0 : 1, bi = bar % 8, p = s % 16;
    const ch = CH[NPROG[sec][bi]], barLen = 16 * S16;
    if (p === 0) {
      play('strings', 'strings', ch[0], t, barLen + 0.6, 0.26, 2.2, 1.6);
      play('strings', 'strings', ch[2], t + 0.4, barLen, 0.08, 2.2, 2.0);
      if (bi % 2 === 0) for (const n of ch.slice(2, 4)) play('choir', 'choir', n, t + 0.5, barLen * 2 - 0.6, 0.13, 2.6, 2.4);
      if (bi === 4) play('bell', 'harp', sec ? 57 : 62, t + 0.3, 5, 0.1, 4);
    }
    // falling harp drops: a slow descending broken chord on alternate bars
    if (bi % 2 === 1 && p % 4 === 0) play('harp', 'harp', [ch[4] + 12, ch[3] + 12, ch[2] + 12, ch[1] + 12][p / 4], t, 4, 0.22, 3);
    // the recorder, rarely, half as fast and an octave up
    if (sec === 1 || bi % 4 < 2) for (const [st8, len, n] of NMEL[bi]) if (st8 * 2 === p) play('recorder', 'calm', n, t, len * 2 * S16 * 0.97, 0.16, 1.4, 0.3);
    // a soft, low pluck like a distant footstep
    if (p === 10 && bi % 4 === 3) play('pizz', 'low', ch[0], t, S16 * 4, 0.2, 0.8);
  }

  // COMBAT: Gothic-style battle music. A Phrygian D minor that drives: staccato low strings on every eighth note, war
  // drums on the beat with off-beat answers, horn calls over held brass chords, and a timpani roll into each new phrase.
  const FPROG = [['Dm', 'Dm', 'C', 'Bb', 'Dm', 'Eb', 'C', 'A'], ['Gm', 'Gm', 'Eb', 'Bb', 'Dm', 'Eb', 'Asus', 'A']];
  const FCALL = [[0, 62], [2, 65], [3, 64], [4, 62], [8, 69], [12, 67], [14, 65]]; // a horn call, every other bar
  function fightScore(s, t) {
    const bar = Math.floor(s / 16), sec = bar < 8 ? 0 : 1, bi = bar % 8, p = s % 16;
    const ch = CH[FPROG[sec][bi]], barLen = 16 * S16;
    if (p === 0) {
      play('strings', 'strings', ch[0], t, barLen + 0.2, 0.3, 0.8, 0.3);
      for (const n of ch.slice(2)) play('strings', 'strings', n + 12, t, barLen, 0.1, 1.0, 0.6);   // high, tense strings
      play('horn', 'brass', ch[1], t, barLen, 0.26, 1.0, 0.5);
      if (bi === 0) for (const n of ch.slice(2, 4)) play('choir', 'choir', n, t, barLen * 2, 0.16, 1.5, 0.8);
    }
    // the drive: staccato eighths on the root, jumping the octave on the off-beats
    if (p % 2 === 0) play('pizz', 'low', ch[0] + (p % 4 === 2 ? 12 : 0), t, S16 * 1.5, p % 4 === 0 ? 0.5 : 0.34, 0.25);
    // war drums: the beat, with answers on the off-beats
    if (p % 4 === 0) play('drum', 'perc', p === 0 || p === 8 ? 36 : 33, t, 1.5, p === 0 ? 0.85 : 0.55, 0.8);
    if (p === 6 || p === 14) play('drum', 'perc', 40, t, 1, 0.35, 0.6);
    // horn call every other bar; trumpet-bright horns an octave down underneath
    if (bi % 2 === 0) for (const [at, n] of FCALL) if (at === p) { play('horn', 'brass', n, t, S16 * 2.6, 0.36, 0.5, 0.05); play('horn', 'brass', n - 12, t, S16 * 2.6, 0.2, 0.5, 0.05); }
    // timpani roll building into the next phrase
    if (bi === 7) { if (p % 2 === 0) play('timp', 'perc', 33, t, 1.2, 0.2 + (p / 16) * 0.5, 0.6); }
    else if (p === 0 && bi % 2 === 0) play('timp', 'perc', ch[0], t, 3, 0.55, 1.2);
    if (p === 12 && bi % 4 === 3) play('bell', 'harp', 74, t, 2, 0.12, 1.5);
  }
  // themes change on a bar line, and their layers cross-fade
  const MIX = {
    day: { strings: 0.9, choir: 0.7, harp: 0.8, lute: 0.7, low: 0, brass: 0.25, calm: 0.85, perc: 0 },
    night: { strings: 0.75, choir: 0.85, harp: 0.75, lute: 0, low: 0.45, brass: 0, calm: 0.6, perc: 0 },
    fight: { strings: 0.95, choir: 0.6, harp: 0.35, lute: 0, low: 0.9, brass: 0.95, calm: 0.3, perc: 0.95 },
  };
  let theme = null, pending = 'day';
  function schedule(s, t) {
    if (s % 16 === 0 && pending !== theme) {
      theme = pending;
      for (const k in MIX[theme]) layers[k].gain.setTargetAtTime(MIX[theme][k], t, 1.2);
    }
    if (theme === 'fight') fightScore(s, t); else if (theme === 'night') nightScore(s, t); else dayScore(s, t);
  }
  function tick() {
    if (!ctx || ctx.state !== 'running') return;
    if (nextT < ctx.currentTime - 1) nextT = ctx.currentTime + 0.05;
    while (nextT < ctx.currentTime + 0.25) { schedule(step, nextT); nextT += S16; step = (step + 1) % LOOP; }
  }
  // 'day' | 'night' | 'fight'. A fight starts on the next bar line, at once; the others wait for the next phrase
  function setTheme(name) {
    if (name === pending) return;
    pending = name;
    if (name === 'fight' && ctx) step = Math.ceil(step / 16) * 16 % LOOP; // jump straight to the next bar
  }
  const apply = () => ctx && out.gain.setTargetAtTime(on ? vol * (ducked ? 0.4 : 1) : 0, ctx.currentTime, 0.15);
  return {
    init, setTheme, get theme() { return theme; },
    toggle() { on = !on; apply(); return on; },
    setVolume(v) { vol = v; apply(); },
    duck(d) { ducked = d; apply(); },
    get volume() { return vol; }, get enabled() { return on; },
  };
})();
function nz({ dur = 0.2, type = 'bandpass', f0 = 1000, f1 = f0, q = 1, gain = 0.4, attack = 0.004, delay = 0, pan = 0 }) {
  if (!AC) return;
  const t = AC.currentTime + delay;
  const s = AC.createBufferSource(); s.buffer = noiseBuf;
  const f = AC.createBiquadFilter(); f.type = type; f.Q.value = q;
  f.frequency.setValueAtTime(f0, t); f.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t + dur);
  const g = AC.createGain(); g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(gain, t + attack); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  let out = s.connect(f).connect(g);
  if (pan && AC.createStereoPanner) { const p = AC.createStereoPanner(); p.pan.value = pan; out = out.connect(p); }
  out.connect(master); s.start(t, Math.random()); s.stop(t + dur + 0.05);
}
function tn({ dur = 0.2, type = 'sine', f0 = 440, f1 = f0, gain = 0.3, attack = 0.004, delay = 0, lp = 0, vib = 0, vibF = 25, pan = 0 }) {
  if (!AC) return;
  const t = AC.currentTime + delay;
  const o = AC.createOscillator(); o.type = type;
  o.frequency.setValueAtTime(f0, t); o.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t + dur);
  let node = o;
  if (vib) { const l = AC.createOscillator(); l.frequency.value = vibF; const lg = AC.createGain(); lg.gain.value = vib; l.connect(lg).connect(o.frequency); l.start(t); l.stop(t + dur + 0.05); }
  if (lp) { const f = AC.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = lp; node.connect(f); node = f; }
  const g = AC.createGain(); g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(gain, t + attack); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  let out = node.connect(g);
  if (pan && AC.createStereoPanner) { const p = AC.createStereoPanner(); p.pan.value = pan; out = out.connect(p); }
  out.connect(master); o.start(t); o.stop(t + dur + 0.05);
}
// A synthesized male voice (no recordings). The pieces that make it read as human rather than a buzzer:
//  · a glottal-pulse source whose harmonics fall off like real vocal folds (pressed/effortful = brighter),
//  · five formants at male vowel frequencies and bandwidths, morphing between vowels,
//  · slow random pitch drift, a little vibrato and loudness shimmer, baked at 10 ms resolution,
//  · aspiration noise through the same formants (a breathy "h" onset and an exhale tail),
//  · creak / vocal fry as sub-harmonic amplitude modulation (the voice "breaking"),
//  · chest resonance and a short outdoor reverb.
// pitch / amp / creak / breath are contours sampled evenly over dur.
const VOWELS = {
  a: [730, 1090, 2440, 3400, 3900], ae: [660, 1720, 2410, 3400, 3900], o: [570, 840, 2410, 3300, 3800],
  u: [320, 870, 2240, 3300, 3800], uh: [520, 1190, 2390, 3350, 3850], e: [530, 1840, 2480, 3400, 3900],
  n: [260, 1050, 2300, 3300, 3800], // clenched hum
};
const FBW = [70, 95, 130, 230, 300], FG = [1, 0.72, 0.36, 0.2, 0.12];
let voiceRig = null;
function getVoiceRig() {
  if (voiceRig && voiceRig.ac === AC) return voiceRig;
  const wave = tilt => { const N = 48, re = new Float32Array(N), im = new Float32Array(N); for (let k = 1; k < N; k++) im[k] = Math.pow(k, -tilt) * (k % 2 ? 1 : 0.85); return AC.createPeriodicWave(re, im); };
  const ir = AC.createBuffer(2, AC.sampleRate * 0.9, AC.sampleRate);
  for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c); for (let i = 0; i < d.length; i++) { const t = i / AC.sampleRate; d[i] = (Math.random() * 2 - 1) * Math.exp(-t * 6) * (t < 0.012 ? 0 : 1); } }
  const verb = AC.createConvolver(); verb.buffer = ir; const wet = AC.createGain(); wet.gain.value = 0.16; verb.connect(wet).connect(master);
  voiceRig = { ac: AC, soft: wave(1.9), pressed: wave(1.25), verb };
  return voiceRig;
}
function voice({ dur, pitch, amp, vowels = ['uh'], creak = [0], breath = [0.15], effort = 0.5, gain = 0.5, delay = 0 }) {
  if (!AC) return;
  const rig = getVoiceRig(), t = AC.currentTime + delay, n = Math.max(8, Math.round(dur * 100));
  const at = (arr, u) => { const x = u * (arr.length - 1), j = Math.min(arr.length - 2, Math.floor(x)); return arr.length < 2 ? arr[0] : lerp(arr[j], arr[j + 1], x - j); };
  let drift = 0;
  const f0 = new Float32Array(n), env = new Float32Array(n), sub = new Float32Array(n), cr = new Float32Array(n), br = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const u = i / (n - 1);
    drift = drift * 0.9 + (Math.random() - 0.5) * 0.012;                       // slow, wandering pitch instability
    const vib = Math.sin(i * 0.01 * 2 * Math.PI * 5.6) * 0.007 * Math.min(1, u * 4); // vibrato settles in after the attack
    f0[i] = at(pitch, u) * (1 + drift + vib); sub[i] = f0[i] * 0.5;
    env[i] = at(amp, u) * (1 + (Math.random() - 0.5) * 0.12) * gain;           // shimmer
    cr[i] = Math.min(0.95, at(creak, u)); br[i] = at(breath, u) * gain;
  }
  env[0] = 0; env[n - 1] = 0;
  const end = t + dur + 0.05;
  // glottal source, amplitude-modulated at half the pitch for creak
  const src = AC.createOscillator(); src.setPeriodicWave(effort > 0.6 ? rig.pressed : rig.soft); src.frequency.setValueCurveAtTime(f0, t, dur);
  const am = AC.createGain(); am.gain.setValueCurveAtTime(cr.map(c => 1 - c * 0.5), t, dur);
  const subO = AC.createOscillator(); subO.type = 'sine'; subO.frequency.setValueCurveAtTime(sub, t, dur);
  const subG = AC.createGain(); subG.gain.setValueCurveAtTime(cr.map(c => c * 0.5), t, dur);
  subO.connect(subG).connect(am.gain); src.connect(am);
  const shaper = AC.createWaveShaper(), k = 1 + effort * 2.5; // vocal strain, kept gentle
  shaper.curve = Float32Array.from({ length: 1024 }, (_, i) => { const x = i / 511.5 - 1; return Math.tanh(k * x) / Math.tanh(k); });
  const vEnv = AC.createGain(); vEnv.gain.setValueCurveAtTime(env, t, dur);
  am.connect(shaper).connect(vEnv);
  // aspiration through the same vocal tract
  const nsrc = AC.createBufferSource(); nsrc.buffer = noiseBuf; nsrc.loop = true;
  const nhp = AC.createBiquadFilter(); nhp.type = 'highpass'; nhp.frequency.value = 400;
  const nEnv = AC.createGain(); nEnv.gain.setValueCurveAtTime(br, t, dur);
  nsrc.connect(nhp).connect(nEnv);
  // formant bank
  const tract = AC.createGain(); tract.gain.value = 1;
  const vs = vowels.map(v => VOWELS[v]);
  for (let fi = 0; fi < 5; fi++) {
    const curve = Float32Array.from({ length: n }, (_, i) => at(vs.map(f => f[fi]), i / (n - 1)) * (1 + effort * 0.06 * (fi === 0 ? 1 : 0)));
    const bp = AC.createBiquadFilter(); bp.type = 'bandpass'; bp.Q.value = curve[0] / FBW[fi];
    bp.frequency.setValueCurveAtTime(curve, t, dur);
    const g = AC.createGain(); g.gain.value = FG[fi] * 6;
    vEnv.connect(bp); nEnv.connect(bp); bp.connect(g).connect(tract);
  }
  const chest = AC.createBiquadFilter(); chest.type = 'lowshelf'; chest.frequency.value = 280; chest.gain.value = 5;
  const air = AC.createBiquadFilter(); air.type = 'lowpass'; air.frequency.value = 5200;
  tract.connect(chest).connect(air);
  air.connect(master); air.connect(rig.verb);
  for (const o of [src, subO]) { o.start(t); o.stop(end); }
  nsrc.start(t, Math.random() * 1.5); nsrc.stop(end);
}
const SFX = {
  swing(step) { nz({ dur: 0.2 + step * 0.03, f0: 450, f1: 2600 + step * 300, q: 1.3, gain: 0.3 + step * 0.04 }); nz({ dur: 0.15, type: 'highpass', f0: 3500, f1: 6500, gain: 0.05 }); },
  hit(heavy) {
    tn({ dur: 0.18, f0: 150, f1: 45, gain: 0.9 });
    nz({ dur: 0.14, type: 'lowpass', f0: 2000, f1: 300, gain: 0.6 });
    nz({ dur: 0.1, f0: 700, f1: 260, q: 3, gain: 0.4, delay: 0.012 });
    if (heavy) { tn({ dur: 0.35, f0: 95, f1: 32, gain: 0.8 }); nz({ dur: 0.25, type: 'lowpass', f0: 900, f1: 120, gain: 0.5 }); }
  },
  block() {
    [640, 1490, 2380, 3720].forEach((f, i) => tn({ dur: 0.55 - i * 0.09, f0: f * rand(0.97, 1.03), f1: f * 0.985, gain: 0.16 / (i + 1) + 0.04, attack: 0.002 }));
    nz({ dur: 0.08, type: 'highpass', f0: 2500, f1: 5200, gain: 0.35 });
  },
  // a beak on the targe: a dull clank of old, rust-eaten plate, its rattle, and the thump of it into his arm
  shield(heavy) {
    [310, 742, 1180, 1930].forEach((f, i) => tn({ dur: 0.3 - i * 0.05, f0: f * rand(0.97, 1.03), f1: f * 0.97, gain: (heavy ? 0.2 : 0.14) / (1 + i * 0.6), attack: 0.002 }));
    tn({ dur: 0.13, f0: 170, f1: 85, gain: heavy ? 0.45 : 0.28, attack: 0.002 }); nz({ dur: 0.07, type: 'bandpass', f0: 2300, f1: 900, gain: heavy ? 0.7 : 0.45 });
  },
  // the beast calls take a pan (-1 left .. 1 right, from Beast.pan()) so a bird off-screen can be heard on its side
  screech(p = 1, pan = 0) {
    tn({ dur: 0.65, type: 'sawtooth', f0: 1150 * p, f1: 480 * p, gain: 0.2, lp: 2600, vib: 90, vibF: 31, pan });
    tn({ dur: 0.55, type: 'square', f0: 760 * p, f1: 330 * p, gain: 0.08, lp: 1800, vib: 60, vibF: 23, delay: 0.03, pan });
    nz({ dur: 0.5, f0: 2200, f1: 1200, q: 2, gain: 0.12, pan });
  },
  squawk(p = 1, pan = 0) {
    tn({ dur: 0.2, type: 'sawtooth', f0: 1350 * p, f1: 760 * p, gain: 0.18, lp: 2800, vib: 70, vibF: 40, pan });
    nz({ dur: 0.15, f0: 1800, f1: 1100, q: 2, gain: 0.1, pan });
  },
  snap(pan = 0) { nz({ dur: 0.07, f0: 3200, f1: 1500, q: 3, gain: 0.25, pan }); tn({ dur: 0.05, f0: 900, f1: 500, gain: 0.1, pan }); },
  hurt(heavy, variant = (Math.random() * 4) | 0) {
    nz({ dur: 0.16, type: 'lowpass', f0: 900, f1: 260, gain: 0.32 });
    const p = rand(0.9, 1.1), d = 0.03;
    if (heavy) { // "HAAGH-hh": a pained cry forced out, cracking at the end, then a ragged breath out
      voice({ dur: 0.85, pitch: [165 * p, 250 * p, 265 * p, 230 * p, 170 * p, 130 * p], amp: [0, 0.9, 1, 0.85, 0.45, 0.15, 0], vowels: ['ae', 'a', 'a', 'a', 'uh', 'uh'],
        creak: [0.1, 0, 0, 0.15, 0.5, 0.8], breath: [0.9, 0.2, 0.12, 0.15, 0.35, 0.6, 0.3], effort: 0.8, gain: 0.36, delay: d });
      return;
    }
    [
      () => voice({ dur: 0.34, pitch: [118 * p, 148 * p, 132 * p, 100 * p], amp: [0, 1, 0.7, 0.2, 0], vowels: ['uh', 'uh', 'u'],           // "uhh!" punched out of the gut
        creak: [0.2, 0, 0.3, 0.7], breath: [0.8, 0.15, 0.25, 0.5, 0.2], effort: 0.5, gain: 0.49, delay: d }),
      () => voice({ dur: 0.42, pitch: [150 * p, 195 * p, 175 * p, 128 * p], amp: [0, 1, 0.85, 0.35, 0], vowels: ['a', 'a', 'uh'],             // "agh!"
        creak: [0, 0, 0.25, 0.75], breath: [0.6, 0.12, 0.2, 0.5, 0.2], effort: 0.65, gain: 0.5, delay: d }),
      () => voice({ dur: 0.36, pitch: [112 * p, 128 * p, 120 * p, 96 * p], amp: [0, 0.8, 1, 0.4, 0], vowels: ['n', 'n', 'uh'],              // "hnngh" through clenched teeth
        creak: [0.3, 0.2, 0.4, 0.8], breath: [0.5, 0.35, 0.3, 0.5, 0.2], effort: 0.55, gain: 0.21, delay: d }),
      () => voice({ dur: 0.26, pitch: [135 * p, 120 * p, 98 * p], amp: [0, 0.6, 1, 0.3, 0], vowels: ['u', 'u', 'uh'],                         // "hoof" — winded
        creak: [0, 0.2, 0.6], breath: [1.4, 0.9, 0.3, 0.4, 0.15], effort: 0.35, gain: 0.32, delay: d }),
    ][variant]();
  },
  // death scream: a long, raw cry that strains, breaks, and collapses into a dying groan and a last breath
  scream() {
    const p = rand(0.93, 1.07);
    voice({ dur: 1.9, pitch: [190 * p, 300 * p, 345 * p, 360 * p, 340 * p, 300 * p, 230 * p, 165 * p], amp: [0, 0.85, 1, 1, 0.95, 0.8, 0.5, 0.2, 0],
      vowels: ['ae', 'a', 'a', 'a', 'a', 'o', 'uh'], creak: [0.05, 0, 0, 0.1, 0.2, 0.45, 0.75, 0.9], breath: [1.0, 0.18, 0.12, 0.12, 0.18, 0.3, 0.5, 0.6, 0.3], effort: 1, gain: 0.39 });
    voice({ dur: 1.5, pitch: [118 * p, 108 * p, 96 * p, 84 * p, 78 * p], amp: [0, 0.7, 0.55, 0.3, 0.1, 0], vowels: ['uh', 'o', 'u', 'u'],
      creak: [0.6, 0.7, 0.85, 0.95], breath: [0.4, 0.3, 0.45, 0.8, 0.5, 0.2], effort: 0.3, gain: 0.35, delay: 1.75 });
  },
  step(heavy) {
    nz({ dur: heavy ? 0.13 : 0.06, type: 'lowpass', f0: heavy ? 260 : 480, f1: 90, gain: heavy ? 0.32 : 0.09 });
    if (heavy) tn({ dur: 0.12, f0: 75, f1: 40, gain: 0.22 });
  },
  draw() { nz({ dur: 0.45, f0: 2400, f1: 7200, q: 4, gain: 0.17 }); tn({ dur: 0.7, f0: 3100, f1: 3050, gain: 0.035, delay: 0.32 }); },
  sheath() { nz({ dur: 0.35, f0: 6500, f1: 1900, q: 4, gain: 0.15 }); tn({ dur: 0.09, f0: 300, f1: 180, gain: 0.22, delay: 0.33 }); },
  thud() { tn({ dur: 0.45, f0: 85, f1: 28, gain: 0.9 }); nz({ dur: 0.35, type: 'lowpass', f0: 500, f1: 70, gain: 0.55 }); },
  // too winded to act: a short, breathy "hhuh" (mostly air, a little voice), quiet next to the hurt grunts
  winded() {
    const p = rand(0.92, 1.08);
    voice({ dur: 0.42, pitch: [112 * p, 120 * p, 104 * p, 92 * p], amp: [0, 0.35, 0.25, 0.08, 0], vowels: ['uh', 'uh', 'u'],
      creak: [0.2, 0.1, 0.4, 0.7], breath: [0.9, 0.8, 0.7, 0.5, 0.2], effort: 0.3, gain: 0.3 });
  },
  dodge() { nz({ dur: 0.26, type: 'lowpass', f0: 900, f1: 180, gain: 0.25 }); },
  gong() { [98, 196.5, 247, 392.7, 523].forEach((f, i) => tn({ dur: 3.2 - i * 0.4, f0: f, f1: f * 0.995, gain: 0.22 / (i + 1), attack: 0.01 })); nz({ dur: 0.3, type: 'lowpass', f0: 600, f1: 100, gain: 0.3 }); },
  // the barrier crackling somewhere far overhead, then a low rumble rolling across the town
  zap(near = 1, pan = 0) {
    for (let i = 0, t = 0; i < 6; i++, t += rand(0.015, 0.07)) nz({ dur: rand(0.02, 0.06), type: 'highpass', f0: rand(2500, 4500), f1: 1400, gain: 0.035 * near, delay: t, pan });
    nz({ dur: 1.4, type: 'lowpass', f0: 260, f1: 50, gain: 0.08 * near, attack: 0.15, delay: rand(0.3, 0.7), pan: pan * 0.5 });
  },
  // the ogre: a roar from the bottom of his chest, grunts, footfalls, the club through the air and into the ground
  roar(p = 1, dur = 1.2) {
    voice({ dur, pitch: [58 * p, 92 * p, 104 * p, 96 * p, 74 * p, 52 * p], amp: [0, 0.8, 1, 1, 0.7, 0.3, 0], vowels: ['o', 'a', 'a', 'a', 'o', 'uh'], creak: [0.6, 0.45, 0.35, 0.45, 0.7, 0.9], breath: [0.7, 0.4, 0.35, 0.4, 0.6, 0.5, 0.2], effort: 0.95, gain: 0.5 });
    tn({ dur: dur * 0.9, type: 'sawtooth', f0: 74 * p, f1: 44 * p, gain: 0.12, lp: 420, vib: 9, vibF: 24, attack: 0.06 }); nz({ dur: dur * 0.9, type: 'lowpass', f0: 620, f1: 180, gain: 0.14, attack: 0.08 });
  },
  grunt(p = 1) { p *= rand(0.92, 1.08); voice({ dur: 0.36, pitch: [66 * p, 88 * p, 62 * p], amp: [0, 0.9, 0.6, 0], vowels: ['uh', 'o', 'uh'], creak: [0.5, 0.4, 0.8], breath: [0.6, 0.35, 0.5, 0.3], effort: 0.6, gain: 0.42 }); },
  stomp(g = 1) { tn({ dur: 0.2, f0: 62, f1: 30, gain: 0.5 * g }); nz({ dur: 0.16, type: 'lowpass', f0: 240, f1: 70, gain: 0.36 * g }); },
  sweep() { nz({ dur: 0.42, f0: 190, f1: 760, q: 0.9, gain: 0.5, attack: 0.1 }); nz({ dur: 0.34, type: 'lowpass', f0: 380, f1: 120, gain: 0.25, attack: 0.08 }); },
  slam() {
    tn({ dur: 0.9, f0: 92, f1: 22, gain: 1 }); tn({ dur: 0.16, f0: 210, f1: 70, gain: 0.5 }); nz({ dur: 0.5, type: 'lowpass', f0: 1100, f1: 60, gain: 0.75 });
    for (let i = 0; i < 5; i++) nz({ dur: 0.06, f0: rand(500, 1300), f1: 300, q: 2, gain: 0.08, delay: 0.14 + i * rand(0.04, 0.09) }); // clods coming down again
  },
  whiff() { nz({ dur: 0.22, f0: 600, f1: 1600, q: 0.8, gain: 0.18 }); },
  lockSwitch() { tn({ dur: 0.06, f0: 1900, f1: 1300, gain: 0.04 }); },
  // knocked flat on the back: the body slapping into the sand, the wind knocked out of him
  knockdown() { tn({ dur: 0.4, f0: 110, f1: 34, gain: 0.85 }); nz({ dur: 0.45, type: 'lowpass', f0: 700, f1: 90, gain: 0.6 }); this.hurt(false, 3); },
};

// ============================================================ the hero
function buildHero() {
  const M = {
    skin: phys(0xc4906f, 0.6, 0, { sheen: 0.3, sheenColor: 0xffd8c0 }),
    leather: std(0x4b3020, 0.8),
    cloth: phys(0x37362c, 0.85, 0, { sheen: 0.7, sheenColor: 0x9fb4cc, sheenRoughness: 0.45 }),
    sash: phys(0x8c2a1c, 0.8, 0, { sheen: 0.5, sheenColor: 0xd0c0c8 }),
    boot: std(0x271a10, 0.75), hair: std(0x2a1b12, 1),
    metal: std(0xd8e0ea, 0.3, 1.0, { roughnessMap: metalRough, emissive: 0x000000 }),
    steel: std(0xa4adb8, 0.85, 0.85, { roughnessMap: metalRough }),
    iron: std(0x5c6168, 1.1, 0.8, { roughnessMap: metalRough }), eye: phys(0x111111, 0.1, 0, { clearcoat: 1 }),
  };
  const root = new THREE.Group(); root.rotation.order = 'YXZ';
  const j = {};
  const hips = new THREE.Group(); hips.position.y = 0.98; root.add(hips); j.hips = hips;
  mesh(new THREE.BoxGeometry(0.34, 0.2, 0.22), M.cloth, hips);
  mesh(new THREE.BoxGeometry(0.37, 0.07, 0.25), M.sash, hips, [0, 0.09, 0]);
  mesh(new THREE.BoxGeometry(0.36, 0.22, 0.05), M.leather, hips, [0, -0.13, 0.1], [0.1, 0, 0]); // tasset front
  mesh(new THREE.BoxGeometry(0.36, 0.22, 0.05), M.leather, hips, [0, -0.13, -0.1], [-0.1, 0, 0]);
  const spine = new THREE.Group(); spine.position.y = 0.1; hips.add(spine); j.spine = spine;
  mesh(new THREE.BoxGeometry(0.4, 0.5, 0.25), M.leather, spine, [0, 0.29, 0]);
  mesh(new THREE.BoxGeometry(0.42, 0.06, 0.27), M.iron, spine, [0, 0.12, 0]);
  mesh(new THREE.BoxGeometry(0.06, 0.55, 0.27), M.sash, spine, [0.05, 0.3, 0], [0, 0, 0.55]); // shoulder strap
  for (const s of [1, -1]) mesh(sphere(0.125, 16, 12), M.steel, spine, [s * 0.24, 0.53, 0], [0, 0, 0], [1.15, 0.72, 1.05]); // pauldrons
  const neck = new THREE.Group(); neck.position.y = 0.56; spine.add(neck); j.neck = neck;
  mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.12, 8), M.skin, neck, [0, 0.05, 0]);
  const head = new THREE.Group(); head.position.y = 0.12; neck.add(head);
  mesh(sphere(0.12, 16, 12), M.skin, head, [0, 0.09, 0.01], [0, 0, 0], [0.95, 1.12, 1.05]);
  mesh(new THREE.SphereGeometry(0.132, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.55), M.steel, head, [0, 0.1, -0.006], [-0.2, 0, 0]); // skullcap
  mesh(new THREE.BoxGeometry(0.022, 0.09, 0.02), M.steel, head, [0, 0.13, 0.13]); // nasal guard
  mesh(new THREE.BoxGeometry(0.17, 0.08, 0.06), M.hair, head, [0, 0.01, 0.1], [0.2, 0, 0]); // beard
  for (const s of [1, -1]) mesh(sphere(0.016, 6, 5), M.eye, head, [s * 0.045, 0.11, 0.115]);
  mesh(new THREE.BoxGeometry(0.03, 0.05, 0.04), M.skin, head, [0, 0.07, 0.125]); // nose

  function arm(s) {
    const sh = new THREE.Group(); sh.position.set(s * 0.27, 0.5, 0); spine.add(sh);
    mesh(capsule(0.058, 0.2), M.cloth, sh, [0, -0.15, 0]);
    const el = new THREE.Group(); el.position.y = -0.3; sh.add(el);
    mesh(capsule(0.05, 0.18), M.skin, el, [0, -0.13, 0]);
    mesh(new THREE.CylinderGeometry(0.064, 0.057, 0.16, 12), M.steel, el, [0, -0.17, 0]); // vambrace
    const ha = new THREE.Group(); ha.position.y = -0.28; el.add(ha);
    mesh(sphere(0.055, 8, 6), M.skin, ha, [0, 0, 0.01], [0, 0, 0], [1, 1.1, 1.2]);
    return [sh, el, ha];
  }
  [j.lSh, j.lEl, j.lHa] = arm(1);
  [j.rSh, j.rEl, j.rHa] = arm(-1);
  function leg(s) {
    const hp = new THREE.Group(); hp.position.set(s * 0.1, -0.04, 0); hips.add(hp);
    mesh(capsule(0.078, 0.28), M.cloth, hp, [0, -0.21, 0]);
    const kn = new THREE.Group(); kn.position.y = -0.44; hp.add(kn);
    mesh(capsule(0.062, 0.26), M.boot, kn, [0, -0.2, 0]);
    mesh(new THREE.BoxGeometry(0.11, 0.07, 0.24), M.boot, kn, [0, -0.43, 0.05]);
    return [hp, kn];
  }
  [j.lHip, j.lKn] = leg(1);
  [j.rHip, j.rKn] = leg(-1);

  // sword — blade along local +Z, grip at origin
  const sword = new THREE.Group();
  mesh(new THREE.CylinderGeometry(0.019, 0.021, 0.2, 8), M.leather, sword, [0, 0, 0.0], [Math.PI / 2, 0, 0]);
  mesh(sphere(0.034, 8, 6), M.iron, sword, [0, 0, -0.115]);
  mesh(new THREE.BoxGeometry(0.24, 0.035, 0.045), M.iron, sword, [0, 0, 0.11]);
  mesh(new THREE.BoxGeometry(0.052, 0.012, 0.86), M.metal, sword, [0, 0, 0.56]);
  mesh(new THREE.BoxGeometry(0.014, 0.016, 0.8), M.iron, sword, [0, 0, 0.53]); // fuller
  const tip = mesh(new THREE.ConeGeometry(0.026, 0.1, 4), M.metal, sword, [0, 0, 1.04], [Math.PI / 2, 0, 0]);
  tip.scale.set(1, 1, 0.25);
  const swordTip = new THREE.Object3D(); swordTip.position.z = 1.05; sword.add(swordTip);
  const swordBase = new THREE.Object3D(); swordBase.position.z = 0.2; sword.add(swordBase);
  const swordMid = new THREE.Object3D(); swordMid.position.z = 0.6; sword.add(swordMid);

  const sheath = new THREE.Group(); sheath.position.set(0.22, 0.02, -0.04); sheath.rotation.set(2.45, 0, -0.12); hips.add(sheath);
  mesh(new THREE.BoxGeometry(0.075, 0.03, 0.9), M.leather, sheath, [0, 0, 0.58]);
  mesh(new THREE.BoxGeometry(0.085, 0.04, 0.06), M.iron, sheath, [0, 0, 1.0]);
  sheath.add(sword);
  root.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return { root, j, sword, swordTip, swordBase, swordMid, sheath, bladeMat: M.metal };
}

// pose system
const PJ = ['spine', 'neck', 'lSh', 'lEl', 'rSh', 'rEl', 'rHa', 'lHip', 'lKn', 'rHip', 'rKn', 'hipR'];
function pose(o) { const p = { hy: o.hy ?? 0 }; for (const k of PJ) p[k] = o[k] ? o[k].slice() : [0, 0, 0]; return p; }
function blend(a, b, t) {
  const o = { hy: lerp(a.hy, b.hy, t) };
  for (const k of PJ) { const x = a[k], y = b[k]; o[k] = [lerp(x[0], y[0], t), lerp(x[1], y[1], t), lerp(x[2], y[2], t)]; }
  return o;
}
const POSE = {
  relaxed: pose({ hy: -0.045, lSh: [0.05, 0, 0.19], rSh: [0.05, 0, -0.19], lEl: [-0.15, 0, 0], rEl: [-0.15, 0, 0] }),
  // standing with the sword sheathed: weight on the left leg, the right knee loose and its foot turned out, the left hand on
  // the hilt (its reach was fitted to the model, like the draw's: the fist closes on the grip)
  atEase: pose({ hipR: [0, 0.12, 0.075], spine: [0.02, -0.1, -0.12], neck: [0.03, 0.1, 0.06], lSh: [0.47, -0.19, 0.1], lEl: [-1.41, 0, 0], rSh: [0.06, 0, -0.13], rEl: [-0.32, 0, 0], rHa: [-0.05, 0, 0], lHip: [0.02, 0.1, -0.05], rHip: [-0.22, -0.3, -0.19], rKn: [0.36, 0, 0], hy: -0.045 }),
  stance: pose({ spine: [0.1, 0.22, 0], neck: [0, -0.2, 0], rSh: [-0.55, 0, -0.25], rEl: [-1.0, 0, 0], rHa: [0.45, 0, 0], lSh: [-0.35, 0, 0.28], lEl: [-0.9, 0, 0], lHip: [-0.42, 0, 0.06], lKn: [0.55, 0, 0], rHip: [0.36, 0, -0.08], rKn: [0.12, 0, 0], hy: -0.083 }),
// the right hand on the hilt at his left hip (chest turned and leaning over it, the left arm out of the way), then the
  // blade coming clear. The reach was fitted to the model: in it the fist closes 2 cm from the hilt.
  draw: pose({ spine: [0.17, 0.95, -0.28], neck: [0.1, -0.7, 0.15], rSh: [-0.94, 1.07, 0.45], rEl: [-0.52, 0, 0], rHa: [0.69, 0.41, 0.6], lSh: [0.2, 0, 0.42], lEl: [-0.5, 0, 0], hy: -0.04 }),
  drawOut: pose({ spine: [0.08, 0.45, -0.08], neck: [0, -0.35, 0.05], rSh: [-1.25, 0.5, 0.1], rEl: [-0.8, 0, 0], rHa: [0.5, 0.2, 0.2], lSh: [0, 0, 0.35], lEl: [-0.7, 0, 0], lHip: [-0.2, 0, 0.04], lKn: [0.25, 0, 0], rHip: [0.15, 0, -0.05], rKn: [0.2, 0, 0], hy: -0.05 }),
  chopW: pose({ spine: [-0.25, 0.15, 0], neck: [0.12, -0.1, 0], rSh: [-2.8, 0, -0.25], rEl: [-1.2, 0, 0], rHa: [0.1, 0, 0], lSh: [-0.6, 0, 0.3], lEl: [-1.0, 0, 0], lHip: [-0.3, 0, 0.06], lKn: [0.3, 0, 0], rHip: [0.3, 0, -0.08], rKn: [0.3, 0, 0], hy: -0.02 }),
  chopS: pose({ spine: [0.5, -0.05, 0], neck: [-0.35, 0, 0], rSh: [-1.05, 0, -0.05], rEl: [-0.1, 0, 0], rHa: [1.05, 0, 0], lSh: [0.4, 0, 0.35], lEl: [-0.5, 0, 0], lHip: [-0.75, 0, 0.06], lKn: [0.75, 0, 0], rHip: [0.45, 0, -0.08], rKn: [0.25, 0, 0], hy: -0.16 }),
  rlW: pose({ spine: [0.05, -1.1, 0], neck: [0, 1.0, 0], rSh: [-0.35, 0, -1.35], rEl: [-0.7, 0, 0], rHa: [0.2, 0, 0], lSh: [-0.8, 0, 0.5], lEl: [-1.0, 0, 0], lHip: [-0.3, 0, 0.06], lKn: [0.35, 0, 0], rHip: [0.3, 0, -0.06], rKn: [0.35, 0, 0], hy: -0.06 }),
  rlS: pose({ spine: [0.2, 1.05, 0], neck: [0, -0.95, 0], rSh: [-0.3, 0, -1.3], rEl: [-0.15, 0, 0], rHa: [0.1, 0, 0], lSh: [0.2, 0, 0.6], lEl: [-0.4, 0, 0], lHip: [-0.6, 0, 0.06], lKn: [0.6, 0, 0], rHip: [0.4, 0, -0.06], rKn: [0.3, 0, 0], hy: -0.14 }),
  lrW: pose({ spine: [0.05, 1.0, 0], neck: [0, -0.9, 0], rSh: [-1.3, 0, 0.55], rEl: [-1.5, 0, 0], rHa: [0.3, 0, 0], lSh: [-0.2, 0, 0.4], lEl: [-0.6, 0, 0], lHip: [-0.3, 0, 0.06], lKn: [0.35, 0, 0], rHip: [0.3, 0, -0.06], rKn: [0.35, 0, 0], hy: -0.06 }),
  lrS: pose({ spine: [0.2, -1.05, 0], neck: [0, 0.95, 0], rSh: [-0.35, 0, -1.45], rEl: [-0.1, 0, 0], rHa: [0.0, 0, 0], lSh: [-0.7, 0, 0.5], lEl: [-0.9, 0, 0], lHip: [-0.6, 0, 0.06], lKn: [0.6, 0, 0], rHip: [0.4, 0, -0.06], rKn: [0.3, 0, 0], hy: -0.14 }),
  heavyW: pose({ spine: [-0.42, 0.35, 0], neck: [0.2, -0.3, 0], rSh: [-3.05, 0, -0.3], rEl: [-1.35, 0, 0], rHa: [0.0, 0, 0], lSh: [-2.6, 0, -0.2], lEl: [-1.2, 0, 0], lHip: [-0.4, 0, 0.06], lKn: [0.25, 0, 0], rHip: [0.35, 0, -0.08], rKn: [0.2, 0, 0], hy: 0.02 }),
  heavyS: pose({ spine: [0.75, -0.1, 0], neck: [-0.5, 0, 0], rSh: [-0.95, 0, 0.0], rEl: [-0.05, 0, 0], rHa: [1.25, 0, 0], lSh: [-0.9, 0, -0.3], lEl: [-0.2, 0, 0], lHip: [-0.95, 0, 0.06], lKn: [1.15, 0, 0], rHip: [0.6, 0, -0.08], rKn: [0.5, 0, 0], hy: -0.3 }),
  // weaving cut: down across to the left, the wrist rolls the blade over high on the left, then down across to the right
  waveW: pose({ spine: [-0.1, -0.95, 0], neck: [0.05, 0.85, 0], rSh: [-1.9, 0, -0.9], rEl: [-1.0, 0, 0], rHa: [0.2, 0, 0], lSh: [-0.7, 0, 0.5], lEl: [-1.0, 0, 0], lHip: [-0.3, 0, 0.06], lKn: [0.35, 0, 0], rHip: [0.3, 0, -0.06], rKn: [0.35, 0, 0], hy: -0.04 }),
  wave1: pose({ spine: [0.3, 0.7, 0], neck: [-0.15, -0.6, 0], rSh: [-0.45, 0, -0.5], rEl: [-0.15, 0, 0], rHa: [0.85, 0, 0], lSh: [0.1, 0, 0.55], lEl: [-0.5, 0, 0], lHip: [-0.55, 0, 0.06], lKn: [0.6, 0, 0], rHip: [0.4, 0, -0.06], rKn: [0.3, 0, 0], hy: -0.13 }),
  waveM: pose({ spine: [-0.05, 0.95, 0], neck: [0.05, -0.85, 0], rSh: [-2.0, 0, 0.45], rEl: [-1.3, 0, 0], rHa: [0.25, 0, 0], lSh: [-0.3, 0, 0.45], lEl: [-0.7, 0, 0], lHip: [-0.4, 0, 0.06], lKn: [0.45, 0, 0], rHip: [0.35, 0, -0.06], rKn: [0.35, 0, 0], hy: -0.07 }),
  wave2: pose({ spine: [0.32, -0.95, 0], neck: [-0.15, 0.85, 0], rSh: [-0.5, 0, -1.35], rEl: [-0.1, 0, 0], rHa: [0.8, 0, 0], lSh: [-0.6, 0, 0.5], lEl: [-0.9, 0, 0], lHip: [-0.65, 0, 0.06], lKn: [0.7, 0, 0], rHip: [0.42, 0, -0.06], rKn: [0.3, 0, 0], hy: -0.16 }),
  // turn-around strike: coil, whip the whole body through a full turn with the blade flung out level, land the cut
  spinW: pose({ spine: [0.15, 0.85, 0], neck: [0, -0.5, 0], rSh: [-0.9, 0, 0.7], rEl: [-1.5, 0, 0], rHa: [0.3, 0, 0], lSh: [-0.3, 0, 0.6], lEl: [-0.8, 0, 0], lHip: [-0.5, 0, 0.1], lKn: [0.75, 0, 0], rHip: [0.3, 0, -0.1], rKn: [0.7, 0, 0], hy: -0.2 }),
  spinA: pose({ spine: [0.1, -0.35, 0], neck: [0, 0.3, 0], rSh: [-0.15, 0, -1.5], rEl: [-0.08, 0, 0], rHa: [0.05, 0, 0], lSh: [-0.2, 0, 1.1], lEl: [-0.5, 0, 0], lHip: [-0.35, 0, 0.14], lKn: [0.55, 0, 0], rHip: [0.25, 0, -0.14], rKn: [0.5, 0, 0], hy: -0.14 }),
  spinS: pose({ spine: [0.28, -1.1, 0], neck: [-0.1, 0.95, 0], rSh: [-0.4, 0, -1.45], rEl: [-0.05, 0, 0], rHa: [0.3, 0, 0], lSh: [-0.7, 0, 0.5], lEl: [-0.9, 0, 0], lHip: [-0.75, 0, 0.08], lKn: [0.85, 0, 0], rHip: [0.45, 0, -0.08], rKn: [0.4, 0, 0], hy: -0.2 }),
  block: pose({ spine: [0.12, 0.15, 0], neck: [-0.05, -0.15, 0], rSh: [-1.25, 0, 0.25], rEl: [-1.25, 0, 0], rHa: [0.65, 1.35, 0], lSh: [-1.0, 0, 0.1], lEl: [-1.4, 0, 0], lHip: [-0.5, 0, 0.06], lKn: [0.68, 0, 0], rHip: [0.42, 0, -0.08], rKn: [0.1, 0, 0], hy: -0.1 }),
  // behind the shield: the left arm is set by `holdShield`, the sword waits low at his right, ready to answer
  shieldBlock: pose({ spine: [0.2, -0.12, 0], neck: [-0.1, 0.1, 0], rSh: [-0.1, 0, -0.42], rEl: [-1.35, 0, 0], rHa: [0.55, 0.1, 0], lSh: [-1.0, 0, 0.1], lEl: [-1.4, 0, 0], lHip: [-0.55, 0, 0.06], lKn: [0.76, 0, 0], rHip: [0.42, 0, -0.08], rKn: [0.14, 0, 0], hy: -0.12 }),
  hurt: pose({ spine: [-0.45, 0, 0.15], neck: [-0.4, 0, 0], rSh: [-0.2, 0, -0.6], rEl: [-0.6, 0, 0], lSh: [-0.1, 0, 0.7], lEl: [-0.4, 0, 0], lHip: [0.2, 0, 0], lKn: [0.4, 0, 0], rHip: [-0.3, 0, 0], rKn: [0.5, 0, 0], hy: -0.08 }),
  jumpUp: pose({ spine: [0.12, 0, 0], neck: [-0.1, 0, 0], rSh: [-0.7, 0, -0.45], rEl: [-0.9, 0, 0], lSh: [-0.6, 0, 0.5], lEl: [-0.8, 0, 0], lHip: [-1.0, 0, 0.05], lKn: [1.4, 0, 0], rHip: [-0.35, 0, -0.05], rKn: [0.7, 0, 0], hy: -0.02 }),
  jumpDown: pose({ spine: [0.05, 0, 0], neck: [0.05, 0, 0], rSh: [-0.35, 0, -0.6], rEl: [-0.6, 0, 0], lSh: [-0.25, 0, 0.65], lEl: [-0.5, 0, 0], lHip: [-0.55, 0, 0.06], lKn: [0.75, 0, 0], rHip: [-0.4, 0, -0.06], rKn: [0.6, 0, 0], hy: 0 }),
  hurtB: pose({ spine: [0.55, 0, -0.12], neck: [0.35, 0, 0], rSh: [0.5, 0, -0.7], rEl: [-0.5, 0, 0], lSh: [0.6, 0, 0.8], lEl: [-0.3, 0, 0], lHip: [-0.5, 0, 0], lKn: [0.6, 0, 0], rHip: [0.3, 0, 0], rKn: [0.3, 0, 0], hy: -0.1 }),
  down: pose({ spine: [-0.15, 0, 0.05], neck: [-0.3, 0.3, 0], rSh: [-0.4, 0, -1.2], rEl: [-0.4, 0, 0], lSh: [-0.3, 0, 1.1], lEl: [-0.6, 0, 0], lHip: [-0.6, 0, 0.12], lKn: [1.0, 0, 0], rHip: [-0.15, 0, -0.1], rKn: [0.35, 0, 0] }),
  dodge: pose({ spine: [0.32, 0, 0], neck: [-0.25, 0, 0], rSh: [-0.4, 0, -0.5], rEl: [-0.9, 0, 0], lSh: [-0.3, 0, 0.6], lEl: [-0.8, 0, 0], lHip: [-0.9, 0, 0], lKn: [1.2, 0, 0], rHip: [-0.35, 0, 0], rKn: [1.0, 0, 0], hy: -0.22 }),
  dead: pose({ spine: [-0.2, 0, 0], neck: [-0.5, 0.4, 0], rSh: [-2.6, 0, -0.6], rEl: [-0.2, 0, 0], lSh: [-2.4, 0, 0.7], lEl: [-0.3, 0, 0], lHip: [-0.2, 0, 0.1], rHip: [-0.1, 0, -0.15], lKn: [0.2, 0, 0], rKn: [0.3, 0, 0] }),
};
// seq: the poses the strike passes through. cuts: which of those segments can wound (the weaving cut lands twice).
const SWINGS = {
  chop: { w: 'chopW', seq: ['chopS'], arc: 0.6, dmg: 1.0, lunge: 1.5 },
  rl: { w: 'rlW', seq: ['rlS'], arc: 1.2, dmg: 0.9, lunge: 1.0 },
  lr: { w: 'lrW', seq: ['lrS'], arc: 1.2, dmg: 0.95, lunge: 1.0 },
  wave: { w: 'waveW', seq: ['wave1', 'waveM', 'wave2'], cuts: [0, 2], arc: 1.25, dmg: 0.7, lunge: 0.9, aMul: 2.7, slow: 1.05 },
  spin: { w: 'spinW', seq: ['spinA', 'spinS'], cuts: [0, 1], once: true, arc: 3.3, dmg: 1.4, lunge: 1.2, aMul: 3.6, wMul: 1.5, spin: true },
  heavy: { w: 'heavyW', seq: ['heavyS'], arc: 0.7, dmg: 1.75, lunge: 2.6, slow: 1.3 },
};
const COMBO = ['chop', 'rl', 'lr', 'spin', 'wave', 'heavy'];
const combo = () => hero.combo || COMBO; // the chain of whoever you play
const easeIn = t => t * t, easeOut = t => 1 - (1 - t) * (1 - t);

const hero = buildHero();
// The playable characters. `build` makes a new, independent rig ({ root, j, sword, sheath, ... } like buildHero's): one for
// the player himself and one for every companion who plays that character. P.char says who the player is.
let heroTemplate = null;
let shieldTemplate = null;
const CHARACTERS = {
  swordsman: { name: 'Swordsman', about: 'Sword, shield and the most health', hp: 100, ready: true, build: () => withShield(heroTemplate ? buildHeroGLB(heroTemplate.scene, heroTemplate.tex) : buildHero()) },
}; // the archer and the wizard join them below (characters.js)
// every swordsman has a shield of his own, on his back until he draws
function withShield(rig) {
  if (!shieldTemplate) return rig;
  const o = rig.shield = shieldTemplate.clone(true); o.userData.grip = shieldTemplate.userData.grip; rig.netParts = [o];
  rig.j.spine.add(o); o.position.copy(SHIELD.back.at); o.quaternion.copy(SHIELD.back.turn); return rig;
}
// ---- surface detail for the hero's leather and hair, and the stand-in Thornbeak, which has no texture coordinates: projected
// from three sides (triplanar, in the part's own space) and blended by the surface's facing. It tints the colour (a
// grey texture: 0.5 = no change) and bumps the normal from the texture's slope, so grain and strands catch the light.
function detailTex(draw) {
  const s = 256, c = document.createElement('canvas'); c.width = c.height = s; const x = c.getContext('2d');
  x.fillStyle = 'rgb(128,128,128)'; x.fillRect(0, 0, s, s); draw(x, s);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 4; return t;
}
const wrapDraw = (x, s, fn) => { for (const ox of [-s, 0, s]) for (const oy of [-s, 0, s]) fn(ox, oy); }; // tileable
// Grainy leather, sized for the screen: a pebbled grain of irregular cells (5-12 mm on the model, finer than that
// only flickers), creases where it flexes, and lighter, worn scuffs.
const leatherTex = detailTex((x, s) => {
  for (let i = 0; i < 420; i++) {
    const px = rand(0, s), py = rand(0, s), r = rand(4, 9), v = rand(120, 146) | 0, q = rand(0, 3);
    wrapDraw(x, s, (ox, oy) => {
      x.fillStyle = 'rgba(78,78,78,.22)'; x.beginPath(); x.ellipse(px + ox, py + oy, r + 1.5, r * 0.8 + 1.5, q, 0, 7); x.fill();
      x.fillStyle = `rgb(${v},${v},${v})`; x.beginPath(); x.ellipse(px + ox, py + oy, r, r * 0.8, q, 0, 7); x.fill();
    });
  }
  for (let i = 0; i < 22; i++) { // creases
    const px = rand(0, s), py = rand(0, s), a = rand(0, 3.14), l = rand(40, 110);
    wrapDraw(x, s, (ox, oy) => { x.strokeStyle = `rgba(55,55,55,${rand(0.35, 0.6)})`; x.lineWidth = rand(1.8, 3.2); x.beginPath(); x.moveTo(px + ox, py + oy);
      x.quadraticCurveTo(px + ox + Math.cos(a) * l * 0.5 + rand(-14, 14), py + oy + Math.sin(a) * l * 0.5 + rand(-14, 14), px + ox + Math.cos(a) * l, py + oy + Math.sin(a) * l); x.stroke(); });
  }
  for (let i = 0; i < 14; i++) { // worn scuffs
    const px = rand(0, s), py = rand(0, s), r = rand(16, 40);
    wrapDraw(x, s, (ox, oy) => { const gr = x.createRadialGradient(px + ox, py + oy, 0, px + ox, py + oy, r); gr.addColorStop(0, 'rgba(176,176,176,.4)'); gr.addColorStop(1, 'rgba(176,176,176,0)'); x.fillStyle = gr; x.fillRect(px + ox - r, py + oy - r, 2 * r, 2 * r); });
  }
});
// Hair: tufts (1-3 cm on the model) of thick strands running down the texture, with dark gaps between the tufts.
const hairTex = detailTex((x, s) => {
  x.fillStyle = 'rgb(78,78,78)'; x.fillRect(0, 0, s, s);
  for (let k = 0; k < 34; k++) {
    const cx = rand(0, s), w = rand(10, 22), y0 = rand(0, s), len = rand(90, 200), sway = rand(-22, 22);
    for (let i = 0; i < 16; i++) {
      const px = cx + rand(-w, w) * (1 - i / 32), v = rand(130, 190) | 0, lw = rand(1.6, 3.2);
      wrapDraw(x, s, (ox, oy) => { x.strokeStyle = `rgba(${v},${v},${v},${rand(0.55, 0.9)})`; x.lineWidth = lw; x.lineCap = 'round'; x.beginPath(); x.moveTo(px + ox, y0 + oy);
        x.bezierCurveTo(px + ox + sway * 0.3, y0 + oy + len * 0.35, px + ox + sway, y0 + oy + len * 0.7, px + ox + sway * 0.7, y0 + oy + len); x.stroke(); });
    }
  }
});
function triplanarDetail(mat, tex, scale, bump, strength = 1, roughVar = 0) {
  // the bump comes from the texture's own slope (central differences in each projection), not from screen-space
  // derivatives: smooth at any resolution, no 2×2-pixel blocks
  mat.onBeforeCompile = sh => {
    sh.uniforms.tDetail = { value: tex };
    sh.vertexShader = 'varying vec3 vObjP; varying vec3 vObjN; varying vec3 vNm0; varying vec3 vNm1; varying vec3 vNm2;\n' + sh.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\n  vObjP = position; vObjN = normal; vNm0 = normalMatrix[0]; vNm1 = normalMatrix[1]; vNm2 = normalMatrix[2];');
    const S = (uv, o) => `texture2D(tDetail, ${uv} + ${o}).r`;
    sh.fragmentShader = 'uniform sampler2D tDetail; varying vec3 vObjP; varying vec3 vObjN; varying vec3 vNm0; varying vec3 vNm1; varying vec3 vNm2;\n' + sh.fragmentShader
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 tw = pow(abs(normalize(vObjN)), vec3(4.0)); tw /= (tw.x + tw.y + tw.z);
        vec3 tp = vObjP * ${scale.toFixed(2)};
        const vec2 e1 = vec2(1.5 / 256.0, 0.0), e2 = vec2(0.0, 1.5 / 256.0);
        float dX = ${S('tp.zy', 'vec2(0.0)')}, dY = ${S('tp.xz', 'vec2(0.0)')}, dZ = ${S('tp.xy', 'vec2(0.0)')};
        float det = dX * tw.x + dY * tw.y + dZ * tw.z;
        // object-space slope of the detail, per projection (plane zy → z,y; xz → x,z; xy → x,y)
        vec3 dn = tw.x * vec3(0.0, ${S('tp.zy', 'e2')} - ${S('tp.zy', '-e2')}, ${S('tp.zy', 'e1')} - ${S('tp.zy', '-e1')})
                + tw.y * vec3(${S('tp.xz', 'e1')} - ${S('tp.xz', '-e1')}, 0.0, ${S('tp.xz', 'e2')} - ${S('tp.xz', '-e2')})
                + tw.z * vec3(${S('tp.xy', 'e1')} - ${S('tp.xy', '-e1')}, ${S('tp.xy', 'e2')} - ${S('tp.xy', '-e2')}, 0.0);
        diffuseColor.rgb *= 1.0 + (det - 0.5) * ${(2 * strength).toFixed(2)};`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + (0.5 - det) * ${roughVar.toFixed(2)}, 0.05, 1.0);`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        normal = normalize(normal - mat3(vNm0, vNm1, vNm2) * dn * ${bump.toFixed(3)});`);
    mat.userData.extraCompile?.(sh);
  };
  mat.customProgramCacheKey = () => 'detail' + scale + bump + strength + (mat.userData.extraKey || '');
  return mat;
}

// ---- the hero's head, sculpted in code after the player's own photos (replacing the model's head, hair and beard)
// Head space: metres, +Y up, +Z the way he faces; the chin is at y ≈ -0.045, the crown at y ≈ 0.22.
// The skin is a dense sphere pushed into shape by smooth feature functions (a rounder face, a straight, prominent
// nose, modest brows, full cheeks, lips, a rounded chin, the neck). The hair and beard are shells grown out from that
// same surface wherever a mask says hair grows, tapering to nothing at the edges so they blend into the skin:
// short and dark at the back and sides, the hairline receding at the temples, a mop of loose curls on top falling
// forward with lighter tips, thick dark brows, and a full dark beard with grey on the cheeks, running down the neck.
function buildFace(headBone, hairMat, skinMat) {
  // the face sits a little higher on the head bone than the old head did, to leave room for a neck above the collar
  const head = new THREE.Group(); head.position.y = 0.006; headBone.add(head);
  const lin = hex => new THREE.Color(hex);                      // colours are given in sRGB; three converts them
  const gauss = (x, y, cx, cy, sx, sy) => Math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2));
  const interp = (tab, t) => { for (let i = 1; i < tab.length; i++) if (t <= tab[i][0]) { const [a, va] = tab[i - 1], [b, vb] = tab[i]; return lerp(va, vb, (t - a) / (b - a)); } return tab[tab.length - 1][1]; };
  const C = new V3(0, 0.095, 0);
  // the skull and face, for a direction d from the centre (before features)
  function base(d) {
    const p = new V3(d.x * 0.074, d.y * (d.y > 0 ? 0.118 : 0.1), d.z * (d.z > 0 ? 0.1 : 0.118)).add(C); // narrow and oval, measured on the photos
    if (p.z > 0.055 && p.y > -0.04 && p.y < 0.175) p.z = 0.055 + (p.z - 0.055) * 0.7;        // a flatter face
    if (p.y < 0.09) { const k = smoothstep(0.09, -0.04, p.y); p.x *= 1 + 0.06 * k * (1 - k) * 4; } // broad cheekbones
    if (p.y < 0.07) p.x *= 1 - 0.2 * smoothstep(0.07, -0.02, p.y) * smoothstep(-0.3, 0.3, d.z); // the jaw narrows to the chin
    if (d.y < 0 && d.z > 0) { p.y -= 0.012 * d.z * smoothstep(0, -0.7, d.y); p.z += 0.012 * d.z * smoothstep(-0.2, -0.7, d.y); } // the chin comes down and forward
    if (d.y < -0.45) { // below the jaw: into the neck
      const t = smoothstep(-0.45, -1, d.y), h = Math.hypot(d.x, d.z) || 1;
      const nr = 0.059 + 0.012 * t * t;                                                    // flaring into the shoulders
      p.x = lerp(p.x, d.x / h * nr, t); p.z = lerp(p.z, -0.01 + d.z / h * nr, t); p.y = lerp(p.y, -0.15, t * t);
    }
    return p;
  }
  // features, added on the surface point p (outward along the surface direction)
  function features(p) {
    const ax = Math.abs(p.x); let out = 0, fwd = 0;
    if (p.z > 0.02) {
      // the nose: a straight bridge from between the eyes to a firm tip, wider at the nostrils
      const t = clamp((0.118 - p.y) / 0.06, 0, 1), w = lerp(0.0085, 0.0135, t);
      const h = p.y > 0.046 ? lerp(0.007, 0.03, smoothstep(0.118, 0.062, p.y)) * smoothstep(0.043, 0.06, p.y) : 0;
      fwd += h * Math.exp(-((p.x / w) ** 2));
      fwd += 0.005 * gauss(p.x, p.y, 0, 0.062, 0.009, 0.007);                             // a rounded tip
      fwd += 0.012 * gauss(ax, p.y, 0.016, 0.054, 0.008, 0.008);                          // nostril wings
      fwd -= 0.02 * gauss(ax, p.y, 0.033, 0.104, 0.015, 0.011);                           // deep-set eye sockets
      fwd += 0.007 * gauss(ax, p.y, 0.033, 0.117, 0.022, 0.006);                          // the brow ridge over them
      fwd += 0.007 * gauss(ax, p.y, 0.05, 0.068, 0.02, 0.022);                            // full cheeks
      fwd += 0.005 * gauss(p.x, p.y, 0, 0.034, 0.02, 0.006) + 0.005 * gauss(p.x, p.y, 0, 0.023, 0.019, 0.006); // lips
      fwd -= 0.003 * gauss(p.x, p.y, 0, 0.0285, 0.022, 0.0025);                           // the line between them
      fwd += 0.006 * gauss(p.x, p.y, 0, -0.004, 0.02, 0.016);                             // rounded chin
    }
    return { out, fwd };
  }
  const SEG = 96, RINGS = 80;
  const sphere = new THREE.SphereGeometry(1, SEG, RINGS), sp = sphere.attributes.position, N = sp.count;
  const dirs = [], skinPts = [];
  for (let i = 0; i < N; i++) {
    const d = new V3().fromBufferAttribute(sp, i).normalize(); dirs.push(d);
    const p = base(d), f = features(p); p.z += f.fwd; skinPts.push(p);
  }
  const skinGeo = sphere.clone(); const P = skinGeo.attributes.position;
  skinPts.forEach((p, i) => P.setXYZ(i, p.x, p.y, p.z)); skinGeo.computeVertexNormals();
  const NRM = skinGeo.attributes.normal;
  // skin tones: fair, warmer and rosier on the cheeks, nose and ears, pink lips
  const skinC = new Float32Array(N * 3), base0 = lin(0xb8855f), rosy = lin(0xb26c56), lip = lin(0x985a4e), shade = lin(0x7c5444), tc = new THREE.Color();
  for (let i = 0; i < N; i++) {
    const p = skinPts[i], ax = Math.abs(p.x);
    tc.copy(base0).lerp(rosy, clamp(gauss(ax, p.y, 0.05, 0.07, 0.02, 0.018) * 0.22 + gauss(p.x, p.y, 0, 0.065, 0.012, 0.02) * 0.25, 0, 1));
    if (p.z > 0.04) tc.lerp(shade, clamp(gauss(ax, p.y, 0.035, 0.106, 0.016, 0.01) * 0.55, 0, 1)); // the shadowed lids and sockets
    if (p.z > 0.05) tc.lerp(lip, clamp(gauss(p.x, p.y, 0, 0.026, 0.02, 0.007) * 1.4, 0, 1));
    skinC[i * 3] = tc.r; skinC[i * 3 + 1] = tc.g; skinC[i * 3 + 2] = tc.b;
  }
  skinGeo.setAttribute('color', new THREE.BufferAttribute(skinC, 3));
  const skin = new THREE.Mesh(skinGeo, skinMat); head.add(skin);

  // ---- hair masks (0..1) on the skin; phi = angle round the head, 0 straight ahead
  const jit = (p, s) => (noise2(p.x * s + 13.1, p.y * s + p.z * s * 0.7) - 0.5);
  // the hairline: high at the receding temples, a short sideburn before the ear, down to the nape at the back
  const HAIRLINE = [[0, 0.166], [0.12, 0.172], [0.3, 0.196], [0.55, 0.2], [0.8, 0.158], [1.1, 0.124], [1.5, 0.108], [1.55, 0.062], [1.7, 0.062], [1.74, 0.134], [2.1, 0.134], [2.25, 0.05], [2.5, 0.0], [3.15, -0.022]];
  const scalpMask = p => { const phi = Math.abs(Math.atan2(p.x, p.z)), y0 = interp(HAIRLINE, phi) + jit(p, 160) * 0.008; return smoothstep(y0 - 0.002, y0 + 0.008, p.y); };
  // the beard: under a line from the sideburn to the corner of the mouth, down onto the neck; lips left bare
  const BEARD_TOP = [[0, 0.049], [0.2, 0.046], [0.4, 0.038], [0.7, 0.046], [0.95, 0.056], [1.3, 0.066], [1.55, 0.07], [1.7, 0.07], [1.76, 0.0], [1.95, -0.06], [3.15, -0.2]];
  const beardMask = p => {
    const phi = Math.abs(Math.atan2(p.x, p.z)), top = interp(BEARD_TOP, phi) + jit(p, 140) * 0.008;
    let m = smoothstep(top + 0.004, top - 0.008, p.y);
    const end = -0.034 + 0.032 * smoothstep(0.5, 1.5, phi);                              // under the chin, rising along the jaw
    m *= smoothstep(end, end + 0.013, p.y);
    if (p.z > 0.03) {
      // the lower lip shows under a full moustache that covers the upper one and runs down past the corners
      const lx = Math.abs(p.x) / 0.0165, ly = (p.y - 0.0235) / 0.0058;
      m *= smoothstep(0.75, 1.05, Math.hypot(lx, ly));
      if (Math.abs(p.x) < 0.032 && p.y > 0.029 && p.y < 0.05) m = Math.max(m, smoothstep(0.05, 0.044, p.y) * smoothstep(0.034, 0.026, Math.abs(p.x)));
    }
    return clamp(m, 0, 1);
  };
  const browMask = p => {
    if (p.z < 0.04) return 0;
    const ax = Math.abs(p.x), yc = 0.117 + Math.min(0, ax - 0.02) * 0.05 - Math.max(0, ax - 0.042) * 0.35; // straight and low, the tails dropping
    const hw = lerp(0.0062, 0.0038, smoothstep(0.015, 0.058, ax)) + jit(p, 700) * 0.0005;  // thick at the inner end
    return smoothstep(hw, hw - 0.0025, Math.abs(p.y - yc)) * smoothstep(0.009, 0.013, ax) * smoothstep(0.06, 0.052, ax);
  };
  // ---- a shell grown from the skin: thickness × mask along the normal (inside the skin where there's no hair)
  function shell(maskFn, thick, colourFn) {
    const geo = sphere.clone(), pos = geo.attributes.position, col = new Float32Array(N * 3), c = new THREE.Color();
    for (let i = 0; i < N; i++) {
      const p = skinPts[i], m = maskFn(p), t = typeof thick === 'function' ? thick(p) : thick, n = new V3().fromBufferAttribute(NRM, i);
      const q = p.clone().addScaledVector(n, m > 0.02 ? m * t : -0.003);
      pos.setXYZ(i, q.x, q.y, q.z);
      colourFn(p, m, c); col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
    }
    // drop the triangles that stay hidden under the skin
    const idx = geo.index.array, keep = [];
    for (let k = 0; k < idx.length; k += 3) if (maskFn(skinPts[idx[k]]) + maskFn(skinPts[idx[k + 1]]) + maskFn(skinPts[idx[k + 2]]) > 0.03) keep.push(idx[k], idx[k + 1], idx[k + 2]);
    geo.setIndex(keep); geo.setAttribute('color', new THREE.BufferAttribute(col, 3)); geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, hairMat); head.add(m); return m;
  }
  const DARK = lin(0x2c2018), DARK2 = lin(0x34261c), GREY = lin(0x7d7a76), TIP = lin(0x5a4632);
  // short back and sides, a little longer towards the top
  shell(scalpMask, p => lerp(0.004, 0.022, smoothstep(0.14, 0.21, p.y)), (p, m, c) => c.copy(DARK).lerp(DARK2, smoothstep(0.15, 0.21, p.y)));
  shell(beardMask, p => (p.y < 0.0 ? 0.012 : 0.0095) - (p.z > 0.05 && p.y > 0.0 ? 0.0035 : 0), (p, m, c) => {
    const ax = Math.abs(p.x), cheek = smoothstep(0.035, 0.065, ax) * smoothstep(-0.01, 0.02, p.y) * smoothstep(0.085, 0.06, p.y);
    const salt = noise2(p.x * 2400, p.y * 2400 + p.z * 1700) > 0.7 ? 1 : 0;              // fine grey hairs among the dark
    c.copy(DARK).lerp(GREY, cheek * (0.18 + 0.4 * salt) + 0.06 * salt).lerp(DARK2, jit(p, 300) + 0.3);
  });
  shell(browMask, 0.004, (p, m, c) => c.copy(DARK));

  // ---- the locks: loose, wavy strands on top, swept up and forward, a forelock falling over the middle of the brow,
  // dark at the root and sun-lightened at the tips
  const curlGeos = [], up = new V3(0, 1, 0);
  const tops = []; for (let i = 0; i < N; i++) { const p = skinPts[i]; if (p.y > 0.15 && scalpMask(p) > 0.6 && Math.abs(p.x) < 0.075 && p.z > -0.075) tops.push(i); }
  const lock = (p, n, axis, len, turns, R, rad, tipK, droop) => {
    const side = new V3().crossVectors(axis, up); if (side.lengthSq() < 0.01) side.set(1, 0, 0); side.normalize();
    const side2 = new V3().crossVectors(axis, side).normalize(), ph = rand(0, 6.28), pts = [];
    for (let s = 0; s <= 16; s++) {
      const t = s / 16, a = ph + t * turns * Math.PI * 2, r = R * (0.3 + t);
      pts.push(p.clone().addScaledVector(n, 0.012).addScaledVector(axis, len * t).addScaledVector(side, Math.cos(a) * r).addScaledVector(side2, Math.sin(a) * r).add(new V3(0, -droop * t * t, 0)));
    }
    const curve = new THREE.CatmullRomCurve3(pts), tube = new THREE.TubeGeometry(curve, 20, 1, 6, false);
    // taper the strand: full at the root, thin at the tip
    const tp = tube.attributes.position, col = new Float32Array(tp.count * 3), c = new THREE.Color(), q = new V3();
    for (let v = 0; v < tp.count; v++) {
      const ring = Math.floor(v / 7), t = ring / 20, ctr = curve.getPointAt(Math.min(1, t));
      q.fromBufferAttribute(tp, v).sub(ctr).multiplyScalar(rad * (1 - 0.65 * t * t)); q.add(ctr); tp.setXYZ(v, q.x, q.y, q.z);
      c.copy(DARK).lerp(DARK2, t).lerp(TIP, smoothstep(0.45, 1, t) * tipK); col[v * 3] = c.r; col[v * 3 + 1] = c.g; col[v * 3 + 2] = c.b;
    }
    tube.setAttribute('color', new THREE.BufferAttribute(col, 3)); tube.deleteAttribute('uv'); tube.computeVertexNormals(); curlGeos.push(tube);
  };
  for (let k = 0; k < 400 && tops.length; k++) {
    const i = tops[(Math.random() * tops.length) | 0], p = skinPts[i], n = new V3().fromBufferAttribute(NRM, i);
    const front = smoothstep(-0.03, 0.06, p.z);
    // up and forward, fanning out sideways a little, with a few strays
    const axis = n.clone().multiplyScalar(0.55).add(new V3(p.x * 6 + rand(-0.4, 0.4), 0.35, 0.3 + front * 0.6)).normalize();
    lock(p, n, axis, rand(0.03, 0.055) * (0.85 + front * 0.35), rand(0.6, 1.5), rand(0.004, 0.008), rand(0.0028, 0.0045), Math.random() < 0.45 ? rand(0.3, 0.9) : 0.08, 0.018 * front);
  }
  // the forelock: a few longer strands from the front-centre, curling down over the forehead
  for (let k = 0; k < 9; k++) {
    let best = null, bd = 1e9; const want = new V3(rand(-0.016, 0.016), 0.178, 0.06);
    for (const i of tops) { const dd = skinPts[i].distanceToSquared(want); if (dd < bd) { bd = dd; best = i; } }
    if (best === null) break;
    const p = skinPts[best], n = new V3().fromBufferAttribute(NRM, best);
    lock(p, n, new V3(rand(-0.25, 0.25), 0.35, 1).normalize(), rand(0.045, 0.06), rand(0.7, 1.1), rand(0.006, 0.01), rand(0.0035, 0.0048), rand(0.4, 1), 0.03);
  }
  if (curlGeos.length) { const curls = new THREE.Mesh(mergeGeometries(curlGeos), hairMat); head.add(curls); }

  // ---- ears: a rimmed, dished shell (helix, bowl, lobe), standing a little proud of the head
  const earGeo = new THREE.SphereGeometry(1, 28, 22), ep = earGeo.attributes.position;
  for (let i = 0; i < ep.count; i++) {
    const x = ep.getX(i), y = ep.getY(i), z = ep.getZ(i);
    const r = Math.hypot(y * 0.85, z), rim = smoothstep(0.55, 0.85, r);                    // the curled outer rim
    const bowl = x > 0 ? 0.6 * Math.exp(-((y * 1.3 + 0.1) ** 2 + (z * 1.5) ** 2) * 2.2) : 0; // the hollow, low and forward
    const lobe = y < -0.55 ? 0.35 : 0;
    ep.setXYZ(i, (x * (0.3 + rim * 0.12 + lobe) - bowl * 0.3) * 0.03, y * 0.036 * (y > 0 ? 1.05 : 0.95), z * 0.021 * (1 - 0.25 * smoothstep(0.2, -0.9, y)));
  }
  earGeo.computeVertexNormals();
  const ec = new Float32Array(ep.count * 3), earC = lin(0xb47e62), earIn = lin(0x965e4c), cc = new THREE.Color();
  for (let i = 0; i < ep.count; i++) { const x = ep.getX(i), y = ep.getY(i), z = ep.getZ(i); cc.copy(earC).lerp(earIn, x > 0 ? clamp(Math.exp(-((y / 0.02) ** 2 + (z / 0.012) ** 2)) * 0.8, 0, 1) : 0); ec[i * 3] = cc.r; ec[i * 3 + 1] = cc.g; ec[i * 3 + 2] = cc.b; }
  earGeo.setAttribute('color', new THREE.BufferAttribute(ec, 3));
  for (const s of [-1, 1]) {
    // set on the side of the head, top level with the brows, bottom with the base of the nose
    const ear = new THREE.Group(); ear.position.set(s * 0.074, 0.09, -0.028); ear.rotation.set(-0.12, s * 0.5, s * 0.06); head.add(ear);
    const em = new THREE.Mesh(earGeo, skinMat); em.scale.x = s; ear.add(em);
  }
  // ---- eyes: one painted ball each (white, a big dark-brown iris, pupil), set deep under heavy upper lids
  const eyeGeo = new THREE.SphereGeometry(0.0118, 40, 30), eg = eyeGeo.attributes.position, eyc = new Float32Array(eg.count * 3);
  const white = lin(0xd9cfc2), irisC = lin(0x3b2416), irisL = lin(0x5a3820), pupC = lin(0x0a0605);
  for (let i = 0; i < eg.count; i++) {
    const a = Math.acos(clamp(eg.getZ(i) / 0.0118, -1, 1));                                  // angle from straight ahead
    cc.copy(white).lerp(lin(0xb8a898), smoothstep(0.7, 1.4, a) * 0.6);
    if (a < 0.68) cc.copy(irisL).lerp(irisC, smoothstep(0.3, 0.62, a));
    if (a < 0.27) cc.copy(pupC);
    eyc[i * 3] = cc.r; eyc[i * 3 + 1] = cc.g; eyc[i * 3 + 2] = cc.b;
  }
  eyeGeo.setAttribute('color', new THREE.BufferAttribute(eyc, 3));
  const eyeMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.18 });
  for (const s of [-1, 1]) {
    const e = new THREE.Group(); e.position.set(s * 0.033, 0.103, 0.063); e.rotation.y = s * 0.06; head.add(e);
    e.add(new THREE.Mesh(eyeGeo, eyeMat));
    // the upper lid comes well down over the iris; the lower one just over its edge
    const lid = new THREE.Mesh(new THREE.SphereGeometry(0.0125, 20, 10, 0, Math.PI * 2, 0, Math.PI * 0.5), skinLidMat); lid.rotation.x = -0.26; e.add(lid);
    const fold = new THREE.Mesh(new THREE.SphereGeometry(0.0132, 20, 6, 0, Math.PI * 2, 0, Math.PI * 0.39), skinLidMat); e.add(fold);
    const low = new THREE.Mesh(new THREE.SphereGeometry(0.0123, 20, 8, 0, Math.PI * 2, Math.PI * 0.68, Math.PI * 0.32), skinLidMat); e.add(low);
  }
  head.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
}
const skinLidMat = new THREE.MeshStandardMaterial({ color: 0xa47868, roughness: 0.7 });
// The hero's textures: his colour, fine normals and metal (green = roughness, blue = metal), projected from his drawings by
// tools/build_hero.py, and two tiling normal maps for his sword and scabbard (tools/build_normals.py). One that fails to
// load is left out, and that surface is just plainer.
async function loadHeroTextures() {
  const N = {}, loader = new THREE.TextureLoader();
  await Promise.all(['color', 'normal', 'metal', 'leather', 'steel'].map(async n => {
    try {
      const t = await loader.loadAsync(`textures/hero-${n}.jpg`); t.anisotropy = 8; N[n] = t;
      if (n === 'leather' || n === 'steel') t.wrapS = t.wrapT = THREE.RepeatWrapping; else t.flipY = false; // glTF's way up
      if (n === 'color') t.colorSpace = THREE.SRGBColorSpace;
    } catch (e) { console.warn(`hero-${n}.jpg failed to load`, e); }
  }));
  return N;
}
// The hero's body is one piece that bends at the joints. Each vertex follows up to three of them, numbered as in
// tools/build_hero.py (_JOINT, _WEIGHT). It was drawn with the arms held out: `bind` says how far each joint is turned then.
const BODY_JOINTS = ['Hips', 'Spine', 'Neck', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'HipR', 'KneeR'];
// a model's geometry with the joints and weights its build script wrote, as three.js wants them
function skinGeometry(geometry) {
  const { _joint: J, _weight: W } = geometry.attributes, n = J.count, idx = new Uint8Array(n * 4), w = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { idx[i * 4 + k] = Math.round(J.getComponent(i, k)); w[i * 4 + k] = W.getComponent(i, k); }
  const g = geometry.clone(); g.deleteAttribute('_joint'); g.deleteAttribute('_weight');
  g.setAttribute('skinIndex', new THREE.Uint8BufferAttribute(idx, 4)); g.setAttribute('skinWeight', new THREE.BufferAttribute(w, 4));
  return g;
}
const KNEE_L = BODY_JOINTS.indexOf('KneeL'); // the right knee is two further on
const ANKLE = { y: 0.125, z: -0.035, sole: 0.08, toe: 0.17, heel: 0.06 }; // where it sits, and how far the sole reaches from it
function bendBody(model, f, colorMap) {
  const bones = BODY_JOINTS.map(f), parts = [];
  f('Body').traverse(o => { if (o.isMesh) parts.push(o); });
  for (const b of bones) b.rotation.z = b.userData.bind || 0;
  model.updateMatrixWorld(true);
  for (const n of ['KneeL', 'KneeR']) { // ankles, which the model doesn't have
    const knee = f(n), an = new THREE.Object3D(); an.name = n.replace('Knee', 'Ankle');
    knee.getWorldPosition(an.position); an.position.y = ANKLE.y; an.position.z = ANKLE.z; knee.worldToLocal(an.position);
    knee.add(an); an.updateWorldMatrix(false, false); bones.push(an);
  }
  const skeleton = new THREE.Skeleton(bones, bones.map(b => b.matrixWorld.clone().invert()));
  const at = new V3();
  for (const o of parts) {
    const g = skinGeometry(o.geometry), { position: pos, skinIndex: J, skinWeight: W } = g.attributes;
    // the model's legs end at the knee, so hand the boots below the ankle over to the added joints (the fourth, free slot)
    for (let i = 0; i < pos.count; i++) for (let k = 0; k < 3; k++) {
      const a = J.getComponent(i, k) - KNEE_L, w = W.getComponent(i, k);
      if ((a !== 0 && a !== 2) || !w) continue;
      const t = smoothstep(ANKLE.y + 0.05, ANKLE.y - 0.03, at.fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld).y);
      if (t > 0) { J.setComponent(i, 3, BODY_JOINTS.length + a / 2); W.setComponent(i, 3, w * t); W.setComponent(i, k, w * (1 - t)); }
    }
    clothWeights(g, colorMap);
    const m = new THREE.SkinnedMesh(g, o.material); m.name = o.name + 'Skinned'; m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false; // its bounds are those of the rest pose
    model.add(m); m.bind(skeleton, o.matrixWorld); o.removeFromParent();
  }
  for (const b of bones) b.rotation.z = 0;
  model.updateMatrixWorld(true);
}
// Secondary motion for the hero: his red mantle and the hem of his gambeson lag behind him, swing past and flutter. They
// are part of his one-piece body, so there is no cloth to simulate: `clothWeights` finds them once (the mantle by its red in
// the colour map, the hem by being tied to the hips below the belt), one spring says how far the cloth trails, and the
// vertex shader moves it. The scabbard swings on the same spring.
const cloth = { off: { value: new V3() }, flut: { value: 0 }, t: { value: 0 }, vel: new V3(), last: new V3(), yaw: 0 };
function clothMotion(mat, C = cloth) { // (the archer's and the wizard's own: what hangs is marked in the model)
  mat.userData.moreKey = 'cloth';
  mat.userData.moreCompile = sh => {
    Object.assign(sh.uniforms, { uCloth: C.off, uFlut: C.flut, uClothT: C.t });
    sh.vertexShader = 'attribute float aCloth; uniform vec3 uCloth; uniform float uFlut, uClothT;\n' + sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
      transformed += aCloth * uCloth * (0.8 + 0.2 * sin(position.x * 14.0 + position.z * 9.0));
      transformed += objectNormal * aCloth * uFlut * sin(uClothT * 11.0 + position.y * 26.0 + position.x * 17.0);`);
  };
}
function clothWeights(g, map) {
  const own = g.attributes._swing; // the archer's and the wizard's build script marks what hangs loose
  if (own) { const w = new Float32Array(own.count); for (let i = 0; i < w.length; i++) w[i] = own.getX(i); g.deleteAttribute('_swing'); g.setAttribute('aCloth', new THREE.BufferAttribute(w, 1)); return; }
  const p = g.attributes.position, uv = g.attributes.uv, J = g.attributes.skinIndex, W = g.attributes.skinWeight; if (!map?.image || !uv) return;
  const S = 512, c = document.createElement('canvas'); c.width = c.height = S; const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(map.image, 0, 0, S, S);
  const D = x.getImageData(0, 0, S, S).data, sums = new Map(), w = new Float32Array(p.count);
  const key = i => `${Math.round(p.getX(i) * 400)},${Math.round(p.getY(i) * 400)},${Math.round(p.getZ(i) * 400)}`; // vertices split along a seam must move together
  for (let i = 0; i < p.count; i++) {
    const k = (clamp(uv.getY(i) * S | 0, 0, S - 1) * S + clamp(uv.getX(i) * S | 0, 0, S - 1)) * 4, r = D[k], y = p.getY(i);
    const red = smoothstep(1.5, 2.1, r / Math.max(1, D[k + 1], D[k + 2])) * smoothstep(35, 60, r);
    let hips = 0; for (let q = 0; q < 4; q++) if (J.getComponent(i, q) === 0) hips += W.getComponent(i, q);
    const v = Math.max(red * smoothstep(1.58, 1.42, y) * smoothstep(1.28, 1.34, y) * smoothstep(0.34, 0.26, Math.abs(p.getX(i))), hips * 0.8 * smoothstep(0.92, 0.72, y));
    const a = sums.get(key(i)) || [0, 0]; a[0] += v; a[1]++; sums.set(key(i), a);
  }
  for (let i = 0; i < p.count; i++) { const a = sums.get(key(i)); w[i] = a[0] / a[1]; }
  g.setAttribute('aCloth', new THREE.BufferAttribute(w, 1));
}
const clothV = new V3();
function updateCloth(dt) {
  if (dt <= 0) return;
  const C = cloth, yaw = hero.root.rotation.y, c = Math.cos(yaw), s = Math.sin(yaw), spin = clamp(angWrap(yaw - C.yaw) / dt, -14, 14); C.yaw = yaw;
  // it trails his speed, is thrown by changes of it, and swings out as he turns (all in his own frame)
  const ax = clamp((P.vel.x - C.last.x) / dt, -60, 60), az = clamp((P.vel.z - C.last.z) / dt, -60, 60); C.last.copy(P.vel);
  const wx = -P.vel.x * 0.011 - ax * 0.0011, wz = -P.vel.z * 0.011 - az * 0.0011, lim = 0.075;
  clothV.set(clamp(wx * c - wz * s - spin * 0.007, -lim, lim), clamp(-P.vy * 0.01 * (P.jy > 0) + Math.abs(spin) * 0.002, -0.03, 0.05), clamp(wx * s + wz * c, -lim, lim));
  const o = C.off.value; C.vel.addScaledVector(clothV.sub(o), 190 * dt).multiplyScalar(Math.exp(-9 * dt)); o.addScaledVector(C.vel, dt);
  if (o.length() > 0.1) o.setLength(0.1);
  C.t.value += dt; C.flut.value = 0.003 + 0.0014 * Math.min(6, Math.hypot(P.vel.x, P.vel.z)) + 0.003 * Weather.rain;
  const sh = hero.sheath; if (sh && !hero.ranged) { const b = sh.userData.base ||= sh.rotation.clone(); sh.rotation.x = b.x + o.z * 3.2; sh.rotation.z = b.z - o.x * 2.6; }
}
// The blade's steel. What makes steel read as steel is what it mirrors: polished along its length, so a light on it is drawn
// out across the blade (anisotropy), flat bevels that flash one after the other, and the marks of use: fine lines of the
// whetstone, smudges, nicks along the edges, a few dark pits.
const bladeMaps = () => bladeMaps.made ||= unseeded(() => {
  const w = 1024, h = 128, make = () => { const c = document.createElement('canvas'); c.width = w; c.height = h; return [c, c.getContext('2d')]; }, [rc, r] = make(), [cc, c] = make();
  r.fillStyle = 'rgb(128,120,128)'; r.fillRect(0, 0, w, h); c.fillStyle = '#e4e7ea'; c.fillRect(0, 0, w, h);
  for (let i = 0; i < 900; i++) { const v = Math.random() < 0.5 ? '0,0,0' : '255,255,255', y = rand(0, h), x = rand(-200, w), l = rand(60, 500); r.fillStyle = `rgba(${v},${rand(0.04, 0.14)})`; r.fillRect(x, y, l, rand(0.4, 1.1)); c.fillStyle = `rgba(${v},${rand(0.01, 0.05)})`; c.fillRect(x, y, l, rand(0.4, 1)); }
  for (let i = 0; i < 26; i++) { const x = rand(0, w), y = rand(0, h), q = rand(14, 60), g = r.createRadialGradient(x, y, 0, x, y, q); g.addColorStop(0, `rgba(255,255,255,${rand(0.08, 0.26)})`); g.addColorStop(1, 'rgba(255,255,255,0)'); r.fillStyle = g; r.fillRect(x - q, y - q, 2 * q, 2 * q); }
  for (let i = 0; i < 70; i++) { const x = rand(0, w), y = rand(0, h), a = rand(-0.9, 0.9), l = rand(8, 46); for (const [g, col] of [[r, 'rgba(255,255,255,.35)'], [c, `rgba(40,44,50,${rand(0.15, 0.45)})`]]) { g.strokeStyle = col; g.lineWidth = rand(0.5, 1.1); g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke(); } }
  for (let i = 0; i < 150; i++) { const x = rand(0, w), y = rand(0, h), q = rand(0.5, 1.7); c.fillStyle = `rgba(58,46,38,${rand(0.25, 0.6)})`; c.beginPath(); c.arc(x, y, q, 0, 7); c.fill(); r.fillStyle = 'rgba(255,255,255,.5)'; r.beginPath(); r.arc(x, y, q, 0, 7); r.fill(); }
  // across it (the texture's height is the blade's width): the honed edges bright and smooth, the fuller dull and darker
  const across = (g, stops) => { const q = g.createLinearGradient(0, 0, 0, h); for (const [at, col] of stops) { q.addColorStop(at, col); q.addColorStop(1 - at, col); } g.fillStyle = q; g.fillRect(0, 0, w, h); };
  across(c, [[0, 'rgba(255,255,255,.95)'], [0.045, 'rgba(255,255,255,.8)'], [0.07, 'rgba(70,76,84,.28)'], [0.29, 'rgba(60,66,74,.2)'], [0.345, 'rgba(255,255,255,.35)'], [0.375, 'rgba(38,42,50,.55)'], [0.5, 'rgba(50,56,64,.38)']]);
  across(r, [[0, 'rgba(0,0,0,.6)'], [0.05, 'rgba(0,0,0,.5)'], [0.075, 'rgba(0,0,0,0)'], [0.36, 'rgba(0,0,0,0)'], [0.39, 'rgba(255,255,255,.22)'], [0.5, 'rgba(255,255,255,.16)']]);
  const tex = (cv, srgb) => { const t = new THREE.CanvasTexture(cv); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; };
  return { rough: tex(rc), color: tex(cc, true) };
});
const bladeSteel = () => mirrored(phys(0xdfe4ea, 0.5, 1, { vertexColors: true, map: bladeMaps().color, roughnessMap: bladeMaps().rough, emissive: 0x000000, envMapIntensity: 1.5, anisotropy: 0.5 }));
// every bevel flat and its edges crisp, but each ring turned a hair, as hand-ground steel is, so that what it mirrors runs
// along it in streaks; the texture lies once across the blade and twice along it
function bladeFacets(geometry) {
  const g = geometry.toNonIndexed(), p = g.attributes.position, uv = new Float32Array(p.count * 2), wide = new Map(), key = i => Math.round(p.getZ(i) * 500); g.computeVertexNormals();
  for (let i = 0; i < p.count; i++) wide.set(key(i), Math.max(wide.get(key(i)) || 1e-4, Math.abs(p.getX(i))));
  const n = g.attributes.normal, v = new V3();
  for (let i = 0; i < p.count; i++) {
    const z = p.getZ(i), w = z * 1.9; uv[i * 2] = w; uv[i * 2 + 1] = 0.5 + 0.5 * p.getX(i) / wide.get(key(i));
    v.fromBufferAttribute(n, i); v.x *= 1.7; v.z += 0.07 * Math.sin(z * 31) + 0.06 * Math.sin(z * 53 + 1) + 0.04 * Math.sin(z * 90 + 2); v.normalize(); n.setXYZ(i, v.x, v.y, v.z);
  }
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); return g;
}
// Blender-built hero (tools/build_hero.py -> models/hero.glb); swapped in place of the primitive hero at load.
function buildHeroGLB(tpl, tex = {}) {
  const vc = { vertexColors: true };
  const N = (name, k) => tex[name] ? { normalMap: tex[name], normalScale: new THREE.Vector2(k, k) } : {};
  const M = {
    // glTF's texture coordinates run downward, so the normal map's green is turned round
    body: std(0xffffff, 1, tex.metal ? 0.8 : 0, { ...vc, map: tex.color || null, roughnessMap: tex.metal || null, metalnessMap: tex.metal || null, envMapIntensity: 0.55,
      ...(tex.normal ? { normalMap: tex.normal, normalScale: new THREE.Vector2(1, -1) } : {}) }),
    leather: triplanarDetail(std(0x3f2718, 0.8, 0, { ...vc, ...N('leather', 1.5) }), leatherTex, 3.2, 0.3, 0.5, 0.3),
    iron: mirrored(std(0x9a9b9c, 0.72, 1, { ...vc, ...N('steel', 0.8), roughnessMap: metalRough, envMapIntensity: 1 })),
    brass: std(0x6b5230, 1.15, 0.8, { ...vc, roughnessMap: metalRough, envMapIntensity: 0.4 }),
    metal: bladeSteel(),
  };
  rimHighlight(M.body, 0x9fc8ff).userData.rimC.value.multiplyScalar(0.4); // just enough to lift him off the background clothMotion(M.body);
  const model = tpl.clone(true);
  model.traverse(o => { if (o.isMesh) { o.material = M[(o.material.name || '').toLowerCase()] || M.leather; o.castShadow = true; o.receiveShadow = true; } });
  const f = n => model.getObjectByName(n);
  const root = new THREE.Group(); root.rotation.order = 'YXZ'; root.add(model);
  const j = { hips: f('Hips'), spine: f('Spine'), neck: f('Neck'), lSh: f('ShoulderL'), lEl: f('ElbowL'), lHa: f('HandL'),
    rSh: f('ShoulderR'), rEl: f('ElbowR'), rHa: f('HandR'), lHip: f('HipL'), lKn: f('KneeL'), rHip: f('HipR'), rKn: f('KneeR') };
  bendBody(model, f, tex.color); j.lAn = f('AnkleL'); j.rAn = f('AnkleR');
  const sword = f('Sword'), scab = f('Scabbard');
  sword.traverse(o => { if (o.isMesh && o.material === M.metal) o.geometry = bladeFacets(o.geometry); });
  sword.removeFromParent(); scab.removeFromParent();
  const mk = z => { const o = new THREE.Object3D(); o.position.z = z; sword.add(o); return o; };
  const swordTip = mk(1.05), swordBase = mk(0.2), swordMid = mk(0.6);
  const sheath = new THREE.Group(); sheath.position.set(0.19, 0.1, 0.1); sheath.rotation.set(2.45, 0, -0.12); j.hips.add(sheath);
  scab.position.set(0, 0, 0); scab.rotation.set(0, 0, 0); sheath.add(scab); sheath.add(sword);
  sword.position.set(0, 0, 0); sword.rotation.set(0, 0, 0);
  return { root, j, sword, swordTip, swordBase, swordMid, sheath, bladeMat: M.metal, grip: new V3(...j.rHa.userData.grip) }; // where the fist closes round the sword
}
scene.add(hero.root);
hero.root.userData.occluder = true; // throws light shafts
const HJMAP = { spine: 'spine', neck: 'neck', lSh: 'lSh', lEl: 'lEl', rSh: 'rSh', rEl: 'rEl', rHa: 'rHa', lHip: 'lHip', lKn: 'lKn', rHip: 'rHip', rKn: 'rKn', hipR: 'hips' };
// at ease he is never quite still: he glances about and shifts his weight, slowly and never in step with himself
const posed = name => hero.poses?.[name] || POSE[name]; // a character's own pose, or else the swordsman's
function atEase(t) {
  const p = blend(posed('atEase'), posed('atEase'), 0), sway = Math.sin(t * 0.55) * 0.6 + Math.sin(t * 0.31 + 1) * 0.4, glance = Math.sin(t * 0.37) * Math.sin(t * 0.23 + 2);
  p.neck[1] += glance * 0.32; p.neck[0] += Math.sin(t * 0.41 + 1) * 0.04; p.spine[1] += glance * 0.03;
  p.hipR[2] += sway * 0.018; p.lHip[2] -= sway * 0.018; p.rHip[2] -= sway * 0.018; p.spine[2] -= sway * 0.024;
  p.rSh[0] += Math.sin(t * 0.7) * 0.03; p.rEl[0] += Math.sin(t * 0.7 + 0.6) * 0.05;
  return p;
}
const breathe = (p, t) => { const br = Math.sin(t * 1.9); p.spine[0] += br * 0.022; p.neck[0] -= br * 0.014; p.lSh[2] += br * 0.018; p.rSh[2] -= br * 0.018; p.hy += br * 0.004; return p; };
function applyHero(p, k, dt) {
  for (const key of PJ) {
    const o = hero.j[HJMAP[key]], v = p[key];
    o.rotation.x = damp(o.rotation.x, v[0], k, dt); o.rotation.y = damp(o.rotation.y, v[1], k, dt); o.rotation.z = damp(o.rotation.z, v[2], k, dt);
  }
  hero.j.hips.position.y = damp(hero.j.hips.position.y, 0.98 + p.hy, k, dt);
  hero.arms?.(p, k, dt, game.state === 'title' ? 'idle' : P.state);
}
// Feet: they point along the shin, but where that would push the toe or the heel into the ground, the ankle gives way.
const footV = new V3();
const footTilt = (h, reach) => { const r = Math.hypot(ANKLE.sole, reach); return h >= r ? Math.PI / 2 : Math.max(0, Math.asin(Math.max(0, h) / r) - Math.atan2(ANKLE.sole, reach)); };
function plantFeet(dt) {
  if (!hero.j.lAn) return; // the stand-in hero has no ankles
  for (const an of [hero.j.lAn, hero.j.rAn]) {
    let turn = 0;
    if (!isDown()) {
      an.parent.updateWorldMatrix(true, false); footV.copy(an.position).applyMatrix4(an.parent.matrixWorld);
      const e = an.parent.matrixWorld.elements, shin = Math.atan2(-e[9], Math.hypot(e[8], e[10])), h = footV.y - groundH(footV.x, footV.z);
      turn = clamp(clamp(shin, -footTilt(h, ANKLE.heel), footTilt(h, ANKLE.toe)) - shin, -0.7, 0.7);
    }
    an.rotation.x = damp(an.rotation.x, turn, 30, dt);
  }
}
// Moves the sword between the hand and the scabbard. With `ease` it starts from where it is and glides to its new place
// (easeSword), so that drawing and sheathing show no jump.
const swordMove = { t: 1, pos: new V3(), rot: new THREE.Quaternion(), home: new V3() }, swordM = new THREE.Matrix4(), swordS = new V3(), noTurn = new THREE.Quaternion();
function setSwordInHand(inHand, ease = false) {
  const hand = hero.hand || hero.j.rHa, parent = inHand ? hand : hero.sheath, w = swordMove; // (the wizard's staff never leaves his hand)
  if (ease) { hero.root.updateMatrixWorld(true); swordM.copy(parent.matrixWorld).invert().multiply(hero.sword.matrixWorld).decompose(w.pos, w.rot, swordS); }
  parent.add(hero.sword);
  w.home.set(0, 0, 0); if (parent === hand && hero.grip) w.home.copy(hero.grip);
  w.t = ease ? 0 : 1; easeSword(0);
}
function easeSword(dt) {
  const w = swordMove; w.t = Math.min(1, w.t + dt / 0.2); const e = w.t * w.t * (3 - 2 * w.t);
  hero.sword.position.lerpVectors(w.pos, w.home, e); hero.sword.quaternion.slerpQuaternions(w.rot, noTurn, e);
}

// ---- the swordsman's shield, a small rusty targe (tools/build_shield.py -> models/shield.glb, from the drawings in art/shield). Sheathed it hangs
// on his back; with the sword out it is strapped to his left forearm. Its own axes: +Z out of the front, +Y up, and the
// forearm along X through its origin, the elbow on the +X side. A character without one hides it (hero.shield.visible = false).
const SHIELD = {
  back: { at: new V3(-0.045, 0.19, -0.2), turn: new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.06, Math.PI, 0.1)) },
  arm: { at: new V3(0, -0.186, 0), turn: new THREE.Quaternion() },
  // how he holds it, in his own frame (+Z ahead, +X his left): where the elbow goes from the shoulder, how far the shield is
  // turned out to his left, and how far its top leans back
  guard: { elbow: new V3(0.06, -0.42, 0.9).normalize(), out: 0.05, lean: 0.08 },
  carry: { elbow: new V3(0.28, -0.9, 0.24).normalize(), out: 0.62, lean: 0.12 },
  swing: { elbow: new V3(0.5, -0.85, 0.02).normalize(), out: 1.05, lean: 0.1 },
};
{ // the front faces back and outward from a bent arm, so that raising it before the chest needs no twist of the forearm
  const a = 0.96, n = new V3(Math.cos(a), 0, -Math.sin(a)), x = new V3(0, 1, 0);
  SHIELD.arm.at.addScaledVector(n, 0.032); // clear of the elbow cup
  SHIELD.arm.turn.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, new V3().crossVectors(n, x), n));
}
async function loadShield() {
  const loader = new THREE.TextureLoader(), T = {};
  const [g] = await Promise.all([new GLTFLoader().loadAsync('models/shield.glb'), ...['color', 'normal', 'metal'].map(async n => {
    const t = await loader.loadAsync(`textures/shield-${n}.jpg`); t.flipY = false; t.anisotropy = 8; if (n === 'color') t.colorSpace = THREE.SRGBColorSpace; T[n] = t;
  })]);
  const mat = mirrored(std(0xffffff, 1, 1, { map: T.color, normalMap: T.normal, normalScale: new THREE.Vector2(1, -1), roughnessMap: T.metal, metalnessMap: T.metal, envMapIntensity: 1.1 }));
  const o = new THREE.Group(), m = g.scene.getObjectByName('Shield'); o.name = 'HeroShield'; m.material = mat; m.castShadow = m.receiveShadow = true; o.add(m);
  o.userData.grip = m.userData.grip; return o;
}
const hasShield = () => !!hero.shield && hero.shield.visible;
const shieldMove = { t: 1, arm: false, pos: new V3(), rot: new THREE.Quaternion() }, shieldArm = { on: false, sh: new THREE.Quaternion(), el: new THREE.Quaternion() };
// Moves the shield between his back and his arm; with `ease` it glides there, as the sword does.
function setShieldOnArm(onArm, ease = false) {
  const o = hero.shield, w = shieldMove; if (!o) return;
  const parent = onArm ? hero.j.lEl : hero.j.spine;
  if (ease) { hero.root.updateMatrixWorld(true); swordM.copy(parent.matrixWorld).invert().multiply(o.matrixWorld).decompose(w.pos, w.rot, swordS); }
  parent.add(o); w.arm = onArm; w.t = ease ? 0 : 1; easeShield(0);
}
const shieldOut = new V3();
function easeShield(dt) {
  const w = shieldMove, o = hero.shield, home = w.arm ? SHIELD.arm : SHIELD.back; if (!o) return;
  w.t = Math.min(1, w.t + dt / 0.3); const e = w.t * w.t * (3 - 2 * w.t);
  o.position.lerpVectors(w.pos, home.at, e); o.quaternion.slerpQuaternions(w.rot, home.turn, e);
  if (w.t < 1) { // round his shoulder, not through him
    o.updateWorldMatrix(true, false); const a = Math.sin(Math.PI * e) * 0.3, y = hero.root.rotation.y;
    shieldOut.set(Math.cos(y), 0, -Math.sin(y)).multiplyScalar(a).applyQuaternion(o.parent.getWorldQuaternion(new THREE.Quaternion()).invert()); o.position.add(shieldOut);
  }
}
// Sets the left arm so that the shield faces where `h` says, whatever the chest is doing. The elbow only bends: what is left
// over of the turn goes into the forearm. Runs after applyHero, and eases in and out of its poses.
const shA = new V3(), shB = new V3(), shC = new V3(), shD = new V3(), shM = new THREE.Matrix4(), shQ = new THREE.Quaternion(), shS = new THREE.Quaternion(), shE = new THREE.Quaternion(), shInv = new THREE.Quaternion();
SHIELD.arm.inv = SHIELD.arm.turn.clone().invert();
function holdShield(h, k, dt) {
  const { lSh, lEl, spine, hips } = hero.j, a = shieldArm;
  if (!h) { a.on = false; return; }
  if (!a.on) { a.on = true; a.sh.copy(lSh.quaternion); a.el.copy(lEl.quaternion); }
  // the shield's own axes in his frame: front, then along the forearm to the elbow, then up; from them the forearm's turn
  shA.set(Math.sin(h.out) * Math.cos(h.lean), Math.sin(h.lean), Math.cos(h.out) * Math.cos(h.lean)); shB.set(Math.cos(h.out), 0, -Math.sin(h.out)); shC.crossVectors(shA, shB);
  shE.setFromRotationMatrix(shM.makeBasis(shB, shC, shA)).multiply(SHIELD.arm.inv);
  // the upper arm points at the elbow, turned so that the elbow bends like a hinge towards the fist
  shC.copy(h.elbow).negate(); shD.copy(shB).negate().addScaledVector(h.elbow, shB.dot(h.elbow)).normalize(); shA.crossVectors(shC, shD);
  shS.setFromRotationMatrix(shM.makeBasis(shA, shC, shD));
  shInv.copy(hips.quaternion).multiply(spine.quaternion).invert();
  const e = 1 - Math.exp(-k * dt);
  a.el.slerp(shQ.copy(shS).invert().multiply(shE), e); a.sh.slerp(shS.premultiply(shInv), e);
  lSh.quaternion.copy(a.sh); lEl.quaternion.copy(a.el);
}

const P = {
  char: 'swordsman',
  pos: new V3(0, 0, 7), yaw: Math.PI, vel: new V3(), hp: 100, maxHp: 100, st: 100, maxSt: 100,
  drawn: false, state: 'idle', t: 0, step: 0, swing: null, swingType: '', times: null, queued: false, failed: false,
  hitSet: new Set(), iframes: 0, stunDur: 0, gait: 0, lastSg: 1, stDelay: 0, swapDone: false, swungSound: false, dodgeDir: new V3(),
  combo: 0, comboT: 0, sheathing: false, ghostHp: 100, gaitW: 0, bank: 0, prevYaw: Math.PI, visYaw: 0, seg: -1, swingId: 0, hurtBack: false, jy: 0, vy: 0, jumpVel: new V3(),
};
// Squash and stretch: a damped spring on the height, for the hero and every bird. A blow or a landing squashes them at once
// (and hit stop holds that frame), then they spring back past their height and settle. `sq` > 0 is squashed; the width
// makes up for it.
const SQ_MAX = 0.24;
const squash = (o, v) => { o.sq = clamp((o.sq || 0) + v, -SQ_MAX, SQ_MAX); o.sqV = 0; };
function springSquash(o, dt) {
  o.sq ||= 0; o.sqV ||= 0; // in short steps, so a slow frame can't blow it up
  for (let left = dt; left > 0; left -= 0.012) { const h = Math.min(left, 0.012); o.sqV += (-o.sq * 330 - o.sqV * 15) * h; o.sq += o.sqV * h; }
}
// He goes over onto his back, `T` seconds from P.t = 0. True on the step he hits the ground.
const DIE_T = 0.55; // how long that takes when he is killed
function fallBack(T, push, dt) {
  const f = toppled(P.t, T, push), hit = P.t >= T && P.t - dt < T;
  hero.root.rotation.x = -1.45 * f;
  hero.root.position.y = groundH(P.pos.x, P.pos.z) + P.jy + 0.12 * f;
  if (hit) { dust(P.pos, 18, 0.9, 1.5); shake = Math.max(shake, 0.25); Marks.scuff(P.pos.x, P.pos.z, P.yaw, 1.5); }
  return hit;
}
// knocked down or getting up: no control, no turning
const isDown = () => P.state === 'dead' || P.state === 'down' || P.state === 'getup';

// ============================================================ the Thornbeak (original creature)
const PALETTES = [
  { plume: 0x3c4048, rust: 0x7a3d22, belly: 0x8a6a4a, name: 'THORNBEAK' },
  { plume: 0x5a5146, rust: 0xa0742e, belly: 0xa08868, name: 'ASHEN THORNBEAK' },
  { plume: 0x1d1a1c, rust: 0x8e1c18, belly: 0x5a3a30, name: 'BLOODCREST THORNBEAK' },
];
// glossy, oily plumage with a cold blue sheen; lacquered beak, thorns and talons
// ---- the stand-in Thornbeak's surfaces: procedural detail textures, projected from three sides like the hero's (no UVs)
// feathers: overlapping vanes in staggered rows, each with a central shaft and fine barbs angled off it
const featherTex = detailTex((x, s) => {
  x.fillStyle = 'rgb(96,96,96)'; x.fillRect(0, 0, s, s);
  const rows = 7, cols = 6, fh = s / rows * 1.9, fw = s / cols * 0.62;
  for (let r = rows; r >= -1; r--) for (let c = 0; c < cols; c++) {
    const cx = (c + (r % 2) * 0.5) / cols * s + rand(-4, 4), cy = r / rows * s + rand(-3, 3), v = rand(120, 160) | 0, a = rand(-0.12, 0.12);
    wrapDraw(x, s, (ox, oy) => {
      x.save(); x.translate(cx + ox, cy + oy); x.rotate(a);
      x.fillStyle = 'rgba(40,40,40,.5)'; x.beginPath(); x.ellipse(0, fh * 0.42, fw * 0.55, fh * 0.52, 0, 0, 7); x.fill();   // the shadow it casts on the one below
      x.fillStyle = `rgb(${v},${v},${v})`; x.beginPath(); x.ellipse(0, fh * 0.38, fw * 0.5, fh * 0.5, 0, 0, 7); x.fill();
      for (let k = 0; k < 16; k++) { const y = fh * (0.02 + k / 16 * 0.78); for (const sd of [-1, 1]) { // barbs
        x.strokeStyle = `rgba(${Math.random() < 0.5 ? '50,50,50' : '200,200,200'},.35)`; x.lineWidth = 0.9;
        x.beginPath(); x.moveTo(0, y); x.lineTo(sd * fw * 0.46, y + fh * 0.12); x.stroke(); } }
      x.strokeStyle = 'rgba(205,205,205,.7)'; x.lineWidth = 1.4; x.beginPath(); x.moveTo(0, -fh * 0.08); x.lineTo(0, fh * 0.82); x.stroke(); // the shaft
      x.restore();
    });
  }
});
// beak, thorns and talons: keratin in layers, growth streaks running its length, darker mottling
const beakTex = detailTex((x, s) => {
  x.fillStyle = 'rgb(128,128,128)'; x.fillRect(0, 0, s, s);
  for (let i = 0; i < 160; i++) { const px = rand(0, s), v = rand(90, 175) | 0, w = rand(0.6, 2.6); wrapDraw(x, s, (ox, oy) => { x.strokeStyle = `rgba(${v},${v},${v},.45)`; x.lineWidth = w; x.beginPath(); x.moveTo(px + ox, oy); x.bezierCurveTo(px + ox + rand(-4, 4), oy + s * 0.33, px + ox + rand(-4, 4), oy + s * 0.66, px + ox + rand(-3, 3), oy + s); x.stroke(); }); }
  for (let i = 0; i < 9; i++) { const py = rand(0, s); wrapDraw(x, s, (ox, oy) => { x.strokeStyle = 'rgba(60,60,60,.35)'; x.lineWidth = rand(1, 2.2); x.beginPath(); x.moveTo(ox, py + oy); x.bezierCurveTo(ox + s * 0.3, py + oy + rand(-6, 6), ox + s * 0.6, py + oy + rand(-6, 6), ox + s, py + oy); x.stroke(); }); } // growth rings
  for (let i = 0; i < 20; i++) { const px = rand(0, s), py = rand(0, s), r = rand(10, 34); wrapDraw(x, s, (ox, oy) => { const gr = x.createRadialGradient(px + ox, py + oy, 0, px + ox, py + oy, r); gr.addColorStop(0, 'rgba(70,70,70,.35)'); gr.addColorStop(1, 'rgba(70,70,70,0)'); x.fillStyle = gr; x.fillRect(px + ox - r, py + oy - r, 2 * r, 2 * r); }); }
});
// Rim light on the fighters (a Fresnel term): the edges that turn away from the viewer catch the light, more from above,
// so both stand clear of the background. The hero's is cool, the birds' a warm orange, which also tells them apart at a glance.
// The lock-on highlight strengthens it to gold on the locked bird. `fl` is the hit flash: the whole body goes hot for an instant.
const rimK = { value: 0.5 };
function rimHighlight(mat, color = 0xff7a34) {
  const hl = { value: 0 }, fl = { value: 0 }, c = { value: new THREE.Color(color) }; Object.assign(mat.userData, { hl, fl, rimC: c, extraKey: 'rim' });
  const add = mat.userData.extraCompile = sh => {
    Object.assign(sh.uniforms, { uHl: hl, uFl: fl, uRimC: c, uRimK: rimK });
    sh.fragmentShader = 'uniform float uHl, uFl, uRimK; uniform vec3 uRimC;\n' + sh.fragmentShader.replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
      { vec3 rimN = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0); float fres = 1.0 - clamp(dot(rimN, normalize(vViewPosition)), 0.0, 1.0);
        float sky = smoothstep(-0.5, 0.8, dot(rimN, (viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz));
        totalEmissiveRadiance += uRimC * uRimK * pow(fres, 3.0) * (0.15 + 0.85 * sky);
        totalEmissiveRadiance += vec3(1.0, 0.68, 0.28) * uHl * pow(fres, 4.0) * 0.5;   // locked on
        totalEmissiveRadiance += vec3(1.0, 0.5, 0.3) * uFl * (0.16 + 0.8 * fres * fres); }`);
  };
  if (!Object.hasOwn(mat, 'onBeforeCompile')) { // triplanarDetail runs extraCompile itself; plain materials need it hooked up
    mat.onBeforeCompile = sh => { add(sh); mat.userData.moreCompile?.(sh); }; mat.customProgramCacheKey = () => 'rim' + (mat.userData.moreKey || '');
  }
  return mat;
}
function beastMaterials(pal) {
  const o = {};
  const T = (m, tex, sc, bump, str, rv) => triplanarDetail(m, tex, sc, bump, str, rv);
  return {
    // matte, dusty feathers: only a faint, warm sheen at grazing angles, no lacquer
    plume: rimHighlight(T(phys(pal.plume, 0.9, 0, { ...o, sheen: 0.25, sheenColor: 0x6a6258, sheenRoughness: 0.8, envMapIntensity: 0.4 }), featherTex, 5.5, 1.3, 0.6, 0.25)),
    rust: rimHighlight(T(phys(pal.rust, 0.9, 0, { ...o, sheen: 0.2, sheenColor: 0x6a5a4a, sheenRoughness: 0.8, envMapIntensity: 0.4 }), featherTex, 6, 1.3, 0.55, 0.25)),
    belly: rimHighlight(T(std(pal.belly, 0.95, 0, { ...o, envMapIntensity: 0.4 }), featherTex, 8, 0.8, 0.35, 0.2)),   // finer, softer down
    bone: T(std(0xb8ac94, 0.7, 0, { ...o, envMapIntensity: 0.5 }), beakTex, 9, 0.9, 0.45, 0.3),
    scale: T(std(0x4a3a28, 0.75, 0, { ...o, envMapIntensity: 0.5 }), leatherTex, 7, 1.3, 0.5, 0.3),            // scaly legs
    claw: T(std(0x1a130d, 0.55, 0, { ...o, envMapIntensity: 0.6 }), beakTex, 12, 0.9, 0.5, 0.3),
    eye: std(0x221100, 0.4, 0, { emissive: 0xffa21a, emissiveIntensity: 2.4 }),
  };
}
// The model measured from its Nano Banana drawings (tools/build_thornbeak.py → models/thornbeak.glb): one skinned mesh on
// named joints, which the procedural animation drives. It was drawn standing, so each joint carries `bind`, its turn about
// X in that pose. Falls back to the primitive model if it fails to load.
let beastTemplate = null;
const BEAST_JOINTS = ['Body', 'Neck1', 'Neck2', 'Head', 'Jaw', 'Tail', 'HipL', 'KneeL', 'AnkleL', 'HipR', 'KneeR', 'AnkleR'];
// colours of each kind (in the order of PALETTES), fine normals and roughness, shared by every bird; one that fails to
// load is left out, and that surface is just plainer
async function loadBeast() {
  const N = {}, loader = new THREE.TextureLoader();
  const [glb] = await Promise.all([new GLTFLoader().loadAsync('models/thornbeak.glb'), ...['color', 'ashen', 'bloodcrest', 'normal', 'rough'].map(async n => {
    try {
      const t = await loader.loadAsync(`textures/thornbeak-${n}.jpg`); t.anisotropy = 8; t.flipY = false; N[n] = t;
      if (n !== 'normal' && n !== 'rough') t.colorSpace = THREE.SRGBColorSpace;
    } catch (e) { console.warn(`thornbeak-${n}.jpg failed to load`, e); }
  })]);
  const model = glb.scene, skin = model.getObjectByName('Skin'), bones = BEAST_JOINTS.map(n => model.getObjectByName(n));
  for (const b of bones) b.rotation.x = b.userData.bind;
  model.updateMatrixWorld(true);
  const inverses = bones.map(b => b.matrixWorld.clone().invert()), geometry = skinGeometry(skin.geometry);
  for (const b of bones) b.rotation.x = 0;
  skin.removeFromParent();
  return { model, geometry, inverses, maps: [N.color, N.ashen || N.color, N.bloodcrest || N.color], normal: N.normal, rough: N.rough };
}
const BEAST_SOLE = [new V3(0, -0.1, 0.6), new V3(0, -0.1, -0.21)]; // the underside of the middle toe's tip and the heel, from the ankle
function buildBeast(scale, pal, build = [1, 1]) {
  if (!beastTemplate) return buildBeastPrimitive(scale, pal);
  const T = beastTemplate, root = new THREE.Group(), model = T.model.clone(true); root.add(model);
  const f = n => model.getObjectByName(n);
  const M = {
    skin: rimHighlight(std(0xffffff, T.rough ? 1 : 0.85, 0, { vertexColors: true, map: T.maps[PALETTES.indexOf(pal)] || null, roughnessMap: T.rough || null, envMapIntensity: 0.45,
      ...(T.normal ? { normalMap: T.normal, normalScale: new THREE.Vector2(1.2, -1.2) } : {}) })), // glTF's texture coordinates run downward
    eye: std(0x8a4a08, 0.3, 0, { emissive: 0xff8a10, emissiveIntensity: 0.8 }),
    pupil: std(0x080503, 0.25, 0),
  };
  const skin = new THREE.SkinnedMesh(T.geometry, M.skin); skin.castShadow = skin.receiveShadow = true;
  skin.frustumCulled = false; // its bounds are those of the drawn pose
  model.add(skin); skin.bind(new THREE.Skeleton(BEAST_JOINTS.map(f), T.inverses), new THREE.Matrix4());
  f('Eyes').material = M.eye; f('Pupils').material = M.pupil;
  const r = {
    root, M, skin, body: f('Body'), n1: f('Neck1'), n2: f('Neck2'), head: f('Head'), jaw: f('Jaw'), tail: f('Tail'),
    lHip: f('HipL'), lKn: f('KneeL'), lAn: f('AnkleL'), rHip: f('HipR'), rKn: f('KneeR'), rAn: f('AnkleR'),
  };
  root.scale.set(scale * build[0], scale * build[1], scale * build[0]);
  r.flashMats = [M.skin]; r.glow = 0.8; r.flash = 0.45; r.lie = 0.44;
  r.sole = BEAST_SOLE;
  return r;
}
function buildBeastPrimitive(scale, pal) {
  const M = beastMaterials(pal);
  const root = new THREE.Group();
  const r = { root, M };
  const body = new THREE.Group(); body.position.y = 1.2; root.add(body); r.body = body;
  mesh(sphere(0.8, 18, 14), M.plume, body, [0, 0, 0], [0, 0, 0], [0.95, 0.82, 1.3]);
  mesh(sphere(0.62, 16, 12), M.belly, body, [0, -0.2, 0.2], [0, 0, 0], [0.85, 0.7, 1.05]);
  for (let i = 0; i < 34; i++) {
    const th = rand(0, Math.PI * 2), ph = rand(-0.5, 1.2);
    const out = new V3(Math.cos(ph) * Math.sin(th) * 0.95, Math.sin(ph) * 0.82, Math.cos(ph) * Math.cos(th) * 1.3);
    const m = mesh(cone(0.13, rand(0.45, 0.7), 5), i % 3 ? M.plume : M.rust, body, [out.x * 0.85, out.y * 0.85, out.z * 0.85]);
    orient(m, out.clone().normalize().multiplyScalar(0.6).add(new V3(0, 0.1, -0.9)));
  }
  for (let i = 0; i < 6; i++) { // back thorns
    const z = lerp(0.7, -0.8, i / 5), y = 0.62 + Math.sin((i / 5) * Math.PI) * 0.12;
    orient(mesh(cone(0.07, 0.42 - Math.abs(i - 2.5) * 0.04, 6), M.bone, body, [0, y, z]), new V3(0, 1, -0.6));
  }
  for (const s of [1, -1]) { // stubby wings
    const w = mesh(sphere(0.3, 10, 8), M.rust, body, [s * 0.74, 0.12, 0.05], [0, 0, s * -0.35], [0.35, 0.8, 1.6]);
    for (let k = 0; k < 3; k++) orient(mesh(cone(0.08, 0.5, 5), M.plume, w, [0, -0.25, -0.25 - k * 0.2]), new V3(0, -0.4, -1));
  }
  const tail = new THREE.Group(); tail.position.set(0, 0.2, -0.95); body.add(tail); r.tail = tail;
  for (let i = -3; i <= 3; i++) {
    const dir = new V3(i * 0.3, 0.45 - Math.abs(i) * 0.06, -1).normalize();
    const len = 1.2 - Math.abs(i) * 0.1;
    const m = mesh(cone(0.12, len, 5), i % 2 ? M.plume : M.rust, tail, dir.clone().multiplyScalar(len / 2).toArray());
    orient(m, dir);
    mesh(cone(0.05, 0.2, 4), M.bone, m, [0, len / 2 + 0.05, 0]);
  }
  // neck chain
  const neckBase = new THREE.Group(); neckBase.position.set(0, 0.35, 0.95); body.add(neckBase);
  const n1 = new THREE.Group(); neckBase.add(n1); r.n1 = n1;
  mesh(capsule(0.21, 0.4), M.plume, n1, [0, 0.24, 0]);
  for (let i = 0; i < 9; i++) { // ruff
    const a = (i / 9) * Math.PI * 2;
    orient(mesh(cone(0.09, 0.42, 5), M.rust, n1, [Math.sin(a) * 0.2, 0.1, Math.cos(a) * 0.2]), new V3(Math.sin(a), -0.3, Math.cos(a) - 0.6));
  }
  const n2 = new THREE.Group(); n2.position.y = 0.5; n1.add(n2); r.n2 = n2;
  mesh(capsule(0.16, 0.36), M.plume, n2, [0, 0.2, 0]);
  const head = new THREE.Group(); head.position.y = 0.46; n2.add(head); r.head = head;
  mesh(sphere(0.25, 14, 12), M.plume, head, [0, 0.04, 0.04], [0, 0, 0], [0.9, 0.82, 1.15]);
  mesh(cone(0.13, 0.62, 8), M.bone, head, [0, 0.0, 0.5], [Math.PI / 2, 0, 0], [1, 1, 0.72]);
  mesh(cone(0.045, 0.16, 6), M.bone, head, [0, -0.05, 0.78], [Math.PI, 0, 0]); // hooked tip
  const jaw = new THREE.Group(); jaw.position.set(0, -0.08, 0.16); head.add(jaw); r.jaw = jaw;
  mesh(cone(0.09, 0.5, 7), M.bone, jaw, [0, -0.01, 0.27], [Math.PI / 2, 0, 0], [1, 1, 0.55]);
  for (const [x, y, z, l] of [[0, 0.2, -0.05, 0.45], [0.1, 0.16, -0.08, 0.32], [-0.1, 0.16, -0.08, 0.32]]) {
    const m = mesh(cone(0.05, l, 6), M.bone, head, [x, y, z]); orient(m, new V3(x * 2, 0.55, -1));
  }
  for (const s of [1, -1]) mesh(sphere(0.042, 8, 6), M.eye, head, [s * 0.17, 0.08, 0.17]).castShadow = false;
  // legs
  function leg(s) {
    const hip = new THREE.Group(); hip.position.set(s * 0.42, -0.28, -0.05); body.add(hip);
    mesh(capsule(0.21, 0.3), M.plume, hip, [0, -0.2, 0]);
    for (let i = 0; i < 5; i++) orient(mesh(cone(0.08, 0.35, 5), i % 2 ? M.rust : M.plume, hip, [s * 0.12, -0.25 - i * 0.03, rand(-0.12, 0.12)]), new V3(s * 0.4, -1, -0.3));
    const kn = new THREE.Group(); kn.position.y = -0.45; hip.add(kn);
    mesh(capsule(0.075, 0.42), M.scale, kn, [0, -0.27, 0]);
    orient(mesh(cone(0.04, 0.18, 5), M.claw, kn, [0, -0.15, -0.07]), new V3(0, -0.2, -1));
    const an = new THREE.Group(); an.position.y = -0.55; kn.add(an);
    for (const t of [-0.5, 0, 0.5]) {
      const toe = new THREE.Group(); toe.rotation.y = t; an.add(toe);
      mesh(capsule(0.045, 0.2), M.scale, toe, [0, -0.02, 0.14], [Math.PI / 2, 0, 0]);
      mesh(cone(0.04, 0.12, 5), M.claw, toe, [0, -0.04, 0.3], [Math.PI / 2 + 0.4, 0, 0]);
    }
    mesh(capsule(0.04, 0.1), M.scale, an, [0, -0.02, -0.1], [-Math.PI / 2, 0, 0]);
    return [hip, kn, an];
  }
  [r.lHip, r.lKn, r.lAn] = leg(1);
  [r.rHip, r.rKn, r.rAn] = leg(-1);
  root.scale.setScalar(scale);
  root.traverse(o => { if (o.isMesh) { o.castShadow = true; } });
  r.flashMats = [M.plume, M.rust, M.belly];
  return r;
}

const beasts = [];
// A pack takes turns: at most two birds press the attack at once, only one of them with a charge, while the rest keep
// circling until there is room. Otherwise four birds could all strike together, which no parry or step can answer.
const PACK_ATTACKERS = 2;
const PRESSING = new Set(['approach', 'peckWind', 'peck', 'peckRec', 'lungeWind', 'lunge', 'rushWind', 'rush']);
const tmpPanV = new V3(), tmpSole = new V3();
const FALL_T = 0.55; // seconds of game time a killed bird takes to hit the ground
// How far over a falling body is, `t` seconds into a fall that takes `T`: slowly at first, then faster and faster, and it
// rocks once as it lands. `push` is how much of it a shove does, evenly from the start. 0 = upright, 1 = lying.
const toppled = (t, T, push = 0) => { const u = t / T, v = (u - 1) / 0.45; return u < 1 ? u * (push + (1 - push) * u) : v < 1 ? 1 - 0.07 * Math.sin(Math.PI * v) : 1; };
class Beast {
  constructor(level, x, delay, kind) {
    this.level = level;
    this.build(level, kind); this.rig.root.userData.occluder = true; scene.add(this.rig.root);
    this.pos = new V3(x, 0, -19.5); this.yaw = 0; this.vel = new V3();
    this.maxHp = Math.round(190 * (1 + 0.22 * (level - 1))); this.hp = this.maxHp; this.ghostHp = this.hp;
    this.dmgMul = 1 + 0.12 * (level - 1); this.aggr = Math.min(1.6, 1 + 0.1 * (level - 1));
    this.radius = 0.78 * this.s; this.state = 'wait'; this.t = -delay;
    this.cdir = Math.random() < 0.5 ? 1 : -1; this.think = 1; this.pecks = 1; this.pw = 0.38; this.hitDone = false;
    this.gait = rand(0, 6); this.lastSg = 1; this.iframes = 0; this.hitChain = 0; this.lastHit = -10;
    this.flash = 0; this.lookOff = 0; this.lookT = 0; this.seed = rand(0, 100); this.stagDur = 0.3; this.stagRoll = 0;
    this.pitch = rand(0.9, 1.1) - level * 0.012 - (this.s - 0.8) * 0.45; // the big ones call lower
    this.dead = false; this.deadT = 0; this.fell = false;
    this.lungeDir = new V3(); this.fwd = new V3(0, 0, 1);
    // how well it reads the hero's wind-ups (medieval-sim's `skill`): rare at first, a real threat by round six
    this.skill = Math.min(0.45, 0.04 + 0.07 * (level - 1)); this.reacted = -1;
    this.rig.root.position.copy(this.pos);
  }
  // its name, size and model
  build(level, kind) {
    const ki = kind ?? Math.min(PALETTES.length - 1, Math.floor((level - 1) / 2)), pal = PALETTES[ki];
    this.name = pal.name;
    // each kind has its own size and build: the plain Thornbeak is chest-high to the hero, the Ashen one stands as tall
    // as his shoulder and is long-legged and lean, the Bloodcrest is a head taller than him and heavy-set. Within a
    // kind they grow a little with the round, and no two birds in a pack are quite the same size.
    const SIZE = [0.8, 1.0, 1.2], BUILD = [[1, 1], [0.94, 1.08], [1.1, 0.97]]; // [width & length, height]
    this.s = SIZE[ki] * (1 + Math.min(level, 9) * 0.008) * rand(0.96, 1.04);
    this.rig = buildBeast(this.s, pal, BUILD[ki]);
    this.pal = pal;
  }
  // the foot that has just come down leaves its print
  track() { const e = lowFoot(this.rig.lAn, this.rig.rAn).matrixWorld.elements; Marks.claw(e[12] + Math.sin(this.yaw) * 0.2 * this.s, e[14] + Math.cos(this.yaw) * 0.2 * this.s, this.yaw, this.s); }
  setState(s) { this.state = s; this.t = 0; this.hitDone = false; }
  forward() { return this.fwd.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)); }
  takeHit(dmg, dir, heavy, flank = false) {
    if (this.dead) return;
    this.hp -= dmg; this.flash = 0.12;
    const hp = this.pos.clone().add(new V3(0, this.mid ?? 1.25 * this.s, 0)).addScaledVector(dir, this.mid ? -0.6 * this.radius : -0.5 * this.s);
    popText(hp, String(dmg), heavy ? 'crit' : '');
    this.bleed(hp, dir, heavy);
    const kill = this.hp <= 0, power = kill ? 1.7 : heavy ? 1.3 : flank ? 1 : 0.6; // the weight of the blow drives everything below
    hitStop = Math.max(hitStop, kill ? 0.17 : heavy ? 0.14 : flank ? 0.1 : 0.07); shake = Math.max(shake, heavy || kill ? 0.55 : 0.3); SFX.hit(heavy);
    impact(hp, dir, power); squash(this, 0.08 + 0.08 * power); this.hitDir = dir.clone(); cameraPunch(dir, power);
    if (heavy || kill) Marks.scuff(this.pos.x + dir.x * 0.6, this.pos.z + dir.z * 0.6, Math.atan2(dir.x, dir.z), 1.2 * this.s);
    if (this.hp <= 0) { this.die(dir); return; }
    this.hitChain = time - this.lastHit < 1.7 ? this.hitChain + 1 : 1; this.lastHit = time;
    if (this.state === 'lunge' && !heavy && !flank) return; // hyper-armour mid-charge, except against a cut from behind
    if (this.hitChain >= 3 && !heavy && !flank && Math.random() < 0.5 * this.aggr) { // breaks the combo with a leap back
      this.setState('hop'); this.iframes = 0.4; this.vel.copy(dir).multiplyScalar(7.5); this.cry('dodge');
      dust(this.pos, 8, 0.6, 1.4); return;
    }
    this.setState('stagger'); this.stagDur = heavy ? 0.6 : flank ? 0.5 : 0.34; this.stagRoll = rand(-0.25, 0.25);
    this.vel.addScaledVector(dir, heavy ? 5.5 : 2.6);
    if (Math.random() < 0.55) this.cry('hurt');
  }
  // what a wound throws up, and its voice: 'hurt', 'dodge' or 'die' (each kind of enemy has its own)
  bleed(at, dir, heavy) { bloodBurst(at, dir, heavy ? 34 : 20); feathers(at, heavy ? 6 : 3, [this.pal.plume >> 16 & 255, this.pal.plume >> 8 & 255, this.pal.plume & 255].map(v => v / 255 * 0.6)); }
  cry(why) { if (why === 'die') SFX.screech(this.pitch * 0.8, this.pan()); else SFX.squawk(this.pitch * (why === 'dodge' ? 1.1 : 1), this.pan()); }
  onBlocked(heavy) {
    if (heavy) { this.setState('lungeRec'); this.vel.multiplyScalar(-0.3); }
    else { this.setState('stagger'); this.stagDur = 0.42; this.stagRoll = rand(-0.2, 0.2); this.vel.copy(this.forward()).multiplyScalar(-2.5); }
  }
  die(dir) {
    this.dead = true; this.hp = 0; this.setState('dead'); this.vel.copy(dir).multiplyScalar(4);
    this.dieRoll = Math.random() < 0.5 ? 1.4 : -1.4;
    this.cry('die'); slowMo = 0.9;
    onBeastDeath();
  }
  decide(dist) {
    let pressing = 0, charging = false;
    for (const e of beasts) if (e !== this && !e.dead && PRESSING.has(e.state)) { pressing++; charging ||= e.state === 'lungeWind' || e.state === 'lunge'; }
    if (pressing >= PACK_ATTACKERS + net.extra) { this.think = this.t + rand(0.25, 0.7); return; } // not its turn: circle on
    const r = Math.random();
    if (dist > 4.2 && !charging && r < 0.42 * this.aggr) { this.setState('lungeWind'); SFX.screech(this.pitch, this.pan()); }
    else this.setState('approach');
  }
  // stereo position of this bird's calls: where it is to the left / right of the camera's view, kept off the hard edges
  pan() {
    camera.getWorldDirection(tmpPanV); const rx = -tmpPanV.z, rz = tmpPanV.x, l = Math.hypot(rx, rz) || 1;
    const cp = camWorldPos(tmpV);
    const dx = this.pos.x - cp.x, dz = this.pos.z - cp.z, d = Math.hypot(dx, dz) || 1;
    return clamp((dx * rx + dz * rz) / (l * d), -1, 1) * 0.75;
  }
  startPeck(n, wind = 0.38) { this.pecks = n; this.pw = wind / Math.sqrt(this.aggr); this.setState('peckWind'); }
  update(dt) {
    this.t += dt; this.iframes = Math.max(0, this.iframes - dt); this.flash = Math.max(0, this.flash - dt);
    const toP = tmpV.set(P.pos.x - this.pos.x, 0, P.pos.z - this.pos.z);
    const dist = toP.length(); const yawP = Math.atan2(toP.x, toP.z);
    const dirP = dist > 0.001 ? toP.clone().divideScalar(dist) : new V3(0, 0, 1);
    const pDead = P.state === 'dead';
    const want = new V3(); let face = yawP, faceK = 6, velK = 6;
    const fwd = this.forward().clone();
    const facingErr = Math.abs(angWrap(yawP - this.yaw));
    // reading the hero (after medieval-sim's fight()): every swing aimed at it gets one roll against its skill, made
    // during the wind-up; on a success it springs aside and back, often pecking straight back in as it lands
    if ((this.state === 'circle' || this.state === 'approach') && P.state === 'attack' && P.t < P.times.w && this.reacted !== P.swingId && dist < 3.4) {
      this.reacted = P.swingId;
      if (Math.abs(angWrap(yawTo(P.pos, this.pos) - P.yaw)) < 0.9 && Math.random() < this.skill) {
        const side = Math.random() < 0.5 ? 1 : -1;
        this.setState('hop'); this.iframes = 0.3;
        this.vel.set(-dirP.z * side, 0, dirP.x * side).multiplyScalar(4.5).addScaledVector(dirP, -5);
        SFX.squawk(this.pitch * 1.15, this.pan()); dust(this.pos, 6, 0.5, 1.1);
      }
    }
    switch (this.state) {
      case 'wait': want.set(0, 0, 0); face = 0; if (this.t > 0) { this.setState('enter'); } break;
      case 'enter': want.copy(fwd).multiplyScalar(3.8); face = this.pos.z < -16 ? 0 : yawP;
        if (this.pos.z > -13.5 || this.t > 3) { this.setState('circle'); this.think = rand(0.6, 1.4); SFX.screech(this.pitch, this.pan()); } break;
      case 'circle': {
        const tang = new V3(-dirP.z, 0, dirP.x).multiplyScalar(this.cdir * 2.4);
        want.copy(dirP).multiplyScalar((dist - 5) * 1.3).add(tang);
        if (want.length() > 3.6) want.setLength(3.6);
        if (pDead) { this.setState('taunt'); break; }
        if (this.t > this.think) this.decide(dist);
        break;
      }
      case 'approach':
        want.copy(dirP).multiplyScalar(4.8 * Math.min(1.25, this.aggr));
        if (dist < 2.5 * this.s) this.startPeck(Math.random() < 0.38 * this.aggr ? 2 : 1);
        else if (this.t > 3.5 || pDead) this.setState('circle');
        break;
      case 'peckWind': faceK = 12; velK = 10;
        if (this.t >= this.pw) { this.setState('peck'); SFX.snap(this.pan()); }
        break;
      case 'peck': faceK = 2; velK = 20; want.copy(fwd).multiplyScalar(3);
        if (!this.hitDone && dist < 2.55 * this.s && facingErr < 0.65) { this.hitDone = true; hitPlayer(this, Math.round(10 * this.dmgMul * rand(0.9, 1.1)), false); }
        if (this.t >= 0.14 && this.state === 'peck') this.setState('peckRec');
        break;
      case 'peckRec': faceK = 3;
        if (this.t >= 0.42) {
          if (this.pecks > 1) { this.pecks--; this.pw = 0.2; this.setState('peckWind'); }
          else { this.setState(Math.random() < 0.5 ? 'backoff' : 'circle'); this.think = rand(0.5, 1.4) / this.aggr; this.cdir = Math.random() < 0.5 ? 1 : -1; }
        }
        break;
      case 'lungeWind': faceK = 9; want.copy(dirP).multiplyScalar(-0.6);
        if (this.t > 0.15 && Math.random() < dt * 20) dust(this.pos, 1, 0.6, 0.6);
        if (this.t >= 0.72 / Math.sqrt(this.aggr)) { this.setState('lunge'); this.lungeDir.copy(fwd); }
        break;
      case 'lunge': faceK = 1.2; velK = 25; want.copy(this.lungeDir).multiplyScalar(12.5);
        if (Math.random() < dt * 40) dust(this.pos, 1, 0.5, 1.2);
        if (!this.hitDone && dist < (this.radius + 0.9) && facingErr < 1.0) {
          this.hitDone = true;
          if (hitPlayer(this, Math.round(21 * this.dmgMul * rand(0.9, 1.1)), true) && this.state === 'lunge') { this.setState('lungeRec'); this.vel.multiplyScalar(0.25); }
        }
        if (this.state === 'lunge' && (this.t > 0.55 || this.pos.length() > ARENA_R - 0.3)) this.setState('lungeRec');
        break;
      case 'lungeRec': faceK = 1; velK = 3;
        if (this.t > 0.9) { this.setState('circle'); this.think = rand(0.8, 1.6); }
        break;
      case 'backoff': want.copy(dirP).multiplyScalar(-3.3);
        if (this.t > 0.7) { this.setState('circle'); }
        break;
      case 'stagger': faceK = 1; velK = 5;
        if (this.t >= this.stagDur) {
          if (this.hitChain >= 2 && Math.random() < 0.35 * this.aggr && dist < 3) this.startPeck(1, 0.22);
          else { this.setState('circle'); this.think = rand(0.3, 1.0); }
        }
        break;
      case 'hop': faceK = 8; velK = 3;
        if (this.t > 0.45) { if (Math.random() < 0.5 && dist < 4) this.startPeck(1, 0.26); else { this.setState('circle'); this.think = rand(0.3, 0.9); } }
        break;
      case 'taunt': {
        const tang = new V3(-dirP.z, 0, dirP.x).multiplyScalar(this.cdir * 1.2);
        want.copy(dirP).multiplyScalar((dist - 3.5) * 0.8).add(tang);
        if (Math.random() < dt * 0.4) SFX.squawk(this.pitch, this.pan());
        break;
      }
      case 'dead':
        faceK = 0; velK = 3; this.deadT += dt;
        if (!this.fell && this.deadT >= FALL_T) { // the body meets the sand, whatever slow motion or a pause did to the clock
          this.fell = true; SFX.thud(); dust(this.pos, 30, 1.2, 1.9); shake = Math.max(shake, 0.28 * this.s); addPool(...this.middle(), 1.15 * this.s);
        }
        break;
    }
    this.move(dt, want, face, faceK, velK);
    this.animate(dt, dist, yawP);
  }
  // eases towards the speed and heading it wants, and stays inside the palisade
  move(dt, want, face, faceK, velK) {
    if (this.state !== 'hop' && this.state !== 'stagger' && this.state !== 'lungeRec' && this.state !== 'dead' || velK > 4) {
      this.vel.x = damp(this.vel.x, want.x, velK, dt); this.vel.z = damp(this.vel.z, want.z, velK, dt);
    } else { this.vel.x = damp(this.vel.x, 0, velK, dt); this.vel.z = damp(this.vel.z, 0, velK, dt); }
    if (faceK > 0) this.yaw = dampAng(this.yaw, face, faceK, dt);
    this.pos.addScaledVector(this.vel, dt);
    if (this.state !== 'wait' && this.state !== 'enter') {
      const l = Math.hypot(this.pos.x, this.pos.z);
      if (l > ARENA_R - this.radius * 0.6) { const k = (ARENA_R - this.radius * 0.6) / l; this.pos.x *= k; this.pos.z *= k; }
      keepOut(this.pos, this.radius * 0.7);
    }
  }
  animate(dt, dist, yawP) {
    const R = this.rig, st = this.state, t = this.t;
    const speed = Math.hypot(this.vel.x, this.vel.z) / this.s;
    const T = { by: 1.2, bx: 0, bz: 0, n1: 0.5, n2: -0.2, hx: -0.3, hy: 0, jaw: 0.05, lh: -0.5, lk: 1.0, la: -0.5, rh: -0.5, rk: 1.0, ra: -0.5, ty: 0, tx: 0.1 };
    let k = 12;
    if (speed > 0.25 && st !== 'dead' && st !== 'hop') {
      const amp = clamp(speed / 3.5, 0, 1.35);
      this.gait += dt * (3 + speed * 1.5);
      const s = Math.sin(this.gait), c = Math.cos(this.gait);
      T.lh += s * 0.65 * amp; T.rh -= s * 0.65 * amp;
      T.lk += Math.max(0, c) * 0.85 * amp; T.rk += Math.max(0, -c) * 0.85 * amp;
      T.la -= Math.max(0, c) * 0.4 * amp; T.ra -= Math.max(0, -c) * 0.4 * amp;
      T.by += Math.abs(c) * 0.08 * amp - 0.05 * amp; T.bz = s * 0.06 * amp; T.bx = 0.12 * amp;
      T.n1 += Math.sin(this.gait * 2) * 0.12 * amp + 0.15 * amp;
      const sg = Math.sign(s); if (sg !== this.lastSg) { this.lastSg = sg; if (dist < 22) SFX.step(true); if (speed > 4) dust(this.pos, 3, 0.4); this.track(); }
    } else {
      T.by += Math.sin(time * 2.2 + this.seed) * 0.012;
      T.n1 += Math.sin(time * 1.5 + this.seed) * 0.04;
    }
    this.lookT -= dt;
    if (this.lookT <= 0) { this.lookT = rand(0.25, 0.9); this.lookOff = rand(-0.3, 0.3); }
    T.hy = clamp(angWrap(yawP - this.yaw), -0.7, 0.7) + this.lookOff;
    T.ty = Math.sin(time * 1.7 + this.seed) * 0.2;
    switch (st) {
      case 'peckWind': { const u = ease(Math.min(1, t / this.pw)); T.n1 = lerp(0.5, -0.3, u); T.n2 = lerp(-0.2, -0.55, u); T.hx = lerp(-0.3, 0.4, u); T.jaw = 0.55 * u; T.bx = -0.14 * u; T.by -= 0.06 * u; T.hy = 0; T.tx = 0.4 * u; k = 18; break; }
      case 'peck': T.n1 = 1.5; T.n2 = 0.4; T.hx = -0.7; T.jaw = 0.08; T.bx = 0.38; T.by = 1.1; T.hy = 0; k = 45; break;
      case 'peckRec': { const u = ease(Math.min(1, t / 0.42)); T.n1 = lerp(1.3, 0.5, u); T.n2 = lerp(0.3, -0.2, u); T.hx = lerp(-0.6, -0.3, u); T.bx = lerp(0.3, 0, u); T.hy *= u; k = 14; break; }
      case 'lungeWind': T.by = 0.98; T.bx = 0.32; T.n1 = 1.0; T.n2 = 0.1; T.hx = -0.6; T.jaw = 0.6 + Math.sin(t * 45) * 0.12; T.hy = 0;
        T.lh = -0.95; T.rh = -0.95; T.lk = 1.65; T.rk = 1.65; T.la = -0.8; T.ra = -0.8; T.tx = 0.6; T.ty = Math.sin(t * 32) * 0.35; k = 14; break;
      case 'lunge': T.bx = 0.42; T.n1 = 1.15; T.n2 = 0.0; T.hx = -0.7; T.jaw = 0.6; T.hy = 0; T.tx = 0.5; k = 20; break;
      case 'lungeRec': { const u = Math.min(1, t / 0.9); T.bx = lerp(0.3, 0, u); T.n1 = lerp(1.2, 0.6, u); T.jaw = 0.3 * (1 - u); break; }
      case 'stagger': T.bx = -0.32; T.bz = this.stagRoll; T.n1 = -0.2; T.n2 = -0.55; T.hx = 0.55; T.jaw = 0.6; T.hy = this.stagRoll * 2; k = 22; break;
      case 'hop': { const u = Math.min(1, t / 0.45); T.lk = 1.8; T.rk = 1.8; T.lh = -1.0; T.rh = -1.0; T.by = 1.2 + Math.sin(u * Math.PI) * 0.75; T.bx = -0.25; T.n1 = 0.1; T.jaw = 0.4; k = 18;
        if (u >= 1 && !this.landed) { this.landed = true; dust(this.pos, 14, 0.8, 1.4); squash(this, 0.16); Marks.scuff(this.pos.x, this.pos.z, Math.atan2(this.vel.x, this.vel.z), 1.1 * this.s); SFX.step(true); } break; }
      case 'taunt': T.jaw = 0.25 + Math.sin(time * 9) * 0.2; T.n1 = 0.2 + Math.sin(time * 3) * 0.2; break;
      case 'dead': T.by = 0.72; T.n1 = 1.2; T.n2 = 0.7; T.hx = 0.4; T.jaw = 0.55; T.lh = -1.4; T.rh = -1.15; T.lk = 0.3; T.rk = 0.45; T.la = 0.2; T.ra = 0.2; T.hy = 0; T.ty = 0; k = 5; break;
    }
    if (st !== 'hop') this.landed = false;
    { const L = this.lag ||= { x: 0, y: 0, vx: 0, vy: 0 }; R.tail.rotation.y -= L.y; R.tail.rotation.x -= L.x; R.n2.rotation.y += L.y * 0.25; }
    const set = (o, x, y, z) => { o.rotation.x = damp(o.rotation.x, x, k, dt); o.rotation.y = damp(o.rotation.y, y, k, dt); o.rotation.z = damp(o.rotation.z, z, k, dt); };
    R.body.position.y = damp(R.body.position.y, T.by, k, dt);
    set(R.body, T.bx, 0, T.bz);
    set(R.n1, T.n1, T.hy * 0.4, 0); set(R.n2, T.n2, T.hy * 0.3, 0); set(R.head, T.hx, T.hy * 0.4, 0);
    set(R.jaw, T.jaw, 0, 0); set(R.tail, T.tx, T.ty, 0);
    set(R.lHip, T.lh, 0, 0); set(R.lKn, T.lk, 0, 0); set(R.lAn, T.la, 0, 0);
    set(R.rHip, T.rh, 0, 0); set(R.rKn, T.rk, 0, 0); set(R.rAn, T.ra, 0, 0);
    // secondary motion: the tail trails the body's turns and rushes, and swings past when it stops (laid over the pose, so
    // it is taken off again before the pose is eased, above)
    const turn = clamp(angWrap(this.yaw - (this.yaw0 ?? this.yaw)) / Math.max(dt, 1e-3), -9, 9), rush = clamp(speed, 0, 9); this.yaw0 = this.yaw;
    const L = this.lag; if (st !== 'dead' && dt > 0) {
      const h = Math.min(dt, 0.02); L.vy += ((clamp(-turn * 0.16, -0.8, 0.8) - L.y) * 130 - L.vy * 8) * h; L.y += L.vy * h;
      L.vx += (((rush - (L.rush ?? rush)) * 0.35 + (this.flash > 0 ? -0.5 : 0) - L.x) * 130 - L.vx * 8) * h; L.x += L.vx * h; L.rush = damp(L.rush ?? rush, rush, 7, dt);
    }
    R.tail.rotation.y += L.y; R.tail.rotation.x += L.x; R.n2.rotation.y -= L.y * 0.25;
    this.settle(dt);
  }
  // where its body is over the ground: a fallen one lies beside the spot it stood on, and its shadow and blood belong under it
  middle() { if (!this.dead) return [this.pos.x, this.pos.z]; const b = this.rig.body; b.updateWorldMatrix(true, false); return [b.matrixWorld.elements[12], b.matrixWorld.elements[14]]; }
  // after the pose: squash and stretch, standing on the ground, falling when killed, hit flash, glowing eyes
  settle(dt) {
    const R = this.rig, st = this.state;
    // squash and stretch: hits and landings squash it, the charge and the peck draw it out along its line, the crouch
    // before a charge gathers it
    const S0 = R.base ||= R.root.scale.clone(); springSquash(this, dt);
    this.ln = damp(this.ln || 0, st === 'lunge' ? 0.14 : st === 'peck' ? 0.09 : st === 'lungeWind' ? -0.09 : 0, st === 'peck' ? 40 : 14, dt);
    const sq = st === 'dead' && this.deadT > FALL_T ? 0 : this.sq; if (st === 'dead') this.ln = 0;
    R.root.scale.set(S0.x * (1 + sq * 0.55 - this.ln * 0.35), S0.y * (1 - sq - this.ln * 0.35), S0.z * (1 + sq * 0.55 + this.ln));
    R.root.position.copy(this.pos); R.root.position.y = groundH(this.pos.x, this.pos.z);
    if (this.flash > 0 && this.hitDir) R.root.position.addScaledVector(this.hitDir, Math.sin(realT * 95) * 0.04 * this.flash / 0.12); // shudders while hit stop holds it
    R.root.rotation.y = this.yaw;
    // the poses turn the legs without minding where the feet end up: a peck drove them up to 20 cm into the ground. Lift
    // the bird until its lowest toe or heel stands on it (never lower it: a stride and a leap have air under them; the
    // fighters in foes.js always have a foot on the ground, unless they say they are in the air)
    if (R.sole && st !== 'dead') {
      const g0 = R.root.position.y; let low = R.plant && !this._air ? 1 : 0;
      for (const a of [R.lAn, R.rAn]) { a.updateWorldMatrix(true, false); for (const q of R.sole) low = Math.min(low, tmpSole.copy(q).applyMatrix4(a.matrixWorld).y - g0); }
      R.root.position.y -= low;
    }
    if (st === 'dead') {
      const fall = toppled(this.deadT, FALL_T); // onto its side
      if (R.crumple) { /* he folds up where he stands, in his own animate() */ } else if (R.onBack) R.root.rotation.set(-1.4 * fall, this.yaw, 0, 'YXZ'); else R.root.rotation.z = this.dieRoll * fall;
      // the fallen sink into the arena floor at the end of the breather, instead of blinking out at the next gong
      const sink = game.state === 'won' ? 1 : game.state === 'between' ? clamp(1 - game.betweenT / 1.5, 0, 1) : 0;
      R.root.position.y = groundH(this.pos.x, this.pos.z) + ((R.crumple ? 0 : R.lie || 0.55) * Math.sin(1.4 * fall) / Math.sin(1.4) - 1.6 * sink * sink) * this.s;
    }
    const f = this.flash > 0 ? this.flash / 0.12 * (R.flash || 1) : 0;
    // focus highlight (as in medieval-sim): the locked beast glows a soft, breathing gold; the one you'd lock next, fainter
    this.hlv = damp(this.hlv || 0, this.hl || 0, 10, dt);
    const h = this.hlv * (0.7 + 0.3 * Math.sin(time * 6)) * (R.rim ?? 1);
    for (const m of R.flashMats) { if (m.userData.hl) { m.userData.hl.value = h; m.userData.fl.value = f; } } // hit flash; lock-on rim
    const tele = st.endsWith('Wind') ? 1 : 0;
    R.M.eye.emissiveIntensity = damp(R.M.eye.emissiveIntensity, st === 'dead' ? 0 : (R.glow || 2.4) + tele * (R.glow ? 1.6 : 5), 10, dt);
  }
  dispose() { scene.remove(this.rig.root); this.rig.skin?.skeleton.dispose(); }
}

// ============================================================ the club ogre
// Sculpted in code, painted over by image generation from every side (tools/build_ogre.py → models/ogre.glb): one skinned
// mesh on named joints, and his club. He was painted with his arms held out, so the arm joints carry `bind`, their turn
// about Z in that pose; with every joint at 0 his arms hang straight down and the club points forward out of his fist.
let ogreTemplate = null;
const OGRE_JOINTS = ['Body', 'Chest', 'Belly', 'Head', 'Jaw', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'AnkleL', 'HipR', 'KneeR', 'AnkleR'];
const OGRE_SOLE = [new V3(0, -0.125, 0.3), new V3(0, -0.125, -0.15)];
async function loadOgre() {
  const N = {}, loader = new THREE.TextureLoader();
  const [glb] = await Promise.all([new GLTFLoader().loadAsync('models/ogre.glb'), ...['color', 'normal', 'rough'].map(async n => {
    try {
      const t = await loader.loadAsync(`textures/ogre-${n}.jpg`); t.anisotropy = 8; t.flipY = false; N[n] = t;
      if (n === 'color') t.colorSpace = THREE.SRGBColorSpace;
    } catch (e) { console.warn(`ogre-${n}.jpg failed to load`, e); }
  })]);
  const model = glb.scene, skin = model.getObjectByName('Skin'), club = model.getObjectByName('Club'), bones = OGRE_JOINTS.map(n => model.getObjectByName(n));
  for (const b of bones) b.rotation.z = b.userData.bind || 0;
  model.updateMatrixWorld(true);
  const inverses = bones.map(b => b.matrixWorld.clone().invert()), geometry = skinGeometry(skin.geometry);
  for (const b of bones) b.rotation.z = 0;
  skin.removeFromParent(); club.removeFromParent();
  return { model, geometry, club: club.geometry, grip: new V3(...model.getObjectByName('HandR').userData.grip), inverses, N };
}
// the plain stand-in, if his model fails to load: the same joints, from primitives
function ogrePrimitive() {
  const M = { skin: rimHighlight(std(0x707a5c, 0.85)), eye: std(0x6a3c08, 0.35, 0, { emissive: 0xff8a10, emissiveIntensity: 0.5 }) }, hide = std(0x4a3626, 0.95), model = new THREE.Group(), J = {};
  const at = { Body: [null, 0, 0.95, 0], Chest: ['Body', 0, 0.37, -0.05], Belly: ['Body', 0, 0.23, 0.05], Head: ['Chest', 0, 0.5, 0.15], Jaw: ['Head', 0, 0.09, 0.14], ShoulderL: ['Chest', 0.56, 0.34, 0.03], ElbowL: ['ShoulderL', 0, -0.5, 0], HandL: ['ElbowL', 0, -0.46, 0], HipL: ['Body', 0.27, -0.11, 0], KneeL: ['HipL', 0, -0.37, 0.05], AnkleL: ['KneeL', 0, -0.34, -0.07] };
  for (const n of OGRE_JOINTS) { const [p, x, y, z] = at[n.replace(/R$/, 'L')], o = J[n] = new THREE.Group(); o.name = n; o.position.set(n.endsWith('R') ? -x : x, y, z); (p ? J[n.endsWith('R') && p.endsWith('L') ? p.replace(/L$/, 'R') : p] : model).add(o); }
  mesh(sphere(0.55, 18, 14), M.skin, J.Belly, [0, -0.03, 0.14], [0, 0, 0], [1, 0.8, 0.92]); mesh(sphere(0.48, 16, 12), M.skin, J.Chest, [0, 0.18, 0], [0, 0, 0], [1.1, 0.75, 0.72]);
  mesh(sphere(0.21, 14, 12), M.skin, J.Head, [0, 0.1, 0.12]); mesh(new THREE.CylinderGeometry(0.47, 0.56, 0.42, 14, 1, true), hide, J.Body, [0, -0.27, 0]).material.side = THREE.DoubleSide;
  for (const s of [1, -1]) {
    const q = s > 0 ? 'L' : 'R'; mesh(sphere(0.03, 8, 6), M.eye, J.Head, [s * 0.08, 0.16, 0.3]);
    mesh(capsule(0.17, 0.34), M.skin, J['Shoulder' + q], [0, -0.22, 0]); mesh(capsule(0.13, 0.32), M.skin, J['Elbow' + q], [0, -0.22, 0]); mesh(sphere(0.12), M.skin, J['Hand' + q], [0, -0.1, 0]);
    mesh(capsule(0.19, 0.2), M.skin, J['Hip' + q], [0, -0.16, 0]); mesh(capsule(0.14, 0.2), hide, J['Knee' + q], [0, -0.16, 0]); mesh(sphere(0.12), M.skin, J['Ankle' + q], [0, -0.05, 0.08], [0, 0, 0], [1, 0.6, 1.8]);
  }
  const club = new THREE.Group(); club.position.set(0, -0.12, 0); J.HandR.add(club); mesh(new THREE.CylinderGeometry(0.18, 0.05, 1.7, 10), darkWood, club, [0, 0, 0.65], [Math.PI / 2, 0, 0]);
  model.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return { model, M };
}
function buildOgre(scale) {
  const T = ogreTemplate, root = new THREE.Group(), { model, M } = T ? { model: T.model.clone(true), M: null } : ogrePrimitive(); root.add(model);
  const f = n => model.getObjectByName(n), r = { root, model, M, club: null };
  if (T) {
    const paint = { map: T.N.color || null, roughnessMap: T.N.rough || null, metalnessMap: T.N.rough || null, envMapIntensity: 0.5, ...(T.N.normal ? { normalMap: T.N.normal, normalScale: new THREE.Vector2(1.1, 1.1) } : {}) };
    r.M = { skin: rimHighlight(std(0xffffff, 1, T.N.rough ? 1 : 0, paint)), eye: std(0x9a5c10, 0.2, 0, { emissive: 0xff8a10, emissiveIntensity: 0.1 }), pupil: std(0x080503, 0.25, 0) };
    const skin = r.skin = new THREE.SkinnedMesh(T.geometry, r.M.skin), club = new THREE.Mesh(T.club, r.M.skin);
    skin.castShadow = skin.receiveShadow = club.castShadow = club.receiveShadow = true; skin.frustumCulled = false;
    model.add(skin); skin.bind(new THREE.Skeleton(OGRE_JOINTS.map(f), T.inverses), new THREE.Matrix4());
    club.position.copy(T.grip); f('HandR').add(club); f('Eyes').material = r.M.eye; f('Pupils').material = r.M.pupil;
  }
  Object.assign(r, { body: f('Body'), chest: f('Chest'), belly: f('Belly'), head: f('Head'), jaw: f('Jaw'), lSh: f('ShoulderL'), lEl: f('ElbowL'), lHa: f('HandL'), rSh: f('ShoulderR'), rEl: f('ElbowR'), rHa: f('HandR'),
    lHip: f('HipL'), lKn: f('KneeL'), lAn: f('AnkleL'), rHip: f('HipR'), rKn: f('KneeR'), rAn: f('AnkleR') });
  r.tip = new THREE.Object3D(); r.tip.position.set(T ? T.grip.x : 0, T ? T.grip.y : -0.12, 1.35); r.rHa.add(r.tip); // the club's head
  root.scale.setScalar(scale); r.flashMats = [r.M.skin]; r.glow = 0.4; r.flash = 0.45; r.lie = 0.17; r.onBack = true; r.rim = 0.5; r.sole = OGRE_SOLE;
  return r;
}
// Poses: [x, y, z] turns of the joints. b = hips, c = chest, h = head, j = jaw; r* = the club arm, l* = the other.
const OGRE_POSE = {
  idle: { by: 0, b: [0.02, 0, 0], c: [0.04, 0, 0], h: [0.02, 0, 0], j: 0, rs: [-0.3, 0, -0.42], re: -1.05, rw: [0.25, 0, 0], ls: [0.05, 0, 0.4], le: -0.45 },
  // the slam: club hauled up behind his head, then brought down in front of him, where it sticks for a moment
  slamW: { by: 0.03, b: [-0.14, 0, 0], c: [-0.24, -0.15, 0], h: [0.25, 0, 0], j: 0.3, rs: [-2.55, 0, -0.12], re: -0.75, rw: [0.6, 0, 0], ls: [-1.5, 0, 0.5], le: -0.9 },
  slamS: { by: -0.12, b: [0.34, 0, 0], c: [0.42, 0.2, 0], h: [-0.45, 0, 0], j: 0.42, rs: [-1.15, 0.15, -0.02], re: -0.2, rw: [1.05, 0, 0], ls: [0.5, 0, 0.75], le: -0.6 },
  // the sweep: wound up to his right, then flat across in front of him
  sweepW: { by: -0.04, b: [0.05, -0.3, 0], c: [0.1, -0.75, 0], h: [0, 0.8, 0], j: 0.15, rs: [0, -0.35, -1.15], re: -0.25, rw: [1.15, 0, 0], ls: [-0.7, 0, 0.35], le: -1.1 },
  sweepS: { by: -0.06, b: [0.16, 0.35, 0], c: [0.18, 0.7, 0], h: [-0.1, -0.7, 0], j: 0.35, rs: [0, 1.25, -1.1], re: -0.15, rw: [1.25, 0, 0], ls: [0.4, 0, 0.9], le: -0.5 },
  // the belly charge
  rushW: { by: -0.1, b: [-0.1, 0, 0], c: [-0.28, 0, 0], h: [-0.1, 0, 0], j: 0.5, rs: [0.5, 0, -0.7], re: -0.9, rw: [0.3, 0, 0], ls: [0.5, 0, 0.8], le: -0.9 },
  rush: { by: -0.06, b: [0.3, 0, 0], c: [-0.06, 0, 0], h: [-0.25, 0, 0], j: 0.45, rs: [0.75, 0, -0.75], re: -0.7, rw: [0.5, 0, 0], ls: [0.7, 0, 0.85], le: -0.8 },
  hurt: { by: -0.05, b: [-0.16, 0, 0], c: [-0.3, 0.25, 0], h: [-0.3, 0.2, 0], j: 0.5, rs: [0.15, 0, -0.75], re: -0.7, rw: [0.5, 0, 0], ls: [-0.9, 0, 0.35], le: -1.5 },
  taunt: { by: 0, b: [-0.06, 0, 0], c: [-0.18, 0, 0], h: [-0.2, 0, 0], j: 0.4, rs: [-2.5, 0, -0.5], re: -0.5, rw: [0.6, 0, 0], ls: [-0.5, 0, 0.9], le: -1.4 },
  dead: { by: 0, b: [0, 0, 0], c: [-0.1, 0, 0], h: [-0.55, 0.4, 0], j: 0.4, rs: [0.1, 0, -1.25], re: -0.1, rw: [1.45, 0, 0], ls: [0.1, 0, 1.1], le: -0.3 },
};
const sagQ = new THREE.Quaternion();
const SLAM = { wind: 1.0, fall: 0.2, rec: 1.25, reach: 1.8, blast: 1.75 }, SWEEP = { wind: 0.72, swing: 0.34, rec: 0.75, reach: 2.45 }, RUSH = { wind: 0.85, dur: 1.6, speed: 8.2 };
// The ground under the club's head, for everyone in the arena: it cracks, a ring of dust runs out, and your own view shakes.
const slamGround = net.share('ogreSlam', (x, z, yaw) => {
  const y = groundH(x, z); Marks.scuff(x, z, yaw, 2.1); Marks.scuff(x, z, yaw + 1.6, 1.7);
  for (let i = 0; i < 26; i++) { const a = i / 26 * Math.PI * 2; fxDust.emit(tmpV.set(x + Math.cos(a) * 0.5, y + 0.1, z + Math.sin(a) * 0.5), tmpV2.set(Math.cos(a) * 5.5, 0.5, Math.sin(a) * 5.5), [0.42, 0.35, 0.26], 0.55, 0.8, 0.1, 3.2, 0.9, 0.4); }
  shake = Math.max(shake, 0.75 * clamp(1.5 - fromView(x, z) / 9, 0.25, 1));
});
// how far that is from whoever looks at this screen (P may stand for another player while an enemy moves)
const fromView = (x, z) => { const c = camWorldPos(tmpV2); return Math.max(0, Math.hypot(c.x - x, c.z - z) - (xrActive ? 0 : 4)); };
// Big, fat and slow. He has names for his strikes the rest of the game knows from the birds: 'peck' is the sweep (a light
// blow, cheap to parry), 'lunge' the slam and 'rush' the belly charge (heavy ones, they knock the hero down). He shrugs
// off light cuts until enough of them land close together, turns slowly, so he can be circled, and his club sticks in the
// ground after a slam: that is when to hit him.
class Ogre extends Beast {
  constructor(level = 1, x = 0, delay = 0) {
    super(level, x, delay);
    this.maxHp = Math.round(430 * (1 + 0.16 * (level - 1))); this.hp = this.ghostHp = this.maxHp;
    this.radius = 0.66 * this.s; this.poise = 0; this.pitch = rand(0.92, 1.05); this.struck = false; this.jig = 0; this.jigV = 0; this.sag = [0, 0]; this.sagV = [0, 0]; this.was = '';
  }
  build() { this.name = 'CLUB OGRE'; this.pal = PALETTES[0]; this.s = 1.36 * rand(0.98, 1.03); this.rig = buildOgre(this.s); }
  track() { const e = lowFoot(this.rig.lAn, this.rig.rAn).matrixWorld.elements; Marks.scuff(e[12], e[14], this.yaw, 0.5 * this.s); }
  takeHit(dmg, dir, heavy, flank = false) {
    if (this.dead) return;
    const open = this.state === 'lungeRec' && this.struck; if (open) dmg = Math.round(dmg * 1.25); // while his club is stuck
    this.hp -= dmg; this.flash = 0.12; this.hitDir = dir.clone();
    const hp = this.pos.clone().add(new V3(0, 1.05 * this.s, 0)).addScaledVector(dir, -0.55 * this.s), kill = this.hp <= 0, power = kill ? 1.8 : heavy ? 1.2 : flank ? 0.9 : 0.55;
    popText(hp, String(dmg), heavy || open ? 'crit' : ''); bloodBurst(hp, dir, heavy ? 34 : 20);
    hitStop = Math.max(hitStop, kill ? 0.19 : heavy ? 0.13 : 0.07); shake = Math.max(shake, heavy || kill ? 0.5 : 0.25); SFX.hit(heavy);
    impact(hp, dir, power); squash(this, 0.04 + 0.05 * power); this.jigV += 5 + 4 * power; cameraPunch(dir, power);
    if (kill) { this.die(dir); return; }
    this.poise = (time - this.lastHit < 2.6 ? this.poise : 0) + dmg * (flank ? 1.6 : 1); this.lastHit = time;
    if (Math.random() < 0.5) SFX.grunt(this.pitch);
    const busy = this.state === 'lunge' || this.state === 'rush' || this.state === 'peck'; // mid-blow nothing stops him
    if (!busy && (heavy || this.poise > 78)) {
      this.poise = 0; this.setState('stagger'); this.stagDur = heavy ? 0.85 : 0.65; this.vel.addScaledVector(dir, heavy ? 2.6 : 1.6); SFX.roar(this.pitch * 1.15, 0.55);
    }
  }
  onBlocked(heavy) {
    if (heavy) { this.vel.multiplyScalar(-0.25); if (this.state === 'rush') this.setState('lungeRec'); } // a parried slam still lands beside the hero
    else { this.setState('stagger'); this.stagDur = 0.6; this.vel.copy(this.forward()).multiplyScalar(-1.6); }
  }
  die(dir) { this.dead = true; this.hp = 0; this.setState('dead'); this.vel.copy(dir).multiplyScalar(1.5); SFX.roar(this.pitch * 0.8, 1.5); slowMo = 1.1; onBeastDeath(); }
  decide(dist) {
    for (const e of beasts) if (e !== this && !e.dead && (e.state === 'lunge' || e.state === 'lungeWind')) { this.think = this.t + rand(0.3, 0.6); return; }
    if (dist > 5 && dist < 12.5 && Math.random() < 0.5 * this.aggr) { this.setState('rushWind'); SFX.roar(this.pitch, 0.85); } else this.setState('approach');
  }
  strike(slam) { this.struck = false; this.setState(slam ? 'lungeWind' : 'peckWind'); this.pw = (slam ? SLAM.wind : SWEEP.wind) / Math.sqrt(this.aggr); SFX.grunt(this.pitch * 0.9); }
  // where the club's head comes down
  slamPoint(out) { return out.copy(this.forward()).multiplyScalar(SLAM.reach * this.s).add(this.pos); }
  slam() {
    const p = this.slamPoint(new V3()); p.y = groundH(p.x, p.z); this.struck = true;
    SFX.slam(); dust(p, 26, 1.1, 2.2); slamGround(p.x, p.z, this.yaw);
    eachPlayer(() => { if (Math.hypot(P.pos.x - p.x, P.pos.z - p.z) < SLAM.blast + 0.25 && P.jy < 0.45) hitPlayer(this, Math.round(26 * this.dmgMul * rand(0.92, 1.08)), true); }); // a well-timed jump clears it
  }
  update(dt) {
    this.t += dt; this.iframes = Math.max(0, this.iframes - dt); this.flash = Math.max(0, this.flash - dt);
    const dx = P.pos.x - this.pos.x, dz = P.pos.z - this.pos.z, dist = Math.hypot(dx, dz), yawP = Math.atan2(dx, dz), dirP = new V3(dx, 0, dz).divideScalar(Math.max(dist, 1e-3));
    const want = new V3(), fwd = this.forward().clone(), err = Math.abs(angWrap(yawP - this.yaw)), pDead = P.state === 'dead', gap = dist - this.radius;
    let face = yawP, faceK = 2.6, velK = 5;
    switch (this.state) {
      case 'wait': face = 0; if (this.t > 0) this.setState('enter'); break;
      case 'enter': want.copy(fwd).multiplyScalar(2.9); face = this.pos.z < -16 ? 0 : yawP;
        if (this.pos.z > -12.8 || this.t > 4) { this.setState('taunt'); SFX.roar(this.pitch, 1.3); } break;
      case 'taunt': // beats his chest: when he comes in, and over a fallen hero
        if (this.t > 1.5 && !pDead) { this.setState('circle'); this.think = rand(0.3, 0.8); }
        else if (pDead && this.t > 3.5) { this.t = 0; SFX.roar(this.pitch, 1.2); } break;
      case 'circle':
        want.copy(dirP).multiplyScalar(clamp((dist - 4.6) * 1.1, -1.6, 2)).add(new V3(-dirP.z, 0, dirP.x).multiplyScalar(this.cdir * 1.1));
        if (pDead) { this.setState('taunt'); SFX.roar(this.pitch, 1.2); break; }
        if (this.t > this.think) this.decide(dist); break;
      case 'approach':
        want.copy(dirP).multiplyScalar(3.1 * Math.min(1.25, this.aggr));
        if (gap < 1.55 && err < 0.9) this.strike(Math.random() < 0.5); // close: either
        else if (gap < 2.1 && err < 0.35 && Math.random() < dt * 4) this.strike(true);
        else if (this.t > 4.5 || pDead) { this.setState('circle'); this.think = rand(0.3, 0.8); } break;
      case 'peckWind': faceK = 3.2; velK = 8; want.copy(fwd).multiplyScalar(gap > 1.3 ? 1.4 : 0);
        if (this.t >= this.pw) { this.setState('peck'); SFX.sweep(); } break;
      case 'peck': faceK = 0.5; velK = 10; want.copy(fwd).multiplyScalar(1.5);
        if (!this.hitDone && this.t > SWEEP.swing * 0.35) eachPlayer(() => { // whoever stands in front of him
          const x = P.pos.x - this.pos.x, z = P.pos.z - this.pos.z; if (P.state === 'dead' || Math.hypot(x, z) > SWEEP.reach * this.s || Math.abs(angWrap(Math.atan2(x, z) - this.yaw)) > 1.35) return;
          this.hitDone = true; hitPlayer(this, Math.round(16 * this.dmgMul * rand(0.9, 1.1)), false);
        });
        if (this.state === 'peck' && this.t >= SWEEP.swing) this.setState('peckRec'); break;
      case 'peckRec': faceK = 1;
        if (this.t >= SWEEP.rec) { if (gap < 2 && Math.random() < 0.3 * this.aggr) this.strike(true); else { this.setState('circle'); this.think = rand(0.5, 1.3) / this.aggr; this.cdir = Math.random() < 0.5 ? 1 : -1; } } break;
      case 'lungeWind': faceK = this.t < this.pw * 0.75 ? 3.4 : 0.4; velK = 8; want.copy(fwd).multiplyScalar(gap > 1.4 && this.t < this.pw * 0.7 ? 1.6 : 0); // the last quarter he no longer follows: step aside then
        if (this.t >= this.pw) { this.setState('lunge'); SFX.sweep(); } break;
      case 'lunge': faceK = 0; velK = 12;
        if (!this.struck && this.t >= SLAM.fall) { this.slam(); if (this.state === 'lunge') this.setState('lungeRec'); } break;
      case 'lungeRec': faceK = this.t > SLAM.rec * 0.6 ? 1 : 0; velK = 5;
        if (this.t > SLAM.rec) { this.struck = false; this.setState('circle'); this.think = rand(0.4, 1.1); } break;
      case 'rushWind': faceK = 4.5; velK = 8; want.copy(dirP).multiplyScalar(-0.5);
        if (Math.random() < dt * 12) dust(this.pos, 1, 0.6, 0.6);
        if (this.t >= RUSH.wind) { this.setState('rush'); this.lungeDir.copy(fwd); } break;
      case 'rush': faceK = 0.7; velK = 9; want.copy(fwd).multiplyScalar(RUSH.speed);
        if (Math.random() < dt * 40) dust(this.pos, 1, 0.6, 1.3);
        if (!this.hitDone && gap < 0.95 && err < 1.1) { this.hitDone = true; this.jigV += 12; if (hitPlayer(this, Math.round(20 * this.dmgMul * rand(0.9, 1.1)), true) && this.state === 'rush') { this.setState('lungeRec'); this.t = 0.4; } }
        if (this.state === 'rush' && (this.t > RUSH.dur || this.pos.length() > ARENA_R - 0.6)) { if (this.pos.length() > ARENA_R - 0.6) { shake = Math.max(shake, 0.4); SFX.thud(); squash(this, 0.14); this.jigV += 10; } this.setState('lungeRec'); } break;
      case 'stagger': faceK = 0.6; velK = 4;
        if (this.t >= this.stagDur) { if (gap < 1.7 && Math.random() < 0.5 * this.aggr) this.strike(false); else { this.setState('circle'); this.think = rand(0.2, 0.7); } } break;
      case 'dead': faceK = 0; velK = 3; this.deadT += dt;
        if (!this.fell && this.deadT >= FALL_T) { this.fell = true; SFX.slam(); dust(this.pos, 46, 1.7, 2.4); shake = Math.max(shake, 0.7); this.jigV += 14; addPool(...this.middle(), 1.5 * this.s); } break;
    }
    const y0 = this.yaw; this.move(dt, want, face, faceK, velK);
    if (faceK > 0) { const most = (this.state === 'rushWind' ? 2.6 : 1.9) * dt; this.yaw = y0 + clamp(angWrap(this.yaw - y0), -most, most); } // a body like that takes its time to come round
    this.animate(dt, dist, yawP);
  }
  animate(dt, dist, yawP) {
    const R = this.rig, st = this.state, t = this.t, O = OGRE_POSE, speed = Math.hypot(this.vel.x, this.vel.z) / this.s;
    if (st !== this.was) { if (st === 'lungeRec' && this.struck) this.jigV += 9; this.was = st; }
    const near = fromView(this.pos.x, this.pos.z); let A = O.idle, B = O.idle, u = 0, k = 9;
    switch (st) {
      case 'peckWind': B = O.sweepW; u = ease(Math.min(1, t / (this.pw * 0.8))); k = 12; break;
      case 'peck': A = O.sweepW; B = O.sweepS; u = ease(Math.min(1, t / SWEEP.swing)); k = 40; break;
      case 'peckRec': A = O.sweepS; u = ease(clamp((t - 0.2) / (SWEEP.rec - 0.2), 0, 1)); k = 10; break;
      case 'lungeWind': B = O.slamW; u = ease(Math.min(1, t / (this.pw * 0.75))); k = 12; break;
      case 'lunge': A = O.slamW; B = O.slamS; u = Math.min(1, t / SLAM.fall) ** 2; k = 60; break;
      case 'lungeRec': A = this.struck ? O.slamS : O.rush; u = ease(clamp((t - 0.7) / (SLAM.rec - 0.7), 0, 1)); k = this.struck ? 30 : 8; break;
      case 'rushWind': B = O.rushW; u = Math.min(1, t / 0.4); k = 10; break;
      case 'rush': A = B = O.rush; k = 12; break;
      case 'stagger': A = O.hurt; u = ease(clamp(t / this.stagDur * 1.6 - 0.6, 0, 1)); k = 16; break;
      case 'taunt': B = O.taunt; u = clamp(Math.min(t * 3, (1.6 - t) * 4), 0, 1); k = 8; break;
      case 'dead': A = B = O.dead; k = 6; break;
    }
    // easing first brings the swinging parts (legs, breath, step) in on top of the pose
    const mix = (a, b) => a + (b - a) * u, m3 = (n, i) => mix(A[n][i], B[n][i]), alive = st !== 'dead';
    let by = mix(A.by, B.by), bx = m3('b', 0), bz = 0, lh = 0, rh = 0, lk = 0.06, rk = 0.06, swing = 0, cz = 0;
    if (speed > 0.15 && alive && st !== 'stagger') {
      const amp = clamp(speed / 2.4, 0, 1.25); this.gait += dt * (2.2 + speed * 1.75); const s = Math.sin(this.gait), c = Math.cos(this.gait);
      lh = s * 0.55 * amp; rh = -s * 0.55 * amp; lk += Math.max(0, c) * 0.9 * amp; rk += Math.max(0, -c) * 0.9 * amp; // a waddle: the weight goes over each foot in turn
      by += Math.abs(c) * 0.05 * amp - 0.03 * amp; bz = c * 0.085 * amp; cz = -c * 0.05 * amp; swing = s * 0.3 * amp;
      const sg = Math.sign(s); if (sg !== this.lastSg) { this.lastSg = sg; this.jigV += 2.2 * amp; if (near < 26) SFX.stomp(clamp(1.2 - near / 24, 0.2, 1) * (speed > 3 ? 1.3 : 0.8)); dust(this.pos, speed > 3 ? 4 : 2, 0.4); shake = Math.max(shake, clamp(0.13 - near * 0.012, 0, 0.1) * amp); this.track(); }
    } else if (st === 'lungeWind' || st === 'lunge' || st === 'peck' || st === 'peckWind' || (st === 'lungeRec' && this.struck)) { lh = -0.2; rh = 0.16; lk = 0.3; rk = 0.25; by -= 0.03; } // feet planted, one ahead
    else if (st === 'rushWind') { rh = Math.sin(t * 13) * 0.3; rk = 0.4; }                                                        // paws the ground
    else if (!alive) { lh = 0.02; rh = -0.06; lk = 0.1; rk = 0.3; }
    const br = Math.sin(time * 1.7 + this.seed), look = alive ? clamp(angWrap(yawP - this.yaw), -0.8, 0.8) : 0;
    const to = (o, a, x, y, z) => { o.rotation.x = damp(o.rotation.x, x, k, dt); o.rotation.y = damp(o.rotation.y, y, k, dt); o.rotation.z = damp(o.rotation.z, z, k, dt); };
    R.body.position.y = damp(R.body.position.y, 0.95 + by, k, dt);
    to(R.body, 0, bx, m3('b', 1), bz); to(R.chest, 0, m3('c', 0) + br * 0.018, m3('c', 1) - swing * 0.3, cz); to(R.head, 0, m3('h', 0) - bx * 0.5 - br * 0.01, m3('h', 1) + look * (st === 'peck' || st === 'peckWind' ? 0 : 0.7), -bz * 0.6);
    R.jaw.rotation.x = damp(R.jaw.rotation.x, mix(A.j, B.j) + (st === 'taunt' ? Math.sin(time * 23) * 0.05 : 0), 14, dt);
    const beat = st === 'taunt' ? Math.sin(time * 15) * 0.28 * u : 0;
    to(R.rSh, 0, m3('rs', 0) - swing * 0.5, m3('rs', 1), m3('rs', 2) - br * 0.015); R.rEl.rotation.x = damp(R.rEl.rotation.x, mix(A.re, B.re), k, dt); to(R.rHa, 0, m3('rw', 0), 0, 0);
    to(R.lSh, 0, m3('ls', 0) + swing + beat, m3('ls', 1), m3('ls', 2) + br * 0.015); R.lEl.rotation.x = damp(R.lEl.rotation.x, mix(A.le, B.le) - Math.abs(beat), k, dt);
    // the legs answer the lean of the hips, so the feet stay under him and flat
    to(R.lHip, 0, lh - lk * 0.5 - bx, 0, -bz + 0.03); to(R.rHip, 0, rh - rk * 0.5 - bx, 0, -bz - 0.03); R.lKn.rotation.x = damp(R.lKn.rotation.x, lk, k, dt); R.rKn.rotation.x = damp(R.rKn.rotation.x, rk, k, dt);
    R.lAn.rotation.x = -(R.lHip.rotation.x + R.lKn.rotation.x + R.body.rotation.x) * 0.9; R.rAn.rotation.x = -(R.rHip.rotation.x + R.rKn.rotation.x + R.body.rotation.x) * 0.9;
    // His belly is a heavy bag on two springs. `jig` is the wobble that steps, blows and his own strikes push. `sag` is which
    // way down is, seen from his hips, and follows late: bent forward the belly drops away from him, leaning back it settles
    // onto him, tilted it slides to that side, and when he lies on his back it spreads out flat. Setting off and stopping swing it too.
    const G = tmpV.set(0, -1, 0).applyQuaternion(R.body.getWorldQuaternion(sagQ).invert()), S = this.sag, W = this.sagV, sy = Math.sin(this.yaw), cy = Math.cos(this.yaw), v0 = this.vel.x * sy + this.vel.z * cy;
    const push = dt > 0 ? clamp((v0 - (this.v0 ?? v0)) / dt / 30, -0.35, 0.35) : 0; this.v0 = v0;
    for (let left = Math.min(dt, 0.05); left > 0; left -= 0.01) {
      const h = Math.min(left, 0.01); this.jigV += (-this.jig * 210 - this.jigV * 7.5) * h; this.jig += this.jigV * h;
      W[0] += ((G.x - S[0]) * 110 - W[0] * 9) * h; S[0] += W[0] * h; W[1] += ((G.z - push - S[1]) * 110 - W[1] * 9) * h; S[1] += W[1] * h;
    }
    const j = clamp(this.jig, -0.5, 0.5), gx = clamp(S[0], -1, 1), fore = clamp(S[1], 0, 1), flat = clamp(-S[1], 0, 1.1), lie = clamp((flat - 0.3) / 0.6, 0, 1);
    R.belly.position.set(gx * 0.09, 0.23 - j * 0.07 - fore * 0.03 + lie * 0.05, 0.05 + fore * 0.05 - lie * 0.02); R.belly.rotation.set(j * 0.3 + fore * 0.3 - Math.min(flat, 0.3) * 0.1, 0, gx * 0.35);
    R.belly.scale.set(1 + j * 0.05 + br * 0.008 - fore * 0.06 + lie * 0.20, 1 - j * 0.09 + fore * 0.08 + lie * 0.10, 1 + j * 0.05 + br * 0.012 + fore * 0.10 - Math.min(flat, 0.3) * 0.25 - lie * 0.30);
    this.settle(dt);
  }
}

// The kinds of enemy a round can bring. They are made with spawnEnemy(type, ...numbers or strings), which in co-op also
// makes them on everybody else's screen.
const foes = createFoes({ Beast, scene, P, beasts, obstacles, ARENA_R, PRESSING, pack: PACK_ATTACKERS, palette: PALETTES[0], keepOut, fxAdd, fxDust, fxNorm, net, nz, tn, voice, groundH, SFX, std, rimHighlight, mirrored, skinGeometry, popText, sparks, impact, dust, bloodBurst, addPool, Marks, squash,
  hitPlayer: (...a) => hitPlayer(...a), eachPlayer: fn => net.eachPlayer(fn), time: () => time, xr: () => xrActive, ready: t => renderer.initTexture(t), jolt: o => { hitStop = Math.max(hitStop, o.hit); shake = Math.max(shake, o.shake); } });
const ENEMIES = { thornbeak: Beast, ogre: Ogre, ...foes.classes };
function spawnEnemy(type, ...args) { const e = net.spawn(type, args, () => new ENEMIES[type](...args)); beasts.push(e); return e; }
// For a blow that can catch several people: runs fn once for every living player, with P standing for him.
const eachPlayer = fn => net.eachPlayer(fn);

// ============================================================ combat glue
// Lock-on with the sword drawn: off by default on desktop (hold LMB / E, or press Tab, to lock); on by default on touch.
let hitStop = 0, slowMo = 0, shake = 0, time = 0, realT = 0, lockOn = TOUCH;
const vignette = document.getElementById('vignette');
let vignetteA = 0;

// Lock-on (after medieval-sim's acquireLock): the lock is sticky. It stays on one beast until that beast dies or gets
// out of range, instead of jumping to whichever beast is nearest this frame. A new lock takes the beast roughly in front,
// nearest first (score = distance × (2.2 − facing)). A quick flick of the mouse switches to the next beast on that side.
const LOCK_RANGE = 30; // the whole arena, gate included: holding the action key finds the bird from anywhere
let lockTarget = null, flickX = 0, flickCd = 0;
// a bird still waiting behind the gate counts only while no other is in the arena, or the hero would turn his back on the
// one attacking him
const lockable = e => e && !e.dead && Math.hypot(e.pos.x - P.pos.x, e.pos.z - P.pos.z) < LOCK_RANGE
  && (e.state !== 'wait' || !beasts.some(o => !o.dead && o.state !== 'wait'));
function acquireLock() {
  let best = null, bs = 1e9;
  const fx = Math.sin(P.yaw), fz = Math.cos(P.yaw);
  for (const e of beasts) {
    if (!lockable(e)) continue;
    const dx = e.pos.x - P.pos.x, dz = e.pos.z - P.pos.z, d = Math.hypot(dx, dz) || 1e-3;
    const s = d * (2.2 - (dx * fx + dz * fz) / d);
    if (s < bs) { bs = s; best = e; }
  }
  return best;
}
function currentTarget() {
  if (!P.drawn || !(lockOn || actionHeld() || touch.portrait) || P.state === 'dead') { lockTarget = null; return null; }
  if (!lockable(lockTarget)) lockTarget = acquireLock();
  return lockTarget;
}
// side > 0: the next beast to the right of the current one (as seen from the hero), side < 0: to the left
function switchTarget(side) {
  const cur = currentTarget(); if (!cur) return false;
  const a0 = yawTo(P.pos, cur.pos);
  let best = null, ba = 1e9;
  for (const e of beasts) {
    if (e === cur || !lockable(e)) continue;
    const da = angWrap(yawTo(P.pos, e.pos) - a0) * -side; // yaw decreases to the right
    if (da > 0.05 && da < ba) { ba = da; best = e; }
  }
  if (!best) return false;
  lockTarget = best; SFX.lockSwitch?.();
  return true;
}

function hitPlayer(e, dmg, heavy) {
  if (net.victim) return net.strikeAlly(e, dmg, heavy); // P stands for a companion: his own game takes it from here
  net.hush();
  if (P.state === 'dead' || P.iframes > 0) return false;
  const angTo = yawTo(P.pos, e.pos);
  const facing = Math.abs(angWrap(angTo - P.yaw)) < 1.25;
  let guardBroken = false;
  const dir = new V3(P.pos.x - e.pos.x, 0, P.pos.z - e.pos.z).normalize();
  hero.root.updateMatrixWorld(true);
  const vrGuard = xrActive && facing ? vr.isGuardingToward(e) : false;
  if ((P.state === 'block' || vrGuard) && facing) {
    // the shield takes a blow for much less than the bare blade does
    const shield = hasShield() && (!xrActive || vrGuard === 'shield'), cost = shield ? (heavy ? 26 : 10) : (heavy ? 38 : 16) * (hero.guardCost || 1);
    const clang = h => (shield ? SFX.shield(h) : hero.ward ? SFX.ward(h) : SFX.block());
    const sp = (shield ? hero.shield : hero.ward || hero.swordMid).getWorldPosition(new V3()); if (shield) sp.addScaledVector(dir, -0.14);
    const guardHand = xrActive && (shield || hero.ranged) ? vr.offHand() : vr.domHand();
    if (P.st >= cost) {
      P.st -= cost; P.stDelay = 0.8; clang(heavy); if (!hero.ward) sparks(sp, 18); impact(sp, dir, heavy ? 1.3 : 0.7, [0.62, 0.82, 1.0]); squash(P, heavy ? 0.1 : 0.05); squash(e, 0.12); if (!xrActive) { cameraPunch(dir, heavy ? 0.9 : 0.4); shake = Math.max(shake, 0.18); }
      if (heavy) Marks.scuff(P.pos.x + dir.x * 0.4, P.pos.z + dir.z * 0.4, Math.atan2(dir.x, dir.z), 1);
      P.vel.copy(dir).multiplyScalar((heavy ? 5 : 2) * (shield ? 0.7 : 1)); hitStop = heavy ? 0.12 : 0.08; popText(sp, shield || hero.ward ? 'BLOCKED' : 'PARRY', 'block');
      if (xrActive) vr.haptic(guardHand, heavy ? 0.9 : 0.55, heavy ? 140 : 80);
      e.onBlocked(heavy); return true;
    }
    P.st = 0; clang(true); sparks(sp, 12); dmg = Math.round(dmg * 0.6); heavy = true; popText(sp, 'GUARD BROKEN', 'block');
    if (xrActive) vr.haptic(guardHand, 1, 160);
    guardBroken = true;
  }
  // a moment of mercy after a hit: until he has his feet again and a beat to answer, another bird can't cut in, or a
  // pack would hold him reeling with nothing to press. A raised guard still parries (above), and can still be broken.
  if (time < P.mercyT && !guardBroken) return false;
  P.hp -= dmg;
  const hp = P.pos.clone().add(new V3(0, 1.35, 0));
  popText(hp, String(dmg), 'player');
  bloodBurst(hp, dir, 14);
  if (!xrActive) { shake = Math.max(shake, heavy ? 0.6 : 0.35); cameraPunch(dir, heavy ? 1.2 : 0.7); }
  else { vr.haptic('both', heavy ? 0.85 : 0.45, heavy ? 150 : 80); }
  hitStop = heavy ? 0.1 : 0.06; vignetteA = 1; squash(P, heavy ? 0.16 : 0.09);
  impact(hp, dir, heavy ? 0.9 : 0.45, [1.0, 0.36, 0.2]);
  P.pain = Math.min(1.6, (P.pain || 0) + (heavy ? 1.2 : 0.8)); P.painSeed = rand(0, 10);
  P.combo = 0;
  if (P.hp <= 0) { P.hp = 0; P.state = 'dead'; P.t = 0; SFX.scream(); P.pain = 2; P.vel.copy(dir).multiplyScalar(3); onPlayerDeath(); return true; }
  trail.samples.length = 0; hero.bladeMat.emissive.setRGB(0, 0, 0);
  // a charge that lands clean knocks him flat on his back (Gothic's knock-down): he lies there until he gets up
  // (Space, attack or W after a moment, or on his own), untouchable while he is down and for a moment after
  if ((e.state === 'lunge' || e.state === 'rush') && e.topples !== false && !e.afar && !guardBroken) {
    P.state = 'down'; P.t = 0; P.iframes = 0.5; P.vel.copy(dir).multiplyScalar(6.5); SFX.knockdown(); dust(P.pos, 10, 0.6, 1.2);
    return true;
  }
  SFX.hurt(heavy);
  P.state = 'hurt'; P.t = 0; P.stunDur = heavy ? 0.75 : 0.36; P.mercyT = time + P.stunDur + 0.3; P.hurtBack = !facing; // hit from behind: pitched forward
  P.vel.copy(dir).multiplyScalar(heavy ? 7.5 : 3);
  return true;
}

function checkPlayerHits() {
  for (const e of beasts) {
    if (e.dead || P.hitSet.has(e) || e.state === 'wait') continue;
    const dx = e.pos.x - P.pos.x, dz = e.pos.z - P.pos.z, d = Math.hypot(dx, dz);
    if (d > 1.55 + e.radius) continue;
    const ang = Math.abs(angWrap(Math.atan2(dx, dz) - P.yaw));
    if (ang > P.swing.arc + 0.3 && !(d < e.radius + 0.5 && ang < 1.7)) continue;
    P.hitSet.add(e);
    if (e.iframes > 0) { SFX.whiff(); continue; }
    const heavy = P.swingType === 'heavy';
    // a cut from behind (the hero is in the beast's back half) bites deeper and always staggers it
    const bf = e.forward(), flank = -(bf.x * dx + bf.z * dz) / Math.max(d, 1e-3) < -0.35;
    const dmg = Math.round(17 * P.swing.dmg * (1 + P.step * 0.12) * (flank ? 1.35 : 1) * rand(0.92, 1.08));
    P.combo++; P.comboT = 2.2;
    if (flank) popText(e.pos.clone().add(new V3(0, e.tall ?? 1.9 * e.s, 0)), 'FROM BEHIND', 'timing');
    e.takeHit(dmg, new V3(dx, 0, dz).normalize(), heavy, flank);
  }
}

function startAttack(step, lf, rt, target, fw) {
  // A forward strike (action + W) or a plain click follows the combo: chop, cross-cuts, turn-around, weave, heavy, so
  // pressing W in rhythm runs the whole chain. A and D always give the cut to that side, at any point in the chain
  // (and still count as a step of it).
  let type = combo()[step];
  if (!fw) { if (lf) type = hero.sides?.[0] || 'rl'; else if (rt) type = hero.sides?.[1] || 'lr'; }
  const sw = hero.swings?.[type] || SWINGS[type];
  Object.assign(P, { state: 'attack', t: 0, step, swing: sw, swingType: type, queued: false, failed: false, swungSound: false });
  P.swingId++; P.queued = null; P.chainGrace = 0; P.atkBuf = null;
  P.hitSet.clear();
  const sp = Math.max(0.72, Math.pow(0.93, step)) * (sw.slow || 1);
  P.times = { w: 0.21 * sp * (sw.wMul || 1), a: 0.11 * sp * (sw.aMul || 1), r: 0.42 * sp };
  if (sw.times) [P.times.w, P.times.a, P.times.r] = sw.times;
  P.seg = -1;
  P.st = Math.max(0, P.st - (7 + step * 2)); P.stDelay = 0.6;
  if (target) P.yaw = dampAng(P.yaw, yawTo(P.pos, target.pos), 30, 0.05);
}

// ============================================================ player update
function updatePlayer(dt) {
  if (xrActive) { vr.updatePlayer(dt); return; }
  const target = currentTarget();
  P.visYaw = 0;
  P.iframes = Math.max(0, P.iframes - dt); P.stDelay -= dt;
  P.comboT -= dt; if (P.comboT <= 0) P.combo = 0;
  flickCd -= dt; flickX *= Math.exp(-10 * dt); // a flick has to be quick, slow drift doesn't add up
  P.chainGrace = (P.chainGrace || 0) - dt;
  const js = touch.stick.active || !gamepad.stick.active ? touch.stick : gamepad.stick; // the on-screen joystick (phones) or a gamepad's left stick, x/y in -1..1, y < 0 = forward
  // action key (left mouse or E, as in medieval-sim): while it is held with the sword out, W A D strike forward / left /
  // right and S guards, instead of moving
  const act = actionHeld();
  const kf = !act && (keys.KeyW || keys.ArrowUp), kb = !act && (keys.KeyS || keys.ArrowDown);
  const kl = !act && (keys.KeyA || keys.ArrowLeft), kr = !act && (keys.KeyD || keys.ArrowRight);
  const fw = kf || js.y < -0.5, bw = kb || js.y > 0.5, lf = kl || js.x < -0.5, rt = kr || js.x > 0.5;
  const wantAttack = pressed.has('Attack') || pressed.has('KeyJ') || pressed.has('AtkF') || pressed.has('AtkL') || pressed.has('AtkR');
  const swF = pressed.has('AtkF'), swL = pressed.has('AtkL') || (lf && !pressed.has('AtkF') && !pressed.has('AtkR')), swR = pressed.has('AtkR') || (rt && !pressed.has('AtkF') && !pressed.has('AtkL'));
  // A strike asked for with a direction (action + W / A / D) while the hero can't start one yet (still guarding, getting
  // over a hit or a landing, the chain just ended, a breath short of stamina) is kept for 0.4 s and fires as soon as he
  // can, instead of being dropped.
  if (pressed.has('AtkF') || pressed.has('AtkL') || pressed.has('AtkR')) P.atkBuf = { l: swL, r: swR, f: swF, t: 0.4 };
  else if (P.atkBuf && (P.atkBuf.t -= dt) <= 0) P.atkBuf = null;
  const wantBlock = keys.KeyK || touch.parry || gamepad.parry || (act && (keys.KeyS || keys.ArrowDown)) || (!gothic() && mouseR);
  const wantDraw = pressed.has('KeyF') || pressed.has('Digit1') || pressed.has('Draw');
  const wantDodge = pressed.has('Space');
  const sprint = keys.ShiftLeft || keys.ShiftRight || gamepad.sprint || (js === touch.stick && Math.hypot(js.x, js.y) > 0.95); // a pad runs on a stick click: pad sticks sit at full tilt most of the time
  const canAct = game.state === 'play' || game.state === 'between';
  let tp = null, k = 14;
  const fwdV = new V3(Math.sin(P.yaw), 0, Math.cos(P.yaw));
  const rightV = new V3(-Math.cos(P.yaw), 0, Math.sin(P.yaw));
  let desired = new V3(), velK = 12, moving = false;

  const startDodge = () => {
    P.state = 'dodge'; P.t = 0; P.st -= 18; P.stDelay = 0.6; P.iframes = 0.28;
    const dirx = (target && (lf || rt)) ? rightV.clone().multiplyScalar(rt ? 1 : -1) : fwdV.clone().multiplyScalar(-1);
    P.dodgeDir.copy(dirx); SFX.dodge(); dust(P.pos, 9, 0.35, 1); squash(P, -0.09); Marks.scuff(P.pos.x + dirx.x * 0.5, P.pos.z + dirx.z * 0.5, Math.atan2(dirx.x, dirx.z), 0.8); trail.samples.length = 0;
  };
  const startDraw = () => { P.state = 'draw'; P.t = 0; P.swapDone = false; P.sheathing = P.drawn; };
  // a jump: a ballistic hop (gravity 14 m/s²) that keeps the run-up's momentum, with a little steering in the air
  const startJump = fwd => {
    P.state = 'jump'; P.t = 0; P.vy = 4.9; P.jumpVel.set(P.vel.x, 0, P.vel.z);
    if (fwd && P.jumpVel.length() < 2) P.jumpVel.addScaledVector(fwdV, 2);
    if (P.drawn) { P.st -= 8; P.stDelay = 0.5; }
    SFX.dodge(); dust(P.pos, 4, 0.3, 0.6); squash(P, -0.1); trail.samples.length = 0;
  };

  switch (P.state) {
    case 'idle':
    case 'block': {
      if (!canAct) { tp = P.drawn ? posed('stance') : posed('relaxed'); break; }
      if (wantDraw) { startDraw(); if (!P.drawn && (pressed.has('AtkF') || pressed.has('AtkL') || pressed.has('AtkR'))) P.pendingAtk = { l: swL, r: swR, f: swF }; break; }
      const buf = !wantAttack && P.atkBuf && !(wantBlock && P.drawn) ? P.atkBuf : null;
      if (wantAttack || buf) {
        const bl = buf ? buf.l : swL, br = buf ? buf.r : swR, bf = buf ? buf.f : swF;
        if (!P.drawn) { startDraw(); P.pendingAtk = { l: bl, r: br, f: bf }; P.atkBuf = null; break; }
        // a strike right after the last one finished still chains (a forgiving late window)
        const late = P.chainGrace > 0 && P.lastStep < combo().length - 1;
        if (P.st >= 6) { startAttack(late ? P.lastStep + 1 : 0, bl, br, target, bf); if (late) popText(hero.swordTip.getWorldPosition(new V3()), 'GOOD', 'timing'); break; }
        if (wantAttack) winded(); // too tired to swing: say so, rather than eat the input
      }
      // Space: locked on, a step back (with a moment of invulnerability); otherwise a jump
      if (wantDodge && target && P.st >= 18) { startDodge(); break; }
      if (wantDodge && !target && P.jy <= 0 && (!P.drawn || P.st >= 8)) { startJump(fw); break; }
      if (wantDodge && (target || (P.jy <= 0 && P.drawn))) winded();
      P.state = wantBlock && P.drawn ? 'block' : 'idle';
      let turn = 0, f = 0, s = 0;
      if (js.active) { // analog: how far the stick is pushed sets the speed
        const dz = v => (Math.abs(v) < 0.15 ? 0 : v);
        f = -dz(js.y) * (js.y > 0 ? 0.65 : 1);
        if (target) s = dz(js.x); else turn = -dz(js.x) * 0.8;
      } else {
        if (fw) f += 1; if (bw) f -= 0.65;
        // A/D turn on the spot; with Space held they strafe instead (and locked on they circle the target)
        if (target || spaceHeld()) { if (lf) s -= 1; if (rt) s += 1; if (spaceHeld() && (lf || rt)) spaceStrafed = true; }
        else { if (lf) turn += 1; if (rt) turn -= 1; }
        if (!gothic()) { if (keys.KeyQ) s -= 1; if (keys.KeyE) s += 1; } // classic: Q / E strafe
      }
      P.yaw += turn * 2.9 * dt;
      if (target) P.yaw = dampAng(P.yaw, yawTo(P.pos, target.pos), 9, dt);
      let speed = P.drawn ? (sprint ? 4.8 : 3.5) : (sprint ? 6.8 : 4.4);
      if (P.state === 'block') speed = 1.3;
      desired.addScaledVector(fwdV, f).addScaledVector(rightV, s * 0.9);
      if (desired.length() > 1) desired.normalize();
      desired.multiplyScalar(speed);
      if (P.state === 'block') { tp = hasShield() ? POSE.shieldBlock : posed('block'); k = 22; }
      else tp = P.drawn ? posed('stance') : posed('relaxed');
      moving = true;
      break;
    }
    case 'draw': {
      P.t += dt;
      if (!P.swapDone && P.t > (P.sheathing ? 0.2 : 0.26)) { P.swapDone = true; P.drawn = !P.drawn; setSwordInHand(P.drawn, true); setShieldOnArm(P.drawn, true); if (!hero.ranged) (P.drawn ? SFX.draw : SFX.sheath)(); else SFX.stow(); }
      // drawing, the hand pulls the blade clear; sheathing, it stays on the hilt until the blade is home
      const reach = P.t < (P.sheathing ? 0.42 : 0.28);
      if (hero.ranged) { tp = P.sheathing === reach ? posed('stance') : posed('relaxed'); k = 12; }
      else { tp = reach ? POSE.draw : P.sheathing ? POSE.relaxed : P.t < 0.38 ? POSE.drawOut : POSE.stance; k = reach ? 20 : 16; }
      if (fw) desired.copy(fwdV).multiplyScalar(2.2);
      if (lf && !target) P.yaw += 2 * dt; if (rt && !target) P.yaw -= 2 * dt;
      moving = true;
      if (wantAttack) P.pendingAtk = { l: swL, r: swR, f: swF };
      if (P.t > (P.pendingAtk && P.drawn ? 0.36 : 0.55)) { // a strike asked for during the draw comes straight out of it
        P.state = 'idle';
        if (P.pendingAtk && P.drawn && P.st >= 6) startAttack(0, P.pendingAtk.l, P.pendingAtk.r, target, P.pendingAtk.f);
        P.pendingAtk = null;
      }
      break;
    }
    case 'attack': {
      P.t += dt;
      const { w, a, r } = P.times, tot = w + a + r, winStart = w + a + 0.05;
      // Chaining: the next strike has to wait until this one has landed. The window opens just after the cut (when the
      // blade glints) and runs to the end of the recovery, plus a short grace after it (`chainGrace` in idle). A press up
      // to 70 ms early is still taken (human timing), and fires as the window opens. Anything earlier, so mashing too,
      // breaks the chain.
      // A press that broke the chain (too early), or one after the last strike of the combo, is never just swallowed:
      // pressed again once this cut has landed, it starts a fresh chain from the first strike.
      if (wantAttack) {
        const chainable = P.step < combo().length - 1 && !P.failed;
        if (chainable && P.t < winStart - 0.12) { P.failed = true; P.queued = null; popText(hero.swordTip.getWorldPosition(new V3()), 'TOO EARLY', 'timing'); }
        else if (P.t >= winStart - 0.12) P.queued = { l: swL, r: swR, f: swF, at: P.t, fresh: !chainable };
      }
      if (P.queued && P.t >= winStart && P.st > 0) {
        const q = P.queued, late = (P.t - winStart) / (tot - winStart);
        if (!q.fresh) popText(hero.swordTip.getWorldPosition(new V3()), late < 0.35 ? 'PERFECT' : 'GOOD', 'timing');
        startAttack(q.fresh ? 0 : P.step + 1, q.l, q.r, target, q.f);
        break;
      }
      if (wantDodge && P.t > w + a && target && P.st >= 18) { startDodge(); hero.bladeMat.emissive.setRGB(0, 0, 0); break; }
      if (wantDodge && P.t > w + a && !target && P.st >= 8) { startJump(fw); hero.bladeMat.emissive.setRGB(0, 0, 0); break; }
      if (!P.swungSound && !P.swing.shot && P.t >= w * 0.7) { SFX.swing(P.step); P.swungSound = true; }
      if (P.t < w && target) P.yaw = dampAng(P.yaw, yawTo(P.pos, target.pos), 10, dt);
      else if (P.t < w) { if (lf) P.yaw += 1.2 * dt; if (rt) P.yaw -= 1.2 * dt; }
      let v = 0;
      if (P.t >= w * 0.5 && P.t < w + a) v = P.swing.lunge * 2.6; else if (P.t < w + a + r * 0.3) v = P.swing.lunge * 0.5;
      desired.copy(fwdV).multiplyScalar(v); velK = 20;
      const sw = P.swing, base = posed('stance');
      if (sw.side && P.t < w) desired.copy(rightV).multiplyScalar(sw.side * 4.6 * Math.min(1, P.t / 0.08) * (1 - P.t / w)); // the archer slips aside as he draws
      const seq = sw.seq || ['stance'], W = POSE[sw.w] || base, last = POSE[seq[seq.length - 1]];
      if (sw.shot) { // the archer's and the wizard's: it flies at the moment a blade would land
        const to = posed(sw.aim), from = sw.from ? posed(sw.from) : to;
        if (P.seg < 0 && P.t >= w) { P.seg = 0; cast.loose(hero); }
        tp = P.t < w ? blend(base, from, easeOut(Math.min(1, P.t / (w * 0.7)))) : P.t < w + a ? blend(from, to, ease((P.t - w) / a)) : blend(to, base, ease(clamp((P.t - w - a - r * 0.3) / (r * 0.7), 0, 1)));
      } else if (P.t < w) tp = blend(base, W, easeOut(P.t / w));                       // quick wind-up that hangs for an instant
      else if (P.t < w + a + 0.025) {
        const u = Math.min(0.9999, (P.t - w) / a) * seq.length, i = Math.floor(u);
        const cutting = !sw.cuts || sw.cuts.includes(i);
        if (i !== P.seg) { P.seg = i; if (i > 0 && cutting && !sw.once) { P.hitSet.clear(); SFX.swing(P.step); } } // each cut of a weaving strike can land
        if (cutting) checkPlayerHits();
        tp = blend(i ? POSE[seq[i - 1]] : W, POSE[seq[i]], cutting ? easeIn(u - i) : ease(u - i)); // cuts accelerate into the target
      } else {
        const x = (P.t - w - a) / r;                                              // follow through past the end of the cut, then recover
        tp = x < 0.3 ? blend(seq.length > 1 ? POSE[seq[seq.length - 2]] : W, last, 1 + 0.07 * Math.sin(Math.PI * x / 0.3))
          : blend(last, base, ease(clamp((x - 0.3) / 0.7, 0, 1)));
      }
      tp = blend(tp, tp, 0); if (!sw.shot) { tp.hipR[1] += tp.spine[1] * 0.26; tp.spine[1] *= 0.82; } // the hips turn into the blow, not just the chest
      if (sw.spin) P.visYaw = -Math.PI * 2 * ease(clamp((P.t - w * 0.3) / (w * 0.7 + a * 1.1), 0, 1)); // the whole body goes round, slow enough to read
      k = sw.shot ? 22 : 30;
      const inWin = P.step < combo().length - 1 && !P.failed && P.t >= winStart - 0.12;
      const g = inWin ? 0.6 + 0.4 * Math.sin(P.t * 40) : 0;
      hero.bladeMat.emissive.setRGB(0.9 * g, 0.55 * g, 0.2 * g);
      if (P.t >= tot) { P.state = 'idle'; hero.bladeMat.emissive.setRGB(0, 0, 0); if (!P.failed) { P.chainGrace = 0.3; P.lastStep = P.step; } }
      break;
    }
    case 'jump': {
      P.t += dt; P.vy -= 14 * dt; P.jy += P.vy * dt;
      desired.copy(P.jumpVel); velK = 1.2;
      if (fw) desired.addScaledVector(fwdV, 1.5); if (bw) desired.addScaledVector(fwdV, -1);
      if (!target) { if (lf) P.yaw += 1.6 * dt; if (rt) P.yaw -= 1.6 * dt; }
      tp = P.vy > 0 ? POSE.jumpUp : POSE.jumpDown; k = 12;
      if (P.jy <= 0 && P.vy < 0) { P.jy = 0; P.vy = 0; P.state = 'land'; P.t = 0; SFX.step(true); dust(P.pos, 10, 0.4, 1.1); squash(P, 0.13); }
      break;
    }
    case 'land': { // knees soak up the landing
      P.t += dt; tp = POSE.dodge; k = 20; velK = 8;
      if (fw) desired.copy(fwdV).multiplyScalar(2);
      if (P.t > 0.14) P.state = 'idle';
      break;
    }
    case 'dodge': {
      P.t += dt; const u = P.t / 0.36;
      desired.copy(P.dodgeDir).multiplyScalar(7.5 * (1 - u)); velK = 30;
      tp = POSE.dodge; k = 20;
      if (P.t > 0.36) P.state = 'idle';
      break;
    }
    case 'hurt': {
      P.t += dt; tp = P.hurtBack ? POSE.hurtB : POSE.hurt; k = 18; velK = 5;
      if (P.t > P.stunDur) P.state = 'idle';
      break;
    }
    case 'down': { // flat on his back in the sand
      P.t += dt; tp = POSE.down; k = 9; velK = 4;
      fallBack(0.36, 0.6, dt);
      P.iframes = Math.max(P.iframes, 0.5);
      if (P.t > 2.4 || (P.t > 0.7 && (wantDodge || wantAttack || fw))) { P.state = 'getup'; P.t = 0; SFX.dodge(); dust(P.pos, 6, 0.4, 0.8); }
      break;
    }
    case 'getup': { // rolls up onto his feet, still crouched, then back on guard
      P.t += dt; tp = POSE.dodge; k = 12; velK = 10;
      hero.root.rotation.x = damp(hero.root.rotation.x, 0, 11, dt);
      hero.root.position.y = damp(hero.root.position.y, groundH(P.pos.x, P.pos.z), 11, dt);
      P.iframes = Math.max(P.iframes, 0.3);
      if (P.t > 0.5) { P.state = 'idle'; hero.root.rotation.x = 0; }
      break;
    }
    case 'dead': {
      P.t += dt; tp = POSE.dead; k = 6; velK = 3;
      if (fallBack(DIE_T, 0.3, dt)) SFX.thud();
      break;
    }
  }
  if (!tp) tp = P.drawn ? posed('stance') : posed('relaxed');

  // ---- locomotion, layered on top of the upper-body pose
  P.vel.x = damp(P.vel.x, desired.x, velK, dt); P.vel.z = damp(P.vel.z, desired.z, velK, dt);
  const spd = Math.hypot(P.vel.x, P.vel.z);
  // standing about with the sword away, he eases into a looser stance, and out of it the moment he moves or draws
  P.ease = damp(P.ease || 0, tp === posed('relaxed') && P.state === 'idle' && desired.lengthSq() < 0.01 && spd < 0.3 ? 1 : 0, 5, dt);
  tp = P.ease > 0.01 ? blend(tp, atEase(time), P.ease) : blend(tp, tp, 0);
  P.gaitW = damp(P.gaitW, moving && spd > 0.3 ? 1 : 0, 9, dt); // the cycle eases in and out instead of snapping on
  const gw = P.gaitW;
  if (gw > 0.02) {
    const a = Math.min(1.2, spd / 4.2) * gw, run = clamp((spd - 4) / 2.5, 0, 1) * gw;
    P.gait += dt * (4 + spd * 1.7);
    const s = Math.sin(P.gait), c = Math.cos(P.gait);
    const fdot = spd > 0.05 ? (P.vel.x * fwdV.x + P.vel.z * fwdV.z) / spd : 1, sdot = spd > 0.05 ? (P.vel.x * rightV.x + P.vel.z * rightV.z) / spd : 0;
    const dir = fdot < -0.3 ? -1 : 1, fa = Math.max(0.3, Math.abs(fdot));
    // legs: swing from the hip; the knee folds only on the leg travelling forward and folds deeper at a run
    const leg = hero.stride || 1; // shorter in a robe
    tp.lHip[0] = tp.lHip[0] * (1 - 0.75 * gw) - s * 0.7 * leg * a * dir * fa; tp.rHip[0] = tp.rHip[0] * (1 - 0.75 * gw) + s * 0.7 * leg * a * dir * fa;
    tp.lKn[0] = lerp(tp.lKn[0], 0.12 + Math.max(0, c * dir) * (1.1 + run * 0.5) * a * leg, gw); tp.rKn[0] = lerp(tp.rKn[0], 0.12 + Math.max(0, -c * dir) * (1.1 + run * 0.5) * a * leg, gw);
    // side-stepping: the legs open and close across the body instead of scissoring forward
    tp.lHip[2] += s * 0.24 * sdot * a; tp.rHip[2] += s * 0.24 * sdot * a;
    // pelvis and chest: the hips twist with the stride and dip over the swinging leg, the chest counter-rotates, the head stays level
    tp.hipR[1] += s * 0.13 * a * dir * fa; tp.hipR[2] += c * 0.03 * a;
    tp.spine[1] -= s * 0.2 * a * dir * fa; tp.spine[2] -= c * 0.035 * a; tp.neck[1] += s * 0.07 * a * dir * fa; tp.neck[2] += c * 0.02 * a;
    tp.hy += (-Math.abs(c) * 0.05 + 0.02) * a;
    if (P.drawn && P.state === 'idle') tp.hy += 0.02 * gw; // he comes up out of his guard to walk
    tp.spine[0] += (P.drawn ? 0.05 : 0.08) * a + run * 0.13; tp.neck[0] -= run * 0.1;
    if (P.state === 'idle') {
      if (!P.drawn) { // free arms swing opposite the legs, elbows folding as each arm comes forward — pumping when running
        tp.lSh[0] = lerp(tp.lSh[0], s * (0.55 + run * 0.35) * a * dir, gw); tp.rSh[0] = lerp(tp.rSh[0], -s * (0.55 + run * 0.35) * a * dir, gw);
        tp.lEl[0] = lerp(tp.lEl[0], -0.25 - Math.max(0, -s * dir) * 0.5 * a - run * 0.7, gw); tp.rEl[0] = lerp(tp.rEl[0], -0.25 - Math.max(0, s * dir) * 0.5 * a - run * 0.7, gw);
      } else { // on guard: the free hand balances the stride and the blade bobs with each step
        tp.lSh[0] += s * 0.2 * a * dir; tp.lEl[0] -= Math.max(0, -s * dir) * 0.2 * a; tp.rSh[0] -= s * 0.06 * a; tp.rHa[0] += c * 0.06 * a;
      }
    }
    const sg = Math.sign(s); if (sg !== P.lastSg) { P.lastSg = sg; SFX.step(false); if (spd > 5) dust(P.pos, 2, 0.2, 0.6); if (hero.j.lAn) { const e = lowFoot(hero.j.lAn, hero.j.rAn).matrixWorld.elements; Marks.boot(e[12] + fwdV.x * 0.05, e[14] + fwdV.z * 0.05, P.yaw); } }
  }
  // lean into acceleration and braking, and bank into turns
  if (P.state === 'idle' || P.state === 'block') tp.spine[0] += clamp(((desired.x - P.vel.x) * fwdV.x + (desired.z - P.vel.z) * fwdV.z) * 0.022, -0.1, 0.14);
  P.bank = damp(P.bank, clamp(angWrap(P.yaw - P.prevYaw) / Math.max(dt, 1e-3) * 0.045, -0.14, 0.14), 6, dt); P.prevYaw = P.yaw;
  tp.spine[2] -= P.bank; tp.neck[2] += P.bank * 0.5;
  // ---- always alive: breathing lifts the chest and shoulders
  breathe(tp, time);
  // ---- standing still: weight drifts from foot to foot, the head looks about, and on guard the blade never quite rests
  const iw = (1 - gw) * (P.state === 'idle' ? 1 : P.state === 'block' ? 0.4 : 0);
  if (iw > 0.02) {
    const ws = Math.sin(time * 0.55 + Math.sin(time * 0.21) * 1.5);
    tp.hipR[2] += ws * 0.045 * iw; tp.spine[2] -= ws * 0.055 * iw; tp.neck[2] += ws * 0.02 * iw; tp.hy -= Math.abs(ws) * 0.008 * iw;
    tp.lKn[0] += Math.max(0, ws) * 0.1 * iw; tp.rKn[0] += Math.max(0, -ws) * 0.1 * iw;
    if (!target) { tp.neck[1] += (Math.sin(time * 0.31) * 0.16 + Math.sin(time * 0.83 + 1) * 0.06) * iw; tp.neck[0] += Math.sin(time * 0.23 + 2) * 0.04 * iw; }
    if (P.drawn) { // light on his feet, point circling
      tp.hy += Math.sin(time * 3.2) * 0.01 * iw; tp.lKn[0] += (0.04 + Math.sin(time * 3.2) * 0.03) * iw; tp.rKn[0] += (0.04 + Math.sin(time * 3.2) * 0.03) * iw;
      tp.rSh[0] += Math.sin(time * 1.7) * 0.035 * iw; tp.rHa[0] += Math.sin(time * 2.3 + 0.5) * 0.06 * iw; tp.rHa[1] += Math.cos(time * 2.3 + 0.5) * 0.05 * iw;
      tp.lSh[0] += Math.sin(time * 1.3 + 2) * 0.04 * iw; tp.spine[1] += Math.sin(time * 0.9) * 0.025 * iw;
    } else { // at ease: arms hang and sway, shoulders settle
      tp.lSh[0] += Math.sin(time * 0.9) * 0.03 * iw; tp.rSh[0] += Math.sin(time * 0.9 + 1.3) * 0.03 * iw;
      tp.lEl[0] -= (0.04 + Math.sin(time * 0.7 + 0.5) * 0.03) * iw; tp.rEl[0] -= (0.04 + Math.sin(time * 0.7 + 2.1) * 0.03) * iw;
    }
  }
  // pain: after a hit he writhes (twisting, doubling over, clutching the wound) and it fades over a second or so;
  // when he dies he thrashes on the ground before going still
  if (P.pain > 0.01) {
    const dead = P.state === 'dead', busy = P.state === 'attack' || P.state === 'block' || P.state === 'dodge';
    const pn = Math.min(1, P.pain) * (busy ? 0.3 : 1), w = time * (dead ? 8 : 11) + P.painSeed;
    tp.spine[0] += (0.2 + Math.sin(w * 0.7) * 0.14) * pn;       // doubles over
    tp.spine[1] += Math.sin(w) * 0.35 * pn;                      // twists
    tp.spine[2] += Math.sin(w * 1.3 + 1) * 0.22 * pn;            // bends to the side
    tp.neck[0] += Math.sin(w * 1.7) * 0.28 * pn; tp.neck[1] += Math.sin(w * 0.9 + 2) * 0.35 * pn;
    if (!busy) { tp.lSh[0] -= (0.5 + Math.sin(w * 1.1) * 0.25) * pn; tp.lSh[2] -= 0.35 * pn; tp.lEl[0] -= 1.2 * pn; } // clutches the wound
    tp.lKn[0] += Math.max(0, Math.sin(w * 0.8)) * 0.4 * pn; tp.rKn[0] += Math.max(0, -Math.sin(w * 0.8)) * 0.4 * pn;
    if (dead) { // kicking and clawing at the sand, once he is down on it
      const kn = pn * toppled(P.t, DIE_T, 0.3) ** 2;
      tp.lHip[0] -= Math.sin(w * 1.2) * 0.7 * kn; tp.rHip[0] += Math.sin(w * 1.2 + 0.8) * 0.7 * kn;
      tp.lKn[0] += Math.abs(Math.sin(w * 1.2)) * 0.6 * kn; tp.rKn[0] += Math.abs(Math.sin(w * 1.2 + 0.8)) * 0.6 * kn;
      tp.rSh[0] += Math.sin(w * 0.9) * 0.8 * kn; tp.rEl[0] -= Math.abs(Math.sin(w * 1.4)) * 0.8 * kn;
      hero.root.rotation.z = Math.sin(w * 0.6) * 0.18 * kn;
    } else tp.hy -= 0.05 * pn;
    k = Math.max(k, 14 * pn);
    P.pain = Math.max(0, P.pain - dt * (dead ? 0.5 : 1.1));
  } else if (P.state === 'dead') hero.root.rotation.z = damp(hero.root.rotation.z, 0, 3, dt);
  applyHero(tp, k, dt); if (swordMove.t < 1) easeSword(dt);
  const limp = isDown() || P.state === 'hurt' || (P.pain || 0) > 0.6;
  holdShield(hasShield() && shieldMove.arm && !limp ? SHIELD[P.state === 'block' ? 'guard' : P.state === 'attack' ? 'swing' : 'carry'] : null, P.state === 'block' ? 20 : 11, dt);
  if (shieldMove.t < 1) easeShield(dt);

  if (P.state !== 'block' && P.state !== 'attack' && P.state !== 'dodge' && P.stDelay <= 0) P.st = Math.min(P.maxSt, P.st + 32 * dt);
  if (P.state === 'block') P.st = Math.min(P.maxSt, P.st + 6 * dt);

  P.pos.addScaledVector(P.vel, dt);
  const l = Math.hypot(P.pos.x, P.pos.z);
  if (l > ARENA_R) { P.pos.x *= ARENA_R / l; P.pos.z *= ARENA_R / l; }
  keepOut(P.pos, 0.3);
  hero.root.position.x = P.pos.x; hero.root.position.z = P.pos.z;
  // knocked out of a jump (hit in the air): he still falls back down
  if (P.state !== 'jump' && P.jy > 0) { P.vy -= 14 * dt; P.jy = Math.max(0, P.jy + P.vy * dt); if (P.jy === 0) P.vy = 0; }
  if (!isDown()) { hero.root.position.y = groundH(P.pos.x, P.pos.z) + P.jy; hero.root.rotation.x = 0; hero.root.rotation.z = 0; }
  hero.root.rotation.y = P.yaw + P.visYaw;
  springSquash(P, dt); hero.root.scale.set(1 + P.sq * 0.5, 1 - P.sq, 1 + P.sq * 0.5);
  updateCloth(dt);
  plantFeet(dt);
  hero.root.updateMatrixWorld(true);
  if (P.state === 'attack' && !P.swing.shot) {
    const { w, a } = P.times;
    if (P.t > w * 0.55 && P.t < w + a + 0.07) trail.push(hero.swordBase.getWorldPosition(new V3()), hero.swordTip.getWorldPosition(new V3()), P.swingType === 'heavy' ? 1.4 : 1);
  }
}

function separate() {
  const all = beasts.filter(e => !e.dead && e.state !== 'wait');
  for (const e of all) {
    const dx = e.pos.x - P.pos.x, dz = e.pos.z - P.pos.z, d = Math.hypot(dx, dz), min = e.radius + 0.4;
    if (d < min && d > 0.0001 && P.state !== 'dead') {
      const push = min - d, nx = dx / d, nz = dz / d;
      P.pos.x -= nx * push * 0.65; P.pos.z -= nz * push * 0.65;
      e.pos.x += nx * push * 0.35; e.pos.z += nz * push * 0.35;
    }
  }
  for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) {
    const a = all[i], b = all[j];
    const dx = b.pos.x - a.pos.x, dz = b.pos.z - a.pos.z, d = Math.hypot(dx, dz), min = a.radius + b.radius;
    if (d < min && d > 0.0001) { const p = (min - d) / 2, nx = dx / d, nz = dz / d; a.pos.x -= nx * p; a.pos.z -= nz * p; b.pos.x += nx * p; b.pos.z += nz * p; }
  }
}

// ============================================================ who you play
// The archer and the wizard (characters.js). Their shots strike through the same Beast.takeHit as the sword.
const cast = createCast({ std, scene, P, hero, beasts, obstacles, ARENA_R, fxAdd, fxDust, net, nz, tn, groundH, SFX, rimHighlight, clothMotion, bendBody, pose, popText, dust,
  time: () => time, xr: () => xrActive, winded: () => winded(), target: () => currentTarget(), leather: () => heroTemplate?.tex.leather, standIn: () => CHARACTERS.swordsman.build(),
  kick: v => { shake = Math.max(shake, v); }, scorch: (x, z) => Marks.scuff(x, z, rand(0, 6), 2),
  lightly(fn) { const h = hitStop, v = shake; fn(); hitStop = Math.max(h, Math.min(hitStop, 0.045)); shake = Math.max(v, shake * 0.55); } }); // a hit from afar doesn't jolt the archer's own arm
SFX.stow = () => { nz({ dur: 0.2, f0: 700, f1: 1500, q: 1.2, gain: 0.14 }); tn({ dur: 0.08, f0: 210, f1: 150, gain: 0.12, delay: 0.1 }); };
Object.assign(CHARACTERS, cast.list);
// puts another character in his place, standing as he stood
function wearCharacter(id) {
  hero.root.traverse(o => o.skeleton?.dispose()); hero.root.removeFromParent();
  for (const k of Object.keys(hero)) delete hero[k];
  Object.assign(hero, CHARACTERS[id].build()); hero.root.userData.occluder = true; scene.add(hero.root); sortedFor = -1;
  if (hero.cloth) Object.assign(cloth, hero.cloth);
  if (xrActive) { hero.root.visible = false; vr.equip(); return keepHealth(id); }
  keepHealth(id);
  if (P.state === 'attack' || P.state === 'draw') P.state = 'idle';
  setSwordInHand(P.drawn); setShieldOnArm(P.drawn); shieldArm.on = false; titleT = 0;
}
function keepHealth(id) { const full = P.hp / P.maxHp; P.char = id; P.maxHp = CHARACTERS[id].hp; P.hp = P.ghostHp = Math.round(full * P.maxHp); }
// the player's choice: fetches the character if need be, and is remembered
async function chooseCharacter(id, keep = true) {
  if (!CHARACTERS[id]) id = 'swordsman';
  settings.char = id; if (keep) saveSettings(); paintPicker(id);
  try { await CHARACTERS[id].load?.(); } catch (e) { if (settings.char === id) { settings.char = P.char; paintPicker(P.char); $('pickSay').textContent = 'Could not load. Try again.'; } return; }
  if (settings.char === id && P.char !== id) wearCharacter(id);
  paintPicker(settings.char);
}
function paintPicker(id) {
  for (const b of document.querySelectorAll('[data-char]')) { const on = b.dataset.char === id; b.setAttribute('aria-pressed', on); b.classList.toggle('busy', on && !CHARACTERS[id].ready); }
  $('pickSay').textContent = CHARACTERS[id].about;
}
for (const b of document.querySelectorAll('[data-char]')) b.onclick = () => chooseCharacter(b.dataset.char);

// ============================================================ rounds
const game = { state: 'title', round: 0, betweenT: 0, deadT: 0, msgT: 0, victoryT: 0 };
const $ = id => document.getElementById(id);
function showMsg(text, sub = '', dur = 2.2) {
  if (xrActive) { vr.showBanner(text, sub, dur); return; }
  $('msg').textContent = text; $('msg').style.opacity = 1;
  $('sub').textContent = sub; $('sub').style.opacity = sub ? 1 : 0;
  game.msgT = dur;
}
// the messages run on the game's clock: pausing holds them, and a restart leaves none behind
function updateMsg(rdt) {
  if (game.victoryT > 0 && (game.victoryT -= rdt) <= 0 && game.state === 'between') game.round === LAST_ROUND ? showMsg('THE ARENA IS YOURS', net.on ? 'but the gate is rising again' : 'all twelve rounds are won', 5) : showMsg('VICTORY', 'catch your breath', 3);
  if (game.msgT > 0 && (game.msgT -= rdt) <= 0) { $('msg').style.opacity = 0; $('sub').style.opacity = 0; }
}
function clearRound(n) {
  game.round = n; game.state = 'play'; game.victoryT = 0;
  for (const e of beasts) e.dispose();
  beasts.length = 0; lockTarget = null; // a restart clears living birds away: don't stay locked on to one that is gone
  $('round').textContent = 'ROUND ' + toRoman(n);
}
// The rounds. Each new kind of enemy is met alone or with an easy companion first and comes back later in company; rounds six
// and twelve are the ogre's. Foes: [type, level, seconds after the one before, kind of Thornbeak]. Level 1 is the plain
// strength, each level adds health and bite. At most four at once: more than that nobody can read, and a headset can't draw.
// After the last round the arena is won; whoever fights on meets endlessRound(), which keeps getting harder.
const ROUNDS = [
  { says: 'a Thornbeak enters the stockade', foes: [['thornbeak', 1, 0, 0]] },
  { says: 'two goblins slip through the gate', foes: [['goblin', 1], ['goblin', 1, 2.4]] },
  { says: 'a skeleton warrior raises its shield', foes: [['skeleton', 1]] },
  { says: 'a blue orb drifts in above the goblins', foes: [['orb', 1], ['goblin', 2, 2], ['goblin', 2, 2]] },
  { says: 'the Ashen Thornbeak brings its brood', foes: [['thornbeak', 4, 0, 1], ['thornbeak', 2, 5, 0]] },
  { says: 'a club ogre stomps into the stockade', foes: [['ogre', 1]] },
  { says: 'a cave elf steps out of the shadows', foes: [['elf', 2]] },
  { says: 'the dead march under a blue light', foes: [['skeleton', 2], ['skeleton', 2, 2.5], ['orb', 3, 3]] },
  { says: 'a goblin raid, and an elf to lead it', foes: [['goblin', 3], ['goblin', 3, 1.2], ['goblin', 3, 1.2], ['elf', 2, 7]] },
  { says: 'the Bloodcrest comes, and the orbs with it', foes: [['thornbeak', 5, 0, 2], ['orb', 2, 5], ['orb', 2, 3]] },
  { says: 'two cave elves and their dead guard', foes: [['skeleton', 4], ['elf', 3, 2], ['elf', 3, 9]] },
  { says: 'everything the arena has left', foes: [['ogre', 2], ['orb', 3, 6], ['skeleton', 3, 9], ['elf', 3, 14]] },
];
const LAST_ROUND = ROUNDS.length;
// past the last round: two to four foes drawn by lot, an ogre every fourth time, each round a little stronger
function endlessRound(n) {
  const past = n - LAST_ROUND, level = 3 + Math.floor(past * 0.6), pick = a => a[Math.floor(Math.random() * a.length)], foes = past % 4 === 0 ? [['ogre', 3 + past / 4]] : [];
  const count = Math.min(4, 3 + Math.floor(past / 4)), bag = ['goblin', 'goblin', 'skeleton', 'skeleton', 'elf', 'orb', 'thornbeak'];
  while (foes.length < count) { const type = pick(bag); if (foes.filter(f => f[0] === type).length < (type === 'goblin' ? 3 : type === 'elf' || type === 'thornbeak' ? 1 : 2)) foes.push(type === 'thornbeak' ? [type, level + 2, 2.5, 1 + past % 2] : [type, level, type === 'goblin' ? 1.4 : 3]); }
  return { foes, says: pick(['the gate will not close', 'the crowd wants more', 'still they come', 'no end to them']) };
}
function announce(text, sub) { showMsg(text, sub); SFX.gong(); }
function startRound(n) {
  clearRound(n); net.roundBegins(n);
  const { foes: list, says } = ROUNDS[n - 1] || endlessRound(n), title = n === LAST_ROUND ? 'THE LAST ROUND' : 'ROUND ' + toRoman(n); let wait = 1.2;
  list.forEach(([type, level, gap = 1.8, kind], i) => { if (i) wait += gap; const x = (i - (list.length - 1) / 2) * 0.7; kind === undefined ? spawnEnemy(type, level, x, wait) : spawnEnemy(type, level, x, wait, kind); });
  net.roundSays(title, says); announce(title, says);
}
// a guest in someone else's fight: the host's rounds come to him (net.js)
function followRound(n, fresh) {
  if (fresh) { closeSheet(); if (paused) resumeGame(); if (xrActive && vr.menuOpen) vr.closeMenu(); $('overlay').classList.add('hidden'); goFullscreen(); resetHero(); if (!xrActive) lockPointer(); }
  else { if (P.state === 'dead') revive(); P.hp = Math.min(P.maxHp, P.hp + (game.healLeft || 0)); }
  game.healLeft = 0; clearRound(n);
}
function onBeastDeath() {
  if (net.guest) return; // the host says when a round is won
  if (beasts.every(e => e.dead) && game.state === 'play') { startBreather(); net.breather(); }
}
function startBreather() {
  game.state = 'between'; game.betweenT = 4.2;
  // the breather heals: the same 45% as ever, but it flows back into the bar over the pause instead of landing at
  // the next gong, so "catch your breath" is something you see
  game.healLeft = Math.min(P.maxHp - P.hp, P.maxHp * 0.45);
  game.victoryT = 0.6;
  if (game.round === LAST_ROUND) { noteBest(); if (firstRound === 1 && !won) { won = true; try { localStorage.setItem('arena-won', '1'); } catch (e) { /* storage unavailable */ } } game.betweenT = net.on ? 9 : 5.5; } // the arena is won: time to enjoy it
}
// co-op: who fell in a round that the others won gets up again in the breather
function revive() { Object.assign(P, { state: 'getup', t: 0, hp: 1, pain: 0, iframes: 1 }); game.healLeft = P.maxHp * 0.45; }
// the furthest round ever reached, kept in this browser: the game-over card shows it, and marks a new one
let bestRound = 0, won = false; try { bestRound = +localStorage.getItem('arena-best') || 0; won = !!localStorage.getItem('arena-won'); } catch (e) { /* storage unavailable */ }
const showBest = () => { $('titleBest').textContent = bestRound > 0 ? (won ? 'You have won the arena' + (bestRound > LAST_ROUND ? '. Your best: round ' + toRoman(bestRound) : '') : 'Your best: round ' + toRoman(bestRound) + (bestRound <= LAST_ROUND ? ' of ' + toRoman(LAST_ROUND) : '')) : ''; }; // on the title screen
showBest();
function noteBest() { // true if this round is further than ever
  if (game.round <= bestRound || firstRound !== 1) return false;
  bestRound = game.round; try { localStorage.setItem('arena-best', String(bestRound)); } catch (e) { /* storage unavailable */ } return true;
}
// all rounds won (alone; in company the fight simply goes on): rest on it, or fight on without end
function arenaWon() {
  game.state = 'won'; showBest(); SFX.gong();
  if (xrActive) vr.openMenu('won'); else showOverlay('won');
}
function fightOn() { if (game.state !== 'won') return; $('overlay').classList.add('hidden'); startRound(game.round + 1); if (!xrActive) lockPointer(); }
const FALLEN_TIPS = ['Parry an orb\'s bolt and it flies back at the orb.', 'A skeleton\'s shield stops light cuts from the front. Get round him, or break it with a heavy blow.', 'When the cave elf vanishes, turn round and raise your guard.', 'Goblins are brave in a pack. Put one down first, then the next.', 'Watch the eyes: they flare before every strike.', 'Parry the pecks, step back from the charge, then punish the recovery.', 'Wait for the blade to glint before you strike again.', 'Get behind a beast: a cut in the back always staggers it.'];
let fallenN = 0;
function onPlayerDeath() { if (!net.fell()) gameOver(); }
function gameOver() {
  game.state = 'dead'; game.deadT = 0; // (the thud comes when he hits the ground: fallBack)
  const prevBest = bestRound, newBest = noteBest();
  setTimeout(() => {
    if (game.state !== 'dead') return; // in co-op the host may have started again already
    if (xrActive) { vr.openMenu('fallen'); return; }
    $('fallenRound').textContent = 'You reached round ' + toRoman(game.round) + '.';
    $('fallenBest').textContent = newBest ? (prevBest ? 'A new best!' : '') : 'Your best: round ' + toRoman(prevBest);
    $('fallenBest').classList.toggle('newbest', newBest);
    $('fallenTip').textContent = FALLEN_TIPS[fallenN++ % FALLEN_TIPS.length];
    showBest(); showOverlay('fallen');
  }, 2200);
}
// the hero back on his feet at his mark, and the last fight's traces gone
function resetHero() {
  Object.assign(P, { hp: P.maxHp, st: P.maxSt, state: 'idle', t: 0, combo: 0, ghostHp: P.maxHp, iframes: 0, pain: 0, jy: 0, vy: 0,
    queued: null, pendingAtk: null, atkBuf: null, chainGrace: 0, comboT: 0, mercyT: 0 });
  hero.bladeMat.emissive.setRGB(0, 0, 0); trail.samples.length = 0; hitStop = slowMo = shake = 0; // a restart can cut a swing or a hit short
  P.pos.set([0, 1.7, -1.7, 3.4][net.slot], 0, 7); P.vel.set(0, 0, 0); P.yaw = Math.PI; // companions side by side
  hero.root.rotation.x = 0; hero.root.position.y = 0;
  for (const d of [...decals, ...pools]) d.visible = false;
  cast.clear(); foes.clear();
  Marks.clear(); squash(P, -(P.sq || 0)); punch.off.set(0, 0, 0); punch.vel.set(0, 0, 0); punch.fov = 0;
  if (xrActive) vr.reset();
}
const firstRound = Math.max(1, Math.floor(+new URLSearchParams(location.search).get('round')) || 1); // ?round=4 starts there, to try a later foe
function resetGame() { resetHero(); startRound(firstRound); }
// back to the title screen from a paused or lost fight
function quitToTitle() {
  net.leave();
  if (paused) { paused = false; $('pause').classList.add('hidden'); Music.duck(false); last = performance.now(); }
  resetHero();
  for (const e of beasts) e.dispose();
  beasts.length = 0; lockTarget = null;
  P.drawn = false; setSwordInHand(false); setShieldOnArm(false); cast.clear(); foes.clear();
  game.state = 'title'; game.round = game.victoryT = game.healLeft = 0; game.msgT = 1e-6; // the next step clears any message
  pressed.clear();
  showOverlay('title');
}
function toRoman(n) { const r = [[10, 'X'], [9, 'IX'], [5, 'V'], [4, 'IV'], [1, 'I']]; let s = ''; for (const [v, c] of r) while (n >= v) { s += c; n -= v; } return s; }

function showOverlay(id) { // 'title', 'party', 'fallen' or 'won'
  for (const k of ['title', 'party', 'fallen', 'won']) $(k).classList.toggle('hidden', k !== id);
  $('overlay').classList.toggle('dead', id === 'fallen');
  $('overlay').classList.remove('hidden');
  if (document.pointerLockElement) document.exitPointerLock();
}
function begin() {
  initAudio();
  goFullscreen();
  $('overlay').classList.add('hidden');
  resetGame();
  lockPointer();
}
$('startBtn').onclick = $('againBtn').onclick = begin; $('onBtn').onclick = fightOn;
$('partyBtn').onclick = () => { showOverlay('party'); $('partyHost').focus({ preventScroll: true }); };

// ============================================================ pause menu
// res: 'auto' (adapts to the frame rate) or a fixed share of the full resolution. Phones start without light shafts.
const settings = { sens: 1, sound: 0.6, bright: 1, shake: 1, weather: 'dynamic', res: 'auto', perf: false, shafts: !TOUCH, controls: 'classic', vrMove: 'both', vrTurn: 'snap', vrHand: 'right', char: 'swordsman' };
try { Object.assign(settings, JSON.parse(localStorage.getItem('arena-settings') || '{}')); } catch (e) { /* storage unavailable */ }
// brightness (like medieval-sim's): scales the tone-mapping exposure, so it lifts the gloom without washing out the sky
const applyBright = () => Daylight.update(); // brightness scales the exposure, which the time of day also sets
applyBright();
const saveSettings = () => { if (!TOUCH) settings[settings.controls === 'gothic' ? 'lockG' : 'lockC'] = lockOn; try { localStorage.setItem('arena-settings', JSON.stringify({ ...settings, music: Music.volume, lockOn, lockV: 2 })); } catch (e) { /* ignore */ } };
try { const st = JSON.parse(localStorage.getItem('arena-settings') || '{}'); if (typeof st.lockOn === 'boolean' && st.lockV === 2) lockOn = st.lockOn; /* older saves stored the old always-on default */ if (typeof st.music === 'number') Music.setVolume(st.music); } catch (e) { /* ignore */ }
let paused = false, resumeGuard = 0;
const canPause = () => (game.state === 'play' || game.state === 'between') && $('overlay').classList.contains('hidden');
function pauseGame() {
  if (paused || !canPause()) return;
  paused = true;
  for (const k in keys) keys[k] = false; mouseR = false; mouseL = false; touch.reset?.();
  $('pauseRound').textContent = 'Round ' + toRoman(game.round);
  $('pause').classList.remove('hidden');
  if (document.pointerLockElement) document.exitPointerLock();
  Music.duck(true);
}
function resumeGame() {
  if (!paused) return;
  paused = false; resumeGuard = performance.now();
  closeSheet(); $('pause').classList.add('hidden');
  Music.duck(false);
  last = performance.now();
  lockPointer();
}
// build stamp (version.js), shown on the loading, title and pause screens so you can tell which version is deployed
{ // shown in the player's own time zone
  const d = new Date(BUILD.date);
  $('build').textContent = `Build ${BUILD.build} · ${isNaN(d) ? BUILD.date : d.toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}`;
}
$('resumeBtn').onclick = resumeGame;
$('restartBtn').onclick = () => { resumeGame(); resetGame(); };
for (const b of document.querySelectorAll('[data-quit]')) b.onclick = quitToTitle;
// a choice that throws the fight away asks once more: the first press only changes the button's words, for 4 seconds
for (const b of document.querySelectorAll('[data-sure]')) {
  const go = b.onclick, label = b.textContent; let t = 0;
  const calm = () => { clearTimeout(t); t = 0; b.textContent = label; b.classList.remove('sure'); };
  b.onclick = () => { if (t) { calm(); go(); } else { b.textContent = b.dataset.sure; b.classList.add('sure'); t = setTimeout(calm, 4000); } };
  b.addEventListener('blur', () => { if (t) calm(); });
}
// ---- the settings and controls sheet, opened over the title, pause and game-over screens
const TABS = ['controls', 'game', 'sound', 'display'];
let sheetFrom = null;
const sheetOpen = () => !$('sheet').classList.contains('hidden');
function showTab(id) {
  for (const k of TABS) { const on = k === id, t = $('tab-' + k); $('pg-' + k).hidden = !on; t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1; }
  document.querySelector('#sheet .pages').scrollTop = 0;
}
// a slider paints its own filled part and says its value
function paintRange(e) {
  e.style.setProperty('--v', (e.value - e.min) / (e.max - e.min) * 100 + '%');
  e.nextElementSibling.textContent = Math.round(e.value * 100) + '%';
}
const RANGES = [...document.querySelectorAll('#sheet input[type=range]')];
for (const e of RANGES) e.addEventListener('input', () => paintRange(e));
function openSheet(id) {
  $('optMusic').value = Music.volume; $('optSound').value = settings.sound; $('optSens').value = settings.sens; $('optLock').checked = lockOn;
  $('optBright').value = settings.bright; $('optShake').value = settings.shake ?? 1; $('optWeather').value = settings.weather; $('optShafts').checked = settings.shafts !== false;
  $('optRes').value = String(settings.res); $('optPerf').checked = !!settings.perf; $('optControls').value = gothic() ? 'gothic' : 'classic';
  $('optVrMove').value = settings.vrMove || 'both'; $('optVrTurn').value = settings.vrTurn || 'snap'; $('optVrHand').value = settings.vrHand || 'right';
  RANGES.forEach(paintRange);
  sheetFrom = document.activeElement; showTab(id);
  $('sheet').classList.remove('hidden');
  for (const k of ['overlay', 'pause']) $(k).inert = true;
  $('tab-' + id).focus({ preventScroll: true });
}
function closeSheet() {
  if (!sheetOpen()) return;
  $('sheet').classList.add('hidden');
  for (const k of ['overlay', 'pause']) $(k).inert = false;
  sheetFrom?.focus?.({ preventScroll: true }); sheetFrom = null;
}
for (const b of document.querySelectorAll('[data-sheet]')) b.onclick = () => openSheet(b.dataset.sheet);
for (const k of TABS) $('tab-' + k).onclick = () => showTab(k);
$('sheetClose').onclick = closeSheet;
$('sheet').addEventListener('click', e => { if (e.target === $('sheet')) closeSheet(); }); // a tap beside it closes it
// ---- menus without a mouse: arrows (or the d-pad / left stick) move between the choices, Enter (A) picks, Esc (B) goes back
const openMenu = () => (sheetOpen() ? $('sheet') : paused ? $('pause') : !$('overlay').classList.contains('hidden') ? $('overlay') : null);
const menuItems = m => [...m.querySelectorAll('button, input, select')].filter(e => e.tabIndex >= 0 && e.offsetParent !== null);
const mainButton = m => [...m.querySelectorAll('.btn.main')].find(e => e.offsetParent !== null);
function menuMove(dx, dy) {
  const m = openMenu(), f = document.activeElement; if (!m) return;
  if (!m.contains(f)) { (mainButton(m) || menuItems(m)[0])?.focus(); return; }
  if (dx && f.getAttribute('role') === 'tab') { const k = TABS[(TABS.indexOf(f.dataset.tab) + dx + TABS.length) % TABS.length]; showTab(k); $('tab-' + k).focus(); return; }
  if (dx && f.type === 'range') { dx > 0 ? f.stepUp() : f.stepDown(); f.dispatchEvent(new Event('input')); return; }
  if (dx && f.tagName === 'SELECT') { const i = clamp(f.selectedIndex + dx, 0, f.options.length - 1); if (i !== f.selectedIndex) { f.selectedIndex = i; f.dispatchEvent(new Event('change')); } return; }
  // the nearest choice in that direction, by where it stands on the screen
  const c = e => { const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }, [fx, fy] = c(f);
  let best = null, bd = 1e9;
  for (const e of menuItems(m)) {
    if (e === f) continue;
    const [x, y] = c(e), along = (x - fx) * dx + (y - fy) * dy, off = Math.abs((x - fx) * dy) + Math.abs((y - fy) * dx);
    if (along < 8 || (dx && off > 20)) continue;
    const d = along + off * 0.2; if (d < bd) { bd = d; best = e; }
  }
  if (best) { best.focus(); best.scrollIntoView({ block: 'nearest' }); }
  else if (dy && m === $('sheet')) document.querySelector('#sheet .pages').scrollTop += dy * 80; // the list of controls has nothing to land on
}
function menuPick() {
  const m = openMenu(), f = document.activeElement; if (!m) return;
  if (m.contains(f) && f !== m) f.tagName === 'SELECT' ? menuMove(1, 0) : f.click(); else mainButton(m)?.click();
}
function menuBack() { if (sheetOpen()) closeSheet(); else if (paused) resumeGame(); else if (!net.on && $('party').offsetParent) $('partyBack').click(); }
function menuKey(e) {
  if (e.ctrlKey || e.altKey || e.metaKey) return;
  const d = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.code], f = document.activeElement;
  if (f?.type === 'text' && !(d && d[1]) && e.code !== 'Escape') { if (e.key === 'Enter' && !e.repeat) $(f.dataset.enter)?.click(); return; } // typing
  if (d) { e.preventDefault(); menuMove(...d); }
  else if (e.code === 'Escape') { if (!e.repeat) menuBack(); }
  else if (e.code === 'Enter' || e.code === 'NumpadEnter') { e.preventDefault(); if (!e.repeat) menuPick(); }
  else if (e.code === 'KeyM' && !e.repeat && f?.tagName !== 'SELECT') toggleMute();
  else if (e.code === 'KeyN' && !e.repeat && f?.tagName !== 'SELECT') Music.toggle();
}
const toggleMute = () => { if (master) master.gain.value = master.gain.value > 0 ? 0 : settings.sound; };
$('optMusic').oninput = e => { Music.setVolume(+e.target.value); saveSettings(); };
$('optSound').oninput = e => { settings.sound = +e.target.value; if (master) master.gain.value = settings.sound; saveSettings(); };
$('optSens').oninput = e => { settings.sens = +e.target.value; saveSettings(); };
$('optLock').onchange = e => { lockOn = e.target.checked; saveSettings(); };
$('optControls').onchange = e => { saveSettings(); settings.controls = e.target.value; applyControls(); saveSettings(); $('optLock').checked = lockOn; };
$('optShake').oninput = e => { settings.shake = +e.target.value; saveSettings(); };
$('optBright').oninput = e => { settings.bright = +e.target.value; applyBright(); saveSettings(); };
$('optWeather').onchange = e => { settings.weather = e.target.value; saveSettings(); };
$('optShafts').onchange = e => { settings.shafts = e.target.checked; saveSettings(); };
$('optRes').onchange = e => { settings.res = e.target.value === 'auto' ? 'auto' : +e.target.value; applyResSetting(); saveSettings(); };
$('optPerf').onchange = e => { settings.perf = e.target.checked; perfEl.style.display = settings.perf ? 'block' : 'none'; saveSettings(); };
$('optVrMove').onchange = e => { settings.vrMove = e.target.value; saveSettings(); vr.refreshMenu?.(); };
$('optVrTurn').onchange = e => { settings.vrTurn = e.target.value; saveSettings(); vr.refreshMenu?.(); };
$('optVrHand').onchange = e => { settings.vrHand = e.target.value; saveSettings(); vr.refreshMenu?.(); };
// losing pointer lock (the browser eats the first Esc press) or the window losing focus pauses the game
document.addEventListener('pointerlockchange', () => {
  if (xrActive) return;
  if (document.pointerLockElement) { pointerLockWorks = true; if (openMenu()) { document.exitPointerLock(); return; } } // granted late, with a menu already up
  if (!document.pointerLockElement && performance.now() - resumeGuard > 300) pauseGame();
});
// a refused lock (e.g. right after Esc, or an embed without the permission): clicks go back to striking
document.addEventListener('pointerlockerror', () => { pointerLockWorks = false; });
addEventListener('blur', () => { if (!xrActive) pauseGame(); });
// a hidden tab goes silent (medieval-sim does the same), so two open tabs never play over each other
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { if (!xrActive) pauseGame(); AC?.suspend(); } else AC?.resume();
});

// ============================================================ input
const keys = {}; const pressed = new Set(); let mouseR = false, pointerLockWorks = false;
// Two desktop control schemes (pause menu → Controls):
// - classic (default): click LMB or J to strike (hold A / D while striking for a side cut, click again as the blade
//   glints to chain), hold RMB or K to parry, Q / E strafe, Space jumps (locked on: steps back);
// - gothic: medieval-sim's action key, below: hold LMB / E to focus, then W / A / D strike and S guards.
const gothic = () => settings.controls === 'gothic';
// Each scheme keeps its own lock-on choice. Classic works as the game first did: lock-on comes on by itself whenever
// the sword is drawn (Tab turns it off); gothic locks on only while the action key is held, unless Tab keeps it on.
function applyControls() {
  document.body.classList.toggle('ctl-gothic', gothic());
  if (typeof settings.lockG !== 'boolean') settings.lockG = lockOn; // the choice saved before the schemes split
  if (typeof settings.lockC !== 'boolean') settings.lockC = true;
  if (!TOUCH) lockOn = gothic() ? settings.lockG : settings.lockC;
}
applyControls();
// The action key (medieval-sim's modern scheme): left mouse or E. Holding it locks on to the beast in front; with the
// sword out, W / A / D then strike forward / left / right (press again to chain) and S guards. Pressing it while a
// direction is already held strikes at once. A quick click on its own also strikes forward.
let mouseL = false, actT = 0, actUsed = false, spaceT = 0, spaceStrafed = false;
const actionHeld = () => gothic() && (mouseL || !!keys.KeyE);
// Space and the right mouse button are the same control: locked on, a step back at once; otherwise the strafe modifier
// while held (with A / D), and a quick tap jumps
const spaceHeld = () => !!keys.Space || (gothic() && mouseR);
function spaceDown(otherHeld) {
  if (otherHeld) return; // the other of the two is already down
  spaceT = performance.now(); spaceStrafed = false;
  if (lockTarget || P.state === 'down') pressed.add('Space');
}
function spaceUp() {
  if (spaceHeld()) return;
  if (!spaceStrafed && !lockTarget && P.state !== 'down' && performance.now() - spaceT < 350) pressed.add('Space'); // a tap: jump
}
const ACT_DIRS = { KeyW: 'AtkF', ArrowUp: 'AtkF', KeyA: 'AtkL', ArrowLeft: 'AtkL', KeyD: 'AtkR', ArrowRight: 'AtkR' };
function actionPress() {
  if (actionHeld()) return; // the other action input is already down
  actT = performance.now(); actUsed = false;
  // holding the action key with the sword sheathed draws it; a strike asked for meanwhile follows the draw
  if (!P.drawn && P.state !== 'draw' && (game.state === 'play' || game.state === 'between')) pressed.add('Draw');
  const held = Object.keys(ACT_DIRS).find(k => keys[k]);
  if (held) { pressed.add(ACT_DIRS[held]); actUsed = true; }
}
// the action key only focuses (draws the sword and locks on while held): letting go never strikes
function actionRelease() {}
// Ctrl draws the sword, and browsers never let a page block Ctrl+W: ask before the tab closes mid-fight
addEventListener('beforeunload', e => { if (game.state === 'play' || game.state === 'between') { e.preventDefault(); e.returnValue = ''; } });
addEventListener('keydown', e => {
  if (openMenu()) { menuKey(e); return; }
  if (['Tab', 'Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
  if (e.ctrlKey && game.state !== 'title' && !paused) e.preventDefault(); // Ctrl+S, Ctrl+D… (Ctrl+W can't be stopped)
  if (!keys[e.code]) {
    pressed.add(e.code);
    if (e.code === 'KeyE' && !paused && gothic()) actionPress();
    if (e.code === 'Space') { pressed.delete('Space'); spaceDown(gothic() && mouseR); }
    if (ACT_DIRS[e.code] && actionHeld()) { pressed.add(ACT_DIRS[e.code]); actUsed = true; }
    if (e.code === 'KeyS' && actionHeld()) actUsed = true;
    if (e.code === 'ControlLeft' || e.code === 'ControlRight') pressed.add('Draw');
  }
  keys[e.code] = true;
  if (e.code === 'Escape') { pauseGame(); return; }
  if (e.code === 'Tab') { lockOn = !lockOn; saveSettings(); }
  if (e.code === 'KeyH') { const on = getComputedStyle($('help')).display !== 'none'; document.body.classList.toggle('helpOn', !on); document.body.classList.toggle('helpOff', on); }
  if (e.code === 'KeyM') toggleMute();
  if (e.code === 'KeyN') Music.toggle();
});
addEventListener('keyup', e => {
  keys[e.code] = false; if (e.code === 'KeyE') actionRelease();
  if (e.code === 'Space' && !(gothic() && mouseR)) spaceUp();
});
addEventListener('blur', () => { for (const k in keys) keys[k] = false; mouseR = false; mouseL = false; });
addEventListener('mousedown', e => {
  if (game.state === 'title' || openMenu()) return;
  if (!document.pointerLockElement && e.target.closest?.('button, input, select, a, label, #touch .tb')) return; // menu and touch buttons
  if (document.pointerLockElement !== renderer.domElement) {
    lockPointer();
    // The click that takes the mouse back (after Esc, alt-tab, a click outside the game) only does that: it used to
    // swing the sword too. Only where pointer lock is known to work, so a page that can't lock still fights on clicks.
    if (pointerLockWorks) { e.preventDefault(); return; }
  }
  if (e.button === 0) { if (gothic()) { actionPress(); mouseL = true; } else pressed.add('Attack'); } // classic: a click strikes
  if (e.button === 2) { mouseR = true; if (gothic()) spaceDown(!!keys.Space); } // classic: held, it parries
  if (e.button === 1) { lockOn = !lockOn; saveSettings(); e.preventDefault(); }
});
addEventListener('mouseup', e => { if (e.button === 2 && mouseR) { mouseR = false; if (gothic()) spaceUp(); } if (e.button === 0 && mouseL) { mouseL = false; actionRelease(); } });
addEventListener('contextmenu', e => e.preventDefault());
let camYaw = Math.PI, camPitch = 0.3, camDist = 4.8, lookBack = false, camSide = 0;
addEventListener('mousemove', e => {
  if (document.pointerLockElement !== renderer.domElement) return;
  const mx = e.movementX, my = e.movementY;
  if (Math.abs(mx) > 300 || Math.abs(my) > 300) return; // Chrome on Windows sometimes reports huge bogus jumps under pointer lock
  look(mx, my);
});
// mouse (and the touch look-pad): turns the hero and tilts the camera; locked on, a quick sideways flick switches beast
function look(mx, my) {
  if (currentTarget()) { // locked on: the mouse doesn't turn the hero, but a quick flick switches target
    flickX += mx * settings.sens;
    if (Math.abs(flickX) > 140 && flickCd <= 0) { if (switchTarget(Math.sign(flickX))) flickCd = 0.35; flickX = 0; }
  } else if (!isDown() && P.state !== 'attack') P.yaw -= mx * 0.0024 * settings.sens;
  camPitch = clamp(camPitch + my * 0.0018 * settings.sens, -0.75, 0.85);
}
// raw (unaccelerated) mouse deltas where the browser supports them, so turning doesn't depend on OS mouse acceleration
function lockPointer() {
  const el = renderer.domElement;
  try { const r = el.requestPointerLock?.({ unadjustedMovement: true }); if (r && r.catch) r.catch(() => el.requestPointerLock?.()?.catch?.(() => {})); }
  catch (e) { try { el.requestPointerLock?.(); } catch (e2) { /* not allowed right now */ } }
}
addEventListener('wheel', e => { camDist = clamp(camDist + Math.sign(e.deltaY) * 0.4, 2.8, 9); }, { passive: true });

// ---- gamepad (the browser's "standard" mapping: Xbox, PlayStation, Switch Pro and most others)
// Left stick moves (click it to run until you let go), right stick looks; locked on, a flick of it switches beast, like
// a mouse flick. X / RB / RT strike (with the left stick pushed sideways: a side cut), LB / LT held parry, A / B jump
// (locked on: step back) and get up, Y draws or sheathes, R3 or View/Select toggles lock-on, the d-pad's left / right
// switch beast and up / down zoom the camera, Start / Menu pauses. In the menus the d-pad or left stick moves, A picks, B goes back, LB / RB change tab.
// Hits and parries rumble the pad where the browser can.
const gamepad = { active: false, stick: { x: 0, y: 0, active: false }, parry: false, sprint: false, buzz: 0 };
(function gamepadInput() {
  const BT = { A: 0, B: 1, X: 2, Y: 3, LB: 4, RB: 5, LT: 6, RT: 7, VIEW: 8, START: 9, L3: 10, R3: 11, UP: 12, DOWN: 13, LEFT: 14, RIGHT: 15 };
  const DZ = 0.18, prev = [];
  let flickArmed = true, lastShake = 0;
  // radial dead zone, rescaled so the stick still reaches full speed
  const stickOf = (x, y) => { const m = Math.hypot(x, y); if (m < DZ) return [0, 0]; const k = Math.min(1, (m - DZ) / (1 - DZ)) / m; return [x * k, y * k]; };
  const stop = () => { Object.assign(gamepad.stick, { x: 0, y: 0, active: false }); gamepad.parry = false; gamepad.sprint = false; };
  // keyboard or mouse use hands the on-screen hints back to them
  const kbm = () => { if (gamepad.active) { gamepad.active = false; document.body.classList.remove('pad'); } };
  addEventListener('keydown', kbm); addEventListener('mousedown', kbm);
  addEventListener('gamepaddisconnected', () => { stop(); kbm(); });
  let navDir = '0,0', navT = 0;
  gamepad.poll = rdt => {
    let gp = null;
    try { for (const p of navigator.getGamepads?.() || []) if (p && p.connected) { if (p.mapping === 'standard') { gp = p; break; } gp = gp || p; } } catch (e) { /* not allowed here */ }
    if (!gp) { if (gamepad.stick.active || gamepad.parry) stop(); return; }
    const held = i => { const b = gp.buttons[i]; return !!b && (b.pressed || b.value > 0.5); };
    const hit = i => held(i) && !prev[i];
    const [lx, ly] = stickOf(gp.axes[0] || 0, gp.axes[1] || 0), [rx, ry] = stickOf(gp.axes[2] || 0, gp.axes[3] || 0);
    const any = gp.buttons.some((b, i) => held(i)) || lx || ly || rx || ry;
    if (any && !gamepad.active) { gamepad.active = true; document.body.classList.add('pad'); }
    try {
      if (openMenu()) {
        stop();
        // d-pad or stick, one step per push, then repeating while it is held
        const dy = held(BT.DOWN) || ly > 0.6 ? 1 : held(BT.UP) || ly < -0.6 ? -1 : 0, dx = dy ? 0 : held(BT.RIGHT) || lx > 0.6 ? 1 : held(BT.LEFT) || lx < -0.6 ? -1 : 0;
        const dir = dx + ',' + dy;
        if (dir !== navDir) { navDir = dir; navT = 0.4; if (dx || dy) menuMove(dx, dy); }
        else if ((dx || dy) && (navT -= rdt) <= 0) { navT = 0.12; menuMove(dx, dy); }
        if (hit(BT.A)) menuPick();
        else if (hit(BT.B)) menuBack();
        else if (hit(BT.START)) { if (paused) resumeGame(); else if (!sheetOpen()) mainButton(openMenu())?.click(); }
        else if (sheetOpen() && (hit(BT.LB) || hit(BT.RB))) { const i = TABS.findIndex(k => !$('pg-' + k).hidden); const k = TABS[(i + (hit(BT.RB) ? 1 : 3)) % 4]; showTab(k); $('tab-' + k).focus(); }
        return;
      }
      if (hit(BT.START)) { stop(); pauseGame(); return; }
      gamepad.stick.x = lx; gamepad.stick.y = ly; gamepad.stick.active = !!(lx || ly);
      if (hit(BT.L3)) gamepad.sprint = true;
      if (!gamepad.stick.active) gamepad.sprint = false;
      gamepad.parry = held(BT.LB) || held(BT.LT);
      if (hit(BT.X) || hit(BT.RB) || hit(BT.RT)) pressed.add('Attack');
      if (hit(BT.A) || hit(BT.B)) pressed.add('Space');
      if (hit(BT.Y)) pressed.add('Draw');
      if (hit(BT.R3) || hit(BT.VIEW)) { lockOn = !lockOn; saveSettings(); }
      if (hit(BT.UP)) camDist = clamp(camDist - 0.6, 2.8, 9); // d-pad up / down: camera in / out, like the mouse wheel
      if (hit(BT.DOWN)) camDist = clamp(camDist + 0.6, 2.8, 9);
      if (currentTarget()) {
        if (hit(BT.LEFT)) switchTarget(-1);
        if (hit(BT.RIGHT)) switchTarget(1);
        // locked on, the right stick doesn't turn the hero: a push to the side switches beast, once per push
        if (Math.abs(rx) > 0.7 && flickArmed) { switchTarget(Math.sign(rx)); flickArmed = false; }
        if (Math.abs(rx) < 0.3) flickArmed = true;
        if (ry) look(0, ry * 700 * rdt);
      } else if (rx || ry) look(rx * 900 * rdt, ry * 700 * rdt); // full tilt: about 2.2 rad/s of turn at the default sensitivity
      // rumble with the camera shake: a hit taken or dealt, a parry
      if (shake > lastShake + 0.05) gp.vibrationActuator?.playEffect?.('dual-rumble', { duration: 60 + shake * 160, strongMagnitude: Math.min(1, shake * 1.2), weakMagnitude: Math.min(1, shake * 0.8) })?.catch?.(() => {});
      // too winded to act: a short, light buzz on the small motor only, unlike a hit's thump
      else if (gamepad.buzz) gp.vibrationActuator?.playEffect?.('dual-rumble', { duration: 70, strongMagnitude: 0, weakMagnitude: 0.45 })?.catch?.(() => {});
      gamepad.buzz = 0;
    } finally {
      lastShake = shake;
      for (let i = 0; i < gp.buttons.length; i++) prev[i] = held(i);
    }
  };
})();

// ---- touch controls: a floating joystick under the left thumb, a look-pad for the right thumb (drag turns the hero and
// tilts the camera; locked on, a quick sideways flick switches beast), and buttons for strike, parry, step back, draw,
// lock-on and pause. They show on phones and tablets, and on any device the moment it is touched.
//
// Held upright (portrait) the controls are simplified for thumbs: the joystick lives in the lower-left quarter, and the
// rest of the screen is one gesture area. Tap = strike (tap again as the blade glints to chain), touch and hold = guard
// (the parry), swipe left / right = a side cut, swipe down = step back (and get up after a knock-down). The sword draws
// itself on the first strike and lock-on is always on; a small button cycles the target.
const touch = { stick: { x: 0, y: 0, active: false }, parry: false, enabled: false, portrait: false };
(function touchControls() {
  const pad = $('tpad'), stick = $('stick'), knob = $('knob'), ring = $('gest'), R = 55;
  let stickId = null, lookId = null, sx = 0, sy = 0, lx = 0, ly = 0;
  let gId = null, gx = 0, gy = 0, gt = 0, gHold = null, gDone = false, gBlock = false;
  function enable() { if (touch.enabled) return; touch.enabled = true; document.body.classList.add('touch'); orient(); }
  function orient() {
    touch.portrait = touch.enabled && innerHeight > innerWidth;
    document.body.classList.toggle('portrait', touch.portrait);
  }
  addEventListener('resize', orient);
  if (TOUCH) enable();
  addEventListener('touchstart', enable, { passive: true, capture: true });
  // …and back off the moment a real mouse is used (a touchscreen laptop, or a tap on a desktop screen), so the touch
  // layer never sits over the game eating mouse clicks. Taps fire pointer events of type 'touch', so they don't count.
  function disable() {
    if (!touch.enabled || TOUCH) return;
    touch.enabled = false; touch.reset?.(); document.body.classList.remove('touch'); orient();
  }
  addEventListener('pointerdown', e => { if (e.pointerType === 'mouse') disable(); }, { capture: true });
  addEventListener('pointermove', e => { if (e.pointerType === 'mouse' && (Math.abs(e.movementX) + Math.abs(e.movementY) > 2 || document.pointerLockElement)) disable(); }, { capture: true });
  const playing = () => !paused && game.state !== 'title';
  const buzz = ms => { try { navigator.vibrate?.(ms); } catch (e) { /* no haptics */ } };
  // tap vs hold is judged by the touch events' own timestamps, so a slow frame on the phone can't turn a tap into a guard
  function gestStart(t, ts) {
    gId = t.identifier; gx = t.clientX; gy = t.clientY; gt = ts; gDone = false; gBlock = false;
    ring.style.left = gx + 'px'; ring.style.top = gy + 'px'; ring.className = 'on';
    clearTimeout(gHold);
    gHold = setTimeout(() => { // still pressing, hardly moved: guard
      if (gId === null || gDone || !playing()) return;
      gBlock = true; touch.parry = true; ring.className = 'on guard'; buzz(12);
    }, 180);
  }
  function gestMove(t) {
    const dx = t.clientX - gx, dy = t.clientY - gy;
    if (gDone || gBlock || Math.hypot(dx, dy) < 38) return;
    gDone = true; clearTimeout(gHold); ring.className = 'on swipe';
    if (!playing()) return;
    if (Math.abs(dx) > Math.abs(dy)) pressed.add(dx < 0 ? 'AtkL' : 'AtkR'); // side cut
    else if (dy > 0) pressed.add('Space');                                 // step back / get up
    else pressed.add('Attack');                                            // swipe up: a strike, like a tap
  }
  function gestEnd(ts, cancelled) {
    clearTimeout(gHold);
    if (gBlock) touch.parry = false;
    // a tap, unless the phone took the touch away (a back swipe, a notification, a call): nobody meant to strike then
    if (!cancelled && !gDone && (!gBlock || ts - gt < 180) && playing()) pressed.add('Attack');
    gId = null; ring.className = '';
  }
  pad.addEventListener('touchstart', e => {
    e.preventDefault();
    for (const t of e.changedTouches) {
      const stickZone = touch.portrait ? t.clientX < innerWidth * 0.5 && t.clientY > innerHeight * 0.5 : t.clientX < innerWidth * 0.45;
      if (touch.portrait && !stickZone) { if (gId === null) gestStart(t, e.timeStamp); continue; }
      if (stickZone && stickId === null) {
        stickId = t.identifier; sx = t.clientX; sy = t.clientY;
        stick.style.left = sx + 'px'; stick.style.top = sy + 'px'; stick.classList.add('on');
        knob.style.transform = ''; touch.stick.active = true; touch.stick.x = touch.stick.y = 0;
      } else if (lookId === null) { lookId = t.identifier; lx = t.clientX; ly = t.clientY; }
    }
  }, { passive: false });
  pad.addEventListener('touchmove', e => {
    e.preventDefault();
    for (const t of e.changedTouches) {
      if (t.identifier === stickId) {
        let dx = t.clientX - sx, dy = t.clientY - sy; const l = Math.hypot(dx, dy);
        if (l > R) { dx *= R / l; dy *= R / l; }
        knob.style.transform = `translate(${dx}px,${dy}px)`;
        touch.stick.x = dx / R; touch.stick.y = dy / R;
      } else if (t.identifier === lookId) {
        if (playing()) look((t.clientX - lx) * 2.2, (t.clientY - ly) * 1.6);
        lx = t.clientX; ly = t.clientY;
      } else if (t.identifier === gId) gestMove(t);
    }
  }, { passive: false });
  const end = e => {
    for (const t of e.changedTouches) {
      if (t.identifier === stickId) { stickId = null; stick.classList.remove('on'); Object.assign(touch.stick, { x: 0, y: 0, active: false }); }
      if (t.identifier === lookId) lookId = null;
      if (t.identifier === gId) gestEnd(e.timeStamp, e.type === 'touchcancel');
    }
  };
  pad.addEventListener('touchend', end); pad.addEventListener('touchcancel', end);
  // buttons: tap actions go through the same `pressed` set as the keyboard; parry is held
  const btn = (id, down, up) => {
    const el = $(id);
    el.addEventListener('touchstart', e => { e.preventDefault(); e.stopPropagation(); el.classList.add('down'); if (playing() || id === 'bPause') down(); }, { passive: false });
    const rel = e => { e.preventDefault(); el.classList.remove('down'); up?.(); };
    el.addEventListener('touchend', rel); el.addEventListener('touchcancel', rel);
  };
  btn('bAtk', () => pressed.add('Attack'));
  btn('bDodge', () => pressed.add('Space'));
  btn('bDraw', () => pressed.add('KeyF'));
  btn('bParry', () => { touch.parry = true; }, () => { touch.parry = false; });
  btn('bLock', () => { lockOn = !lockOn; saveSettings(); });
  btn('bPause', () => { if (paused) resumeGame(); else pauseGame(); });
  btn('bTarget', () => { if (!switchTarget(1)) switchTarget(-1); });
  touch.reset = () => {
    stickId = lookId = gId = null; clearTimeout(gHold); ring.className = '';
    stick.classList.remove('on'); Object.assign(touch.stick, { x: 0, y: 0, active: false }); touch.parry = false;
  };
})();
// on a phone, going full screen gives the arena the whole display (either way up)
function goFullscreen() {
  if (!touch.enabled || document.fullscreenElement) return;
  const el = document.documentElement;
  try { el.requestFullscreen?.({ navigationUI: 'hide' })?.catch(() => {}); } catch (e) { /* not allowed */ }
}

// ============================================================ camera / hud / pops
const pops = [];
function popText(p, text, cls) {
  if (xrActive) { vr.popText(p, text, cls); return; }
  const el = document.createElement('div'); el.className = 'pop ' + cls; el.textContent = text;
  $('pops').appendChild(el); pops.push({ el, p: p.clone().add(new V3(rand(-0.2, 0.2), 0, rand(-0.2, 0.2))), t: 0 });
}
function updatePops(dt) {
  for (let i = pops.length - 1; i >= 0; i--) {
    const o = pops[i]; o.t += dt; o.p.y += dt * 0.9;
    const v = o.p.clone().project(camera);
    const x = (v.x * 0.5 + 0.5) * innerWidth, y = (-v.y * 0.5 + 0.5) * innerHeight;
    const sc = o.t < 0.1 ? 1.5 - o.t * 5 : 1;
    o.el.style.transform = `translate(${x}px,${y}px) translate(-50%,-50%) scale(${sc})`;
    o.el.style.opacity = v.z < 1 ? Math.max(0, 1 - Math.max(0, o.t - 0.5) / 0.5) : 0;
    if (o.t > 1) { o.el.remove(); pops.splice(i, 1); }
  }
}
const camLook = new V3(0, 1.5, 0), camPos = new V3(0, 4, 14);
// The camera's own reaction to a blow: a short shove along it and a snap of the lens, both on a spring in real time, so
// they play through hit stop. Kept apart from `camPos`, which follows the hero, so they never drag the view off him.
const punch = { off: new V3(), vel: new V3(), fov: 0, lens: 0 };
function cameraPunch(dir, power) {
  const k = settings.shake ?? 1; punch.vel.addScaledVector(dir, 1.7 * power * k); punch.vel.clampLength(0, 4); punch.fov = Math.max(punch.fov, 2.4 * power * k);
}
let titleT = 0;
const CALM = matchMedia('(prefers-reduced-motion: reduce)').matches;
function updateCamera(dt) {
  if (game.state === 'title') {
    // in front of the hero, drifting slowly from side to side, with him clear of the menu: to its right on a wide screen,
    // above the buttons on a tall one
    const a = CALM ? 0.3 : 0.3 + Math.sin(time * 0.12) * 0.35, wide = camera.aspect >= 1, r = wide ? 3.6 : 3.4;
    camera.position.set(hero.root.position.x + Math.sin(a) * r, 1.35, hero.root.position.z - Math.cos(a) * r);
    camera.lookAt(hero.root.position.x, wide ? 1.25 : 1.3, hero.root.position.z);
    if (wide) camera.rotateY(Math.atan(Math.tan(camera.fov * Math.PI / 360) * camera.aspect * 0.42)); // him at 42 % of the way from the centre to the right edge
    camPos.copy(camera.position);
    return;
  }
  const target = currentTarget();
  // hold R to look back over your shoulder (medieval-sim's look-back); the view snaps round and snaps back
  const back = !!keys.KeyR && !target && !isDown(), wantYaw = P.yaw + (back ? Math.PI : 0), snap = back !== lookBack;
  lookBack = back;
  camYaw = snap ? wantYaw : dampAng(camYaw, wantYaw, target ? 8.5 : 6.5, dt);
  const hor = camDist * Math.cos(camPitch), h = 1.55 + camDist * Math.sin(camPitch) + P.jy * 0.5; // the camera rises a little with a jump
  // locked on, the camera eases over the hero's right shoulder, so the beast shows beside him instead of behind him
  camSide += ((target ? 1.35 : 0) - camSide) * (1 - Math.exp(-3 * dt));
  const sideV = new V3(-Math.cos(camYaw), 0, Math.sin(camYaw)).multiplyScalar(camSide);
  const cp = new V3(P.pos.x - Math.sin(camYaw) * hor, h, P.pos.z - Math.cos(camYaw) * hor).add(sideV);
  const rl = Math.hypot(cp.x, cp.z);
  const gazeUp = clamp((0.12 - camPitch) * 1.9, 0, 1.38);
  let lost = 0;
  if (rl > 18.0) { // the palisade is in the way
    cp.x *= 18.0 / rl; cp.z *= 18.0 / rl;
    // what it loses in distance it gains in height, or a hero with his back to the wall fills the bottom of the screen
    // and is cut off at the waist; from above, and looking down a little more, he and the beast in front of him both fit
    lost = Math.max(0, hor - Math.hypot(cp.x - P.pos.x, cp.z - P.pos.z)) * (1 - gazeUp / 1.38);
    cp.y += lost * 0.42;
    const k = 0.6 * lost / hor; cp.addScaledVector(sideV, -k); sideV.multiplyScalar(1 - k); // this close, the full shoulder offset pushes him off a narrow screen
  }
  cp.y = Math.max(cp.y, groundH(cp.x, cp.z) + 0.4); // below level the camera hugs the ground and tilts its gaze up instead
  const look = new V3(P.pos.x, 1.45 + P.jy * 0.6, P.pos.z).addScaledVector(new V3(Math.sin(camYaw), 0, Math.cos(camYaw)), 1.2);
  look.add(sideV);
  if (target) look.lerp(new V3(target.pos.x, 1.2, target.pos.z), 0.22 * (1 - gazeUp / 1.38));
  if (target) look.y -= lost * 0.13;
  look.y += Math.tan(gazeUp) * (hor + 1.2);
  if (snap) { camLook.copy(look); camPos.copy(cp); }
  camLook.lerp(look, 1 - Math.exp(-12 * dt));
  camPos.lerp(cp, 1 - Math.exp(-17 * dt)); // damped, but quick: the view keeps up with a step back or a charge
  camera.position.copy(camPos);
  for (let left = dt; left > 0; left -= 0.012) { const h = Math.min(left, 0.012); punch.vel.addScaledVector(punch.off, -260 * h).multiplyScalar(Math.exp(-20 * h)); punch.off.addScaledVector(punch.vel, h); }
  camera.position.add(punch.off); punch.fov *= Math.exp(-9 * dt);
  if (Math.abs(punch.fov - punch.lens) > 0.01) { punch.lens = punch.fov > 0.02 ? punch.fov : 0; fitFov(); camera.fov -= punch.lens; camera.updateProjectionMatrix(); }
  // the Camera shake option scales it (0 turns it off; the pad's rumble is separate and stays). Smooth and quick rather
  // than a new random place every frame, which looked like a stutter on fast screens
  if (shake > 0) {
    const k = shake * 0.1 * (settings.shake ?? 1), q = realT;
    camera.position.add(tmpV.set(Math.sin(q * 61) + 0.5 * Math.sin(q * 97 + 1), Math.sin(q * 71 + 2) + 0.5 * Math.sin(q * 109), Math.sin(q * 53 + 4) + 0.5 * Math.sin(q * 89 + 3)).multiplyScalar(k)); shake = Math.max(0, shake - dt * 2.2);
  }
  camera.position.y = Math.max(camera.position.y, groundH(camera.position.x, camera.position.z) + 0.3);
  camera.lookAt(camLook);
  if (window.__dbgCam) { camera.position.copy(window.__dbgCam.pos); camera.lookAt(window.__dbgCam.target); } // debug: a fixed view
}
// Gothic-style bars, drawn here rather than taken from Gothic: a frame of dark, worn iron with tapered, riveted ends
// and a sunken channel, and fills of grainy, bevelled colour like Gothic's bar textures. The frame is a CSS
// border-image (the ends keep their shape at any width), and the fills are cut off by clip-path instead of squeezed,
// so their grain doesn't smear as the bar drops.
const SKIN = {}; // the same canvases, for the panels in VR (vr-ui.js)
(function barSkins() {
  const cv = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return [c, c.getContext('2d')]; };
  const W = 256, H = 44, [fc, f] = cv(W, H);
  const shape = () => { f.beginPath(); f.moveTo(2, 22); f.lineTo(20, 3); f.lineTo(W - 20, 3); f.lineTo(W - 2, 22); f.lineTo(W - 20, 41); f.lineTo(20, 41); f.closePath(); };
  shape(); f.save(); f.clip();
  const mg = f.createLinearGradient(0, 3, 0, 41);
  mg.addColorStop(0, '#9b9384'); mg.addColorStop(0.18, '#6d665a'); mg.addColorStop(0.55, '#47413a'); mg.addColorStop(1, '#221d18');
  f.fillStyle = mg; f.fillRect(0, 0, W, H);
  for (let i = 0; i < 900; i++) { f.fillStyle = `rgba(${Math.random() < 0.5 ? '0,0,0' : '255,240,220'},${rand(0.04, 0.16)})`; f.fillRect(rand(0, W), rand(0, H), rand(1, 3), rand(1, 2)); } // pitting
  for (let i = 0; i < 26; i++) { f.strokeStyle = `rgba(20,14,10,${rand(0.15, 0.4)})`; f.lineWidth = rand(0.5, 1.2); const x = rand(0, W), y = rand(3, 41); f.beginPath(); f.moveTo(x, y); f.lineTo(x + rand(-14, 14), y + rand(-2, 2)); f.stroke(); } // scratches
  for (let i = 0; i < 10; i++) { const x = rand(0, W), gr = f.createRadialGradient(x, 30, 0, x, 30, rand(6, 16)); gr.addColorStop(0, 'rgba(110,52,22,.35)'); gr.addColorStop(1, 'rgba(110,52,22,0)'); f.fillStyle = gr; f.fillRect(x - 16, 14, 32, 30); } // rust
  // the sunken channel the fill sits in
  f.fillStyle = '#0d0806'; f.fillRect(24, 10, W - 48, 24);
  const ch = f.createLinearGradient(0, 10, 0, 34); ch.addColorStop(0, 'rgba(0,0,0,.85)'); ch.addColorStop(0.3, 'rgba(0,0,0,0)'); ch.addColorStop(1, 'rgba(255,230,190,.08)');
  f.fillStyle = ch; f.fillRect(24, 10, W - 48, 24);
  f.restore();
  // bevels: a lit upper edge, a dark outline, and the lip around the channel
  shape(); f.strokeStyle = '#0b0705'; f.lineWidth = 2.5; f.stroke();
  f.strokeStyle = 'rgba(235,225,200,.45)'; f.lineWidth = 1; f.beginPath(); f.moveTo(21, 5); f.lineTo(W - 21, 5); f.stroke();
  f.strokeStyle = 'rgba(0,0,0,.9)'; f.strokeRect(24.5, 10.5, W - 49, 23);
  f.strokeStyle = 'rgba(220,205,170,.25)'; f.beginPath(); f.moveTo(24, 34.5); f.lineTo(W - 24, 34.5); f.stroke();
  for (const x of [12, W - 12]) { // rivets on the ends
    const rg = f.createRadialGradient(x - 1.2, 20.5, 0.5, x, 22, 4.5); rg.addColorStop(0, '#d9d0bd'); rg.addColorStop(0.5, '#6d665a'); rg.addColorStop(1, '#1a1511');
    f.fillStyle = rg; f.beginPath(); f.arc(x, 22, 4.2, 0, 7); f.fill();
  }
  SKIN.frame = fc;
  const fill = (top, mid, bot) => {
    const [c, x] = cv(128, 24);
    const gr = x.createLinearGradient(0, 0, 0, 24);
    gr.addColorStop(0, top); gr.addColorStop(0.32, mid); gr.addColorStop(1, bot);
    x.fillStyle = gr; x.fillRect(0, 0, 128, 24);
    for (let i = 0; i < 40; i++) { x.fillStyle = `rgba(0,0,0,${rand(0.05, 0.18)})`; x.fillRect(0, rand(0, 24), 128, rand(0.5, 1.5)); } // fibrous streaks
    for (let i = 0; i < 700; i++) { x.fillStyle = `rgba(${Math.random() < 0.55 ? '0,0,0' : '255,235,210'},${rand(0.04, 0.16)})`; x.fillRect(rand(0, 128), rand(0, 24), rand(1, 2.5), 1); } // grain
    x.fillStyle = 'rgba(255,240,220,.28)'; x.fillRect(0, 4, 128, 1.5); // the glossy bead along the top
    x.fillStyle = 'rgba(0,0,0,.35)'; x.fillRect(0, 22, 128, 2);
    return `url(${c.toDataURL()})`;
  };
  const css = document.documentElement.style;
  css.setProperty('--bar-frame', `url(${fc.toDataURL()})`);
  css.setProperty('--fill-hp', fill('#f0745c', '#c0281b', '#4e0905'));
  css.setProperty('--fill-st', fill('#ece0a0', '#ad9338', '#3e3210'));
  css.setProperty('--fill-foe', fill('#e9875a', '#a8381a', '#3d0f05'));
})();
// Worn UI: the same treatment for the lettering and the menus. A grain layer (specks, pitting, fine scratches) lies over
// every surface; gold lettering is a cast, rubbed gradient; and a wear mask chips and scratches the big letters and
// the buttons, as if the paint had worn off. Applied in index.html through CSS variables.
(function uiSkins() {
  const cv = s => { const c = document.createElement('canvas'); c.width = c.height = s; return [c, c.getContext('2d')]; };
  const url = c => `url(${c.toDataURL()})`, css = document.documentElement.style;
  // grain: transparent, so it darkens and lightens whatever it lies on
  const [gc, g] = cv(256);
  for (let i = 0; i < 2600; i++) { g.fillStyle = `rgba(${Math.random() < 0.6 ? '0,0,0' : '255,240,215'},${rand(0.04, 0.16)})`; g.fillRect(rand(0, 256), rand(0, 256), rand(0.8, 2.4), rand(0.8, 2.2)); }
  for (let i = 0; i < 40; i++) { const x = rand(0, 256), y = rand(0, 256), r = rand(6, 26), gr = g.createRadialGradient(x, y, 0, x, y, r); gr.addColorStop(0, `rgba(0,0,0,${rand(0.05, 0.14)})`); gr.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = gr; g.fillRect(x - r, y - r, 2 * r, 2 * r); } // grime
  for (let i = 0; i < 34; i++) { g.strokeStyle = `rgba(${Math.random() < 0.5 ? '0,0,0' : '255,235,200'},${rand(0.06, 0.16)})`; g.lineWidth = rand(0.5, 1.1); const x = rand(0, 256), y = rand(0, 256), a = rand(-0.5, 0.5); g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * rand(14, 60), y + Math.sin(a) * rand(14, 60)); g.stroke(); }
  css.setProperty('--tex-grain', url(gc)); SKIN.grain = gc;
  // a quieter grain for full-screen backdrops (bright specks there read as falling snow)
  const [bc, b] = cv(256);
  for (let i = 0; i < 1800; i++) { b.fillStyle = `rgba(${Math.random() < 0.85 ? '0,0,0' : '255,240,215'},${rand(0.03, 0.08)})`; b.fillRect(rand(0, 256), rand(0, 256), rand(0.8, 2), rand(0.8, 2)); }
  for (let i = 0; i < 30; i++) { const x = rand(0, 256), y = rand(0, 256), r = rand(10, 40), gr = b.createRadialGradient(x, y, 0, x, y, r); gr.addColorStop(0, `rgba(0,0,0,${rand(0.04, 0.1)})`); gr.addColorStop(1, 'rgba(0,0,0,0)'); b.fillStyle = gr; b.fillRect(x - r, y - r, 2 * r, 2 * r); }
  css.setProperty('--tex-grain-bg', url(bc));
  // wear mask: opaque, with chips, pits and scratches knocked out of it
  const wear = (chips, scratches) => {
    const [c, x] = cv(256);
    x.fillStyle = '#fff'; x.fillRect(0, 0, 256, 256);
    x.globalCompositeOperation = 'destination-out';
    for (let i = 0; i < chips; i++) { x.fillStyle = `rgba(0,0,0,${rand(0.35, 0.95)})`; x.beginPath(); x.ellipse(rand(0, 256), rand(0, 256), rand(0.6, 2.6), rand(0.5, 1.8), rand(0, 3), 0, 7); x.fill(); }
    for (let i = 0; i < scratches; i++) { x.strokeStyle = `rgba(0,0,0,${rand(0.35, 0.8)})`; x.lineWidth = rand(0.6, 1.4); const sx = rand(0, 256), sy = rand(0, 256), a = rand(0, 3.14); x.beginPath(); x.moveTo(sx, sy); x.lineTo(sx + Math.cos(a) * rand(8, 34), sy + Math.sin(a) * rand(8, 34)); x.stroke(); }
    for (let i = 0; i < 400; i++) { x.fillStyle = `rgba(0,0,0,${rand(0.08, 0.3)})`; x.fillRect(rand(0, 256), rand(0, 256), 1, 1); } // fine pitting
    return url(c);
  };
  css.setProperty('--tex-wear', wear(260, 22));       // big lettering
  css.setProperty('--tex-wear-soft', wear(110, 10));  // buttons and small panels
})();
// The HUD is updated every frame, but a DOM write is never free: textContent always replaces the text node, and any
// change re-runs style and layout for the HUD. So the elements are looked up once, and a value is written only when it
// differs from the last one written.
const hudEl = new Map();
const H = (id, sel) => { const k = sel ? id + ' ' + sel : id; let e = hudEl.get(k); if (!e) hudEl.set(k, e = sel ? $(id).querySelector(sel) : $(id)); return e; };
const putText = (el, s) => { if (el.__text !== s) { el.__text = s; el.textContent = s; } };
const putStyle = (el, k, v) => { const c = el.__css || (el.__css = {}); if (c[k] !== v) { c[k] = v; el.style[k] = v; } };
const setBar = (el, v) => putStyle(el, 'clipPath', `inset(0 ${(100 - clamp(v, 0, 1) * 100).toFixed(1)}% 0 0)`);
const THREAT_STATES = new Set(['peckWind', 'peck', 'lungeWind', 'lunge', 'rushWind', 'rush']); let threatEls = null;
// an action refused for want of stamina: the stamina bar flashes red and shakes, once per press
let windedT = 0;
function winded() { if (windedT < 0.2) { SFX.winded(); gamepad.buzz = 1; } windedT = 0.45; } // the breath at most once per flash
// Whose health the bar at the top shows: the locked beast; without a lock the one you cut last (for 4 s), or else the
// nearest, never just the first of the pack.
function shownFoe() {
  const t = currentTarget(); if (t) return t;
  let hit = null, near = null, nd = 1e9;
  for (const e of beasts) {
    if (e.dead || e.state === 'wait') continue;
    if (time - e.lastHit < 4 && (!hit || e.lastHit > hit.lastHit)) hit = e;
    const d = Math.hypot(e.pos.x - P.pos.x, e.pos.z - P.pos.z); if (d < nd) { nd = d; near = e; }
  }
  return hit || near;
}
function updateHUD(dt) {
  windedT = Math.max(0, windedT - dt); H('pst').classList.toggle('winded', windedT > 0);
  P.ghostHp = damp(P.ghostHp, P.hp, 3, dt);
  setBar(H('php', '.fill'), P.hp / P.maxHp);
  setBar(H('php', '.ghost'), P.ghostHp / P.maxHp);
  setBar(H('pst', '.fill'), P.st / P.maxSt);
  putText(H('stance'), P.state === 'down' ? (P.t > 0.7 ? `KNOCKED DOWN — ${touch.portrait ? 'TAP' : touch.enabled ? 'TAP STRIKE' : gamepad.active ? 'PRESS A' : 'SPACE'} TO RISE` : 'KNOCKED DOWN') : P.drawn ? (P.state === 'block' ? 'GUARD' : (currentTarget() ? 'LOCKED · ' : '') + (hero.weapon ? hero.weapon + ' READY' : 'SWORD DRAWN')) : (touch.portrait ? 'UNARMED — TAP TO STRIKE' : touch.enabled ? 'UNARMED — TAP DRAW' : gamepad.active ? 'UNARMED — PRESS Y TO DRAW' : gothic() ? 'UNARMED — PRESS CTRL' : 'UNARMED — CLICK TO DRAW'));
  const tgt = shownFoe();
  const eb = H('ebox');
  if (tgt && game.state !== 'title') {
    putStyle(eb, 'opacity', '1');
    for (const e of beasts) e.ghostHp = damp(e.ghostHp, e.hp, 3, dt); // all of them, so a bird you turn back to doesn't replay an old wound
    setBar(H('ebar', '.fill'), tgt.hp / tgt.maxHp);
    setBar(H('ebar', '.ghost'), tgt.ghostHp / tgt.maxHp);
    putText(H('ename'), beasts.length > 1 ? `${tgt.name} · ${beasts.filter(e => !e.dead).length} LEFT` : tgt.name);
  } else putStyle(eb, 'opacity', '0');
  // a small gold chevron over the locked beast's head
  if (touch.enabled) putStyle(H('touch'), 'visibility', game.state === 'title' || !H('overlay').classList.contains('hidden') ? 'hidden' : '');
  if (touch.enabled) { putText(H('bDodge'), currentTarget() ? 'STEP' : 'JUMP'); H('bLock').classList.toggle('lit', lockOn); putText(H('bDraw'), P.drawn ? 'SHEATHE' : 'DRAW'); }
  const lm = H('lockmark'), lt = currentTarget();
  if (lt && game.state !== 'title') {
    const v = tmpV2.set(lt.pos.x, groundH(lt.pos.x, lt.pos.z) + (lt.tall ? lt.tall + 0.25 : 2.6 * lt.s), lt.pos.z).project(camera);
    const x = (v.x * 0.5 + 0.5) * innerWidth, y = (-v.y * 0.5 + 0.5) * innerHeight + Math.sin(time * 5) * 3;
    putStyle(lm, 'transform', `translate(${(x - 6).toFixed(1)}px,${(y - 12).toFixed(1)}px) rotate(45deg)`); putStyle(lm, 'opacity', v.z < 1 ? '1' : '0');
  } else putStyle(lm, 'opacity', '0');
  // off-screen danger: a beast winding up (or mid-) attack outside the view, or behind the camera, gets a red chevron
  // at the screen edge in its direction, pulsing faster as the strike nears
  const th = threatEls || (threatEls = [...document.querySelectorAll('.threat')]); let ti = 0;
  if (game.state === 'play' && P.state !== 'dead') for (const e of beasts) {
    if (ti >= th.length || e.dead || !THREAT_STATES.has(e.state)) continue;
    const v = tmpV2.set(e.pos.x, groundH(e.pos.x, e.pos.z) + (e.mid ?? 1.2 * e.s), e.pos.z).project(camera);
    const behind = v.z > 1; if (!behind && Math.abs(v.x) < 0.92 && Math.abs(v.y) < 0.92) continue; // on screen: it's visible already
    let dx = behind ? -v.x : v.x, dy = behind ? -v.y : v.y; if (behind && Math.hypot(dx, dy) < 0.05) dy = -1;
    const k = 0.86 / Math.max(Math.abs(dx), Math.abs(dy)); dx *= k; dy *= k;
    const x = (dx * 0.5 + 0.5) * innerWidth, y = (-dy * 0.5 + 0.5) * innerHeight, ang = Math.atan2(-dy, dx) * 180 / Math.PI - 45;
    const el = th[ti++]; putStyle(el, 'transform', `translate(${(x - 11).toFixed(0)}px,${(y - 11).toFixed(0)}px) rotate(${ang.toFixed(0)}deg)`);
    putStyle(el, 'opacity', (0.8 + 0.2 * Math.sin(time * (e.state.endsWith('Wind') ? 14 : 24))).toFixed(2));
  }
  for (; ti < th.length; ti++) putStyle(th[ti], 'opacity', '0');
  const c = H('combo');
  if (P.combo >= 2) { putText(H('combo', '.n'), P.combo + '×'); putText(H('combo', '.t'), 'CHAIN'); putStyle(c, 'opacity', Math.min(1, P.comboT).toFixed(2)); }
  else putStyle(c, 'opacity', '0');
  vignetteA = Math.max(0, vignetteA - dt * 2.5);
  const low = P.hp / P.maxHp < 0.3 && P.state !== 'dead' ? 0.25 + Math.sin(time * 5) * 0.1 : 0;
  putStyle(vignette, 'opacity', Math.max(vignetteA * 0.8, low).toFixed(3));
}

// ============================================================ main loop
let last = performance.now();
const clockEl = { crackle: 0 };
function updateBanners() {
  for (const b of banners) {
    const pos = b.m.geometry.attributes.position, arr = pos.array;
    for (let i = 0; i < arr.length; i += 3) {
      const x = b.base[i], y = b.base[i + 1];
      const amt = (1.2 - y) / 2.4;
      arr[i + 2] = b.base[i + 2] + Math.sin(time * 2.2 + y * 2 + x * 3 + b.ph) * 0.12 * amt;
    }
    pos.needsUpdate = true;
  }
}
// ---- depth pre-pass
// Almost all of the frame time is pixel shading (lit, shadowed, environment-mapped materials, plus the sky and barrier
// shaders). Without help, a pixel is often shaded several times — a far house, then the stands, then the palisade in
// front of it — and the costly sky is shaded behind everything. So each frame first lays down depth for every opaque
// surface with a trivial colourless shader, and only then renders for real: the depth test now rejects every hidden
// fragment before its shader runs, so each pixel is shaded exactly once. The picture is identical.
// One depth material per side × kind of mesh. three.js keeps one compiled program per material; when the same material
// is drawn on a plain mesh and then an instanced one (or one with instance colours, or morph targets), it has to work
// out the program again for every switch — parameters, cache key strings and all — which cost more CPU time and garbage
// than the pre-pass's draws themselves.
const depthMats = new Map();
const depthMat = o => {
  const k = o.material.side * 8 + (o.isInstancedMesh ? 1 : 0) + (o.instanceColor ? 2 : 0) + (o.geometry.morphAttributes.position ? 4 : 0);
  let m = depthMats.get(k);
  if (!m) depthMats.set(k, m = new THREE.MeshBasicMaterial({ colorWrite: false, side: o.material.side, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 })); // nudged back so the real pass always wins ties
  return m;
};
renderer.shadowMap.autoUpdate = false; // the frame is rendered in two passes; the shadow map only needs one update
const prepassed = []; let shadowFrame = 0;
// ---- light shafts (volumetric light in screen space, after GPU Gems 3, ch. 13)
// At a quarter of the resolution, draw the sun as a bright disc with everything solid in front of it in black; then
// blur that radially away from the sun's place on screen and add it over the frame. Whatever stands between the camera
// and the sun (the hero's head, a beast, the palisade, a roof edge) throws visible shafts of light. Skipped entirely when
// the sun is behind the camera, set, or buried in cloud.
const Shafts = (() => {
  const SCALE = 0.2, N = TOUCH ? 28 : 40;
  const rt = new THREE.WebGLRenderTarget(4, 4, { depthBuffer: true });
  const black = new THREE.MeshBasicMaterial({ color: 0x000000, fog: false });
  const sunTex = (() => { const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d');
    const gr = x.createRadialGradient(64, 64, 0, 64, 64, 64); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.12, 'rgba(255,255,255,.9)'); gr.addColorStop(0.35, 'rgba(255,255,255,.25)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = gr; x.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c); })();
  const sunSprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: sunTex, depthWrite: false, depthTest: false, fog: false }));
  sunSprite.scale.setScalar(120); const sunScene = new THREE.Scene(); sunScene.add(sunSprite);
  const mat = new THREE.ShaderMaterial({
    uniforms: { tOcc: { value: rt.texture }, sunPos: { value: new THREE.Vector2() }, strength: { value: 0 }, tint: { value: new THREE.Color() } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: `uniform sampler2D tOcc; uniform vec2 sunPos; uniform float strength; uniform vec3 tint; varying vec2 vUv;
      void main(){
        vec2 d = (vUv - sunPos) * (0.92 / ${N}.0), uv = vUv; float w = 1.0, sum = 0.0;
        for (int i = 0; i < ${N}; i++) { uv -= d; sum += texture2D(tOcc, uv).r * w; w *= 0.972; }
        gl_FragColor = vec4(tint * sum * (strength / ${N}.0), 1.0);
      }`,
    blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, transparent: true,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat); quad.frustumCulled = false;
  const qScene = new THREE.Scene(); qScene.add(quad); const qCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const v = new V3(), fwd = new V3(), clear = new THREE.Color(); let odd = false, fresh = false;
  function size() { rt.setSize(Math.max(4, innerWidth * SCALE | 0), Math.max(4, innerHeight * SCALE | 0)); }
  size(); addEventListener('resize', size);
  function render() {
    const D = Daylight.st, oc = skyU.overcast.value;
    const sunUp = smoothstep(0.0, 0.12, SUN_DIR.y) * (1 - smoothstep(0.25, 0.6, oc)); // none once the sky clouds over (it was still paying for a faint 10 % in rain)
    camera.getWorldDirection(fwd);
    const facing = fwd.dot(SUN_DIR);
    if (sunUp < 0.02 || facing < 0.2 || settings.shafts === false) { fresh = false; return; }
    v.copy(SUN_DIR).multiplyScalar(250).add(camera.position); sunSprite.position.copy(v);
    v.project(camera);
    const off = Math.max(Math.abs(v.x), Math.abs(v.y)), edge = 1 - smoothstep(1.0, 1.6, off);
    const strength = 1.25 * sunUp * edge * smoothstep(0.2, 0.5, facing);
    if (strength < 0.01) { fresh = false; return; }
    mat.uniforms.sunPos.value.set(v.x * 0.5 + 0.5, v.y * 0.5 + 0.5);
    mat.uniforms.strength.value = strength;
    mat.uniforms.tint.value.setRGB(1.0, 0.86, 0.66).lerp(clear.setRGB(1.0, 0.55, 0.28), D.dusk);
    const layers = camera.layers.mask, ac = renderer.autoClear;
    renderer.getClearColor(clear); const ca = renderer.getClearAlpha();
    // the occlusion picture is redrawn every other frame (it's blurred anyway): half the cost
    if ((odd = !odd) || !fresh) {
      renderer.setRenderTarget(rt); renderer.setClearColor(0x000000, 1);
      renderer.autoClear = true; renderer.render(sunScene, camera);                  // the bright sun
      renderer.autoClear = false; camera.layers.set(OCC); scene.overrideMaterial = black;
      renderer.render(scene, camera);                                               // everything solid in front of it, black
      scene.overrideMaterial = null; camera.layers.mask = layers;
      renderer.setRenderTarget(null); renderer.setClearColor(clear, ca); fresh = true;
    }
    renderer.autoClear = false; renderer.render(qScene, qCam);                      // streak it out and add it over the frame
    renderer.autoClear = ac;
    mat.uniforms.tint.value.setRGB(1.0, 0.86, 0.66);
  }
  return { render };
})();
// The layer sort (and the list of meshes for the pre-pass) is rebuilt only when the scene changes (a beast enters, the
// hero model loads) or every second, not walked every frame. Layer 2 marks the light-shaft occluders: the characters
// and anything big; pebbles, straw and arrows stay out of that pass.
const prepassList = []; let sortedFor = -1, sortAge = 0;
const OCC = 2;
function sortLayers() {
  if (xrActive) {
    prepassList.length = 0;
    scene.traverse(o => { if (o.isMesh || o.isPoints || o.isLine || o.isSprite) o.layers.set(0); });
    sortedFor = scene.children.length; sortAge = 0;
    return;
  }
  prepassList.length = 0;
  scene.traverse(o => {
    if (!o.isMesh && !o.isPoints && !o.isLine && !o.isSprite) return;
    const m = o.material;
    if (o.isMesh && !m.transparent && !m.isShaderMaterial && m.depthWrite && m.depthTest && !m.userData.noPrepass) {
      let ch = false; for (let p = o; p; p = p.parent) if (p.userData.occluder) { ch = true; break; }
      if (!o.geometry.boundingSphere) o.geometry.computeBoundingSphere();
      const big = !o.isInstancedMesh && o.geometry.boundingSphere.radius * o.matrixWorld.getMaxScaleOnAxis() > 0.8;
      // The pre-pass pays off for large surfaces only. The hero and the beasts cover little of the screen, and the main
      // pass already draws opaque things front to back, so pre-drawing their ~160 parts saved almost no shading for a
      // lot of draw calls; the same for small loose props. They go straight to the main pass.
      if (ch || (!big && !o.isInstancedMesh)) o.layers.set(1); else { o.layers.set(0); prepassList.push(o); }
      if (ch || big) o.layers.enable(OCC);
    } else o.layers.set(1); // transparent things, particles, lightning, sky, barrier: main pass only
  });
  sortedFor = scene.children.length; sortAge = 0;
}
// ---- VR: a lighter scene to draw twice, 72 times a second (vr-lite.js)
let town = null, skyCubes = null; const townParts = new Set(), isTown = o => townParts.has(o), vrScale = new VRScale();
function prepareVR() { // at load in a headset's own browser, otherwise when VR is first entered
  if (!town) {
    town = buildWorld(renderer, scene, [...townParts]); townParts.add(town.group); sunShadow?.setWorld(town.shade);
    for (const o of townParts) if (o !== town.group) { o.updateMatrix(); o.matrixAutoUpdate = false; }
  }
  skyCubes ||= new SkyCubes(renderer, sky, barrier.dome);
  scene.traverse(o => { const m = o.material; if (m?.transparent && m.side === THREE.DoubleSide) m.forceSinglePass = true; }); // flat things: three.js would draw them twice, and set them up anew each time
}
function lightenVR(on) { if (on) try { prepareVR(); } catch (e) { console.warn('VR runs without its lighter scene', e); } town?.set(on); skyCubes?.set(on); sortByShader(renderer, on); if (!on) for (const f of fighters()) for (const m of f.meshes) setLevel(m, 0); }
const bodies = new WeakMap(), fighterList = [];
// everybody in the arena, and how finely to draw each: by distance, with a little slack so nobody flickers between two
function fighters() {
  fighterList.length = 0; const eye = camWorldPos(tmpV2);
  for (const root of [...beasts.map(e => e.rig.root), ...net.bodies(), vr.armoury]) {
    let b = bodies.get(root);
    if (!b || b.age-- <= 0) { b = { level: b?.level ?? 0, age: 90, meshes: [] }; root.traverse(o => { if (o.isMesh && o.geometry.index?.count > 3000) b.meshes.push(o); }); bodies.set(root, b); }
    const e = root.matrixWorld.elements, d = Math.hypot(e[12] - eye.x, e[14] - eye.z);
    if (root === vr.armoury) b.level = 1; else if (levelAt(d * 0.92) > b.level || levelAt(d * 1.08) < b.level) b.level = levelAt(d);
    fighterList.push(b);
  }
  return fighterList;
}
function drawFrame() {
  if (scene.children.length !== sortedFor || ++sortAge > 60) sortLayers();
  if (xrActive) {
    camera.layers.set(0);
    const xrCam = renderer.xr.getCamera?.();
    if (xrCam) { xrCam.layers.set(0); if (xrCam.cameras) for (const c of xrCam.cameras) c.layers.set(0); }
    for (const f of fighters()) for (const m of f.meshes) setLevel(m, f.level);
    if (sunShadow) sunShadow.update(isTown, m => setLevel(m, 2)); else if ((shadowFrame = (shadowFrame + 1) % 3) === 0) renderer.shadowMap.needsUpdate = true;
    skyCubes?.update();
    renderer.autoClear = true; renderer.render(scene, camera);
    return;
  }
  prepassed.length = 0;
  for (const o of prepassList) { if (!o.parent) continue; prepassed.push(o, o.material); o.material = o.userData.depthMat || (o.userData.depthMat = depthMat(o)); }
  camera.layers.set(0);
  renderer.render(scene, camera);
  for (let i = 0; i < prepassed.length; i += 2) prepassed[i].material = prepassed[i + 1];
  camera.layers.enable(1);
  // Shadows are real, from the sun (or moon) where it stands, which moves every 2 s with the clock (Daylight). The shadow
  // map is re-rendered every other frame: half the cost, and the characters' shadows still follow them smoothly.
  if (sunShadow) sunShadow.update(isTown); else if ((shadowFrame = (shadowFrame + 1) % 2) === 0) renderer.shadowMap.needsUpdate = true;
  renderer.autoClear = false; renderer.render(scene, camera); renderer.autoClear = true;
  Shafts.render();
}
// ---- dynamic resolution, v2
// The first version averaged the frame rate over 2 s and stepped down below 50 fps. That misfired: one hitch in a window
// (the sky reflection being re-taken as clouds roll in, a shader compiled the first time rain falls) dragged the average
// under the line; a browser capping the frame rate (battery saver, a 50 Hz screen, a background tab) looked exactly like
// a slow GPU; and it only stepped back up above 58 fps, which a 60 Hz screen with a little jitter rarely reports.
// Now:
//  · where the browser offers GPU timer queries (EXT_disjoint_timer_query_webgl2), the decision is made on the GPU's own
//    time per frame: shrink only if the GPU can't draw the frame in ~14 ms, grow back while there's room at the next step;
//  · without them, on the median frame time (hitches don't count), and only after two slow windows in a row;
//  · a frame rate pinned at a cap with an idle GPU never shrinks the picture.
// ?perf=1 or F3 shows a readout: fps, frame and GPU times, resolution, weather, and the scaler's last decision.
let daylightT = 0;
let prevNow = performance.now(), frCool = 3, slowWins = 0;
const frTimes = [], gpuTimes = [];
const RES = { last: 'start', gpu: null, fps: 0, frameMs: 0 };
const median = a => { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const GPUT = (() => { // GPU frame timing, if the browser offers it
  const gl = renderer.getContext(), ext = gl.getExtension && gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (!ext || !gl.createQuery) return null;
  let open = null; const pending = [];
  return {
    begin() { if (open || pending.length > 4) return; open = gl.createQuery(); gl.beginQuery(ext.TIME_ELAPSED_EXT, open); },
    end() { if (!open) return; gl.endQuery(ext.TIME_ELAPSED_EXT); pending.push(open); open = null; },
    poll() {
      while (pending.length && gl.getQueryParameter(pending[0], gl.QUERY_RESULT_AVAILABLE)) {
        const q = pending.shift(), ok = !gl.getParameter(ext.GPU_DISJOINT_EXT);
        if (ok) gpuTimes.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
        gl.deleteQuery(q);
      }
      if (gpuTimes.length > 240) gpuTimes.splice(0, gpuTimes.length - 240);
    },
  };
})();
function setRes(pr, why) {
  if (renderer.xr.isPresenting || xrActive) return;
  pixelRatio = pr; renderer.setPixelRatio(pr); renderer.setSize(innerWidth, innerHeight);
  for (const p of particleSystems) p.mat.uniforms.scale.value = pointScale();
  RES.last = why; frCool = 4; frTimes.length = 0; gpuTimes.length = 0;
  (window.__resLog = window.__resLog || []).push(`${new Date().toLocaleTimeString()} ${pr.toFixed(3)}× ${why}`);
}
function adaptResolution(fdt) {
  if (renderer.xr.isPresenting || xrActive) return;
  GPUT?.poll();
  if (!(fdt > 0) || fdt > 0.25) return;           // tab switches and one-off hitches don't count
  frTimes.push(fdt * 1000); frCool -= fdt;
  if (frTimes.reduce((a, b) => a + b, 0) < 2000) return;
  const fms = median(frTimes), gms = gpuTimes.length >= 10 ? median(gpuTimes) : null;
  RES.fps = 1000 / fms; RES.frameMs = fms; RES.gpu = gms; frTimes.length = 0; gpuTimes.length = 0;
  if (window.__noAdapt || frCool > 0 || settings.res !== 'auto') return;
  const pr = pixelRatio, upK = ((pr + 0.125) / pr) ** 2;   // pixels cost ~ the square of the ratio
  if (gms !== null) {                              // decide on the GPU's own time
    if (gms > 14 && pr > (TOUCH ? 0.75 : 0.5)) { slowWins++; if (slowWins >= 2) { slowWins = 0; setRes(Math.max(TOUCH ? 0.75 : 0.5, pr - (gms > 24 ? 0.25 : 0.125)), `GPU ${gms.toFixed(1)} ms`); } }
    else { slowWins = 0; if (gms * upK < 11 && pr < MAX_PR) setRes(Math.min(MAX_PR, pr + 0.125), `GPU ${gms.toFixed(1)} ms, room to grow`); }
    return;
  }
  // no GPU timing: the median frame time; a frame rate pinned to a cap (30/50/60 Hz) with no jitter isn't the GPU
  const capped = [16.67, 20, 33.33].some(c => Math.abs(fms - c) < 0.6);
  // phones get more leeway: a steady 40 fps is fine on a phone, and below 0.75× the picture turns to mush
  const slow = TOUCH ? 28 : 21, grow = TOUCH ? 20 : 17.5, floor = TOUCH ? 0.75 : 0.5;
  if (fms > slow && !capped && pr > floor) { slowWins++; if (slowWins >= 2) { slowWins = 0; setRes(Math.max(floor, pr - (fms > 40 ? 0.25 : 0.125)), `frame ${fms.toFixed(1)} ms`); } }
  else { slowWins = 0; if (fms < grow && pr < MAX_PR) setRes(Math.min(MAX_PR, pr + 0.125), `frame ${fms.toFixed(1)} ms, steady`); }
}
// the readout (?perf=1 or F3)
const perfEl = document.createElement('div');
perfEl.style.cssText = 'position:fixed;right:12px;top:52px;z-index:8;font:11px/1.45 monospace;color:#e8ddc4;background:rgba(0,0,0,.55);padding:6px 9px;pointer-events:none;white-space:pre;display:none';
document.body.appendChild(perfEl);
if (new URLSearchParams(location.search).has('perf') || settings.perf) perfEl.style.display = 'block';
// a fixed resolution from the pause menu (or back to automatic)
// fixed choices are absolute pixel ratios (1× = one rendered pixel per CSS pixel), listed up to what the screen can show
const RES_CHOICES = [...new Set([MAX_PR, 1.5, 1.25, 1, 0.75, 0.5].filter(v => v <= MAX_PR + 1e-6))].sort((a, b) => b - a);
{ const sel = $('optRes'); sel.innerHTML = '<option value="auto">Automatic</option>' + RES_CHOICES.map(v => `<option value="${v}">${+v.toFixed(3)}×${Math.abs(v - MAX_PR) < 1e-6 ? ' (sharpest)' : ''}</option>`).join(''); }
if (settings.res !== 'auto' && !RES_CHOICES.includes(+settings.res)) settings.res = RES_CHOICES.reduce((a, b) => Math.abs(b - settings.res) < Math.abs(a - settings.res) ? b : a);
function applyResSetting() { if (settings.res === 'auto') { RES.last = 'automatic'; frCool = 2; } else setRes(+settings.res, `fixed at ${+(+settings.res).toFixed(3)}×`); }
if (settings.res !== 'auto') applyResSetting();
addEventListener('keydown', e => { if (e.code === 'F3') { e.preventDefault(); perfEl.style.display = perfEl.style.display === 'none' ? 'block' : 'none'; } });
let perfT = 0;
function updatePerf(dt) {
  if (perfEl.style.display === 'none' || (perfT -= dt) > 0) return; perfT = 0.5;
  const w = Weather.wx;
  perfEl.textContent = `${RES.fps.toFixed(0)} fps · frame ${RES.frameMs.toFixed(1)} ms\nGPU ${RES.gpu === null ? (GPUT ? 'measuring…' : 'n/a in this browser') : RES.gpu.toFixed(1) + ' ms'}\nresolution ${pixelRatio.toFixed(3)}× (max ${MAX_PR})\nrain ${w.rain.toFixed(2)} · clouds ${w.cloud.toFixed(2)} · barrier ${Weather.agitation.toFixed(2)}\nlast change: ${RES.last}`;
}
function loop(now, xrFrame) {
  if (!now) now = performance.now();
  // `now` is when the frame began, which after a long load can lie before the `last` set at the end of it. Time must not
  // run backwards then: every eased motion would run away from its target, and the hero's arms fold through his body.
  const rdt = clamp((now - last) / 1000, 0, 0.05); last = now;
  if (xrFrame) vrScale.frame(now, xrFrame, renderer.xr.getReferenceSpace());
  if (xrActive && vr.menuOpen && !net.on) { // (in company the fight doesn't wait for a menu)
    vr.update(rdt, xrFrame);
    Weather.silence();
    if (!window.__noRender) drawFrame();
    pressed.clear();
    return;
  }
  if (paused && !net.on) { gamepad.poll(rdt); Weather.silence(); if (!window.__noRender) drawFrame(); pressed.clear(); return; }
  tick(rdt, xrFrame);
  if (!xrActive) { adaptResolution((now - prevNow) / 1000); prevNow = now; }
  if (!window.__noRender) { if (!xrActive) GPUT?.begin(); drawFrame(); if (!xrActive) GPUT?.end(); } // debug: __noRender = true keeps the page responsive in software-rendered tests
  updatePerf(rdt);
  pressed.clear();
}
// one step of the world, without drawing (rdt: real seconds; dt: game seconds, slowed by hit-stop and slow motion)
function tick(rdt, xrFrame) {
  if (!xrActive) gamepad.poll(rdt);
  else vr.update(rdt, xrFrame);
  let dt = rdt; realT += rdt;
  if (hitStop > 0) { hitStop -= rdt; dt *= 0.06; }
  else if (slowMo > 0 && !net.on) { slowMo -= rdt; dt *= 0.35; }
  time += dt;
  net.update(rdt);

  if (game.state !== 'title') {
    updatePlayer(dt);
    const tg = xrActive ? null : currentTarget(), cand = xrActive ? hero.aimAt : !tg && P.drawn && P.state !== 'dead' ? acquireLock() : null;
    for (const e of beasts) e.hl = e === tg ? 1 : e === cand ? 0.35 : 0;
    if (net.guest) net.follow(rdt); // the host runs them
    else if (!window.__freezeAI) for (const e of beasts) net.on ? net.drive(e, rdt) : e.update(dt); // (one player's hit stop doesn't hold up the others)
    separate(); if (net.host) net.push(separate);
    if (xrActive) vr.postPhysics(dt, rdt);
    if (game.state === 'between') {
      game.betweenT -= rdt;
      if (game.healLeft > 0 && P.state !== 'dead' && game.betweenT < 3.6) { // after the last kill's hit-stop and slow-mo
        const h = Math.min(game.healLeft, P.maxHp * 0.45 / 2.6 * rdt); P.hp = Math.min(P.maxHp, P.hp + h); game.healLeft -= h;
      }
      if (game.betweenT <= 0 && !net.guest) { if (P.state === 'dead') revive(); P.hp = Math.min(P.maxHp, P.hp + (game.healLeft || 0)); game.healLeft = 0; if (game.round === LAST_ROUND && !net.on) arenaWon(); else startRound(game.round + 1); }
    }
  } else {
    applyHero(breathe(atEase(CALM ? 0 : time), CALM ? 0 : time), titleT > 0 ? 6 : 1e4, dt); titleT += dt; // the first frame takes the pose at once
    hero.root.position.set(0, groundH(0, 7), 7); hero.root.rotation.y = Math.PI; plantFeet(dt);
  }
  if ((daylightT -= rdt) <= 0) { daylightT = 2; Daylight.update(); } // the clock moves slowly: a few updates a minute is plenty
  Ambience.update(rdt);
  updateTorches(dt, time);
  grassWind.value += dt * (1 + Weather.rain * 0.6); // a storm blows harder
  Weather.update(dt, time);
  barrier.update(dt, time); skyU.time.value = time;
  clockEl.crackle -= rdt;
  if (clockEl.crackle <= 0 && AC) { clockEl.crackle = rand(0.05, 0.35); SFX.crackle?.(); }
  updateBanners();
  const fighting = game.state === 'play' && beasts.some(e => !e.dead && e.state !== 'wait');
  Music.setTheme(fighting ? 'fight' : Daylight.st.night > 0.5 ? 'night' : 'day');
  fxAdd.update(dt); fxDust.update(dt); fxNorm.update(dt); Marks.update(); updateContacts(); ArenaBolt.update(dt); trail.update(dt); cast.update(dt); foes.update(dt);
  const friend = xrActive ? null : net.watched(); // fallen, you watch a companion fight on
  if (friend) net.asPlayer(friend, () => updateCamera(rdt)); else if (!xrActive) updateCamera(rdt);
  else vr.updateHUD(rdt);
  sky.position.copy(camWorldPos());
  if (!xrActive) { updateHUD(rdt); updatePops(rdt); }
  updateMsg(rdt);
  net.send(rdt);
}

// ============================================================ WebXR / Oculus Quest 2
// Full standalone Quest 2 support inside game.js (no external assets): Touch controllers + optical hand tracking,
// continuous swept sword collision & physical parrying, thumbstick locomotion + parabolic arc teleport, and 3D HUD/menus.
const vr = unseeded(() => {
  const rig = new THREE.Group(); rig.visible = false; rig.rotation.order = 'YXZ'; scene.add(rig);
  const swordMount = new THREE.Group(); swordMount.visible = false; rig.add(swordMount);
  const swordPivot = new THREE.Group(); swordMount.add(swordPivot);

  // Everything held in a controller is placed in WebXR's grip space: -Z runs along the handle towards the thumb, +Y back
  // towards the forearm, and the back of the hand faces +X (right) or -X (left). On the Quest's Touch controllers the plastic
  // handle lies within 2.5 degrees of that Z axis (measured on Meta's models in @webxr-input-profiles), its middle 11 mm to the
  // palm's side and 3 cm down. So the hilt goes straight along it, blade out past the thumb, an edge leading from the knuckles.
  const HANDLE = { x: 0.011, y: 0.001, z: 0.03 };
  const ctrlSwordQuat = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new V3(0, 1, 0), new V3(1, 0, 0), new V3(0, 0, -1)));
  const HAND_CANT = 1.15; // tracked bare hands: how far the blade leans from the forearm's line towards the thumb's side (pi/2 = square)
  const shieldMount = new THREE.Group(); shieldMount.visible = false; rig.add(shieldMount);

  // The player's hands and sleeves (vr-arms.js): fetched once a headset is known to be there, so nobody else waits for them
  let arms = null, armsLoad = null;
  const armsReady = () => armsLoad ||= loadArms({ std, mirrored, anisotropy: 4 }).then(kit => {
    arms = { right: new Arm(kit, 'right'), left: new Arm(kit, 'left') }; rig.add(arms.right.group, arms.left.group); sortedFor = -1;
  }).catch(e => { armsLoad = null; console.warn('vr-arms.glb failed to load, no hands are shown', e); });

  const slots = [0, 1].map(i => {
    const ctrl = renderer.xr.getController(i);
    const grip = renderer.xr.getControllerGrip(i);
    const hand = renderer.xr.getHand(i);
    rig.add(ctrl, grip, hand);
    const s = {
      i, ctrl, grip, hand,
      handedness: null, inputSource: null, isHand: false,
      selectHeld: false, pinchHeld: false, prevBtns: [],
      snapArmed: true, handHoldT: 0,
      hasHandPose: false, handPos: new V3(), handQuat: new THREE.Quaternion(),
      fakeJoints: null,
    };
    const onConnect = e => {
      const src = e.data;
      s.inputSource = src;
      s.handedness = src.handedness || null;
      s.isHand = !!src.hand;
    };
    const onDisconnect = () => {
      s.inputSource = null; s.handedness = null; s.isHand = false;
      s.selectHeld = false; s.pinchHeld = false; s.prevBtns.length = 0;
    };
    ctrl.addEventListener('connected', onConnect);
    ctrl.addEventListener('disconnected', onDisconnect);
    hand.addEventListener('connected', onConnect);
    hand.addEventListener('disconnected', onDisconnect);
    ctrl.addEventListener('selectstart', () => { s.selectHeld = true; if (state.menuOpen) state.menuClickPending = s.handedness || 'right'; });
    ctrl.addEventListener('selectend', () => { s.selectHeld = false; });
    hand.addEventListener('pinchstart', () => { s.pinchHeld = true; if (state.menuOpen) state.menuClickPending = s.handedness || 'right'; });
    hand.addEventListener('pinchend', () => { s.pinchHeld = false; });
    return s;
  });

  // Teleport arc + pulsing target ring
  const TP_STEPS = 24;
  const tpPositions = new Float32Array((TP_STEPS + 1) * 3);
  // the arc is a flat ribbon that fades in from the hand
  const UI = makeUi(SKIN), tpRibbon = new Float32Array((TP_STEPS + 1) * 6), tpFade = new Float32Array((TP_STEPS + 1) * 8).fill(1), tpIdx = [];
  for (let i = 0; i <= TP_STEPS; i++) { tpFade[i * 8 + 3] = tpFade[i * 8 + 7] = Math.min(1, i / 3) * 0.85; if (i < TP_STEPS) tpIdx.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2); }
  const tpGeo = new THREE.BufferGeometry(); tpGeo.setIndex(tpIdx);
  tpGeo.setAttribute('position', new THREE.BufferAttribute(tpRibbon, 3)); tpGeo.setAttribute('color', new THREE.BufferAttribute(tpFade, 4));
  const uiMat = o => new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false, fog: false, ...o }); // drawn in its own colours, not the scene's light
  const uiTex = cv => { const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return t; };
  const tpMat = uiMat({ color: 0xf0cf8a, vertexColors: true, side: THREE.DoubleSide });
  const tpLine = new THREE.Mesh(tpGeo, tpMat); tpLine.frustumCulled = false; tpLine.visible = false; scene.add(tpLine);
  const tpRingMat = uiMat({ color: 0xf0cf8a, map: uiTex(UI.ring()) });
  const tpRing = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.1).rotateX(-Math.PI / 2), tpRingMat); tpRing.visible = false; scene.add(tpRing);

  // Laser pointer for 3D VR menu
  const laserGeo = new THREE.CylinderGeometry(0.0011, 0.0026, 1, 6, 1, true).rotateX(Math.PI / 2).translate(0, 0, 0.5); // a beam along +Z that thins and fades
  { const p = laserGeo.attributes.position, c = new Float32Array(p.count * 4).fill(1); for (let i = 0; i < p.count; i++) c[i * 4 + 3] = p.getZ(i) > 0.5 ? 0.2 : 0.85; laserGeo.setAttribute('color', new THREE.BufferAttribute(c, 4)); }
  const laserLine = new THREE.Mesh(laserGeo, uiMat({ color: 0xffdf9e, vertexColors: true }));
  laserLine.frustumCulled = false; laserLine.visible = false; scene.add(laserLine);
  const laserDot = new THREE.Mesh(new THREE.PlaneGeometry(0.052, 0.052), uiMat({ color: 0xfff0c0, map: uiTex(UI.spot()), depthTest: false }));
  laserDot.renderOrder = 1000; laserDot.visible = false; scene.add(laserDot);

  // Health and stamina on the off arm's sleeve (Arm.inlay() in vr-arms.js), and one line of small print that is rarely shown
  const sleeveCv = document.createElement('canvas'); [sleeveCv.width, sleeveCv.height] = UI_SIZE.sleeve;
  const sleeveCtx = sleeveCv.getContext('2d'), sleeveTex = uiTex(sleeveCv);
  const sleeveMat = std(0xffffff, 0.55, 0, { map: sleeveTex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const noteCv = document.createElement('canvas'); [noteCv.width, noteCv.height] = UI_SIZE.note;
  const noteTex = uiTex(noteCv), noteMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.15, 0.025), uiMat({ map: noteTex, opacity: 0 }));
  noteMesh.visible = false; rig.add(noteMesh);

  // Floating beast HP bar sprite
  const foeCv = document.createElement('canvas'); [foeCv.width, foeCv.height] = UI_SIZE.foe;
  const foeCtx = foeCv.getContext('2d');
  const foeTex = uiTex(foeCv);
  const foeBar = new THREE.Sprite(new THREE.SpriteMaterial({ map: foeTex, transparent: true, depthTest: false, toneMapped: false, fog: false }));
  foeBar.scale.set(1.25, 0.22, 1); foeBar.visible = false; foeBar.renderOrder = 20; scene.add(foeBar);

  // 3D Round / Victory banner
  const banCv = document.createElement('canvas'); [banCv.width, banCv.height] = UI_SIZE.banner;
  const banCtx = banCv.getContext('2d');
  const banTex = uiTex(banCv);
  const banMat = uiMat({ map: banTex, opacity: 0, depthTest: false });
  const banMesh = new THREE.Mesh(new THREE.PlaneGeometry(2.1, 0.66), banMat); banMesh.visible = false; banMesh.renderOrder = 50; scene.add(banMesh);

  // Camera-attached damage vignette & teleport comfort blink
  const vigMat = new THREE.ShaderMaterial({
    transparent: true, depthTest: false, depthWrite: false,
    uniforms: { uDmg: { value: 0 }, uBlink: { value: 0 } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform float uDmg, uBlink; varying vec2 vUv;
      void main(){
        float d = length((vUv - 0.5) * 2.0);
        float red = smoothstep(0.55, 1.3, d) * uDmg * 0.72;
        float blk = uBlink * 0.85;
        vec3 col = mix(vec3(0.65, 0.04, 0.03), vec3(0.02, 0.01, 0.01), blk);
        gl_FragColor = vec4(col, max(red, blk));
      }`,
  });
  const vigQuad = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), vigMat);
  vigQuad.position.set(0, 0, -0.25); vigQuad.renderOrder = 999; vigQuad.visible = false;

  // Pooled 3D popup sprites
  const POP_POOL = 16;
  const popPool = Array.from({ length: POP_POOL }, () => {
    const cv = document.createElement('canvas'); [cv.width, cv.height] = UI_SIZE.pop;
    const ctx = cv.getContext('2d');
    const tex = uiTex(cv);
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, opacity: 0, depthTest: false, toneMapped: false, fog: false });
    const sp = new THREE.Sprite(mat); sp.scale.set(0.8, 0.2, 1); sp.visible = false; sp.renderOrder = 30; scene.add(sp);
    return { cv, ctx, tex, mat, sp, active: false, t: 0, pos: new V3() };
  });

  // Interactive 3D Pause & Fallen menu panel
  const MENU_W = 1.2; // metres; the canvas has a soft margin round the sheet
  const menuCv = document.createElement('canvas'); [menuCv.width, menuCv.height] = UI_SIZE.menu;
  const menuCtx = menuCv.getContext('2d');
  const menuTex = uiTex(menuCv);
  const menuMesh = new THREE.Mesh(new THREE.PlaneGeometry(MENU_W, MENU_W), uiMat({ map: menuTex, depthTest: false }));
  menuMesh.visible = false; menuMesh.renderOrder = 100; scene.add(menuMesh);
  let menuButtons = [], hoveredBtn = null; // the id of the button pointed at
  fontsReady(() => { state.note = state.foeKey = ''; if (state.menuOpen) drawMenu(); });

  // Scratch vectors / matrices
  const vA = new V3(), vB = new V3(), vC = new V3(), vD = new V3(), vE = new V3(), vF = new V3();
  const prevBase = new V3(), prevTip = new V3(), prevMid = new V3();
  const currBase = new V3(), currTip = new V3(), currMid = new V3();
  const sBase = new V3(), sTip = new V3(), tmpHit = new V3(), tmpClose = new V3();
  const tmpM = new THREE.Matrix4(), tmpQ = new THREE.Quaternion(), tmpQ2 = new THREE.Quaternion();
  const headFwd = new V3(), headRight = new V3(), prevHeadLocal = new V3();
  const tmpScl = new V3(), jW = new V3(), jI = new V3(), jM = new V3(), jP = new V3(), rayTmp = new V3(), hudPos = new V3(), hudQ = new THREE.Quaternion();

  function readPose(obj, outPos, outQuat) {
    if (obj.matrixAutoUpdate === false) obj.matrix.decompose(outPos, outQuat, tmpScl);
    else { outPos.copy(obj.position); outQuat.copy(obj.quaternion); }
  }
  function jointPos(j, out) {
    if (!j || j.visible === false) return null;
    if (j.matrix && j.matrixAutoUpdate === false) return out.setFromMatrixPosition(j.matrix);
    return out.copy(j.position);
  }

  const state = {
    active: false, session: null, rigYaw: 0, downDip: 0,
    hasPrevHead: false, hasPrevBlade: false, justMoved: false,
    swordSpeed: 0, peakSpeed: 0, peakT: 0, whooshCd: 0,
    swingDir: new V3(0, 0, -1), moveVel: new V3(),
    hitCd: new Map(), lastHitDir: new Map(), insideBeast: new Set(),
    tpAiming: false, tpValid: false, tpPoint: new V3(), tpCd: 0, tpByDom: false, blinkT: 0,
    menuOpen: false, menuMode: 'pause', menuClickPending: null,
    bannerT: 0, bannerDur: 2.2,
    wristT: 0, wristKey: '', note: '', hintFor: '', hintT: 0, foeKey: '',
    gaitAcc: 0,
  };

  const domHand = () => (settings.vrHand === 'left' ? 'left' : 'right');
  const offHand = () => (domHand() === 'right' ? 'left' : 'right');
  const slotBySide = side => slots.find(s => s.handedness === side) || (side === 'right' ? slots[0] : slots[1]);

  function haptic(side, intensity = 0.6, duration = 70) {
    const targets = side === 'both' ? slots : [slotBySide(side)];
    for (const s of targets) {
      const act = s?.inputSource?.gamepad?.hapticActuators?.[0];
      if (!act) continue;
      try { act.pulse?.(clamp(intensity, 0, 1), duration)?.catch?.(() => {}); } catch (e) { /* unsupported */ }
    }
  }

  // Exact closest point on segment AB to point P
  function segPointDistSq(a, b, p, out) {
    const abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
    const len2 = abx * abx + aby * aby + abz * abz;
    const t = len2 > 1e-8 ? clamp(((p.x - a.x) * abx + (p.y - a.y) * aby + (p.z - a.z) * abz) / len2, 0, 1) : 0;
    out.set(a.x + abx * t, a.y + aby * t, a.z + abz * t);
    return out.distanceToSquared(p);
  }

  // WebXR xr-standard thumbstick reading (Quest 2 Touch uses axes[2], axes[3])
  function readStick(gp) {
    if (!gp?.axes?.length) return [0, 0];
    let x = 0, y = 0;
    if (gp.axes.length >= 4) {
      x = gp.axes[2] || 0; y = gp.axes[3] || 0;
      if (Math.abs(x) < 0.01 && Math.abs(y) < 0.01 && (Math.abs(gp.axes[0] || 0) > 0.01 || Math.abs(gp.axes[1] || 0) > 0.01)) {
        x = gp.axes[0] || 0; y = gp.axes[1] || 0;
      }
    } else { x = gp.axes[0] || 0; y = gp.axes[1] || 0; }
    const m = Math.hypot(x, y), DZ = 0.16;
    if (m < DZ) return [0, 0];
    const k = Math.min(1, (m - DZ) / (1 - DZ)) / m;
    return [x * k, y * k];
  }

  // Compute palm-anchored sword pose from WebXR hand joints (rig-local coordinates)
  function computeHandSwordPose(joints, isRight, outPos, outQuat) {
    const wrist = jointPos(joints?.['wrist'], jW);
    const idx = jointPos(joints?.['index-finger-phalanx-proximal'] || joints?.['index-finger-metacarpal'], jI);
    const mid = jointPos(joints?.['middle-finger-phalanx-proximal'] || joints?.['middle-finger-metacarpal'], jM);
    const pnk = jointPos(joints?.['pinky-finger-phalanx-proximal'] || joints?.['pinky-finger-metacarpal'], jP);
    if (!wrist || !idx || !mid || !pnk) return false;
    vA.subVectors(mid, wrist).normalize(); // vFwd (wrist -> knuckle)
    vB.subVectors(idx, pnk).normalize();   // vAcross (pinky -> index, hilt axis)
    vC.copy(vA).multiplyScalar(Math.cos(HAND_CANT)).addScaledVector(vB, Math.sin(HAND_CANT)).normalize(); // zAxis (blade +Z)
    vD.crossVectors(vA, vB).normalize();   // back-of-hand normal
    if (!isRight) vD.negate();
    outPos.lerpVectors(wrist, mid, 0.72).addScaledVector(vD, -0.022);
    rayTmp.copy(vD).addScaledVector(vC, -vD.dot(vC)).normalize(); // yAxis (blade flat)
    vF.crossVectors(rayTmp, vC).normalize(); // xAxis (cutting edge)
    tmpM.makeBasis(vF, rayTmp, vC);
    outQuat.setFromRotationMatrix(tmpM);
    return true;
  }

  // Check thumb-to-index pinch hysteresis on tracked hand
  function updateHandPinch(s) {
    const j = s.fakeJoints || s.hand?.joints;
    const tPos = jointPos(j?.['thumb-tip'], jW);
    const iPos = jointPos(j?.['index-finger-tip'], jI);
    if (!tPos || !iPos) return s.pinchHeld;
    const d = tPos.distanceTo(iPos);
    if (!s.pinchHeld && d < 0.028) { s.pinchHeld = true; if (state.menuOpen) state.menuClickPending = s.handedness || 'right'; }
    else if (s.pinchHeld && d > 0.042) s.pinchHeld = false;
    return s.pinchHeld;
  }

  // Both arms, once everything held is in its place: tracked fingers as they are, fingers round a controller by what they hold
  const armP = new V3(), armQ = new THREE.Quaternion(), armE = new THREE.Euler(0, 0, 0, 'YXZ'), HOLD = new V3();
  function updateArms(dt) {
    if (!arms) return; const alive = P.state !== 'dead', yaw = armE.setFromQuaternion(camera.quaternion).y;
    for (const side of ['right', 'left']) {
      const a = arms[side], s = slotBySide(side); if (a.who !== P.char) a.dress(a.who = P.char); // wears what the fighter wears
      const joints = s.fakeJoints || (s.isHand ? s.hand?.joints : null), main = side === domHand(), k = side === 'right' ? 1 : -1; let on = false;
      if (joints) on = a.track(joints);
      else if (!s.isHand && (s.inputSource || !state.session)) { // (a simulated visit has no controllers to ask for)
        const armed = alive && P.drawn, held = hero.vrOff ? !main : main;
        const name = armed && (held || !main && hero.shield && shieldMount.visible) ? 'fist' : armed && main && hero.inVR?.string ? 'string' : armed && !main && hero.warding ? 'open' : 'ease';
        const b = i => s.inputSource?.gamepad?.buttons?.[i]?.value || (s.inputSource?.gamepad?.buttons?.[i]?.pressed ? 1 : 0);
        readPose(s.grip, armP, armQ); on = a.hold(armP, armQ, HOLD.set(HANDLE.x * k, HANDLE.y, 0), name, { trigger: b(0), grip: b(1) }, dt);
      }
      if (on !== a.group.visible) { a.group.visible = on; a.fresh = true; }
      if (on) a.reach(camera.position, yaw, dt);
    }
  }

  function updateSwordMount(rdt) {
    const dom = slotBySide(domHand());
    swordMount.visible = P.drawn && P.state !== 'dead' && !hero.ranged;
    if (!swordMount.visible) return;
    const isRight = domHand() === 'right';
    const joints = dom.fakeJoints || (dom.isHand ? dom.hand?.joints : null);
    if (joints && computeHandSwordPose(joints, isRight, vE, tmpQ)) {
      if (!dom.hasHandPose) { dom.handPos.copy(vE); dom.handQuat.copy(tmpQ); dom.hasHandPose = true; }
      else {
        const kp = 1 - Math.exp(-35 * Math.max(rdt, 1 / 120)), kq = 1 - Math.exp(-30 * Math.max(rdt, 1 / 120));
        dom.handPos.lerp(vE, kp); dom.handQuat.slerp(tmpQ, kq);
      }
      dom.handHoldT = 0.15;
      swordMount.position.copy(dom.handPos);
      swordMount.quaternion.copy(dom.handQuat);
      swordPivot.position.set(0, 0, 0);
      swordPivot.quaternion.identity();
    } else if (dom.hasHandPose && dom.isHand && dom.handHoldT > 0) {
      dom.handHoldT -= rdt;
      swordMount.position.copy(dom.handPos);
      swordMount.quaternion.copy(dom.handQuat);
      swordPivot.position.set(0, 0, 0);
      swordPivot.quaternion.identity();
    } else {
      dom.hasHandPose = false;
      readPose(dom.grip, swordMount.position, swordMount.quaternion);
      swordPivot.position.set(isRight ? HANDLE.x : -HANDLE.x, HANDLE.y, HANDLE.z + 0.03); // the fist close under the guard
      swordPivot.quaternion.copy(ctrlSwordQuat);
    }
  }

  // The shield on the other hand: the fist holds its front strap, upright along the handle, and it faces where the back of the
  // hand does, the elbow behind its far side. So a forearm laid across the chest puts it between him and the bird.
  const shX = new V3(), shY = new V3(), shZ = new V3(), shP = new V3(), shT = new THREE.Quaternion();
  function updateShieldMount(rdt) {
    shieldMount.visible = P.drawn && P.state !== 'dead';
    if (!hero.shield || !shieldMount.visible) return;
    const off = slotBySide(offHand()), right = offHand() === 'right', grip = (hero.shield.userData.grip || 0.11) * (right ? 1 : -1);
    const joints = off.fakeJoints || (off.isHand ? off.hand?.joints : null);
    const wr = jointPos(joints?.['wrist'], jW), mid = jointPos(joints?.['middle-finger-phalanx-proximal'], jM), idx = jointPos(joints?.['index-finger-phalanx-proximal'], jI), pnk = jointPos(joints?.['pinky-finger-phalanx-proximal'], jP);
    let k = 1;
    if (wr && mid && idx && pnk) {
      shX.subVectors(mid, wr).normalize(); shY.subVectors(idx, pnk).normalize(); shZ.crossVectors(shX, shY).normalize();
      if (!right) { shZ.negate(); shX.negate(); } // front = back of the hand, X towards the elbow (right hand: away from it)
      shP.lerpVectors(wr, mid, 0.8).addScaledVector(shZ, -0.02); k = 1 - Math.exp(-30 * Math.max(rdt, 1 / 120));
      tmpM.makeBasis(shX, shY.crossVectors(shZ, shX), shZ); shT.setFromRotationMatrix(tmpM);
    } else if (off.isHand) return; // lost sight of the hand: it stays where it was
    else {
      readPose(off.grip, shP, shT);
      tmpM.makeBasis(shX.set(0, right ? -1 : 1, 0), shY.set(0, 0, -1), shZ.set(right ? 1 : -1, 0, 0)); shP.add(vF.set(right ? HANDLE.x : -HANDLE.x, HANDLE.y, 0.01).applyQuaternion(shT)); shT.multiply(tmpQ2.setFromRotationMatrix(tmpM));
    }
    shP.add(vF.set(-grip, 0, joints ? 0.035 : 0.03).applyQuaternion(shT)); // clear of the knuckles and the strap inside the fist; its origin lies between the two straps
    shieldMount.position.lerp(shP, k); shieldMount.quaternion.slerp(shT, k);
  }
  // A fist in the rig's space, tracked or round a controller's handle: +Z up along what it holds, -Y out past the knuckles.
  function readFist(side, out) {
    const s = slotBySide(side), right = side === 'right', joints = s.fakeJoints || (s.isHand ? s.hand?.joints : null);
    const wr = jointPos(joints?.['wrist'], jW), mid = jointPos(joints?.['middle-finger-phalanx-proximal'], jM), idx = jointPos(joints?.['index-finger-phalanx-proximal'], jI), pnk = jointPos(joints?.['pinky-finger-phalanx-proximal'], jP);
    out.tracked = !!joints || s.isHand; out.seen = !out.tracked || !!(wr && mid && idx && pnk);
    if (wr && mid && idx && pnk) {
      shZ.subVectors(idx, pnk).normalize(); shY.subVectors(wr, mid).addScaledVector(shZ, -shZ.dot(shY)).normalize(); shX.crossVectors(shY, shZ);
      out.p.lerpVectors(wr, mid, 0.8).addScaledVector(shX, right ? 0.022 : -0.022); out.q.setFromRotationMatrix(tmpM.makeBasis(shX, shY, shZ));
    } else if (!out.tracked) {
      readPose(s.grip, out.p, out.q); out.p.add(vF.set(right ? HANDLE.x : -HANDLE.x, HANDLE.y, HANDLE.z).applyQuaternion(out.q)); out.q.multiply(FIST);
    }
    const b = i => { const x = s.inputSource?.gamepad?.buttons?.[i]; return !!x && (x.pressed || x.value > 0.5); };
    out.trigger = s.selectHeld || s.pinchHeld || b(0); out.grip = b(1); return out;
  }
  const FIST = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new V3(-1, 0, 0), new V3(0, 1, 0), new V3(0, 0, -1)));
  const fist = () => ({ p: new V3(), q: new THREE.Quaternion(), trigger: false, grip: false, tracked: false, seen: true });
  const hold = { rig, dt: 0, main: fist(), other: fist(), ray: { o: new V3(), d: new V3() }, head: new V3(), look: new V3(), busy: false, tracked: false, aiming: false,
    haptic: (who, v, ms) => haptic(who === 'both' ? 'both' : who === 'main' ? domHand() : offHand(), v, ms) };
  // the bow or the staff (characters.js says what a hand does with it)
  function updateHeld(dt) {
    if (!hero.vr) return; const I = hold; I.dt = dt; rig.updateMatrixWorld(true);
    readFist(domHand(), I.main); readFist(offHand(), I.other); getAimRay(domHand(), I.ray.o, I.ray.d); camWorldPos(I.head); camera.getWorldDirection(I.look);
    I.busy = state.menuOpen || isDown(); I.tracked = I.main.tracked; I.aiming = state.tpAiming; hero.vr(hero, I);
  }
  // hangs whatever the fighter carries in the player's hands
  function equip() {
    for (const m of [swordPivot, shieldMount]) m.clear();
    for (const o of [...rig.children]) if (o.userData.held) o.removeFromParent();
    if (hero.ranged) { for (const o of [hero.sword, hero.ward]) if (o) { o.userData.held = true; rig.add(o); } hero.sword.scale.setScalar(1); }
    else { swordPivot.add(hero.sword); hero.sword.position.set(0, 0, 0); hero.sword.quaternion.identity(); }
    if (hero.shield) { shieldMove.t = 1; shieldMount.add(hero.shield); hero.shield.position.set(0, 0, 0); hero.shield.quaternion.identity(); }
    state.hasPrevBlade = false; sortedFor = -1;
  }
  // Is the shield between him and this foe?
  function shieldToward(e) {
    if (!hasShield() || !shieldMount.visible) return false;
    shieldMount.updateWorldMatrix(true, false); shZ.setFromMatrixColumn(shieldMount.matrixWorld, 2); shP.setFromMatrixPosition(shieldMount.matrixWorld);
    const hmd = camWorldPos(vA), h = shP.y - groundH(P.pos.x, P.pos.z), fx = e.pos.x - hmd.x, fz = e.pos.z - hmd.z, d = Math.hypot(fx, fz) || 1e-3;
    if (h < 0.55 || h > 1.95 || (shZ.x * fx + shZ.z * fz) / d < 0.5) return false;
    return Math.abs(angWrap(Math.atan2(shP.x - hmd.x, shP.z - hmd.z) - Math.atan2(fx, fz))) < 1.0;
  }

  function computeTeleportArc(origin, dir) {
    const v0 = 9.5, g = -9.8, stepDt = 0.055;
    let valid = false, hitIdx = TP_STEPS;
    const p = vA.copy(origin), vel = vB.copy(dir).normalize().multiplyScalar(v0);
    const outPt = vC.copy(origin);
    tpPositions[0] = p.x; tpPositions[1] = p.y; tpPositions[2] = p.z;
    let landed = false;
    for (let i = 1; i <= TP_STEPS; i++) {
      const px = p.x, py = p.y, pz = p.z;
      p.addScaledVector(vel, stepDt); vel.y += g * stepDt;
      const gh = groundH(p.x, p.z);
      if (p.y <= gh && !landed) {
        const t = clamp((py - gh) / Math.max(py - p.y, 1e-4), 0, 1);
        outPt.set(lerp(px, p.x, t), gh, lerp(pz, p.z, t));
        landed = true; hitIdx = i;
        tpPositions[i * 3] = outPt.x; tpPositions[i * 3 + 1] = outPt.y + 0.03; tpPositions[i * 3 + 2] = outPt.z;
        p.copy(outPt);
      } else {
        const yy = landed ? outPt.y + 0.03 : p.y;
        tpPositions[i * 3] = landed ? outPt.x : p.x;
        tpPositions[i * 3 + 1] = yy;
        tpPositions[i * 3 + 2] = landed ? outPt.z : p.z;
      }
    }
    if (landed) {
      const r0 = Math.hypot(outPt.x, outPt.z);
      valid = r0 <= ARENA_R - 0.5;
      if (valid) {
        keepOut(outPt, 0.4);
        if (Math.hypot(outPt.x, outPt.z) > ARENA_R - 0.4) valid = false;
      }
      if (valid) {
        for (const e of beasts) {
          if (!e.dead && e.state !== 'wait' && Math.hypot(outPt.x - e.pos.x, outPt.z - e.pos.z) < e.radius + 0.35) { valid = false; break; }
        }
      }
      outPt.y = groundH(outPt.x, outPt.z);
      state.tpPoint.copy(outPt);
    }
    state.tpValid = landed && valid;
    const side = 0.013 / (Math.hypot(dir.x, dir.z) || 1), sx = -dir.z * side, sz = dir.x * side; // half the ribbon's width, level
    for (let i = 0; i <= TP_STEPS; i++) for (const k of [0, 1]) {
      const o = i * 6 + k * 3, d = k ? 1 : -1;
      tpRibbon[o] = tpPositions[i * 3] + sx * d; tpRibbon[o + 1] = tpPositions[i * 3 + 1]; tpRibbon[o + 2] = tpPositions[i * 3 + 2] + sz * d;
    }
    tpGeo.attributes.position.needsUpdate = true;
    tpGeo.setDrawRange(0, Math.min(TP_STEPS, hitIdx) * 6);
    const col = state.tpValid ? 0xf0cf8a : 0xc43a2b;
    tpMat.color.setHex(col); tpRingMat.color.setHex(col);
    tpLine.visible = true;
    tpRing.visible = landed;
    if (landed) {
      tpRing.position.set(outPt.x, outPt.y + 0.04, outPt.z);
      const pulse = 1 + Math.sin(realT * 8) * 0.08;
      tpRing.scale.setScalar(pulse);
    }
    return { valid: state.tpValid, point: state.tpPoint.clone(), landed };
  }

  function hideTeleport() {
    state.tpAiming = false; state.tpValid = false;
    tpLine.visible = false; tpRing.visible = false;
  }

  function commitTeleport() {
    if (!state.tpValid || state.tpCd > 0 || P.state === 'dead') { hideTeleport(); return false; }
    P.pos.set(state.tpPoint.x, 0, state.tpPoint.z);
    P.vel.set(0, 0, 0);
    state.justMoved = true; state.blinkT = 0.11; state.tpCd = 0.22;
    P.iframes = Math.max(P.iframes, 0.16);
    SFX.dodge(); dust(P.pos, 8, 0.35, 0.9);
    haptic(offHand(), 0.35, 50);
    hideTeleport();
    return true;
  }

  function getAimRay(side, outOrig, outDir) {
    const s = slotBySide(side);
    const joints = s.fakeJoints || (s.isHand ? s.hand?.joints : null);
    const wr = jointPos(joints?.['wrist'], jW);
    const mid = jointPos(joints?.['middle-finger-metacarpal'], jM);
    if (wr && mid) {
      outOrig.copy(mid).applyMatrix4(rig.matrixWorld);
      rayTmp.subVectors(mid, wr).normalize();
      outDir.copy(rayTmp).transformDirection(rig.matrixWorld).normalize();
      return true;
    }
    s.ctrl.updateWorldMatrix(true, false);
    s.ctrl.getWorldPosition(outOrig);
    outDir.set(0, 0, -1).applyQuaternion(s.ctrl.getWorldQuaternion(tmpQ)).normalize();
    return true;
  }

  // ---- Floating beast bar & 3D banner & 3D popups
  function drawFoeBar(tgt) {
    const left = beasts.filter(e => !e.dead).length;
    UI.foe(foeCtx, beasts.length > 1 ? `${tgt.name} · ${left} LEFT` : tgt.name, tgt.hp / tgt.maxHp, tgt.ghostHp / tgt.maxHp);
    foeTex.needsUpdate = true;
  }

  function showBanner(text, sub = '', dur = 2.2) {
    UI.banner(banCtx, text, sub); banTex.needsUpdate = true;
    state.bannerT = dur; state.bannerDur = dur; banMesh.visible = true; banMat.opacity = 1;
  }

  function popText3D(p, text, cls) {
    const slot = popPool.find(o => !o.active) || popPool[0];
    UI.pop(slot.ctx, text, cls);
    slot.tex.needsUpdate = true;
    slot.pos.copy(p).add(new V3(rand(-0.15, 0.15), 0.15, rand(-0.15, 0.15)));
    slot.t = 0; slot.active = true; slot.sp.visible = true; slot.mat.opacity = 1;
  }

  // ---- Interactive 3D Pause & Fallen menu
  function drawMenu() {
    const fallen = state.menuMode === 'fallen';
    menuButtons = UI.menu(menuCtx, state.menuMode === 'won' ? {
      title: 'The arena is yours', sub: 'All ' + LAST_ROUND + ' rounds are won', rows: [],
      main: { id: 'on', label: 'Fight on' }, foot: [{ id: 'restart', label: 'Start again' }, { id: 'exit', label: 'Exit VR' }],
    } : fallen ? {
      title: 'You have fallen', sub: 'You reached round ' + toRoman(game.round), rows: [],
      main: { id: 'again', label: net.guest ? 'Waiting for the host' : 'Fight again' }, foot: [{ id: 'exit', label: 'Exit VR' }],
    } : {
      title: 'Paused', sub: [game.round > 0 && 'Round ' + toRoman(game.round), hero.hint].filter(Boolean).join(' · '),
      main: { id: 'resume', label: 'Resume' },
      rows: [
        { id: 'move', label: 'Movement', value: settings.vrMove === 'stick' ? 'Stick' : settings.vrMove === 'teleport' ? 'Teleport' : 'Stick + teleport' },
        { id: 'turn', label: 'Turning', value: settings.vrTurn === 'smooth' ? 'Smooth' : 'Steps of 30°' },
        { id: 'hand', label: 'Weapon hand', value: settings.vrHand === 'left' ? 'Left' : 'Right' },
        { id: 'who', label: 'Fighter', value: (CHARACTERS[settings.char] || CHARACTERS[P.char]).name + (settings.char !== P.char ? '…' : '') },
      ],
      foot: [{ id: 'restart', label: net.guest ? 'Only the host restarts' : 'Restart' }, { id: 'exit', label: 'Exit VR' }],
    }, hoveredBtn);
    menuTex.needsUpdate = true;
  }

  function openMenu(mode = 'pause') {
    state.menuOpen = true; state.menuMode = mode; hoveredBtn = null; state.menuClickPending = null;
    hideTeleport();
    const cp = camWorldPos(vA);
    camera.getWorldDirection(vB); vB.y = 0; if (vB.lengthSq() < 1e-4) vB.set(0, 0, -1); vB.normalize();
    menuMesh.position.copy(cp).addScaledVector(vB, 1.8);
    menuMesh.lookAt(cp.x, menuMesh.position.y, cp.z);
    menuMesh.visible = true; drawMenu();
    noteMesh.visible = foeBar.visible = banMesh.visible = false; state.bannerT = 0; // nothing may show through the menu
    for (const o of popPool) { o.active = false; o.sp.visible = false; }
    Music.duck(true);
  }

  function closeMenu() {
    state.menuOpen = false; menuMesh.visible = false; laserLine.visible = false; laserDot.visible = false;
    Music.duck(false);
    state.hasPrevBlade = false;
  }

  function activateMenuBtn(id) {
    if (id === 'resume') closeMenu(); else if (id === 'on') { closeMenu(); fightOn(); }
    else if (id === 'again' || id === 'restart') { if (net.guest) return; closeMenu(); resetGame(); }
    else if (id === 'move') {
      const order = ['both', 'stick', 'teleport'];
      settings.vrMove = order[(order.indexOf(settings.vrMove || 'both') + 1) % order.length];
      saveSettings(); drawMenu();
    } else if (id === 'turn') {
      settings.vrTurn = settings.vrTurn === 'smooth' ? 'snap' : 'smooth';
      saveSettings(); drawMenu();
    } else if (id === 'hand') {
      settings.vrHand = settings.vrHand === 'left' ? 'right' : 'left';
      saveSettings(); state.hasPrevBlade = false; drawMenu();
    } else if (id === 'who') {
      const order = Object.keys(CHARACTERS); chooseCharacter(order[(order.indexOf(settings.char) + 1) % order.length]).then(() => { if (state.menuOpen) drawMenu(); }); drawMenu();
    } else if (id === 'exit') {
      if (state.session) state.session.end?.().catch?.(() => {});
      else simulateExit();
    }
  }

  function updateMenuRay() {
    const side = domHand();
    getAimRay(side, vA, vB);
    const n = vC.set(0, 0, 1).applyQuaternion(menuMesh.quaternion);
    const denom = vB.dot(n);
    let hit = null, over = null;
    if (Math.abs(denom) > 1e-4) {
      const t = vD.subVectors(menuMesh.position, vA).dot(n) / denom;
      if (t > 0.1 && t < 8) {
        vE.copy(vA).addScaledVector(vB, t);
        const local = menuMesh.worldToLocal(vF.copy(vE));
        const px = (local.x / MENU_W + 0.5) * menuCv.width, py = (0.5 - local.y / MENU_W) * menuCv.height;
        if (px >= 0 && px <= menuCv.width && py >= 0 && py <= menuCv.height) {
          hit = vE;
          over = menuButtons.find(b => px >= b.x && px <= b.x + b.w && py >= b.y && py <= b.y + b.h)?.id ?? null;
        }
      }
    }
    if (over !== hoveredBtn) { hoveredBtn = over; drawMenu(); }
    const end = hit || vD.copy(vA).addScaledVector(vB, 2.2);
    laserLine.position.copy(vA); laserLine.lookAt(end); laserLine.scale.z = Math.max(0.01, vA.distanceTo(end));
    laserLine.visible = true;
    laserDot.visible = !!hit; if (hit) { laserDot.position.copy(hit); laserDot.quaternion.copy(menuMesh.quaternion); }
    if (state.menuClickPending) {
      state.menuClickPending = null;
      if (hoveredBtn) activateMenuBtn(hoveredBtn);
      else if (state.menuMode === 'fallen') activateMenuBtn('again');
    }
  }

  function reset() {
    state.hasPrevBlade = false; state.hitCd.clear(); state.lastHitDir.clear(); state.insideBeast.clear();
    state.downDip = 0; state.swordSpeed = 0; state.peakSpeed = 0; state.moveVel.set(0, 0, 0);
    hideTeleport();
    for (const o of popPool) { o.active = false; o.sp.visible = false; }
  }

  // Sync roomscale HMD delta + move + turn + teleport
  function update(rdt, xrFrame) {
    state.tpCd = Math.max(0, state.tpCd - rdt);
    state.blinkT = Math.max(0, state.blinkT - rdt);
    state.whooshCd = Math.max(0, state.whooshCd - rdt);
    for (const [e, t] of state.hitCd) { if (t - rdt <= 0) state.hitCd.delete(e); else state.hitCd.set(e, t - rdt); }

    // Update hand tracking visuals & pinch hysteresis
    for (const s of slots) { updateHandPinch(s); }

    // Read controller buttons (edge-triggered)
    const dom = slotBySide(domHand()), off = slotBySide(offHand());
    const btnState = (s, idx) => { const b = s?.inputSource?.gamepad?.buttons?.[idx]; return !!b && (b.pressed || b.value > 0.5); };
    const btnHit = (s, idx) => btnState(s, idx) && !s.prevBtns[idx];

    if (btnHit(off, 4) || btnHit(dom, 5)) { // X or B toggles VR pause menu
      if (state.menuOpen && state.menuMode === 'pause') closeMenu();
      else if (!state.menuOpen && P.state !== 'dead') openMenu('pause');
    }

    if (state.menuOpen) {
      state.moveVel.set(0, 0, 0);
      if (btnHit(dom, 0) || btnHit(off, 0)) state.menuClickPending = domHand();
      if (state.menuMode === 'fallen' && (btnHit(dom, 4) || btnHit(off, 4))) activateMenuBtn('again');
      for (const s of slots) { const bs = s.inputSource?.gamepad?.buttons; if (bs) for (let i = 0; i < bs.length; i++) s.prevBtns[i] = btnState(s, i); }
      updateSwordMount(rdt); updateShieldMount(rdt); updateHeld(rdt); updateArms(rdt);
      updateMenuRay();
      return;
    }

    // Roomscale head delta (xrFrame viewerPose if available, else camera local position)
    const refSpace = renderer.xr.getReferenceSpace?.();
    const viewerPose = xrFrame && refSpace ? xrFrame.getViewerPose?.(refSpace) : null;
    if (viewerPose) {
      const p = viewerPose.transform.position;
      vA.set(p.x, p.y, p.z);
    } else {
      vA.copy(camera.position);
    }
    if (!state.hasPrevHead) { prevHeadLocal.copy(vA); state.hasPrevHead = true; }
    const dLx = vA.x - prevHeadLocal.x, dLz = vA.z - prevHeadLocal.z;
    prevHeadLocal.copy(vA);
    const cy = Math.cos(state.rigYaw), sy = Math.sin(state.rigYaw);
    P.pos.x += dLx * cy + dLz * sy;
    P.pos.z += -dLx * sy + dLz * cy;

    // Facing & horizontal basis from HMD world direction
    camera.getWorldDirection(headFwd);
    headFwd.y = 0; if (headFwd.lengthSq() < 1e-4) headFwd.set(0, 0, -1); headFwd.normalize();
    headRight.set(-headFwd.z, 0, headFwd.x).normalize();
    P.yaw = Math.atan2(headFwd.x, headFwd.z);

    // Thumbstick movement & turning
    const offGP = off.inputSource?.gamepad, domGP = dom.inputSource?.gamepad;
    const [lx, ly] = readStick(offGP);
    const [rx, ry] = readStick(domGP);
    const mode = settings.vrMove || 'both';
    const allowStick = mode === 'both' || mode === 'stick';
    const allowTp = mode === 'both' || mode === 'teleport';

    state.moveVel.set(0, 0, 0);
    if (allowStick && !isDown() && (lx || ly)) {
      const sprint = btnState(off, 3) || Math.hypot(lx, ly) > 0.94;
      const spd = P.drawn ? (sprint ? 5.2 : 3.6) : (sprint ? 6.2 : 4.2);
      state.moveVel.addScaledVector(headFwd, -ly).addScaledVector(headRight, lx);
      if (state.moveVel.length() > 1) state.moveVel.normalize();
      state.moveVel.multiplyScalar(spd);
      state.gaitAcc += rdt * spd;
      if (state.gaitAcc > 1.7) { state.gaitAcc = 0; SFX.step(false); }
    }

    // Turning (dominant stick X; in teleport-only mode off-hand stick X also turns)
    const turnX = Math.abs(rx) >= Math.abs(lx) || mode !== 'teleport' ? rx : lx;
    if (settings.vrTurn === 'smooth') {
      if (Math.abs(turnX) > 0) state.rigYaw -= turnX * 2.1 * rdt;
    } else {
      if (Math.abs(turnX) > 0.65 && dom.snapArmed) {
        state.rigYaw -= Math.sign(turnX) * (Math.PI / 6);
        dom.snapArmed = false; state.justMoved = true;
      } else if (Math.abs(turnX) < 0.25) dom.snapArmed = true;
    }

    // Action buttons: Y draws/sheathes, A or off-hand grip steps back / gets up
    if (btnHit(off, 5)) {
      P.drawn = !P.drawn; (hero.ranged ? SFX.stow : P.drawn ? SFX.draw : SFX.sheath)();
      state.hasPrevBlade = false;
    }
    if ((btnHit(dom, 4) || btnHit(off, 1)) && !isDown()) {
      if (P.st >= 18) {
        P.st -= 18; P.stDelay = 0.6; P.iframes = Math.max(P.iframes, 0.28);
        P.vel.copy(headFwd).multiplyScalar(-7.5); SFX.dodge(); dust(P.pos, 8, 0.35, 1);
      } else winded();
    } else if ((btnHit(dom, 4) || btnHit(off, 1)) && P.state === 'down' && P.t > 0.7) {
      P.state = 'getup'; P.t = 0; SFX.dodge();
    }

    // Teleport aim / release
    if (allowTp && P.state !== 'dead') {
      // a bare hand closed round the bow always looks pinched, so there the other hand's pinch teleports, away from the string
      const bow = hero.vrOff && P.drawn, bare = bow && off.isHand, drawing = !!hero.inVR?.string;
      const offAim = !drawing && !bare && (btnState(off, 0) || off.selectHeld || off.pinchHeld || (mode === 'teleport' && ly < -0.5));
      const domAim = !drawing && ((mode === 'both' && ry < -0.65) || (bare && dom.pinchHeld && (state.tpAiming || hold.main.p.distanceTo(hold.other.p) > 0.5)));
      const wantAim = offAim || domAim;
      if (wantAim) {
        state.tpAiming = true; state.tpByDom = !offAim && domAim;
        getAimRay(state.tpByDom ? domHand() : offHand(), vE, vF);
        computeTeleportArc(vE, vF);
      } else if (state.tpAiming) {
        commitTeleport();
      }
    } else if (state.tpAiming) hideTeleport();

    // Sync rig to player world XZ immediately for controller & sword placement
    syncRigTransform();
    updateSwordMount(rdt); updateShieldMount(rdt); updateHeld(rdt); updateArms(rdt);

    for (const s of slots) { const bs = s.inputSource?.gamepad?.buttons; if (bs) for (let i = 0; i < bs.length; i++) s.prevBtns[i] = btnState(s, i); }
  }

  function syncRigTransform() {
    const cy = Math.cos(state.rigYaw), sy = Math.sin(state.rigYaw);
    const ox = prevHeadLocal.x * cy + prevHeadLocal.z * sy;
    const oz = -prevHeadLocal.x * sy + prevHeadLocal.z * cy;
    rig.position.set(P.pos.x - ox, groundH(P.pos.x, P.pos.z) + P.jy - state.downDip, P.pos.z - oz);
    rig.rotation.y = state.rigYaw;
    rig.updateMatrixWorld(true);
  }

  function updatePlayer(dt) {
    P.iframes = Math.max(0, P.iframes - dt); P.stDelay -= dt;
    P.comboT -= dt; if (P.comboT <= 0) P.combo = 0;
    if (P.state === 'hurt') { P.t += dt; if (P.t > P.stunDur) P.state = 'idle'; }
    else if (P.state === 'down') {
      P.t += dt; P.iframes = Math.max(P.iframes, 0.5);
      state.downDip = damp(state.downDip, 0.45, 8, dt);
      if (P.t > 2.4) { P.state = 'getup'; P.t = 0; SFX.dodge(); }
    } else if (P.state === 'getup') {
      P.t += dt; state.downDip = damp(state.downDip, 0, 10, dt); P.iframes = Math.max(P.iframes, 0.3);
      if (P.t > 0.5) { P.state = 'idle'; state.downDip = 0; }
    } else if (P.state === 'dead') {
      P.t += dt; state.downDip = damp(state.downDip, 0.55, 4, dt);
    } else {
      state.downDip = damp(state.downDip, 0, 10, dt);
      if (P.stDelay <= 0) P.st = Math.min(P.maxSt, P.st + (hero.warding ? 6 : 32) * dt);
    }
    P.vel.x = damp(P.vel.x, state.moveVel.x, 10, dt);
    P.vel.z = damp(P.vel.z, state.moveVel.z, 10, dt);
    P.pos.addScaledVector(P.vel, dt);
    const l = Math.hypot(P.pos.x, P.pos.z);
    if (l > ARENA_R) { P.pos.x *= ARENA_R / l; P.pos.z *= ARENA_R / l; }
    keepOut(P.pos, 0.3);
    syncRigTransform();
  }

  // Swept blade collision + active physical parry after beast positions are updated
  function postPhysics(dt, rdt) {
    syncRigTransform();
    if (!P.drawn || P.state === 'dead' || state.menuOpen || hero.ranged) { state.hasPrevBlade = false; return; }
    hero.swordBase.getWorldPosition(currBase);
    hero.swordTip.getWorldPosition(currTip);
    hero.swordMid.getWorldPosition(currMid);
    if (!state.hasPrevBlade || state.justMoved) {
      prevBase.copy(currBase); prevTip.copy(currTip); prevMid.copy(currMid);
      state.hasPrevBlade = true; state.justMoved = false; state.swordSpeed = 0;
      return;
    }
    const safeDt = Math.max(rdt, 1 / 180);
    const tipDelta = vA.subVectors(currTip, prevTip);
    const instSpeed = tipDelta.length() / safeDt;
    if (instSpeed > 0.2) state.swingDir.copy(tipDelta).normalize();
    if (instSpeed >= state.peakSpeed) { state.peakSpeed = instSpeed; state.peakT = 0.045; }
    else if ((state.peakT -= rdt) <= 0) state.peakSpeed = instSpeed;
    state.swordSpeed = state.peakSpeed;

    if (state.swordSpeed > 2.0) trail.push(currBase, currTip, state.swordSpeed >= 5.5 ? 1.4 : 1);
    if (state.swordSpeed > 3.2 && state.whooshCd <= 0) { SFX.swing(Math.min(5, P.combo)); state.whooshCd = 0.24; }

    for (const e of beasts) {
      if (e.dead || e.state === 'wait') continue;
      e.rig.root.updateMatrixWorld(true);
      const bodyP = e.rig.body.getWorldPosition(vB);
      const headP = e.rig.head.getWorldPosition(vC);
      const [rb, rh, rl, yl] = e.hitR || [0.72, 0.42, 0.52, 0.65]; // body, head and legs, and how high the legs' middle is
      const lowP = vD.set(e.pos.x, groundH(e.pos.x, e.pos.z) + yl * e.s, e.pos.z);
      const spheres = [
        { p: bodyP, r: rb * e.s + 0.045, part: 'body' },
        { p: headP, r: rh * e.s + 0.045, part: 'head' },
        { p: lowP, r: rl * e.s + 0.045, part: 'low' },
      ];
      let hit = null, hitPart = 'body';
      for (const u of [0.25, 0.5, 0.75, 1.0]) {
        sBase.lerpVectors(prevBase, currBase, u);
        sTip.lerpVectors(prevTip, currTip, u);
        for (const sp of spheres) {
          if (segPointDistSq(sBase, sTip, sp.p, tmpClose) <= sp.r * sp.r) {
            hit = tmpHit.copy(tmpClose); hitPart = sp.part; break;
          }
        }
        if (hit) break;
      }
      if (!hit) { state.insideBeast.delete(e); continue; }

      // Active physical parry when holding sword in path of peck/lunge
      if ((e.state === 'peck' || e.state === 'lunge' || e.state === 'rush') && !e.hitDone && state.swordSpeed < 4.5 && (state.hitCd.get(e) || 0) <= 0) {
        const heavy = e.state !== 'peck', cost = heavy ? 38 : 16;
        const dir = vE.set(P.pos.x - e.pos.x, 0, P.pos.z - e.pos.z).normalize();
        if (P.st >= cost) {
          P.st -= cost; P.stDelay = 0.8; SFX.block(); sparks(hit, 18); impact(hit, dir, heavy ? 1.3 : 0.7, [0.62, 0.82, 1.0]);
          squash(e, 0.12); hitStop = heavy ? 0.12 : 0.08; popText3D(hit, 'PARRY', 'block');
          haptic(domHand(), heavy ? 0.9 : 0.55, heavy ? 140 : 80);
          e.onBlocked(heavy); e.hitDone = true; state.hitCd.set(e, 0.35);
          continue;
        }
      }

      // Offensive slash hit with anti-wiggle cooldown & reversal check
      if (state.swordSpeed < 2.2) continue;
      if ((state.hitCd.get(e) || 0) > 0) continue;
      if (state.insideBeast.has(e)) {
        const prevDir = state.lastHitDir.get(e);
        if (prevDir && prevDir.dot(state.swingDir) > 0.5) continue;
      }
      state.insideBeast.add(e);
      state.hitCd.set(e, 0.26);
      state.lastHitDir.set(e, (state.lastHitDir.get(e) || new V3()).copy(state.swingDir));
      if (e.iframes > 0) { SFX.whiff(); continue; }

      const dx = e.pos.x - P.pos.x, dz = e.pos.z - P.pos.z, d = Math.hypot(dx, dz) || 1e-3;
      const bf = e.forward(), flank = -(bf.x * dx + bf.z * dz) / d < -0.35;
      const heavy = state.swordSpeed >= 5.5, headshot = hitPart === 'head';
      const cost = heavy ? 12 : 7;
      let mult = 1;
      if (P.st >= 4) { P.st = Math.max(0, P.st - cost); P.stDelay = 0.55; }
      else { mult = 0.4; winded(); haptic(domHand(), 0.25, 45); }
      const speedFactor = clamp(state.swordSpeed / 4.2, 0.7, 1.85);
      const dmg = Math.max(1, Math.round(18 * speedFactor * mult * (heavy ? 1.25 : 1) * (flank ? 1.35 : 1) * (headshot ? 1.2 : 1) * rand(0.92, 1.08)));
      P.combo++; P.comboT = 2.4;
      if (flank) popText3D(e.pos.clone().add(new V3(0, e.tall ?? 1.9 * e.s, 0)), 'FROM BEHIND', 'timing');
      else if (headshot && heavy) popText3D(e.pos.clone().add(new V3(0, e.tall ?? 2.0 * e.s, 0)), 'HEADSTRIKE', 'timing');
      e.takeHit(dmg, new V3(dx / d, 0, dz / d), heavy, flank);
      haptic(domHand(), heavy ? 0.95 : 0.45, heavy ? 110 : 55);
    }

    prevBase.copy(currBase); prevTip.copy(currTip); prevMid.copy(currMid);
  }

  function isGuardingToward(e) {
    if (!xrActive || !P.drawn || isDown() || state.menuOpen) return false;
    if (shieldToward(e)) return 'shield';
    const hmd = camWorldPos(vA);
    if (hero.ward) { hero.ward.getWorldPosition(vB); return !!hero.warding && Math.abs(angWrap(Math.atan2(vB.x - hmd.x, vB.z - hmd.z) - yawTo(hmd, e.pos))) < 1.1 && 'ward'; }
    if (hero.inVR?.string) return false; // an archer drawing his bow has no hand free to parry
    hero.swordMid.getWorldPosition(vB);
    hero.swordBase.getWorldPosition(vC);
    hero.swordTip.getWorldPosition(vD);
    if (vD.y <= vC.y - 0.35) return false;
    const g = groundH(P.pos.x, P.pos.z);
    if (vB.y < g + 0.75 || vB.y > g + 2.0) return false;
    const d = Math.hypot(vB.x - hmd.x, vB.z - hmd.z);
    if (d < 0.2 || d > 1.05) return false;
    const toBlade = Math.atan2(vB.x - hmd.x, vB.z - hmd.z);
    const toFoe = yawTo(hmd, e.pos);
    return Math.abs(angWrap(toBlade - toFoe)) < 1.15 && 'sword';
  }

  function updateHUD(dt) {
    // Health and stamina on the sleeve
    const side = offHand();
    if (arms) for (const s of ['left', 'right']) arms[s].inlay(s === side ? sleeveMat : null);
    if ((state.wristT -= dt) <= 0) {
      state.wristT = 0.066;
      const key = `${Math.round(P.hp)}|${Math.round(P.ghostHp)}|${Math.round(P.st)}|${P.char}`;
      if (key !== state.wristKey) { state.wristKey = key; UI.sleeve(sleeveCtx, P.char, P.hp / P.maxHp, P.ghostHp / P.maxHp, P.st / P.maxSt); sleeveTex.needsUpdate = true; }
    }
    // The small print: the frame rate if asked for, or how to use bow and staff during the first seconds with them
    const hint = P.drawn && hero.hint && game.round > 0 && !hero.inVR?.string ? hero.hint : ''; // (not in the line of an arrow)
    if (state.hintFor !== P.char) { state.hintFor = P.char; state.hintT = 10; }
    if (hint) state.hintT -= dt;
    const note = settings.perf ? `${vrScale.fps.toFixed(0)} fps · ${Math.round(vrScale.scale * 100)} %` : hint && state.hintT > 0 ? hint : '';
    if (note && note !== state.note) { state.note = note; UI.note(noteCv.getContext('2d'), note); noteTex.needsUpdate = true; }
    noteMesh.material.opacity += ((note ? 0.7 : 0) - noteMesh.material.opacity) * Math.min(1, dt * 4);
    noteMesh.visible = noteMesh.material.opacity > 0.02 && !state.menuOpen;
    if (noteMesh.visible) {
      const off = slotBySide(side), j = off.fakeJoints || (off.isHand ? off.hand?.joints : null);
      if (!jointPos(j?.['wrist'], hudPos)) readPose(off.grip, hudPos, hudQ);
      noteMesh.position.copy(hudPos).add(vB.set(0, 0.1, 0)); noteMesh.lookAt(camWorldPos(vA));
    }

    // Floating beast HP bar
    const tgt = shownFoe();
    if (tgt && game.state !== 'title' && !state.menuOpen) {
      foeBar.visible = true;
      foeBar.position.set(tgt.pos.x, groundH(tgt.pos.x, tgt.pos.z) + (tgt.tall ? tgt.tall + 0.2 : 2.5 * tgt.s), tgt.pos.z);
      const fk = `${tgt.name}|${Math.round(tgt.hp)}|${Math.round(tgt.ghostHp)}|${beasts.filter(e => !e.dead).length}`;
      if (fk !== state.foeKey) { state.foeKey = fk; drawFoeBar(tgt); }
    } else foeBar.visible = false;

    // 3D Banner
    if (state.bannerT > 0) {
      state.bannerT -= dt;
      const cp = camWorldPos(vA); camera.getWorldDirection(vB); vB.y = 0; if (vB.lengthSq() < 1e-4) vB.set(0, 0, -1); vB.normalize();
      banMesh.position.copy(cp).addScaledVector(vB, 3.2); banMesh.position.y = cp.y + 1.05; // above a beast's bar
      banMesh.lookAt(cp.x, banMesh.position.y, cp.z);
      banMat.opacity = clamp(state.bannerT / Math.min(0.6, state.bannerDur), 0, 1);
      if (state.bannerT <= 0) banMesh.visible = false;
    }

    // 3D Popup sprites
    for (const o of popPool) {
      if (!o.active) continue;
      o.t += dt; o.pos.y += dt * 0.85;
      o.sp.position.copy(o.pos);
      o.mat.opacity = Math.max(0, 1 - Math.max(0, o.t - 0.45) / 0.5);
      const sc = o.t < 0.1 ? 1.4 - o.t * 4 : 1;
      o.sp.scale.set(0.8 * sc, 0.2 * sc, 1);
      if (o.t > 0.95) { o.active = false; o.sp.visible = false; }
    }

    // Camera-attached damage vignette & teleport blink
    vignetteA = Math.max(0, vignetteA - dt * 2.5);
    const low = P.hp / P.maxHp < 0.3 && P.state !== 'dead' ? 0.25 + Math.sin(time * 5) * 0.1 : 0;
    vigMat.uniforms.uDmg.value = Math.max(vignetteA, low);
    vigMat.uniforms.uBlink.value = state.blinkT > 0 ? clamp(state.blinkT / 0.11, 0, 1) : 0;
    vigQuad.visible = vigMat.uniforms.uDmg.value > 0.01 || vigMat.uniforms.uBlink.value > 0.01;
  }

  function onSessionStart(session = null) {
    loadLods(); armsReady(); xrActive = true; lightenVR(true); state.active = true; state.session = session; state.menuOpen = false;
    sortedFor = -1;
    if (paused) { paused = false; $('pause').classList.add('hidden'); }
    if (game.state === 'title' || game.state === 'dead' || game.state === 'won') { $('overlay').classList.add('hidden'); if (net.guest) resetHero(); else resetGame(); } // a guest waits for the host inside
    P.drawn = true;
    hero.root.visible = false;
    rig.visible = true;
    state.rigYaw = angWrap(P.yaw - Math.PI);
    state.hasPrevHead = false; state.hasPrevBlade = false;
    state.hitCd.clear(); state.lastHitDir.clear(); state.insideBeast.clear();
    rig.add(camera);
    camera.position.set(0, 1.6, 0);
    camera.quaternion.identity();
    camera.add(vigQuad);
    equip(); swordMount.visible = !hero.ranged;
    // Place default controller grip pose forward-right so sword starts in front of player even without tracked input
    const dom = slotBySide(domHand()), off = slotBySide(offHand());
    dom.handedness = domHand(); off.handedness = offHand();
    dom.grip.position.set(domHand() === 'right' ? 0.28 : -0.28, 1.15, -0.35);
    off.grip.position.set(offHand() === 'right' ? 0.28 : -0.28, 1.1, -0.3);
    dom.ctrl.position.set(domHand() === 'right' ? 0.28 : -0.28, 1.15, -0.35);
    off.ctrl.position.set(offHand() === 'right' ? 0.28 : -0.28, 1.1, -0.3);
    dom.ctrl.quaternion.setFromAxisAngle(new V3(1, 0, 0), 0.35);
    off.ctrl.quaternion.setFromAxisAngle(new V3(1, 0, 0), 0.35);
    dom.grip.updateMatrix(); off.grip.updateMatrix();
    dom.ctrl.updateMatrix(); off.ctrl.updateMatrix();
    syncRigTransform();
    sortLayers();
    Music.duck(false);
    initAudio();
  }

  function onSessionEnd() {
    xrActive = false; lightenVR(false); state.active = false; state.session = null; state.menuOpen = false;
    sortedFor = -1;
    closeMenu(); hideTeleport();
    rig.visible = false; swordMount.visible = false; shieldMount.visible = false;
    noteMesh.visible = false; foeBar.visible = false; banMesh.visible = false;
    vigQuad.visible = false; laserLine.visible = false; laserDot.visible = false;
    for (const o of popPool) { o.active = false; o.sp.visible = false; }
    camera.remove(vigQuad);
    rig.remove(camera);
    hero.root.visible = true; if (hero.ranged) cast.leaveVR(hero);
    shieldMount.visible = false; setSwordInHand(P.drawn, false); setShieldOnArm(P.drawn, false);
    camera.aspect = innerWidth / innerHeight; fitFov(); camera.updateProjectionMatrix();
    renderer.setPixelRatio(pixelRatio); renderer.setSize(innerWidth, innerHeight);
    sortLayers();
    if (canPause()) pauseGame(); else if (game.state === 'title') showOverlay(net.on ? 'party' : 'title'); else if (game.state === 'dead') showOverlay('fallen'); else if (game.state === 'won') showOverlay('won');
  }

  async function enter() {
    initAudio();
    if (!navigator.xr) return;
    try {
      const session = await navigator.xr.requestSession('immersive-vr', {
        optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'],
      });
      renderer.xr.setFramebufferScaleFactor?.(0.9);
      renderer.xr.setFoveation?.(1);
      session.addEventListener('end', onSessionEnd);
      await renderer.xr.setSession(session);
      await vrScale.start(session, LITE);
      onSessionStart(session);
    } catch (e) { console.warn('VR session failed to start', e); }
  }

  async function checkSupport() {
    const force = new URLSearchParams(location.search).has('vr');
    let ok = force;
    if (!ok && navigator.xr?.isSessionSupported) {
      try { ok = await navigator.xr.isSessionSupported('immersive-vr'); } catch (e) { ok = false; }
    }
    if (ok) armsReady(); document.body.classList.toggle('vr-ready', !!ok);
    for (const id of ['vrBtn', 'pauseVrBtn']) $(id)?.classList.toggle('hidden', !ok);
  }
  $('vrBtn')?.addEventListener('click', enter);
  $('pauseVrBtn')?.addEventListener('click', enter);
  navigator.xr?.addEventListener?.('devicechange', checkSupport);

  // Deterministic simulation helpers for automated verification without Quest hardware
  function simulateEnter() { onSessionStart(null); }
  function simulateExit() { onSessionEnd(); }
  function simulateHandPose(side, joints) {
    const s = slotBySide(side);
    s.handedness = side; s.isHand = true; s.fakeJoints = joints;
    updateSwordMount(1 / 60); updateArms(1 / 60);
    return { pos: swordMount.position.clone(), quat: swordMount.quaternion.clone() };
  }
  function simulateSwordSwipe(fromPos, toPos, duration = 0.12, steps = 6) {
    const dom = slotBySide(domHand());
    dom.isHand = false; dom.fakeJoints = null; dom.hasHandPose = false;
    state.hasPrevBlade = false; state.justMoved = false;
    const dt = duration / steps;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      vA.lerpVectors(fromPos, toPos, t);
      rig.worldToLocal(vA);
      dom.grip.position.copy(vA);
      dom.grip.quaternion.identity();
      dom.grip.updateMatrix();
      updateSwordMount(dt);
      postPhysics(dt, dt);
    }
  }
  function simulateStick(lx, ly, duration = 0.5, rx = 0, ry = 0) {
    const off = slotBySide(offHand()), dom = slotBySide(domHand());
    off.inputSource = { handedness: offHand(), gamepad: { axes: [0, 0, lx, ly], buttons: [] } };
    dom.inputSource = { handedness: domHand(), gamepad: { axes: [0, 0, rx, ry], buttons: [] } };
    const steps = Math.max(1, Math.round(duration * 60));
    for (let i = 0; i < steps; i++) { tick(1 / 60); pressed.clear(); }
    off.inputSource = null; dom.inputSource = null; state.moveVel.set(0, 0, 0);
  }
  function simulateTeleportAim(origin, dir) {
    state.tpAiming = true;
    return computeTeleportArc(origin, dir);
  }
  function simulateTeleportCommit() { return commitTeleport(); }
  function simulateParryCheck(e) { return isGuardingToward(e); }

  return {
    rig, swordMount, swordPivot, shieldMount, slots, state, updateShieldMount,
    get active() { return state.active; },
    get menuOpen() { return state.menuOpen; },
    armoury: rig,
    get rigYaw() { return state.rigYaw; },
    set rigYaw(v) { state.rigYaw = v; },
    domHand, offHand, haptic, update, updatePlayer, postPhysics, updateHUD,
    isGuardingToward, popText: popText3D, showBanner, openMenu, closeMenu,
    refreshMenu: () => { if (state.menuOpen) drawMenu(); },
    reset, enter, checkSupport,
    simulateEnter, simulateExit, simulateHandPose, simulateSwordSwipe, armsReady, get arms() { return arms; },
    simulateStick, simulateTeleportAim, simulateTeleportCommit, simulateParryCheck, equip, hold,
    computeTeleportArc, computeHandSwordPose,
    get tpLine() { return tpLine; }, get tpRing() { return tpRing; },
  };
});

// debug hooks (like medieval-sim's): ?auto=1 skips the title screen; window.__game exposes the state, and
// __game.step(seconds) runs the world in 1/60 s steps without drawing, for quick tests; __freezeAI = true stops the beasts
window.__game = { net, cast, wearCharacter, chooseCharacter, CHARACTERS, ENEMIES, foes, spawnEnemy, eachPlayer, Beast, Ogre, SFX, Marks, impact, punch, cloth, contacts, bolt: ArenaBolt.strike, setShake: v => { shake = v; },
  P, beasts, obstacles, hero, camera, scene, THREE, game, settings, Weather, POSE, vr,
  startRound, ROUNDS, endlessRound, resetGame, startAttack, hitPlayer, currentTarget, switchTarget, acquireLock, barrierSpawn: barrier.spawn,
  get lockTarget() { return lockTarget; }, get lockOn() { return lockOn; }, set lockOn(v) { lockOn = v; },
  press(code) { pressed.add(code); }, Daylight, adapt: s => adaptResolution(s), get pixelRatio() { return pixelRatio; }, setHour: h => { Daylight.setHour(h); },
  renderer, draw: () => drawFrame(), vrScale, sunShadow, get town() { return town; },
  // debug: average cost of a frame (simulation + drawing) over n frames, and what the renderer drew
  bench(n = 5) { renderer.setPixelRatio(1); const t0 = performance.now(); for (let i = 0; i < n; i++) { tick(1 / 60); drawFrame(); renderer.getContext().finish(); } const ms = (performance.now() - t0) / n; renderer.setPixelRatio(pixelRatio); return { ms: +ms.toFixed(1), calls: renderer.info.render.calls, tris: renderer.info.render.triangles }; }, hold(code, v = true) { keys[code] = v; },
  step(seconds, fps = 60) { for (let i = 0; i < Math.round(seconds * fps); i++) { tick(1 / fps); pressed.clear(); } },
};
let newsT = 0;
net.attach({ P, hero, beasts, game, scene, camera, settings, POSE, SFX, CHARACTERS, ENEMIES, PRESSING, Trail, groundH, camWorldPos, bloodBurst, showMsg, hitPlayer,
  toRoman, begin, quitToTitle, gameOver, revive, startBreather, followRound, announce, wakeAudio: initAudio, xr: () => xrActive,
  openTitle: () => showOverlay('title'), openParty: () => showOverlay('party'),
  news(text) { $('news').textContent = text; $('news').style.opacity = 1; clearTimeout(newsT); newsT = setTimeout(() => { $('news').style.opacity = 0; }, 3500); },
  // a blow somebody else dealt or took: it shows, but doesn't stop or shake this player's own picture
  quietly(fn) { const k = [hitStop, slowMo, shake, punch.fov], v = punch.vel.clone(); try { fn(); } finally { [hitStop, slowMo, shake, punch.fov] = k; punch.vel.copy(v); } },
  background() { const now = performance.now(), dt = clamp((now - last) / 1000, 0, 0.05); last = now; tick(dt); pressed.clear(); } });
SFX.crackle = () => nz({ dur: 0.03, type: 'highpass', f0: 2200, f1: 3200, gain: rand(0.01, 0.04) });
// ============================================================ loading: build + warm up every shader before play
// Physical materials (clearcoat/sheen) are slow to compile on Windows/ANGLE; doing it here instead of
// on the first frame a beast appears avoids a multi-second freeze when entering the arena.
// the bar only ever moves forward
let loadPct = 0;
const loadTo = p => { if (p > loadPct) { loadPct = p; $('loadFill').style.transform = `scaleX(${p / 100})`; $('loadBar').setAttribute('aria-valuenow', Math.round(p)); } };
async function preload() {
  const step = async (label, pct, fn) => {
    $('loadStep').textContent = label; loadTo(pct);
    await new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));
    await fn();
  };
  let warm, warmOgre, coolFoes;
  await step('Raising the town', 15, () => { buildTown(); Math.random = realRandom; for (const o of scene.children) if (o.isMesh && o !== sky && o !== barrier.dome && o.visible && !o.material.isShaderMaterial && !o.material.transparent) townParts.add(o); for (const b of banners) townParts.delete(b.m); }); // the world is built: back to real randomness
  await step('Waking the Thornbeak', 25, async () => {
    // the models and textures are most of the wait on a phone: each one that arrives moves the bar (25 to 60 %)
    THREE.DefaultLoadingManager.onProgress = (url, done, total) => loadTo(25 + 35 * done / Math.max(total, 36));
    const ogreLoad = loadOgre(), foesLoad = foes.load(); ogreLoad.catch(() => {}); // reported below
    try {
      const [h, tex] = await Promise.all([new GLTFLoader().loadAsync('models/hero.glb'), loadHeroTextures()]);
      heroTemplate = { scene: h.scene, tex };
    } catch (e) { console.warn('hero.glb failed to load, using primitive hero', e); }
    try { shieldTemplate = await loadShield(); } catch (e) { console.warn('shield.glb failed to load, he fights without', e); }
    wearCharacter('swordsman'); await chooseCharacter(settings.char, false);
    try { beastTemplate = await loadBeast(); for (const t of beastTemplate.maps) if (t) renderer.initTexture(t); } // no hitch when the next kind walks in
    catch (e) { console.warn('thornbeak.glb failed to load, using primitive model', e); }
    try { ogreTemplate = await ogreLoad; for (const t of Object.values(ogreTemplate.N)) renderer.initTexture(t); }
    catch (e) { console.warn('ogre.glb failed to load, using primitive model', e); }
    await foesLoad;
  });
  await step('Opening the cage', 62, () => {
    warm = new Beast(1, 0, 0); warm.pos.set(0, 0, 0); warm.rig.root.position.set(0, 0, 0);
    warmOgre = new Ogre(); warmOgre.pos.set(2, 0, 0); warmOgre.rig.root.position.set(2, 0, 0); coolFoes = foes.warm();
    setSwordInHand(true);
    popText(new V3(0, -50, 0), '', '');
  });
  await step('Sharpening the sword', 70, async () => {
    rebakeEnv(); // what his steel mirrors, in the light of this hour
    camera.position.set(0, 4, 10); camera.lookAt(0, 1.5, 0);
    Weather.warm(true); // the rain's material too, so the first shower doesn't stall on a shader compile
    if (renderer.compileAsync) await renderer.compileAsync(scene, camera); else renderer.compile(scene, camera);
    Weather.warm(false);
  });
  await step('Lighting the torches', 88, () => {
    trail.push(new V3(0, 1, 0), new V3(0, 2, 0)); trail.update(0);
    renderer.render(scene, camera);
  });
  await step('Calling the musicians', 96, () => {
    try { initAudio(); } catch (e) { console.warn(e); }
  });
  if (LITE) await step('Calling the musicians', 98, async () => { await loadLods(); try { prepareVR(); } catch (e) { console.warn('VR runs without its lighter scene', e); } });
  warm.dispose(); warmOgre.dispose(); coolFoes(); trail.samples.length = 0; setSwordInHand(false);
  THREE.DefaultLoadingManager.onProgress = undefined;
  loadTo(100); $('loadStep').textContent = 'Ready';
  $('loading').classList.add('hidden');
  showOverlay(net.invited ? 'party' : 'title');
  vr.checkSupport();
  last = performance.now();
  renderer.setAnimationLoop(loop);
  if (new URLSearchParams(location.search).has('auto')) begin();
}
preload().catch(e => { console.error(e); window.loadFailed?.('The game hit a problem while starting. Try again.'); });
