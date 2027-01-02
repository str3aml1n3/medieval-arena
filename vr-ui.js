// What the panels look like in a headset: the pause and fallen menus, the bands on the sleeve, the bar over a beast, banners and hit
// numbers, all drawn on canvases in the style of the flat menus (index.html): Cinzel and Alegreya Sans, dark leather, worn gold,
// and the same iron bars (barSkins() and uiSkins() in game.js). Only drawing happens here; game.js decides what to say and when.
// Everything keeps to sizes that stay sharp on a Quest 2 and is redrawn only when something on it changes.
export const SIZE = { menu: [1024, 1024], sleeve: [384, 64], note: [384, 64], foe: [640, 112], banner: [1024, 320], pop: [384, 96] };
const HEAD = "'Cinzel',Georgia,serif", TEXT = "'Alegreya Sans','Segoe UI',system-ui,sans-serif";
// a canvas draws with a web font only once it has arrived; `redraw` is called then
export const fontsReady = redraw => Promise.all([`700 40px ${HEAD}`, `400 40px ${TEXT}`, `700 40px ${TEXT}`].map(f => document.fonts?.load(f))).then(redraw, () => {});

export function makeUi(skin) { // skin: { frame, grain } canvases
  const HP = ['#e8604a', '#c4241a', '#8e140d', '#560804'], ST = ['#f2e2a0', '#c9a945', '#94792a', '#4c3c12'], FOE = ['#ee8554', '#c23d1a', '#8a2510', '#4c1206'];
  const clamp01 = v => Math.min(1, Math.max(0, v || 0));
  const vertical = (c, y0, y1, ...stops) => { const g = c.createLinearGradient(0, y0, 0, y1); stops.forEach((s, i) => g.addColorStop(i / (stops.length - 1), s)); return g; };
  const box = (c, x, y, w, h, r) => { c.beginPath(); c.roundRect ? c.roundRect(x, y, w, h, r) : c.rect(x, y, w, h); };
  const spaced = (c, px) => { if ('letterSpacing' in c) c.letterSpacing = px + 'px'; };

  // One line of text, made smaller if it would not fit `max`. o: align, color (or 'gold'), edge (width of the dark rim), gap (letter spacing)
  function text(c, s, x, y, size, o = {}) {
    const font = k => { c.font = `${o.weight || 700} ${k}px ${o.head ? HEAD : TEXT}`; spaced(c, (o.gap || 0) * k); };
    font(size);
    const w = c.measureText(s).width; if (o.max && w > o.max) font(size *= o.max / w);
    c.textAlign = o.align || 'left'; c.textBaseline = 'alphabetic'; c.lineJoin = 'round';
    if (o.align === 'center') x += (o.gap || 0) * size / 2; // the space after the last letter
    if (o.edge) { c.strokeStyle = o.rim || 'rgba(12,6,3,.85)'; c.lineWidth = o.edge; c.strokeText(s, x, y + o.edge * 0.25); }
    c.fillStyle = o.color === 'gold' ? vertical(c, y - size * 0.74, y + size * 0.04, '#fff3d0', '#efcb86', '#b98742') : Array.isArray(o.color) ? vertical(c, y - size * 0.74, y, ...o.color) : o.color || '#eadfc8';
    c.fillText(s, x, y); spaced(c, 0);
  }

  // A thin gold line that fades out to both sides, with a small diamond in the middle
  function ornament(c, x, y, half) {
    const g = c.createLinearGradient(x - half, 0, x + half, 0);
    g.addColorStop(0, 'rgba(226,189,114,0)'); g.addColorStop(0.5, 'rgba(226,189,114,.85)'); g.addColorStop(1, 'rgba(226,189,114,0)');
    c.fillStyle = g; c.fillRect(x - half, y - 1, half - 14, 2); c.fillRect(x + 14, y - 1, half - 14, 2);
    c.fillStyle = '#e2bd72'; c.beginPath(); c.moveTo(x, y - 7); c.lineTo(x + 7, y); c.lineTo(x, y + 7); c.lineTo(x - 7, y); c.fill();
  }

  const grain = (c, x, y, w, h, a) => { c.save(); c.globalAlpha *= a; c.fillStyle = c.grain ??= c.createPattern(skin.grain, 'repeat'); c.fillRect(x, y, w, h); c.restore(); };

  // The leather sheet everything stands on: a soft shadow round it, light from above, a fine gold edge
  function sheet(c, x, y, w, h, r, alpha) {
    c.save(); c.globalAlpha = alpha;
    c.shadowColor = 'rgba(0,0,0,.75)'; c.shadowBlur = Math.min(x, y) * 0.8; c.shadowOffsetY = Math.min(x, y) * 0.15;
    c.fillStyle = vertical(c, y, y + h, '#32211a', '#1f140e', '#130b07'); box(c, x, y, w, h, r); c.fill();
    c.shadowColor = 'transparent'; c.clip();
    const g = c.createRadialGradient(x + w / 2, y, 0, x + w / 2, y, w * 0.7); g.addColorStop(0, 'rgba(214,150,78,.2)'); g.addColorStop(1, 'rgba(214,150,78,0)');
    c.fillStyle = g; c.fillRect(x, y, w, h); grain(c, x, y, w, h, 0.55);
    c.restore();
    c.lineWidth = 2; c.strokeStyle = vertical(c, y, y + h, 'rgba(240,207,138,.75)', 'rgba(190,140,74,.35)', 'rgba(150,104,50,.5)'); box(c, x, y, w, h, r); c.stroke();
  }

  // The iron bar of the flat screen: the frame's ends keep their shape, the middle is stretched
  function bar(c, x, y, w, h, fill, value, ghost) {
    const f = skin.frame, k = h / f.height, e = 24 * k, cx = x + e, cw = w - 2 * e, cy = y + 10 * k, ch = 24 * k;
    c.drawImage(f, 0, 0, 24, f.height, x, y, e, h); c.drawImage(f, 24, 0, f.width - 48, f.height, cx, y, cw, h); c.drawImage(f, f.width - 24, 0, 24, f.height, x + w - e, y, e, h);
    if (ghost > value) { c.fillStyle = 'rgba(255,226,190,.4)'; c.fillRect(cx, cy, cw * clamp01(ghost), ch); }
    const v = cw * clamp01(value); if (v < 1) return;
    c.save(); c.beginPath(); c.rect(cx, cy, v, ch); c.clip();
    c.fillStyle = vertical(c, cy, cy + ch, ...fill); c.fillRect(cx, cy, v, ch); grain(c, cx, cy, v, ch, 0.5);
    c.fillStyle = 'rgba(255,240,220,.3)'; c.fillRect(cx, cy + ch * 0.16, v, Math.max(1.5, ch * 0.07)); // a gloss along the top
    const g = c.createLinearGradient(cx + v - 10, 0, cx + v, 0); g.addColorStop(0, 'rgba(255,236,200,0)'); g.addColorStop(1, 'rgba(255,236,200,.55)'); // the bright end
    c.fillStyle = g; c.fillRect(cx + v - 10, cy, 10, ch); c.restore();
  }

  // Health and stamina as part of the sleeve on the off arm: two narrow bands round the cuff, worked like a trim. Enamel let into
  // the swordsman's bracer, thread in the archer's leather and the wizard's cloth. The colour runs back as they are spent and
  // leaves a shallow groove through which the sleeve shows. Arm.inlay() in vr-arms.js lays this on, lit like the sleeve.
  const TRIM = { swordsman: ['#74170f', '#7d6230', '#6d6048'], archer: ['#8a2414', '#8a6830', '#8a693f'], wizard: ['#861d2a', '#947332', '#7f8292'] };
  function sleeve(c, who, hp, ghost, st) {
    const [W, H] = SIZE.sleeve, trim = TRIM[who] || TRIM.swordsman, sewn = who !== 'swordsman', x = W * 0.1, len = W * 0.8;
    c.clearRect(0, 0, W, H);
    const band = (y, h, color, v, gh) => {
      c.fillStyle = vertical(c, y, y + h, 'rgba(8,5,4,.6)', 'rgba(8,5,4,.36)'); c.fillRect(0, y, W, h);
      const put = (from, to, style) => {
        const a = x + len * clamp01(from), b = x + len * clamp01(to); if (b <= a) return; c.fillStyle = style;
        if (!sewn) { c.fillRect(a, y, b - a, h); return; }
        for (let t = a; t < b; t += 4) { c.beginPath(); c.moveTo(t + 2, y); c.lineTo(t + 5, y); c.lineTo(t + 3, y + h); c.lineTo(t, y + h); c.fill(); } // slanting stitches
      };
      put(v, gh, 'rgba(214,180,140,.3)'); put(0, v, color);
      if (v > 0.02) { c.fillStyle = color; c.fillRect(0, y, x, h); }
      c.fillStyle = vertical(c, y, y + h, 'rgba(0,0,0,.4)', 'rgba(255,235,205,.1)', 'rgba(0,0,0,.15)'); c.fillRect(0, y, W, h); // let in, not laid on
    };
    band(10, 24, trim[0], hp, ghost); band(44, 11, trim[1], st, 0);
    grain(c, 0, 10, W, 45, 0.9);
    c.strokeStyle = trim[2]; c.lineWidth = 2; if (sewn) c.setLineDash([6, 3]);
    for (const y of [7, 39, 58]) { c.beginPath(); c.moveTo(0, y); c.lineTo(W, y); c.stroke(); } c.setLineDash([]);
    c.save(); c.globalCompositeOperation = 'destination-in'; const g = c.createLinearGradient(0, 0, W, 0); // it goes on round the arm, out of sight
    g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(0.08, '#000'); g.addColorStop(0.92, '#000'); g.addColorStop(1, 'rgba(0,0,0,0)'); c.fillStyle = g; c.fillRect(0, 0, W, H); c.restore();
  }
  // one line of small print over the off hand: how a weapon is used, or the frame rate if the player asked for it
  function note(c, s) { const [W, H] = SIZE.note; c.clearRect(0, 0, W, H); text(c, s, W / 2, 42, 30, { align: 'center', edge: 5, rim: 'rgba(12,6,3,.5)', color: 'rgba(241,232,214,.95)', max: W - 16 }); }

  function foe(c, name, hp, ghost) {
    const [W, H] = SIZE.foe; c.clearRect(0, 0, W, H);
    text(c, name, W / 2, 38, 30, { head: true, align: 'center', gap: 0.12, color: 'gold', edge: 7, max: W - 24 });
    bar(c, 30, 52, W - 60, 50, FOE, hp, ghost);
  }

  function banner(c, title, sub) {
    const [W, H] = SIZE.banner; c.clearRect(0, 0, W, H);
    c.save(); c.translate(W / 2, H / 2); c.scale(1, H / W); // a shade that fades out on every side, to read on a bright sky
    const g = c.createRadialGradient(0, 0, 0, 0, 0, W / 2); g.addColorStop(0, 'rgba(13,8,6,.74)'); g.addColorStop(0.5, 'rgba(13,8,6,.46)'); g.addColorStop(1, 'rgba(13,8,6,0)');
    c.fillStyle = g; c.fillRect(-W / 2, -W / 2, W, W); c.restore();
    text(c, title, W / 2, sub ? 158 : 194, 100, { head: true, align: 'center', gap: 0.08, color: 'gold', edge: 9, rim: 'rgba(12,6,3,.6)', max: W - 120 });
    ornament(c, W / 2, sub ? 194 : 232, 300);
    if (sub) text(c, sub, W / 2, 246, 40, { align: 'center', gap: 0.04, color: '#f1e8d6', edge: 5, rim: 'rgba(12,6,3,.6)', max: W - 160 });
  }

  const POP = { crit: [68, '#fff0b8', '#ffb347', '#e0661c'], player: [58, '#ffb0a0', '#ff5b4b', '#b81f16'], block: [46, '#ffffff', '#d6e0ea', '#8fa0b2'], timing: [38, '#fffbe0', '#f6e7a8', '#d3b45c'], '': [56, '#fff4de', '#ffd9a0', '#d79a50'] };
  function pop(c, s, cls) {
    const [W, H] = SIZE.pop, [size, ...color] = POP[cls] || POP['']; c.clearRect(0, 0, W, H);
    text(c, s, W / 2, H / 2 + size * 0.36, size, { head: true, align: 'center', gap: cls === 'timing' || cls === 'block' ? 0.08 : 0, color, edge: 9, max: W - 24 });
  }

  function button(c, b, hover) {
    const { x, y, w, h } = b, r = 10;
    c.save(); c.shadowColor = hover ? 'rgba(255,196,104,.55)' : 'rgba(0,0,0,.6)'; c.shadowBlur = hover ? 26 : 12; c.shadowOffsetY = hover ? 0 : 5;
    c.fillStyle = b.main ? (hover ? vertical(c, y, y + h, '#ffe3a6', '#e6b768', '#a87835') : vertical(c, y, y + h, '#f0cf8a', '#cf9f54', '#8f6428'))
      : (hover ? vertical(c, y, y + h, '#6a4628', '#452b19', '#2f1c10') : vertical(c, y, y + h, '#3f2a1b', '#271910', '#190f09'));
    box(c, x, y, w, h, r); c.fill(); c.shadowColor = 'transparent'; c.clip(); grain(c, x, y, w, h, 0.8); c.restore();
    c.lineWidth = 2; c.strokeStyle = b.main ? vertical(c, y, y + h, '#fff0c6', '#8a6128') : vertical(c, y, y + h, hover ? '#ffe9b8' : 'rgba(248,224,170,.7)', hover ? '#c89850' : 'rgba(120,85,40,.6)');
    box(c, x + 1, y + 1, w - 2, h - 2, r - 1); c.stroke();
    const size = b.main ? 46 : 38;
    text(c, b.label, x + w / 2, y + h / 2 + size * 0.35, size, { head: true, align: 'center', gap: 0.03, color: b.main ? '#1d1108' : hover ? '#fff3d2' : '#f0d9a6', edge: b.main ? 0 : 4, max: w - 40 });
  }

  // a setting: what it is on the left, what it stands on at the right, and an arrow that says it can be changed
  function row(c, b, hover) {
    const { x, y, w, h } = b, mid = y + h / 2;
    if (hover) { const g = c.createLinearGradient(x, 0, x + w, 0); g.addColorStop(0, 'rgba(226,170,92,.1)'); g.addColorStop(1, 'rgba(226,170,92,.36)'); c.fillStyle = g; box(c, x, y + 4, w, h - 8, 10); c.fill(); }
    else if (!b.last) { c.fillStyle = 'rgba(241,232,214,.1)'; c.fillRect(x + 12, y + h - 1, w - 24, 2); }
    text(c, b.label, x + 20, mid + 13, 38, { weight: 400, color: hover ? '#fff3d2' : 'rgba(241,232,214,.78)' });
    text(c, b.value, x + w - 56, mid + 13, 40, { align: 'right', color: hover ? '#fff3d2' : '#f0d9a6', max: w * 0.56 });
    c.strokeStyle = hover ? '#fff3d2' : '#c1954a'; c.lineWidth = 4; c.lineCap = c.lineJoin = 'round';
    c.beginPath(); c.moveTo(x + w - 32, mid - 11); c.lineTo(x + w - 21, mid); c.lineTo(x + w - 32, mid + 11); c.stroke();
  }

  // Draws the menu and returns its buttons with their places on the canvas.
  // m: { title, sub, main: {id,label}, rows: [{id,label,value}], foot: [{id,label}] }; hover: the id pointed at
  function menu(c, m, hover) {
    const [W, H] = SIZE.menu, X = 124, w = W - 2 * X, gap = 20, rowH = 92, out = [];
    const tall = 232 + 108 + (m.rows.length ? 24 + m.rows.length * rowH : 0) + 24 + 92 + 56, top = Math.round((H - tall) / 2);
    c.clearRect(0, 0, W, H);
    sheet(c, 64, top, W - 128, tall, 30, 0.97);
    text(c, m.title, W / 2, top + 108, 80, { head: true, align: 'center', gap: 0.03, color: 'gold', edge: 6, rim: 'rgba(8,4,2,.6)', max: w });
    if (m.sub) text(c, m.sub, W / 2, top + 158, 34, { align: 'center', weight: 400, color: 'rgba(241,232,214,.82)', max: w });
    ornament(c, W / 2, top + 194, 300);
    let y = top + 232;
    out.push({ ...m.main, main: true, x: X, y, w, h: 108 }); y += 108 + 24;
    m.rows.forEach((r, i) => { out.push({ ...r, row: true, last: i === m.rows.length - 1, x: X, y, w, h: rowH }); y += rowH; });
    if (m.rows.length) y += 24;
    const fw = (w - gap * (m.foot.length - 1)) / m.foot.length;
    m.foot.forEach((b, i) => out.push({ ...b, x: X + i * (fw + gap), y, w: fw, h: 92 }));
    for (const b of out) (b.row ? row : button)(c, b, b.id === hover);
    return out;
  }

  // White pictures, tinted by their material: the ring on the ground where a teleport ends, and the spot where the pointer meets the menu
  function ring() {
    const cv = document.createElement('canvas'); cv.width = cv.height = 256; const c = cv.getContext('2d');
    const g = c.createRadialGradient(128, 128, 0, 128, 128, 128);
    for (const [at, a] of [[0, 0.34], [0.3, 0.1], [0.62, 0.12], [0.76, 0.5], [0.84, 0.22], [1, 0]]) g.addColorStop(at, `rgba(255,255,255,${a})`);
    c.fillStyle = g; c.fillRect(0, 0, 256, 256);
    c.strokeStyle = '#fff'; c.lineWidth = 5; c.beginPath(); c.arc(128, 128, 98, 0, 7); c.stroke();
    c.lineWidth = 2; c.globalAlpha = 0.6; c.beginPath(); c.arc(128, 128, 84, 0, 7); c.stroke(); c.globalAlpha = 1;
    c.fillStyle = '#fff'; for (let i = 0; i < 4; i++) { c.save(); c.translate(128, 128); c.rotate(i * Math.PI / 2); c.beginPath(); c.moveTo(0, -62); c.lineTo(9, -76); c.lineTo(0, -90); c.lineTo(-9, -76); c.fill(); c.restore(); }
    return cv;
  }
  function spot() {
    const cv = document.createElement('canvas'); cv.width = cv.height = 64; const c = cv.getContext('2d'), g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
    for (const [at, a] of [[0, 1], [0.26, 1], [0.36, 0.45], [1, 0]]) g.addColorStop(at, `rgba(255,255,255,${a})`);
    c.fillStyle = g; c.fillRect(0, 0, 64, 64); return cv;
  }
  return { sleeve, note, foe, banner, pop, menu, ring, spot };
}
