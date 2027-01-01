// What one VR picture costs, in an emulated Quest 2:  NODE_PATH=... node tools/vr_measure.js [out.jpg] ['&round=7&lite=1']
// Needs the npm packages playwright (with its Chromium), iwer and three@0.160.0 where Node finds them. Times are those of a
// software renderer: only good for comparing one version with another. Draw calls and triangles are real (both eyes).
const http = require('http'), fs = require('fs'), path = require('path'), { chromium } = require('playwright');
const ROOT = path.resolve(__dirname, '..'), out = process.argv[2] || 'vr.jpg', query = process.argv[3] || '&round=3&lite=1';
const pkg = (name, file) => { const d = require.resolve.paths(name).map(p => path.join(p, name)).find(fs.existsSync); if (!d) throw new Error('npm install ' + name); return path.join(d, file); };
const TYPES = { '.js': 'text/javascript', '.html': 'text/html', '.jpg': 'image/jpeg', '.json': 'application/json' };
(async () => {
  const srv = http.createServer((q, r) => fs.readFile(path.join(ROOT, q.url.split('?')[0].replace(/\/$/, '/index.html')), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': TYPES[path.extname(q.url.split('?')[0])] || (q.url.startsWith('/?') ? 'text/html' : 'application/octet-stream') }); r.end(d); }));
  await new Promise(r => srv.listen(0, '127.0.0.1', r));
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: 1600, height: 900 } });
  await p.route(u => u.hostname !== '127.0.0.1', r => { const m = r.request().url().match(/unpkg\.com\/three@[\d.]+\/(.*)/); return m ? r.fulfill({ path: pkg('three', m[1]), contentType: 'text/javascript' }) : r.abort(); });
  p.on('pageerror', e => console.log('ERROR', e.message)); p.on('console', m => { if (m.type() === 'error' && !/ERR_FAILED/.test(m.text())) console.log(m.text().slice(0, 500)); });
  await p.addInitScript({ path: pkg('iwer', 'build/iwer.js') });
  await p.addInitScript(() => {
    window.__noRender = true; const d = window.__xr = new IWER.XRDevice(IWER.metaQuest2, { stereoEnabled: true }); d.installRuntime({ polyfillLayers: false, forceInstall: true });
    const S = window.__gl = { calls: 0, tris: 0 }, P = WebGL2RenderingContext.prototype, count = (n, f) => { const g = P[n]; P[n] = function (...a) { S.calls++; if (a[0] === 4) S.tris += f(a) / 3; return g.apply(this, a); }; };
    count('drawElements', a => a[1]); count('drawArrays', a => a[2]); count('drawElementsInstanced', a => a[1] * a[4]); count('drawArraysInstanced', a => a[2] * a[3]);
  });
  await p.goto(`http://127.0.0.1:${srv.address().port}/?hour=11${query}`);
  await p.waitForFunction(() => document.getElementById('loading')?.classList.contains('hidden'), null, { timeout: 120000, polling: 200 });
  await p.evaluate(() => { window.__freezeAI = true; document.getElementById('vrBtn').click(); });
  await p.waitForFunction(() => __game.renderer.xr.isPresenting, null, { timeout: 60000, polling: 200 });
  console.log(await p.evaluate(async () => {
    await __game.vr.armsReady(); __game.step(4, 30); window.__noRender = false;
    const s = __game.renderer.xr.getSession(), frame = () => new Promise(r => s.requestAnimationFrame(r)), rows = [];
    for (let i = 0; i < 4; i++) await frame();
    for (let i = 0; i < 6; i++) { __gl.calls = __gl.tris = 0; const t = performance.now(); await frame(); rows.push(`${__gl.calls} draw calls, ${Math.round(__gl.tris)} triangles, ${Math.round(performance.now() - t)} ms`); }
    return rows.join('\n');
  }));
  await p.screenshot({ path: out, type: 'jpeg', quality: 88 }); await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
