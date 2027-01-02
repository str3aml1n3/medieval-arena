# Packages the game as a self-contained HTML5 zip for itch.io:  python3 tools/build_itch.py [out.zip]
#
# The zip holds index.html, game.js, version.js, the models and icons, plus local copies of three.js (the addons the
# game imports and whatever they import in turn) and the FluidR3_GM soundfont files the music uses, so the itch.io
# page does not depend on unpkg or GitHub Pages being up. If a download fails, that piece keeps its CDN URL and the
# build prints a warning (pass --strict to fail instead). Default output: dist/medieval-arena-itch.zip
import io, json, pathlib, posixpath, re, sys, tarfile, urllib.request, zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
THREE_VER = '0.160.0'
THREE_TGZ = f'https://registry.npmjs.org/three/-/three-{THREE_VER}.tgz'
SF_URL = 'https://gleitz.github.io/midi-js-soundfonts/FluidR3_GM/'
SF_MIRRORS = [SF_URL, 'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/']
FILES = ['index.html', 'game.js', 'net.js', 'characters.js', 'foes.js', 'vr-arms.js', 'vr-lite.js', 'vr-ui.js', 'version.js', 'vendor/peerjs.min.js', 'vendor/peerjs.LICENSE', 'favicon.ico', 'apple-touch-icon.png', 'icon-512.png',
         'models/hero.glb', 'models/archer.glb', 'models/wizard.glb', 'models/shield.glb', 'models/thornbeak.glb', 'models/ogre.glb', *(f'models/{n}.glb' for n in ('goblin', 'elf', 'skeleton', 'foe-arms', 'orb')), 'models/vr-arms.glb', 'models/lods.bin', 'models/lods.json',
         'textures/loading-wide.jpg', 'textures/loading-tall.jpg',
         *(f'textures/hero-{n}.jpg' for n in ('color', 'normal', 'metal', 'leather', 'steel')),
         *(f'textures/shield-{n}.jpg' for n in ('color', 'normal', 'metal')),
         *(f'textures/{who}{part}-{n}.jpg' for who in ('archer', 'wizard') for part in ('', '-skin') for n in ('color', 'normal', 'metal')),
         *(f'textures/{who}-{n}.jpg' for who in ('ogre', 'goblin', 'elf', 'skeleton', 'foe-arms') for n in ('color', 'normal', 'rough')), 'textures/orb-color.jpg', 'textures/orb-glow.jpg',
         *(f'textures/vr-{n}.jpg' for n in ('hand-color', 'hand-normal', 'sword-color', 'sword-normal', 'sword-metal', 'archer-color', 'archer-normal', 'wizard-color', 'wizard-normal')),
         *(f'textures/thornbeak-{n}.jpg' for n in ('color', 'ashen', 'bloodcrest', 'normal', 'rough'))]

args = [a for a in sys.argv[1:] if not a.startswith('--')]
strict = '--strict' in sys.argv
out = pathlib.Path(args[0]) if args else ROOT / 'dist' / 'medieval-arena-itch.zip'


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'medieval-arena-build'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fetch_any(urls):
    errors = []
    for url in urls:
        try:
            return fetch(url)
        except Exception as e:  # noqa: BLE001
            errors.append(f'{url}: {e}')
    raise OSError('; '.join(errors))


def warn(msg):
    if strict:
        sys.exit('error: ' + msg)
    print('warning: ' + msg, file=sys.stderr)


files = {f: (ROOT / f).read_bytes() for f in FILES}
index = files['index.html'].decode()
game = files['game.js'].decode()

# --- three.js: pull the npm tarball and copy the build plus every addon reachable from the game's imports
try:
    tar = tarfile.open(fileobj=io.BytesIO(fetch(THREE_TGZ)), mode='r:gz')
    pkg = lambda p: tar.extractfile('package/' + p).read()
    files['vendor/three/build/three.module.js'] = pkg('build/three.module.js')
    todo = sorted(set(re.findall(r"from 'three/addons/([^']+)'", game)))
    seen = set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        src = pkg('examples/jsm/' + rel).decode()
        files['vendor/three/addons/' + rel] = src.encode()
        base = pathlib.PurePosixPath(rel).parent
        for dep in re.findall(r"""(?:from|import)\s*['"](\.{1,2}/[^'"]+)['"]""", src):
            todo.append(posixpath.normpath(str(base / dep)))
    imports = {'three': './vendor/three/build/three.module.js', 'three/addons/': './vendor/three/addons/'}
    index, n = re.subn(r'(<script type="importmap">\s*)\{.*?\}\s*\}', lambda m: m.group(1) + json.dumps({'imports': imports}),
                       index, count=1, flags=re.S)
    if not n:
        sys.exit('error: could not find the importmap in index.html')
    print(f'three.js {THREE_VER}: vendored {len(seen)} addon file(s)')
except Exception as e:  # noqa: BLE001
    warn(f'three.js not vendored, keeping unpkg ({e})')

# --- soundfonts: copy each instrument file the score loads and point the game at the local folder
insts = re.findall(r"\[\s*'([a-z0-9_]+)',\s*\d+,\s*\d+\s*\]", game[game.index('const INST'):game.index('const ORDER')])
try:
    for name in insts:
        files[f'soundfonts/{name}-mp3.js'] = fetch_any([m + name + '-mp3.js' for m in SF_MIRRORS])
    game = game.replace(f"const SF = '{SF_URL}';", "const SF = './soundfonts/';", 1)
    print(f'soundfonts: vendored {len(insts)} instrument(s)')
except Exception as e:  # noqa: BLE001
    warn(f'soundfonts not vendored, keeping {SF_URL} ({e})')

files['index.html'] = index.encode()
files['game.js'] = game.encode()

out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name in sorted(files):
        z.writestr(name, files[name])
build = re.search(r'build: (\d+)', files['version.js'].decode()).group(1)
print(f'{out}  ({len(files)} files, {out.stat().st_size / 1e6:.1f} MB, build {build})')
