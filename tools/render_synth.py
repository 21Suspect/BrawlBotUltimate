"""Synthetic, perfectly labelled training frames for the vision model (YOLO, same convention as tools/make_yolo.py).

Each frame: a real battle background (logs/trainset frame with its labelled figures/ball removed by patch fill)
+ 3D figures rendered through the game camera (src/camera.json, pinhole fit in tools/models3d/gamecam.py) at the
correct scale, posed from their animations (idle / walk / attack / super), random team (me / mate / enemy),
plus everything the game draws around them: blob shadow, team ring, health bar with white HP number and name
(me: green name, green bar, ammo bar), occasional bush occlusion, motion blur, hit flashes, projectiles and
effects; summons (mate_spawn / enemy_spawn); the ball with or without the two white arcs.

Figures: by default original procedural stand-ins (tools/models3d/standin.py). Any glTF models can be used with
--models DIR (*.glb with animations, or catalog.py --convert output: <brawler>/<skin>/{idle,walk,attack}.glb).

  venv/bin/python -I tools/render_synth.py --n 2000                # -> datasets/synth/{images,labels}/{train,val}
  venv/bin/python -I tools/render_synth.py --n 12 --examples       # + datasets/synth/examples/ (boxes drawn)
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
from models3d import hud, props  # noqa: E402
from models3d.gamecam import default_camera  # noqa: E402
from models3d.glrender import GLRenderer, model_to_world, composite  # noqa: E402
from models3d.gltf_model import Model  # noqa: E402

sys.path.insert(0, str(ROOT / 'src'))
try:  # the bot's own code (project files): menu filter + single-frame figure detector
    import scene as _scene  # noqa: E402
    import tracker as _tracker  # noqa: E402
except Exception:  # pragma: no cover
    _scene = _tracker = None

OUT = ROOT / 'datasets' / 'synth'
W, H = 1448, 664
CLASSES = ['me', 'mate', 'enemy', 'ball', 'mate_spawn', 'enemy_spawn']


def _make_yolo_consts():
    """Box convention constants read from tools/make_yolo.py (kept in sync without importing it)."""
    src = (ROOT / 'tools' / 'make_yolo.py').read_text()
    half = float(re.search(r'^BOX_HALF_W\s*=\s*([\d.]+)', src, re.M).group(1))
    top = float(re.search(r'^BOX_TOP\s*=\s*([\d.]+)', src, re.M).group(1))
    return half, top


BOX_HALF_W, BOX_TOP = _make_yolo_consts()


def fig_box(f):
    """Identical to make_yolo.fig_box (fractions of the frame)."""
    x0, x1 = f['x'] - max(BOX_HALF_W, f.get('rx', 0)), f['x'] + max(BOX_HALF_W, f.get('rx', 0))
    y0, y1 = f.get('bar_y', f['y'] - .17) - BOX_TOP, f['y'] + f.get('ry', .04)
    return x0, y0, x1, y1


def ball_box(b):
    r = (b.get('r') or .012) * 1.15
    return b['x'] - r, b['y'] - r * W / H, b['x'] + r, b['y'] + r * W / H


def yolo_lines(objs):
    lines = []
    for cls, (x0, y0, x1, y1) in objs:
        x0, y0, x1, y1 = max(0., x0), max(0., y0), min(1., x1), min(1., y1)
        if x1 - x0 < .004 or y1 - y0 < .004:
            continue
        lines.append(f'{cls} {(x0 + x1) / 2:.5f} {(y0 + y1) / 2:.5f} {x1 - x0:.5f} {y1 - y0:.5f}')
    return lines


# ---------------------------------------------------------------------------------------------- models
class FigureBank:
    """Loads figure models; each entry: dict(name, roles={role: (Model, anim_name)}, height)."""

    def __init__(self, models_dir=None, n_standins=48, rng=None):
        self.entries = []
        if models_dir:
            self._load_dir(Path(models_dir))
        if not self.entries:
            from models3d import standin
            d = ROOT / 'data' / 'game' / 'models' / 'standins'
            have = sorted(d.glob('standin_*.glb')) if d.is_dir() else []
            if len(have) < n_standins:
                have = standin.make(n_standins, d)
            for p in have[:n_standins]:
                m = Model(p)
                roles = {r: (m, r) for r in ('idle', 'walk', 'attack', 'super') if r in m.animations}
                self.entries.append(dict(name=p.stem, roles=roles, scale=1.0, strip=[]))

    def _load_dir(self, d):
        role_files = ('idle', 'walk', 'attack', 'super')
        dirs = {p.parent for p in d.rglob('*.glb')}
        for sd in sorted(dirs):
            files = {p.stem: p for p in sd.glob('*.glb')}
            if any(r in files for r in role_files):
                roles = {}
                for r in role_files:
                    if r in files:
                        m = Model(files[r])
                        if m.animations:
                            roles[r] = (m, next(iter(m.animations)))
                if roles:
                    self.entries.append(self._norm(sd.name if sd.name != 'standins' else sd.stem, roles))
            else:
                for p in files.values():
                    m = Model(p)
                    if not m.mesh_nodes:
                        continue
                    an = list(m.animations)
                    roles = {r: (m, a) for r in role_files for a in an if r in a.lower()}
                    if not roles:
                        roles = {'idle': (m, an[0] if an else None)}
                    self.entries.append(self._norm(p.stem, roles))

    def _norm(self, name, roles):
        m0 = next(iter(roles.values()))[0]
        lo, hi = m0.bounds()
        h = max(hi[1] - lo[1], 1e-3)
        target = 1.7
        scale = target / h if h > 3 else 1.0  # converted game models are ~12.7 units tall; stand-ins are in tiles
        strip = set()
        for m, a in roles.values():  # root motion: animated nodes travelling far horizontally
            if a and a in m.animations:
                for node, ch in m.animations[a]['channels'].items():
                    if 'translation' in ch:
                        v = ch['translation'][1]
                        if v.ndim == 2 and v.shape[1] >= 3 and np.ptp(v[:, [0, 2]], 0).max() > .3 * h:
                            strip.add(node)
        return dict(name=name, roles=roles, scale=scale, strip=sorted(strip))

    def pick(self, rng):
        return self.entries[int(rng.integers(len(self.entries)))]


# ---------------------------------------------------------------------------------------------- backgrounds
class BackgroundPool:
    """Real battle frames with their labelled figures and ball removed (horizontal patch fill)."""

    def __init__(self, roots=None, max_files=4000, rng=None):
        roots = roots or [ROOT / 'logs' / 'trainset']
        self.items = []
        self.me_pos, self.other_pos = [], []
        for r in roots:
            for js in sorted(Path(r).glob('*/*.json')):
                img = js.with_suffix('.jpg')
                if not img.exists():
                    continue
                try:
                    d = json.loads(js.read_text())
                except ValueError:
                    continue
                if not d.get('me'):
                    continue
                self.items.append((img, d))
                m = d['me']
                self.me_pos.append((m['x'], m['y']))
                for k in ('mates', 'enemies'):
                    for f in d.get(k) or []:
                        if 0.12 < f['y'] < 0.99:
                            self.other_pos.append((f['x'], f['y']))
        rng = rng or np.random.default_rng(0)
        if len(self.items) > max_files:
            idx = rng.choice(len(self.items), max_files, replace=False)
            self.items = [self.items[i] for i in sorted(idx)]
        if not self.items:
            raise SystemExit('no labelled battle frames found in logs/trainset')

    @staticmethod
    def removal_boxes(d):
        boxes = []
        figs = [('me', d['me'])] + [(k, f) for k in ('mates', 'enemies') for f in d.get(k) or []]
        sp = d.get('spawns') or []
        if isinstance(sp, dict):
            sp = (sp.get('mates') or []) + (sp.get('enemies') or [])
        figs += [('spawn', f) for f in sp]
        for kind, f in figs:
            rx = max(.036, f.get('rx', .025) + .008)
            top = f.get('bar_y', f['y'] - .12) - (.035 if kind == 'me' else .06)
            boxes.append([(f['x'] - rx) * W, top * H, (f['x'] + rx) * W, (f['y'] + f.get('ry', .035) + .015) * H])
        b = d.get('ball')
        if b and b.get('x') is not None:
            r = (b.get('r') or .014) * W * 2.6
            boxes.append([b['x'] * W - r, b['y'] * H - r, b['x'] * W + r, b['y'] * H + r])
        return [np.array(bx) for bx in boxes]

    def get(self, rng, tries=8):
        """-> (RGB background without figures, meta). Labelled figures/ball are patched over; then the bot's own
        single-frame detector (src/tracker.detect) must find nothing left, otherwise the found ones are patched
        too (2 rounds) or another frame is taken. Menu/lobby frames (src/scene.menu_screen) are skipped."""
        for _ in range(tries):
            img_p, d = self.items[int(rng.integers(len(self.items)))]
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            if bgr.shape[1] != W:
                bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
            if _scene is not None and _scene.menu_screen(bgr):
                continue
            img = bgr[..., ::-1].copy()  # RGB
            boxes = self.removal_boxes(d)
            hud_boxes = [np.array([(x - r) * W, y * H - r * W, (x + r) * W, y * H + r * W]) for x, y, r in hud.HUD_ZONES]
            filled = sum(self._fill(img, bx, boxes + hud_boxes, rng) for bx in boxes)
            clean = True
            if _tracker is not None:
                for rnd in range(3):
                    det = _tracker.detect(np.ascontiguousarray(img[..., ::-1]))
                    left = ([det['me']] if det.get('me') else []) + list(det.get('mates') or []) + list(det.get('enemies') or [])
                    if not left:
                        break
                    if rnd == 2:
                        clean = False
                        break
                    extra = self.removal_boxes(dict(me=left[0], mates=left[1:]))
                    boxes += extra
                    filled += sum(self._fill(img, bx, boxes + hud_boxes, rng) for bx in extra)
            if clean:
                return img, dict(src=str(img_p.relative_to(ROOT)), removed=len(boxes), filled=filled)
        return img, dict(src=str(img_p.relative_to(ROOT)), removed=len(boxes), filled=filled, unclean=True)

    @staticmethod
    def _fill(img, bx, avoid, rng):
        x0, y0, x1, y1 = bx
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1)), min(H, int(y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return 0
        bw = x1 - x0
        cands = [s * k for k in range(bw + 10, 520, 23) for s in (-1, 1)]
        rng.shuffle(cands)
        for dx in cands:
            for dy in (0, -23, 23, -46, 46):
                sx0, sy0, sx1, sy1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
                if sx0 < 0 or sx1 > W or sy0 < 0 or sy1 > H:
                    continue
                if any(not (sx1 < a[0] or sx0 > a[2] or sy1 < a[1] or sy0 > a[3]) for a in avoid):
                    continue
                patch = img[sy0:sy1, sx0:sx1].astype(np.float32)
                # match the patch's border colour to the target's border (lighting differs across the frame)
                def border(a):
                    return np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
                gain = border(img[y0:y1, x0:x1].astype(np.float32)).mean(0) - border(patch).mean(0)
                patch = np.clip(patch + gain * .8, 0, 255)
                m = np.zeros((y1 - y0, x1 - x0), np.float32)
                f = 6
                m[f:-f or None, f:-f or None] = 1
                m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
                m = np.maximum(m, .0)
                reg = img[y0:y1, x0:x1].astype(np.float32)
                img[y0:y1, x0:x1] = (reg * (1 - m) + patch * m).astype(np.uint8)
                return 1
        return 0


# ---------------------------------------------------------------------------------------------- scene
class SynthRenderer:
    def __init__(self, bank, cam=None, ssaa=2):
        self.bank = bank
        self.cam = cam or default_camera()
        self.gl = GLRenderer((W, H), ssaa)

    def figure_items(self, fig):
        e = fig['entry']
        role = fig['anim'] if fig['anim'] in e['roles'] else ('idle' if 'idle' in e['roles'] else next(iter(e['roles'])))
        m, an = e['roles'][role]
        items = []
        for pos, nrm, pr in m.posed(an, fig['t'], strip_root_motion=e['strip']):
            P, N = model_to_world(pos, nrm, fig['xy'], fig['heading'], e['scale'] * fig.get('scale', 1.0))
            items.append(dict(pos=P, nrm=N, uv=pr.uv, idx=pr.idx, tex=pr.tex, color=pr.color,
                              flash=fig.get('flash', 0.0), alpha=fig.get('alpha', 1.0), blend=fig.get('alpha', 1.0) < 1,
                              tint=fig.get('tint', (1, 1, 1)), tint_k=fig.get('tint_k', 0.0)))
        return items

    def compose(self, bg, figs, ball=None, rng=None, anchor=(0.0, 0.0), effects=True, ground_layer=None):
        """bg: RGB uint8 frame. figs: list of dicts (kind me/mate/enemy, spawn bool, xy, heading, anim, t, name,
        hp, hp_frac, ammo, blur (dx,dy px), bush (0..1 occlusion), flash). ball: dict(xy, arcs, z, carried).
        -> (image RGB uint8, objects [(cls, box)], per-figure label dicts)."""
        rng = rng or np.random.default_rng()
        cam = self.cam
        img = bg.copy()
        labels = []
        # ground: shadows, rings, ball arcs
        for f in figs:
            props_r = .45 if not f.get('spawn') else .35
            hud.shadow(img, cam, f['xy'], props_r, anchor)
        if ball is not None and not ball.get('carried'):
            hud.shadow(img, cam, ball['xy'], .36, anchor, .3)
        ring_info = {}
        for i, f in enumerate(figs):
            kind = f['kind']
            r = hud.RING_R[kind] * (.8 if f.get('spawn') else 1.0)
            ring_info[i] = hud.ring(img, cam, f['xy'], kind, anchor, alpha=f.get('ring_alpha', 1.0), r=r)
        if ball is not None and ball.get('arcs'):
            props.ball_arcs(img, cam, ball['xy'], anchor, rot=ball.get('arc_rot', 0.0))
        # 3D: sharp pass + motion-blurred pass
        sharp, blurred = [], []
        for f in figs:
            its = props.turret_items(f['xy'], rng) if f.get('spawn') else self.figure_items(f)
            (blurred if f.get('blur') else sharp).extend(its)
        if ball is not None:
            sharp.append(props.ball_item(ball['xy'], z=ball.get('z'), spin=ball.get('spin', 0.0)))
        layer = self.gl.render(cam, sharp, anchor) if sharp else None
        if layer is not None:
            img = composite(img, props.outline_layer(layer, 1))
        for f in figs:
            if f.get('blur') and not f.get('spawn'):
                lay = self.gl.render(cam, self.figure_items(f), anchor)
                lay = props.motion_blur(props.outline_layer(lay, 1), *f['blur'])
                img = composite(img, lay)
        # bush occlusion over the lower body
        for i, f in enumerate(figs):
            if f.get('bush'):
                cx, cy, rx, ry = ring_info[i]
                (tx, ty), = cam.project([[f['xy'][0], f['xy'][1], 1.7]], anchor)[0]
                hgt = (cy - ty) * f['bush']
                wb = rx * rng.uniform(2.2, 4.0)
                props.bush_patch(img, cx - wb / 2 + rng.normal(0, 6), cy + ry * .6 - hgt, cx + wb / 2, cy + ry * 1.8, rng)
        # effects
        if effects:
            for _ in range(int(rng.poisson(2.0))):
                x, y = rng.uniform(150, W - 150), rng.uniform(80, H - 60)
                props.projectile(img, x, y, rng.uniform(0, math.pi), rng.uniform(10, 34), rng.uniform(5, 12),
                                 props.PROJ_COLS[int(rng.integers(len(props.PROJ_COLS)))])
            for i, f in enumerate(figs):
                cx, cy, _, _ = ring_info[i]
                if f.get('anim') in ('attack', 'super') and rng.random() < .6:
                    props.sparks(img, cx + rng.normal(0, 15), cy - 30 + rng.normal(0, 10), rng)
                if rng.random() < .08:
                    props.smoke(img, cx, cy - 10, rng)
        # UI on top
        objs = []
        for i, f in enumerate(figs):
            cx, cy, rx, ry = ring_info[i]
            ui = hud.figure_ui(img, cam, f['xy'], f['kind'], None if f.get('spawn') else f.get('name'),
                               f['hp'], f['hp_frac'], anchor, ammo=f.get('ammo') if f['kind'] == 'me' else None,
                               shield_icon=f.get('shield_icon'))
            lab = dict(x=cx / W, y=(cy + ry * .0) / H, rx=rx / W, ry=ry / H, bar_x=ui['bar_x'] / W, bar_y=ui['bar_y'] / H)
            cls = {'me': 0, 'mate': 1, 'enemy': 2}[f['kind']]
            if f.get('spawn'):
                cls = 4 if f['kind'] == 'mate' else 5
            if f.get('spawn_bubble'):
                hud.spawn_bubble(img, cam, f['xy'], anchor)
            objs.append((cls, fig_box(lab)))
            labels.append(dict(lab, cls=CLASSES[cls], kind=f['kind'], spawn=bool(f.get('spawn')),
                               model=f['entry']['name'] if f.get('entry') else 'turret', anim=f.get('anim'),
                               xy=[float(f['xy'][0]), float(f['xy'][1])], bush=f.get('bush', 0), blur=bool(f.get('blur'))))
        if ball is not None and not ball.get('hidden'):
            z = ball.get('z') or .43
            (bx, by), = cam.project([[ball['xy'][0], ball['xy'][1], z]], anchor)[0]
            (ex, _), = cam.project([[ball['xy'][0] + .43, ball['xy'][1], z]], anchor)[0]
            b = dict(x=bx / W, y=by / H, r=abs(ex - bx) / W)
            objs.append((3, ball_box(b)))
            labels.append(dict(b, cls='ball', arcs=bool(ball.get('arcs'))))
        return img, objs, labels


def random_scene(bank, pool, cam, rng):
    figs = []
    pr = random.Random(int(rng.integers(1 << 30)))

    def ground_at(fx, fy):
        return cam.unproject_ground([[fx * W, fy * H]])[0]

    def ok_pos(fx, fy):
        if not (.04 < fx < .96 and .14 < fy < .97):
            return False
        for x, y, r in hud.HUD_ZONES:
            if math.hypot((fx - x) * W, (fy - y) * H) < r * W * 1.1:
                return False
        return True

    def sample(pos_pool, tries=30):
        for _ in range(tries):
            x, y = pos_pool[int(rng.integers(len(pos_pool)))]
            x, y = x + rng.normal(0, .03), y + rng.normal(0, .03)
            if ok_pos(x, y):
                g = ground_at(x, y)
                if all(np.hypot(*(g - f['xy'])) > .9 for f in figs):
                    return g
        return None

    def new_fig(kind, xy, spawn=False):
        anim = rng.choice(['idle', 'walk', 'walk', 'walk', 'attack', 'super'], p=[.25, .2, .2, .15, .15, .05])
        hp, frac = hud.random_hp(pr)
        f = dict(kind=kind, xy=xy, spawn=spawn, entry=None if spawn else bank.pick(rng), anim=str(anim),
                 t=float(rng.uniform(0, 2)), heading=float(rng.uniform(-math.pi, math.pi)),
                 name=hud.random_name(pr), hp=hp, hp_frac=frac, scale=float(rng.uniform(.8, .96)),
                 shield_icon=kind != 'me' and rng.random() < .5)
        if kind == 'me':
            f['ammo'] = float(rng.choice([3.0, 3.0, rng.uniform(0, 3)]))
        if anim == 'walk' and rng.random() < .3:
            a = f['heading']
            sp = rng.uniform(3, 9)
            f['blur'] = (math.sin(a) * sp, math.cos(a) * sp * .7)
        if rng.random() < .12:
            f['bush'] = float(rng.uniform(.25, .65))
        if rng.random() < .05:
            f['flash'] = float(rng.uniform(.3, .7))
        if rng.random() < .04:
            f['spawn_bubble'] = True
        return f

    if rng.random() < .95:
        g = sample(pool.me_pos)
        if g is not None:
            figs.append(new_fig('me', g))
    for kind, lam in (('mate', 1.2), ('enemy', 1.8)):
        for _ in range(min(3, int(rng.poisson(lam)))):
            g = sample(pool.other_pos)
            if g is not None:
                figs.append(new_fig(kind, g))
    if rng.random() < .15:
        g = sample(pool.other_pos)
        if g is not None:
            figs.append(new_fig(str(rng.choice(['mate', 'enemy'])), g, spawn=True))
    ball = None
    if rng.random() < .65:
        g = sample(pool.other_pos + pool.me_pos)
        if g is not None:
            ball = dict(xy=g, arcs=bool(rng.random() < .6), arc_rot=float(rng.uniform(0, math.pi)),
                        spin=float(rng.uniform(0, 6.28)), z=float(.43 + (rng.uniform(0, .8) if rng.random() < .15 else 0)))
    return figs, ball


def post(img, rng):
    out = img.astype(np.float32)
    out = out * rng.uniform(.92, 1.08) + rng.uniform(-8, 8)
    out += rng.normal(0, rng.uniform(0, 3.0), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < .15:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.4, .9))
    return out


def draw_boxes(img_bgr, lines):
    cols = [(0, 255, 0), (255, 160, 0), (0, 0, 255), (255, 255, 255), (255, 255, 0), (0, 128, 255)]
    for ln in lines:
        c, x, y, w, h = ln.split()
        c = int(c); x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
        cv2.rectangle(img_bgr, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), cols[c], 2)
        cv2.putText(img_bgr, CLASSES[c], (int(x - w / 2), int(y - h / 2) - 3), cv2.FONT_HERSHEY_SIMPLEX, .45, cols[c], 1, cv2.LINE_AA)
    return img_bgr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--models', help='directory with glTF models (default: procedural stand-ins)')
    ap.add_argument('--standins', type=int, default=48)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=10)
    ap.add_argument('--examples', action='store_true', help='also write the first 12 frames with boxes to examples/')
    ap.add_argument('--quality', type=int, nargs=2, default=(70, 95))
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)
    cam = default_camera()
    bank = FigureBank(a.models, a.standins, rng)
    pool = BackgroundPool(rng=rng)
    sr = SynthRenderer(bank, cam)
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    man = open(out / 'manifest.jsonl', 'a')
    ex = []
    t0 = time.time()
    counts = [0] * len(CLASSES)
    for i in range(a.n):
        bg, bmeta = pool.get(rng)
        figs, ball = random_scene(bank, pool, cam, rng)
        img, objs, labels = sr.compose(bg, figs, ball, rng)
        img = post(img, rng)
        lines = yolo_lines(objs)
        split = 'val' if a.val_every and i % a.val_every == a.val_every - 1 else 'train'
        name = f'synth_{a.seed:03d}_{i:06d}'
        bgr = img[..., ::-1]
        cv2.imwrite(str(out / 'images' / split / f'{name}.jpg'), bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(a.quality[0], a.quality[1] + 1))])
        (out / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        for ln in lines:
            counts[int(ln.split()[0])] += 1
        man.write(json.dumps(dict(image=f'images/{split}/{name}.jpg', background=bmeta, objects=labels)) + '\n')
        if a.examples and len(ex) < 12:
            ex.append((name, draw_boxes(bgr.copy(), lines)))
        if (i + 1) % 50 == 0:
            print(f'{i + 1}/{a.n}  {(time.time() - t0) / (i + 1):.2f} s/frame', flush=True)
    man.close()
    (out / 'data.yaml').write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n" +
                                   ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    if ex:
        exd = out / 'examples'
        exd.mkdir(exist_ok=True)
        for name, im in ex:
            cv2.imwrite(str(exd / f'{name}_boxes.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        th = [cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for _, im in ex]
        while len(th) % 3:
            th.append(np.zeros_like(th[0]))
        rows = [np.hstack(th[k:k + 3]) for k in range(0, len(th), 3)]
        cv2.imwrite(str(exd / 'grid.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps({'frames': a.n, 'objects': dict(zip(CLASSES, counts)), 's_per_frame': round((time.time() - t0) / max(a.n, 1), 3),
                      'out': str(out)}))


if __name__ == '__main__':
    main()
