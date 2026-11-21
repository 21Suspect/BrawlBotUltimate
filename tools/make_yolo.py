"""Build a YOLO dataset from what the classic tracker is sure about (auto-labels), for training the vision model (ROADMAP Phase 4).

  .venv/bin/python tools/make_yolo.py                 # -> datasets/brawl/{images,labels}/{train,val}, datasets/brawl/data.yaml

Sources
  logs/burst/*        recorded frame sequences -> run perception.Perception over them (tracking over time gives better labels)
  logs/trainset/*     frames + labels saved live by the app while the bot plays (hardcases.TrainSet)
  logs/dataset/*      hard cases saved live (only their confident parts are used)
  data/menus, logs/shots   menu/result screens -> empty label files (negatives: no figures in menus)

Only confident labels: figures that are confirmed tracks with conf >= CONF_MIN and not 'stale'; the ball only when state == 'seen'.
Box convention (needed to turn model boxes back into feet/hit ovals, see perception_model.py):
  figure: x +- BOX_HALF_W, from bar_y - BOX_TOP above the health bar down to the bottom of the feet oval (y + ry)
  ball:   centre +- 1.15 r"""
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import perception  # noqa: E402
import scene  # noqa: E402
import screens  # noqa: E402

OUT = ROOT / 'datasets' / 'brawl'
CLASSES = ['me', 'mate', 'enemy', 'ball', 'mate_spawn', 'enemy_spawn']
CONF_MIN = .6
BOX_HALF_W = .03          # fraction of image width
BOX_TOP = .012            # above the health bar centre (fraction of height)
BURST_STEP = 3            # bursts are ~50 fps: every 3rd frame is enough
VAL_FOLDERS = {'e3', 'glitch3'}
W, H = 1448, 664


def fig_box(f):
    x0, x1 = f['x'] - max(BOX_HALF_W, f.get('rx', 0)), f['x'] + max(BOX_HALF_W, f.get('rx', 0))
    y0, y1 = f.get('bar_y', f['y'] - .17) - BOX_TOP, f['y'] + f.get('ry', .04)
    return x0, y0, x1, y1


def ball_box(b):
    r = (b.get('r') or .012) * 1.15
    return b['x'] - r, b['y'] - r * W / H, b['x'] + r, b['y'] + r * W / H


def labels_from(res):
    out = []
    if res.get('me'):
        out.append((0, fig_box(res['me'])))
    for kind, cls, spawn_cls in (('mates', 1, 4), ('enemies', 2, 5)):
        for f in res.get(kind) or []:
            if f.get('stale') or (f.get('conf') is not None and f['conf'] < CONF_MIN):
                continue
            out.append((spawn_cls if f.get('spawn') else cls, fig_box(f)))
    sp = res.get('spawns') or {}
    for f in (sp.get('mates') if isinstance(sp, dict) else sp) or []:
        out.append((4, fig_box(f)))
    b = res.get('ball')
    if b and b.get('state') == 'seen':
        out.append((3, ball_box(b)))
    lines = []
    for cls, (x0, y0, x1, y1) in out:
        x0, y0, x1, y1 = max(0., x0), max(0., y0), min(1., x1), min(1., y1)
        if x1 - x0 < .004 or y1 - y0 < .004:
            continue
        lines.append(f'{cls} {(x0 + x1) / 2:.5f} {(y0 + y1) / 2:.5f} {x1 - x0:.5f} {y1 - y0:.5f}')
    return lines


def put(img_path, lines, split, name):
    di, dl = OUT / 'images' / split, OUT / 'labels' / split
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    dst = di / f'{name}.jpg'
    if not dst.exists():
        os.symlink(img_path, dst)
    (dl / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))


GT_FILES = None


def held_out():
    """Frames used as hand-checked ground truth (tests/labels/*.json) and their neighbours (+-6 frames, ~0.12 s) never go into training:
    otherwise the benchmark against them would measure memorisation."""
    global GT_FILES
    if GT_FILES is None:
        GT_FILES = set()
        for name in ('burst_detections.json', 'ball_gt.json'):
            try:
                for it in json.loads((ROOT / 'tests' / 'labels' / name).read_text())['items']:
                    p = Path(it['file'])
                    m = re.match(r'(\d+)_', p.name)
                    GT_FILES.add((p.parent.name, int(m.group(1)) if m else -1))
            except (OSError, ValueError, KeyError):
                pass
    return GT_FILES


def is_held_out(folder, fname):
    m = re.match(r'(\d+)_', fname)
    i = int(m.group(1)) if m else -10 ** 6
    return any(f == folder and abs(i - j) <= 6 for f, j in held_out())


def from_bursts(stats):
    for folder in sorted((ROOT / 'logs' / 'burst').iterdir()):
        if not folder.is_dir():
            continue
        p = perception.Perception(screens.ScreenClassifier())
        split = 'val' if folder.name in VAL_FOLDERS else 'train'
        for i, f in enumerate(sorted(folder.glob('*.jpg'))):
            m = re.match(r'(\d+)_(\d+)\.jpg', f.name)
            img = cv2.imread(str(f))
            if img is None:
                continue
            if img.shape[1] != W:
                img = cv2.resize(img, (W, round(img.shape[0] * W / img.shape[1])), interpolation=cv2.INTER_AREA)
            res = p.process(img, int(m.group(2)) / 1000.0 if m else i * .02)
            if i % BURST_STEP or not res.get('battle'):
                continue
            if is_held_out(folder.name, f.name):
                stats['held_out'] = stats.get('held_out', 0) + 1
                continue
            put(f.resolve(), labels_from(res), split, f'burst_{folder.name}_{f.stem}')
            stats[split] += 1


def from_saved(root, prefix, stats, split_every=8):
    for meta in sorted(root.glob('*/*.json')):
        img = meta.with_suffix('.jpg')
        if not img.exists():
            continue
        try:
            res = json.loads(meta.read_text())
        except ValueError:
            continue
        if not res.get('me'):
            continue
        im = cv2.imread(str(img))
        if im is None or scene.menu_screen(im):                      # lobby/result frame mistaken for a battle (PLAY / WEITER button): skip
            stats['skipped_lobby'] = stats.get('skipped_lobby', 0) + 1
            continue
        split = 'val' if hash(meta.stem) % split_every == 0 else 'train'
        put(img.resolve(), labels_from(res), split, f'{prefix}_{meta.parent.name}_{meta.stem}')
        stats[split] += 1


def negatives(stats):
    clf = screens.ScreenClassifier()
    for f in sorted(list((ROOT / 'data' / 'menus').glob('*.jpg')) + list((ROOT / 'logs' / 'shots').glob('*.jpg'))):
        img = cv2.imread(str(f))
        if img is None or img.shape[0] > img.shape[1]:
            continue
        if clf.classify(img)[0] in ('battle', 'unknown'):
            continue                                                   # only screens that are surely not a battle
        put(f.resolve(), [], 'train', f'neg_{f.parent.name}_{f.stem}')
        stats['neg'] += 1


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    stats = dict(train=0, val=0, neg=0)
    from_bursts(stats)
    from_saved(ROOT / 'logs' / 'trainset', 'live', stats)
    from_saved(ROOT / 'logs' / 'dataset', 'hard', stats)
    negatives(stats)
    (OUT / 'data.yaml').write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n" +
                                   ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    counts = [0] * len(CLASSES)
    for t in (OUT / 'labels').glob('*/*.txt'):
        for line in t.read_text().split('\n'):
            if line.strip():
                counts[int(line.split()[0])] += 1
    print(stats, dict(zip(CLASSES, counts)))


if __name__ == '__main__':
    main()
