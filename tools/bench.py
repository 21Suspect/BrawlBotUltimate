"""Offline-Vergleich der Wahrnehmung (Phase 0/1): alte Kette (Tracker + Ball je Bild wie bisher im viewer) gegen die neue
(perception.Perception) auf denselben echten Bilderfolgen (logs/burst/*), ohne iPhone.

  .venv/bin/python tools/bench.py                    # alle Bilderfolgen, beide Ketten
  .venv/bin/python tools/bench.py d1 d5 --only new   # bestimmte Folgen / nur eine Kette
  .venv/bin/python tools/bench.py --json

Kennzahlen (je Kette, über alle Folgen):
  me_pct            Kampfbilder mit eigener Figur
  player_recall     handgeprüfte Spieler (tests/labels/burst_detections.json), die als Gegner/Mitspieler ausgegeben werden
  false_fig_rate    handgeprüfte Fehltreffer/beschworene Objekte, die trotzdem als Gegner/Mitspieler ausgegeben werden
  count_flicker     Gegner-/Mitspielerzahl springt für 1-2 Bilder um und zurück (je 100 Kampfbilder)
  id_jumps          eine Figur springt zwischen zwei Bildern > 0,08 Bildbreiten in Weltkoordinaten (falsche Zuordnung, je 100 Bilder)
  screen_locked     Figuren, die > 30 Bilder an derselben Bildstelle stehen, während die Kamera > 60 px wandert (Bedienelemente)
  ball_pct          Kampfbilder mit Ball
  ball_jump_pct     Ball springt zwischen zwei Bildern > 60 px (1448er Bild)
  ball_teleports    Ball springt weg und sofort zurück (A-B-A, je 100 Bilder)
  ms                Rechenzeit je Bild"""
import argparse
import collections
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import motion          # noqa: E402
import perception      # noqa: E402
import scene           # noqa: E402
import screens         # noqa: E402
import tracker         # noqa: E402

BURST = ROOT / 'logs' / 'burst'
LABELS = ROOT / 'tests' / 'labels' / 'burst_detections.json'
BALL_GT = ROOT / 'tests' / 'labels' / 'ball_gt.json'
BALL_OK_PX = 30.0                  # gemeldeter Ball höchstens so weit von der Handmarkierung = richtig


class Legacy:
    """Die bisherige Kette, nacheinander auf demselben Bild (viewer.run_analysis + viewer.terrain_loop)."""

    def __init__(self, screen_clf=None):
        self.screen_clf, self.votes = screen_clf, collections.deque(maxlen=6)
        self.tracker = tracker.Tracker()
        self.motion = motion.MotionEstimator()
        self.terrain_mem = scene.TerrainMemory()
        self.ball_last, self.ball_t, self.terrain = None, -1e9, None

    def process(self, img, t):
        t0 = time.perf_counter()
        was = self.tracker.battle
        res = self.tracker.update(img, t)
        perception.screen_gate(self.screen_clf, self.votes, img, res, self.tracker, was)
        self.motion.update(img)
        if not res['battle']:
            self.terrain, self.ball_last = None, None
            self.terrain_mem.reset()
            res.update(ball=None, cam=tuple(self.motion.total), ms=(time.perf_counter() - t0) * 1000)
            return res
        hsv = self.tracker.hsv
        self.terrain = self.terrain_mem.update(img, hsv)
        prev = (self.ball_last['x'], self.ball_last['y']) if self.ball_last and t - self.ball_t < 1.0 else None
        ball = scene.find_ball(img, hsv, prev, flipper=(self.terrain or {}).get('map') == 'flipper')
        if ball and self.ball_last and t - self.ball_t < .5:
            for k in ('x', 'y', 'r'):
                ball[k] = .6 * ball[k] + .4 * self.ball_last[k]
        if ball:
            self.ball_last, self.ball_t = ball, t
        elif self.ball_last and t - self.ball_t < .3:
            ball = self.ball_last
        res.update(ball=ball, cam=tuple(self.motion.total), ms=(time.perf_counter() - t0) * 1000)
        return res


class Original:
    """The friend's ORIGINAL chain (commit afdf77d, its own unmodified modules via tools/original.py): tracker, terrain + ball finder,
    motion, screen classifier with its own references, and the original viewer's menu gate (viewer.classify_screen)."""

    def __init__(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        import original
        o = original.load(['tracker', 'scene', 'motion', 'screens'])
        self.scene = o['scene']
        self.clf, self.votes = o['screens'].ScreenClassifier(), collections.deque(maxlen=6)
        self.tracker = o['tracker'].Tracker()
        self.motion = o['motion'].MotionEstimator()
        self.terrain_mem = o['scene'].TerrainMemory()
        self.ball_last, self.ball_t, self.terrain = None, -1e9, None

    def process(self, img, t):
        t0 = time.perf_counter()
        res = self.tracker.update(img, t)
        self.votes.append(self.clf.classify(img)[0])
        v = list(self.votes)
        if res['battle'] and len(v) == self.votes.maxlen and not any(k in ('battle', 'unknown') for k in v):
            self.tracker.reset()
            res['battle'] = False
        if not res['battle']:
            self.terrain, self.ball_last = None, None
            self.terrain_mem.reset()
            self.motion.reset()
            res.update(ball=None, cam=(0.0, 0.0), ms=(time.perf_counter() - t0) * 1000)
            return res
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        dx, dy, _r = self.motion.update(img)
        self.terrain = self.terrain_mem.update(img, hsv, shift=(dx, dy), occ=self.scene.occlusion_boxes(res))
        prev = (self.ball_last['x'], self.ball_last['y']) if self.ball_last and t - self.ball_t < 1.0 else None
        ball = self.scene.find_ball(img, hsv, prev, flipper=(self.terrain or {}).get('map') == 'flipper')
        if ball and self.ball_last and t - self.ball_t < .5:
            for k in ('x', 'y', 'r'):
                ball[k] = .6 * ball[k] + .4 * self.ball_last[k]
        if ball:
            self.ball_last, self.ball_t = ball, t
        elif self.ball_last and t - self.ball_t < .3:
            ball = self.ball_last
        res.update(ball=ball, cam=tuple(self.motion.total), ms=(time.perf_counter() - t0) * 1000)
        return res


def frames(folder):
    out = []
    for f in sorted(Path(folder).glob('*.jpg')):
        m = re.match(r'(\d+)_(\d+)\.jpg', f.name)
        out.append((int(m.group(2)) / 1000.0 if m else len(out) * .02, f))
    return out


def run(folder, pipe, w_ref=1448.0):
    rows = []
    for t, f in frames(folder):
        img = cv2.imread(str(f))
        if img is None:
            continue
        if img.shape[1] != int(w_ref):                               # volle Auflösung (glitch*): wie in der App verkleinern
            img = cv2.resize(img, (int(w_ref), round(img.shape[0] * w_ref / img.shape[1])), interpolation=cv2.INTER_AREA)
        res = pipe.process(img, t)
        rows.append((f, res))
    return rows


def ball_eval(rows, gt, m):
    """Ball gegen Handmarkierung: richtig / falsche Stelle / verpasst (Ball da, nichts gemeldet) / erfunden (kein Ball da, trotzdem gemeldet)."""
    by_file = {str(f): r for f, r in rows}
    for g in gt:
        r = by_file.get(g['file'])
        if r is None or not r.get('battle'):
            continue
        b, t = r.get('ball'), g['ball']
        if t is None:
            m['gt_none'] += 1
            st = (b.get('state') or 'seen') if b else None             # alte Kette kennt keine Zustände: jeder Ball gilt als 'gesehen'
            m['ball_invented'] += bool(b) and st == 'seen'                   # 'gesehen', obwohl kein Ball da ist: echter Fehlgriff
            m['ball_held_claims'] += st == 'held'                            # Aussage über den Halter (Ball kann verdeckt sein)
            m['ball_memory'] += st == 'predicted'                            # kurzes Gedächtnis (<= 0,6 s nach der letzten Sichtung)
        else:
            m['gt_ball'] += 1
            if not b:
                m['ball_missed'] += 1
            elif math.hypot((b['x'] - t['x']) * 1448, (b['y'] - t['y']) * 664) <= BALL_OK_PX:
                m['ball_right'] += 1
            else:
                m['ball_wrong'] += 1


def metrics(rows, labels, gt=()):
    W, H = 1448.0, 664.0
    m = collections.Counter()
    ms = []
    battle = [(f, r) for f, r in rows if r.get('battle')]
    m['frames'], m['battle'] = len(rows), len(battle)
    for f, r in rows:
        ms.append(r.get('ms') or 0)
    for f, r in battle:
        m['me'] += bool(r.get('me'))
        m['ball'] += bool(r.get('ball'))
    # Zahl-Flackern
    for kind in ('enemies', 'mates'):
        c = [len(r.get(kind) or []) for _f, r in battle]
        for i in range(1, len(c) - 2):
            if c[i] != c[i - 1] and (c[i + 1] == c[i - 1] or c[i + 2] == c[i - 1]):
                m['count_flicker'] += 1
    # Sprünge in Weltkoordinaten (Kamera abgezogen)
    wpos = lambda r, fg: (fg['x'] * W - r['cam'][0], fg['y'] * H - r['cam'][1])
    for (fa, a), (fb, b) in zip(battle, battle[1:]):
        for kind in ('enemies', 'mates'):
            A = [x for x in a.get(kind) or [] if not x.get('stale')]
            B = [x for x in b.get(kind) or [] if not x.get('stale')]
            if A and len(A) == len(B):
                for x in B:
                    d = min(math.hypot(wpos(b, x)[0] - wpos(a, y)[0], wpos(b, x)[1] - wpos(a, y)[1]) for y in A)
                    if d > .08 * W:
                        m['id_jumps'] += 1
        A, B = a.get('ball'), b.get('ball')
        if A and B:
            m['ball_pairs'] += 1
            if math.hypot((A['x'] - B['x']) * W, (A['y'] - B['y']) * H) > 60:
                m['ball_jumps'] += 1
    for a, b, c in zip(battle, battle[1:], battle[2:]):
        A, B, C = a[1].get('ball'), b[1].get('ball'), c[1].get('ball')
        if A and B and C:
            d = lambda p, q: math.hypot((p['x'] - q['x']) * W, (p['y'] - q['y']) * H)
            if d(A, B) > 80 and d(B, C) > 80 and d(A, C) < 40:
                m['ball_teleports'] += 1
    # Bildfeste Figuren bei wandernder Kamera
    spots = collections.defaultdict(list)
    for i, (_f, r) in enumerate(battle):
        for kind in ('enemies', 'mates'):
            for x in r.get(kind) or []:
                if not x.get('stale'):
                    spots[(kind, round(x['x'] * W / 8), round(x['y'] * H / 8))].append(r['cam'])
    for cams in spots.values():
        if len(cams) > 30 and max(math.hypot(c[0] - cams[0][0], c[1] - cams[0][1]) for c in cams) > 60:
            m['screen_locked'] += 1
    # Handgeprüfte Detektionen
    by_file = {str(f): r for f, r in rows}
    for lab in labels:
        r = by_file.get(str(ROOT / lab['file'])) or by_file.get(lab['file'])
        if r is None:
            continue
        out = [x for k in ('enemies', 'mates') for x in (r.get(k) or []) if not x.get('stale')]
        hit = any(abs(x['bar_x'] - lab['bar_x']) < .03 and abs(x['bar_y'] - lab['bar_y']) < .04 for x in out)
        if lab['label'] == 'player':
            m['lab_players'] += 1
            m['lab_players_hit'] += hit
        else:
            m['lab_false'] += 1
            m['lab_false_hit'] += hit
    ball_eval(rows, gt, m)
    m['_ms'] = sum(ms)
    return m


def summary(m):
    pct = lambda a, b: round(100.0 * m[a] / m[b], 1) if m[b] else None
    per100 = lambda a: round(100.0 * m[a] / m['battle'], 2) if m['battle'] else None
    return dict(frames=m['frames'], battle=m['battle'], me_pct=pct('me', 'battle'),
                player_recall=pct('lab_players_hit', 'lab_players'), false_fig_rate=pct('lab_false_hit', 'lab_false'),
                count_flicker=per100('count_flicker'), id_jumps=per100('id_jumps'), screen_locked=m['screen_locked'],
                ball_pct=pct('ball', 'battle'), ball_jump_pct=pct('ball_jumps', 'ball_pairs'), ball_teleports=per100('ball_teleports'),
                ball_right=f"{m['ball_right']}/{m['gt_ball']}", ball_wrong=m['ball_wrong'], ball_missed=m['ball_missed'],
                ball_invented=f"{m['ball_invented']}/{m['gt_none']}", ball_held_claims=m['ball_held_claims'], ball_memory=m['ball_memory'],
                ms=round(m['_ms'] / max(1, m['frames']), 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='*')
    ap.add_argument('--only', choices=('orig', 'old', 'new', 'model'))
    ap.add_argument('--pipes', default=None, help='comma list, e.g. orig,model')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--per-folder', action='store_true')
    a = ap.parse_args(argv)
    folders = [BURST / f for f in a.folders] if a.folders else sorted(p for p in BURST.iterdir() if p.is_dir())
    labels = json.load(open(LABELS))['items'] if LABELS.exists() else []
    labels = [dict(l, file=str(ROOT / l['file'])) for l in labels]
    gt = [dict(g, file=str(ROOT / g['file'])) for g in json.load(open(BALL_GT))['items']] if BALL_GT.exists() else []
    clf = screens.ScreenClassifier()
    pipes = {'orig': lambda: Original(), 'old': lambda: Legacy(clf), 'new': lambda: perception.Perception(clf)}
    if (ROOT / 'models' / 'brawl_det.mlpackage').exists():
        import detector
        det = detector.Detector()
        pipes['model'] = lambda: perception.Perception(clf, detector=det)      # YOLO26 on the Neural Engine + classic evidence
    if a.only:
        pipes = {a.only: pipes[a.only]}
    elif a.pipes:
        pipes = {k: pipes[k] for k in a.pipes.split(',')}
    else:
        pipes.pop('orig', None)
    out = {}
    for name, make in pipes.items():
        total = collections.Counter()
        per = {}
        for folder in folders:
            m = metrics(run(folder, make()), labels, gt)
            per[folder.name] = summary(m)
            total.update(m)
        out[name] = dict(total=summary(total), **({'folders': per} if a.per_folder else {}))
    if a.json:
        print(json.dumps(out, indent=1))
        return out
    keys = list(next(iter(out.values()))['total'].keys())
    print(f"{'':16s}" + ''.join(f'{n:>10s}' for n in out))
    for k in keys:
        print(f'{k:16s}' + ''.join(f"{str(out[n]['total'][k]):>10s}" for n in out))
    if a.per_folder:
        for n in out:
            for fn, s in out[n]['folders'].items():
                print(n, fn, s)
    return out


if __name__ == '__main__':
    main()
