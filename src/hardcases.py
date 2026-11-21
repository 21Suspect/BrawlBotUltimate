"""Schwierige Stellen live sammeln (Phase 1, 'je mehr er spielt, desto besser'): wenn die Wahrnehmung unsicher ist, wird das Bild
in voller Analysegröße plus die Wahrnehmungsdaten nach logs/dataset/<Datum>/ gelegt. Daraus werden später Handmarkierungen
(tests/labels/*.json), Regeln geprüft und das kleine Erkennungsmodell trainiert (ROADMAP Phase 4).

Auslöser (je Art höchstens alle MIN_GAP_S Sekunden, höchstens MAX_PER_SESSION Bilder je Sitzung):
  ball_switch    Ball springt zu einem entfernten Kandidaten
  ball_lost      Ball verschwunden (kein Halter)
  ball_lookalike Kandidat mit Bögen, der nicht wie der gelernte Ball aussieht (Effekt? oder falsch gelernt?)
  hud_drop       Spur als Bedienelement verworfen
  low_conf       Figur knapp unter/über der Anzeigeschwelle (Güte 0,3-0,5)
  spawn          neues beschworenes Objekt erkannt
  periodic       alle PERIODIC_S Sekunden ein normales Bild (Vergleichsmaterial)"""
import json
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent / 'logs' / 'dataset'
MIN_GAP_S = 2.0
MAX_PER_SESSION = 400
PERIODIC_S = 20.0


def _fig(f):
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in f.items() if k in (
        'x', 'y', 'rx', 'ry', 'bar_x', 'bar_y', 'vx', 'vy', 'hp', 'conf', 'id', 'spawn', 'in_bush', 'stale', 'state', 'owner', 'free', 'r')}


class HardCases:
    def __init__(self, folder=None, enabled=True):
        self.dir = Path(folder) if folder else ROOT / time.strftime('%Y%m%d')
        self.enabled = enabled
        self.last = {}
        self.n = 0
        self._prev_ball = None
        self._prev_switches = 0
        self._prev_hud = 0
        self._spawn_ids = set()
        self.counts = {}

    def check(self, img, res, perception, t):
        """Nach jedem Wahrnehmungsschritt aufrufen. Rückgabe: Liste der ausgelösten Arten."""
        if not self.enabled or not res.get('battle') or self.n >= MAX_PER_SESSION:
            return []
        kinds = []
        bt = perception.ball
        b = res.get('ball')
        if bt.switches > self._prev_switches:
            kinds.append('ball_switch')
        self._prev_switches = bt.switches
        if self._prev_ball is not None and b is None and self._prev_ball.get('state') != 'held':
            kinds.append('ball_lost')
        self._prev_ball = b
        if getattr(bt, 'rejected_lookalike', 0):
            kinds.append('ball_lookalike')
            bt.rejected_lookalike = 0
        hud = perception.tracker.dropped.get('hud', 0)
        if hud > self._prev_hud:
            kinds.append('hud_drop')
        self._prev_hud = hud
        for kind in ('enemies', 'mates'):
            for f in res.get(kind) or []:
                if f.get('conf') is not None and .3 <= f['conf'] <= .5:
                    kinds.append('low_conf')
                    break
        for f in (res.get('spawns') or {}).get('mates', []) + [e for e in res.get('enemies') or [] if e.get('spawn')]:
            if f.get('id') not in self._spawn_ids:
                self._spawn_ids.add(f.get('id'))
                kinds.append('spawn')
        if t - self.last.get('periodic', -1e9) >= PERIODIC_S:
            kinds.append('periodic')
        saved = []
        for k in dict.fromkeys(kinds):
            if t - self.last.get(k, -1e9) < MIN_GAP_S:
                continue
            self.last[k] = t
            saved.append(k)
        if saved:
            self._save(img, res, perception, t, saved)
        return saved

    def _save(self, img, res, perception, t, kinds):
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            name = time.strftime('%H%M%S') + f'_{int((t % 1) * 1000):03d}_' + '+'.join(kinds)
            cv2.imwrite(str(self.dir / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            bt = perception.ball
            meta = dict(t=t, kinds=kinds, me=res.get('me') and _fig(res['me']), mates=[_fig(f) for f in res.get('mates') or []],
                        enemies=[_fig(f) for f in res.get('enemies') or []], spawns=[_fig(f) for f in (res.get('spawns') or {}).get('mates', [])],
                        ball=res.get('ball') and _fig(res['ball']), ball_look=bt.look and [round(v, 1) for v in bt.look], ball_look_n=bt.look_n,
                        ball_cands=getattr(bt, 'last_cands', None), hp=res.get('hp'), cam=res.get('cam'),
                        terrain_map=(res.get('terrain') or {}).get('map'))
            (self.dir / f'{name}.json').write_text(json.dumps(meta, default=float))
            self.n += 1
            for k in kinds:
                self.counts[k] = self.counts.get(k, 0) + 1
        except Exception as exc:                                    # Sammeln darf nie das Spielen stören
            print('hardcases:', exc, flush=True)


TRAIN_ROOT = Path(__file__).resolve().parent.parent / 'logs' / 'trainset'
TRAIN_EVERY_S = .4                # im Kampf so oft ein Bild + Auto-Markierung (Trainingsdaten für das Erkennungsmodell, ROADMAP Phase 4)
TRAIN_MAX = 4000                  # höchstens so viele Bilder je Sitzung (~600 MB)


class TrainSet:
    """Trainingsdaten sammeln, während der Bot spielt: Bild (1448x664) + alles, was die Wahrnehmung darin sieht (Figuren mit Güte/Belegen,
    Ball mit Zustand, beschworene Objekte). tools/make_yolo.py macht daraus einen YOLO-Datensatz (nur sichere Markierungen)."""

    def __init__(self, folder=None, enabled=True):
        self.dir = Path(folder) if folder else TRAIN_ROOT / time.strftime('%Y%m%d')
        self.enabled, self.n, self.last = enabled, 0, -1e9

    def add(self, img, res, perception, t):
        if not self.enabled or not res.get('battle') or not res.get('me') or self.n >= TRAIN_MAX or t - self.last < TRAIN_EVERY_S:
            return False
        self.last = t
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            name = time.strftime('%H%M%S') + f'_{int((t % 1) * 1000):03d}'
            cv2.imwrite(str(self.dir / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            bt = perception.ball
            meta = dict(t=t, me=_fig(res['me']), mates=[_fig(f) for f in res.get('mates') or []],
                        enemies=[_fig(f) for f in res.get('enemies') or []], spawns=[_fig(f) for f in (res.get('spawns') or {}).get('mates', [])],
                        ball=res.get('ball') and _fig(res['ball']), ball_look_n=bt.look_n, hp=res.get('hp'),
                        map=(res.get('terrain') or {}).get('map'))
            (self.dir / f'{name}.json').write_text(json.dumps(meta, default=float))
            self.n += 1
            return True
        except Exception as exc:
            print('trainset:', exc, flush=True)
            return False
