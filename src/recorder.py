"""Kampfaufzeichnung für Wiedergabe und Tests: pro Entscheidungstakt eine JSON-Zeile (Figuren, Ball, Leben, Sicherheit, Entscheidung).

Das Gelände (Mauern, Tonnen) wird höchstens alle TERRAIN_EVERY Sekunden mitgeschrieben; die Wiedergabe nimmt jeweils das letzte.
Datei: logs/replays/<Zeit>.jsonl (beim Schließen gzip-komprimiert zu .jsonl.gz). Mit tools/replay.py lässt sich die Taktik
(strategy.decide) auf einer Aufzeichnung neu laufen lassen und mit den damals getroffenen Entscheidungen vergleichen."""
import gzip
import json
import os
import shutil
import time
from pathlib import Path

REPLAYS = Path(__file__).resolve().parent.parent / 'logs' / 'replays'
TERRAIN_EVERY = 1.0
KEYS = ('x', 'y', 'rx', 'ry')


def _fig(f, nd=4):
    """Figur/Ball kompakt; seit Phase 1 auch Geschwindigkeit (vx, vy), Balken-Leben, Spur-id, Güte, Busch, Objekt-Flag, Ballzustand."""
    if not f:
        return None
    out = {k: round(float(f[k]), nd) for k in ('x', 'y', 'rx', 'ry', 'r', 'vx', 'vy') if f.get(k) is not None}
    for k in ('hp', 'conf'):
        if f.get(k) is not None:
            out[k] = round(float(f[k]), 2)
    if 'free' in f:
        out['free'] = f['free']                                   # Ball: True (Bögen), False (gehalten), None (unklar)
    for k in ('id', 'state', 'owner'):
        if f.get(k) is not None:
            out[k] = f[k]
    for k in ('stale', 'spawn', 'in_bush'):
        if f.get(k):
            out[k] = True
    return out


def pack_tracks(tr):
    """Alles, was die Taktik bekommt (Wiedergabe mit tools/replay.py, Bewertung mit tools/judge.py)."""
    out = dict(me=_fig(tr.get('me')), mates=[_fig(f) for f in tr.get('mates') or []], enemies=[_fig(f) for f in tr.get('enemies') or []],
               ball=_fig(tr.get('ball')), hp=None if tr.get('hp') is None else round(float(tr['hp']), 3))
    sp = tr.get('spawns') or {}
    if sp.get('mates'):
        out['own_spawns'] = [_fig(f) for f in sp['mates']]
    if tr.get('cam') is not None:
        out['cam'] = [round(float(tr['cam'][0]), 1), round(float(tr['cam'][1]), 1)]
    mp = tr.get('map')
    if mp:                                                        # map localization (maploc): which map, where we are on its grid
        out['map'] = dict(key=mp.get('key'), score=mp.get('score'), flip=mp.get('flip'), stable=bool(mp.get('stable')))
        if tr.get('me_map'):
            out['me_map'] = [round(float(tr['me_map'][0]), 2), round(float(tr['me_map'][1]), 2)]
    return out


def pack_terrain(t):
    if not t:
        return None
    grid = {id(g) for g in t.get('grid_walls') or []}            # grid walls come from the map file: not recorded (map key is in the tracks)
    return dict(walls=[[[round(p[0], 4), round(p[1], 4)] for p in poly] for poly in t.get('walls', []) if id(poly) not in grid],
                drums=[{k: round(float(v), 4) for k, v in d.items()} for d in t.get('drums', [])])


class Recorder:
    def __init__(self, folder=None):
        self.dir = Path(folder) if folder else REPLAYS
        self.f = None
        self.path = None
        self.t0 = 0.0
        self.terrain_t = -1e9

    @property
    def active(self):
        return self.f is not None

    def start(self, meta=None, now=None):
        self.close()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.path = self.dir / (time.strftime('%Y%m%d-%H%M%S') + '.jsonl')
            self.f = open(self.path, 'w')
        except OSError:
            self.f = None
            return None
        self.t0 = time.monotonic() if now is None else now
        self.terrain_t = -1e9
        self.f.write(json.dumps(dict(meta=dict(meta or {}, start=time.strftime('%Y-%m-%d %H:%M:%S')))) + '\n')
        return self.path

    def add(self, now, tr, terrain, decision, safety=None, cfg=None, extra=None):
        if self.f is None:
            return
        row = dict(t=round(now - self.t0, 3), tr=pack_tracks(tr), safety=None if safety is None else round(float(safety), 1))
        if terrain and now - self.terrain_t >= TERRAIN_EVERY:
            row['terrain'] = pack_terrain(terrain)
            self.terrain_t = now
        if decision:
            mv = decision.get('move')
            sh = decision.get('shoot')
            row['d'] = dict(why=decision.get('why'), move=None if mv is None else [round(mv[0], 3), round(mv[1], 3)],
                            shoot=sh is not None, carry=bool(decision.get('carry')), passing=bool(decision.get('passing')), blocked=bool(decision.get('blocked')), near=round(decision.get('near_d', 99.0), 2))
            if sh is not None:
                row['d']['aim'] = [round(float(sh[0]), 3), round(float(sh[1]), 3)]
            if decision.get('ctx'):
                row['d']['ctx'] = decision['ctx']                 # Eingaben der Entscheidung (Schwellen, wer hat den Ball, Unterzahl …)
        if extra:
            row.update({k: v for k, v in extra.items() if v is not None})
        try:
            self.f.write(json.dumps(row) + '\n')
        except (OSError, ValueError):
            self.f = None

    def close(self):
        if self.f is None:
            return None
        try:
            self.f.close()
        finally:
            self.f = None
        try:                                                   # gzip, Original weg
            gz = Path(str(self.path) + '.gz')
            with open(self.path, 'rb') as src, gzip.open(gz, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            os.remove(self.path)
            self.path = gz
        except OSError:
            pass
        return self.path


def load(path):
    """Aufzeichnung lesen -> (meta, [Zeilen]). Das Gelände wird in jede Zeile übernommen (das jeweils letzte bekannte)."""
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    meta, rows, terrain = {}, [], None
    with opener(path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if 'meta' in row:
                meta = row['meta']
                continue
            if row.get('terrain') is not None:
                terrain = row['terrain']
            row['terrain'] = terrain
            rows.append(row)
    return meta, rows
