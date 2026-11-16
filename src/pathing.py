"""A*-Wegsuche um Mauern und Tonnen (Raster, ohne KI). Spieler -> Mitspieler/Gegner, Weg in Kacheln.

Hindernisse (Mauern, Tonnen) werden auf ein grobes Raster gezeichnet und um den Radius der Trefferfläche
(Standring des Spielers) aufgeblasen: so bleibt der Weg so weit weg, dass die Figur wirklich durchpasst.
Der Weg wird danach per Sichtlinie geglättet (wenige gerade Stücke) und mit der echten Kachelmetrik gemessen.
"""
import heapq
import math

import cv2
import numpy as np

import scene

CELL = 18.0 / 1448          # Rasterzelle als Bruchteil der Bildbreite (~18 px bei 1448 Breite)
MAX_EXPAND = 4000           # Obergrenze an Knoten pro Suche (hält den Thread kurz)
MIN_RADIUS = 0.012          # Mindestradius der Trefferfläche (Bruchteil der Breite)


def build_grid(terrain, w, h, me):
    """Belegungsraster: 1 = frei, 0 = Hindernis (bereits aufgeblasen). Gibt (free, gw, gh) zurück."""
    cw = max(4, int(round(1.0 / CELL)))
    gw = cw
    gh = max(4, int(round(cw * h / w)))
    occ = np.zeros((gh, gw), np.uint8)
    for poly in (terrain or {}).get('walls', []):
        pts = np.array([[p[0] * gw, p[1] * gh] for p in poly], np.float32)
        cv2.fillPoly(occ, [np.round(pts).astype(np.int32)], 1)
    for d in (terrain or {}).get('drums', []):
        cv2.ellipse(occ, (int(round(d['x'] * gw)), int(round(d['y'] * gh))),
                    (max(1, int(round(d['rx'] * gw))), max(1, int(round(d['ry'] * gh)))), 0, 0, 360, 1, -1)
    rx = max(me.get('rx', 0) if me else 0, MIN_RADIUS)
    ry = max(me.get('ry', 0) if me else 0, MIN_RADIUS * .66 * w / h)
    kx, ky = max(1, int(round(rx * gw))), max(1, int(round(ry * gh)))
    occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kx + 1, 2 * ky + 1)))
    return occ == 0, gw, gh


def _clear(free, cx, cy, r=2):
    gh, gw = free.shape
    free[max(0, cy - r):min(gh, cy + r + 1), max(0, cx - r):min(gw, cx + r + 1)] = True


def _astar(free, start, goal, ch, cv_):
    """A* auf dem Raster, 8 Nachbarn, Kosten in Kacheln. Rückgabe: Liste von (x, y)-Zellen oder None."""
    gh, gw = free.shape
    fl = free.ravel().tolist()
    sx, sy = start
    gx, gy = goal
    diag = math.hypot(ch, cv_)
    inf = 1e18
    g = {}
    parent = {}
    s = sy * gw + sx
    t = gy * gw + gx
    g[s] = 0.0
    heap = [(math.hypot((gx - sx) * ch, (gy - sy) * cv_), s)]
    closed = set()
    n = 0
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == t:
            out = [cur]
            while cur in parent:
                cur = parent[cur]
                out.append(cur)
            return [(i % gw, i // gw) for i in reversed(out)]
        if cur in closed:
            continue
        closed.add(cur)
        n += 1
        if n > MAX_EXPAND:
            return None
        cx, cy = cur % gw, cur // gw
        gc = g[cur]
        for dx, dy, cost in ((1, 0, ch), (-1, 0, ch), (0, 1, cv_), (0, -1, cv_),
                             (1, 1, diag), (1, -1, diag), (-1, 1, diag), (-1, -1, diag)):
            nx, ny = cx + dx, cy + dy
            if nx < 0 or ny < 0 or nx >= gw or ny >= gh:
                continue
            ni = ny * gw + nx
            if not fl[ni] or ni in closed:
                continue
            if dx and dy and not (fl[cy * gw + nx] and fl[ny * gw + cx]):   # keine Ecken schneiden
                continue
            ng = gc + cost
            if ng < g.get(ni, inf):
                g[ni] = ng
                parent[ni] = cur
                heapq.heappush(heap, (ng + math.hypot((gx - nx) * ch, (gy - ny) * cv_), ni))
    return None


def _line_free(free, a, b):
    """Sichtlinie zwischen zwei Zellen frei (Abtastung im halben Zellabstand)."""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
    xs = np.rint(np.linspace(a[0], b[0], n + 1)).astype(int)
    ys = np.rint(np.linspace(a[1], b[1], n + 1)).astype(int)
    return bool(free[ys, xs].all())


def _smooth(free, cells):
    """Geradeaus-Abkürzungen (String Pulling): so wenige Eckpunkte wie möglich."""
    if len(cells) <= 2:
        return cells
    out, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not _line_free(free, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def plan(terrain, res, w, h):
    """Wege vom Spieler zu allen Mitspielern und Gegnern.

    Rückgabe: dict(mates=[...], enemies=[...]) mit je dict(pts=[(x, y) in Bruchteilen], dist=Kacheln, direct=bool)
    oder None, wenn der Spieler fehlt. direct=True: kein Weg gefunden, gerade Linie als Ersatz.
    """
    me = res.get('me')
    if not me:
        return None
    free, gw, gh = build_grid(terrain, w, h, me)
    ch = (w / gw) / (scene.TILE_W * w)                       # Kachelkosten pro Schritt horizontal / vertikal
    cv_ = (h / gh) / (scene.TILE_W * w * scene.TILE_VY)

    def cell(f):
        return (min(gw - 1, max(0, int(f['x'] * gw))), min(gh - 1, max(0, int(f['y'] * gh))))

    start = cell(me)
    _clear(free, *start, r=2)
    out = dict(mates=[], enemies=[])
    for kind in ('mates', 'enemies'):
        for f in res[kind]:
            goal = cell(f)
            _clear(free, *goal, r=2)
            cells = _astar(free, start, goal, ch, cv_)
            if cells is None:
                pts, direct = [(me['x'], me['y']), (f['x'], f['y'])], True
            else:
                cells = _smooth(free, cells)
                pts = [((cx + .5) / gw, (cy + .5) / gh) for cx, cy in cells]
                pts[0], pts[-1] = (me['x'], me['y']), (f['x'], f['y'])
                direct = False
            d = sum(scene.tiles(dict(x=a[0], y=a[1]), dict(x=b[0], y=b[1]), w, h) for a, b in zip(pts, pts[1:]))
            out[kind].append(dict(pts=pts, dist=d, direct=direct, x=f['x'], y=f['y']))
    return out


def route(terrain, me, target, w, h):
    """Weg vom Spieler zu einem Punkt (Bruchteile) um Mauern/Tonnen. Rückgabe: Liste von Punkten (Bruchteile), erster = Spieler,
    oder None, wenn kein Weg gefunden wurde. Gedacht für die Taktik: nur nötig, wenn die Luftlinie blockiert ist."""
    if not me:
        return None
    free, gw, gh = build_grid(terrain, w, h, me)
    ch = (w / gw) / (scene.TILE_W * w)
    cv_ = (h / gh) / (scene.TILE_W * w * scene.TILE_VY)

    def cell(p):
        return (min(gw - 1, max(0, int(p[0] * gw))), min(gh - 1, max(0, int(p[1] * gh))))

    start, goal = cell((me['x'], me['y'])), cell(target)
    _clear(free, *start, r=2)
    _clear(free, *goal, r=1)
    cells = _astar(free, start, goal, ch, cv_)
    if cells is None:
        return None
    cells = _smooth(free, cells)
    pts = [((cx + .5) / gw, (cy + .5) / gh) for cx, cy in cells]
    pts[0] = (me['x'], me['y'])
    return pts
