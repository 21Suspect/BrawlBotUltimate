"""Map localization: where is the camera on the known map grid (data/game/brawl_ball.json, extracted from the game)?

The detected walls of the frame (scene.find_terrain polygons, screen fractions) are projected into a top-down ground image through the
camera model (camera.py, perspective) and matched against the map's visible walls. Result: the map position (tiles) of the ground point
under the screen centre -> every screen point can be converted to map coordinates and back. With that the bot knows
  - its own map position, both goals exactly (kick at the goal mouth),
  - every wall including invisible ones (map border 'J', water), also off-screen -> real path planning,
  - the bush tiles (enemies hiding there; learn the bush/wall colours of this map from the pixels on those tiles),
  - impossible detections (a figure inside a wall).
The game always shows the own team at the bottom; when we are the grid's top team the view is the grid rotated by 180 degrees (most
Brawl Ball maps are point symmetric, then it does not matter). Both orientations are tried."""
import json
from pathlib import Path

import cv2
import numpy as np

import camera

GAME = Path(__file__).resolve().parent.parent / 'data' / 'game'
DATA = GAME / 'brawl_ball.json'            # Brawl Ball maps with goal geometry
ALL_MAPS = GAME / 'maps.json'              # every map of every mode (1082, grids from the game files)


def _tile_sets():
    """Tile code properties from the game's tile table (data/game/tiles.json): which codes block walking / shots, which are bushes."""
    mv, pj, bush = set(), set(), set()
    try:
        for t in json.loads((GAME / 'tiles.json').read_text())['tiles']:
            c = t.get('code')
            if not c or c in '.-':
                continue
            if t.get('blocks_movement'):
                mv.add(c)
            if t.get('blocks_projectiles'):
                pj.add(c)
            if t.get('is_bush'):
                bush.add(c)
    except (OSError, ValueError, KeyError):
        pass
    return (mv or set('MXYCINTBEJW')), (pj or set('MXYCINTBEJ')), (bush or set('F'))


MOVE_BLOCK, SHOT_BLOCK, BUSH = _tile_sets()
VISIBLE = (MOVE_BLOCK & SHOT_BLOCK) - {'J'}       # solid walls you can see (what scene.find_terrain detects): crates, walls, fences ...
BLOCKING = set(SHOT_BLOCK)                 # walls incl. the invisible border 'J' - for steering AND line of sight (water is left out:
                                           # it blocks walking but not shots; the planner has one mask for both)
WATER = MOVE_BLOCK - SHOT_BLOCK            # water, rope fences: walk around, shoot over
PPT = 6                                    # pixels per tile in the top-down images
VIEW = (-17.0, 17.0, -10.0, 10.0)          # ground window around the screen-centre point (tiles): x0, x1, y0, y1
MIN_SCORE = .45                            # below: not localized
BALL_BLOCK = set(SHOT_BLOCK)               # tiles the ball bounces off (water / bushes do not stop it)
BALL_R = .4                                # brawl_ball.json ball.collision_radius_tiles (120 units)
KICK_TILES = 8.5                           # kick range 8 tiles (brawl_ball.json kick.range_tiles) + ~0.5 tile rolling out
GOAL_LINE_INSET = .5                       # ball centre this far past the outer edge of the mouth row = goal (as in sim/rules.py)
_MAPS = None


def maps():
    """All maps with a grid (maps.json), Brawl Ball maps carry their goal geometry (brawl_ball.json)."""
    global _MAPS
    if _MAPS is None:
        out = {}
        for path in (ALL_MAPS, DATA):
            try:
                for k, m in json.loads(path.read_text())['maps'].items():
                    if m.get('grid'):
                        out[k] = dict(out.get(k) or {}, **m)
            except (OSError, ValueError, KeyError):
                pass
        _MAPS = out
    return _MAPS


def _norm(txt):
    return ''.join(ch for ch in str(txt).lower() if ch.isalnum())


MODE_ALIASES = {'brawlball': ('BrawlBall', 'BrawlBallV2', 'BrawlBall5v5'), 'ball': ('BrawlBall', 'BrawlBallV2', 'BrawlBall5v5'),
                'gemgrab': ('GemGrab', 'GemGrab5v5'), 'juwelenjagd': ('GemGrab', 'GemGrab5v5'), 'heist': ('Heist',), 'tresorraub': ('Heist',),
                'bounty': ('Bounty',), 'kopfgeld': ('Bounty',), 'knockout': ('Knockout', 'Knockout5v5'), 'hotzone': ('KingOfHill',),
                'heissezone': ('KingOfHill',), 'heisszone': ('KingOfHill',), 'showdown': ('Showdown', 'DuoShowdown', 'TrioShowdown'),
                'solosd': ('Showdown',), 'duosd': ('DuoShowdown',), 'duoshowdown': ('DuoShowdown',), 'wipeout': ('Deathmatch', 'Deathmatch5v5'),
                'siege': ('Siege',), 'belagerung': ('Siege',), 'payload': ('Payload',)}


def keys_for_mode(mode):
    """Map keys of a game mode (bot config text like 'Brawl Ball', 'Juwelenjagd', or a mode id like 'GemGrab'); None = all maps."""
    if not mode:
        return None
    n = _norm(mode)
    want = {_norm(x) for x in MODE_ALIASES.get(n, (mode,))}
    keys = [k for k, m in maps().items() if any(_norm(md) in want for md in m.get('modes') or [])]
    return keys or None


def find_map(name, mode=None):
    """Map key for a displayed map name (German or English, OCR-tolerant), e.g. 'Volltrefferpark' -> 'Laserball_3'."""
    import difflib
    if not name:
        return None
    if name in maps():
        return name                                        # already a key
    n = _norm(name)
    best, best_r = None, 0.0
    pool = set(keys_for_mode(mode) or maps())
    for key, m in maps().items():
        if key not in pool or m.get('disabled_everywhere'):
            continue
        for cand in (m.get('names_de') or []) + (m.get('names_en') or []):         # display names only (keys look like mode names)
            c = _norm(cand)
            r = difflib.SequenceMatcher(None, n, c).ratio()
            if r > best_r:
                best, best_r = key, r
    return best if best_r >= .8 else None


def _grid_mask(grid, codes):
    h, w = len(grid), len(grid[0])
    m = np.zeros((h * PPT, w * PPT), np.float32)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch in codes:
                m[r * PPT:(r + 1) * PPT, c * PPT:(c + 1) * PPT] = 1.0
    return m


_REMAP = None
_MASKS = {}


def _remap():
    """Remap tables top-down ground image (tiles around the screen-centre point) <- screen pixels. Depend only on the camera -> shared."""
    global _REMAP
    if _REMAP is None:
        x0, x1, y0, y1 = VIEW
        gw, gh = int((x1 - x0) * PPT), int((y1 - y0) * PPT)
        GX, GY = np.meshgrid(x0 + (np.arange(gw) + .5) / PPT, y0 + (np.arange(gh) + .5) / PPT)
        H = camera.H
        d = H[2, 0] * GX + H[2, 1] * GY + H[2, 2]
        _REMAP = (((H[0, 0] * GX + H[0, 1] * GY + H[0, 2]) / d).astype(np.float32),          # screen px (1448 frame)
                  ((H[1, 0] * GX + H[1, 1] * GY + H[1, 2]) / d).astype(np.float32))
    return _REMAP


def _masks(key):
    """(visible-wall mask, same rotated by 180 degrees), each padded for matchTemplate – cached per map."""
    if key not in _MASKS:
        vis = _grid_mask(maps()[key]['grid'], VISIBLE)
        pad = int(18 * PPT)
        _MASKS[key] = tuple(cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0) for m in (vis, vis[::-1, ::-1].copy()))
    return _MASKS[key]


def topdown(walls, fw=1448, fh=664):
    """Wall polygons (screen fractions) -> top-down ground image around the screen-centre point (PPT px per tile)."""
    sm = np.zeros((fh, fw), np.uint8)
    for poly in walls or []:
        if len(poly) >= 3:
            cv2.fillPoly(sm, [np.array([[x * fw, y * fh] for x, y in poly], np.int32)], 255)
    mx, my = _remap()
    return cv2.remap(sm, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255.0


def identify(walls_list, keys=None):
    """Which map is this? walls_list: wall polygons of a few frames (different camera positions help). Every candidate map is matched in
    both orientations; the score of a map is the mean of its per-frame best matches. -> [(score, key, flip)] best first.
    About 2 ms per map and frame (matchTemplate on the CPU, releases the GIL -> run it in a thread)."""
    tds = [td for td in (topdown(w) for w in walls_list) if td.sum() >= 30]
    if not tds:
        return []
    out = []
    for key in keys or list(maps()):
        try:
            masks = _masks(key)
        except (KeyError, IndexError, TypeError):
            continue
        per_flip = []
        for fi, big in enumerate(masks):
            if big.shape[0] < tds[0].shape[0] or big.shape[1] < tds[0].shape[1]:
                continue
            per_flip.append((float(np.mean([cv2.minMaxLoc(cv2.matchTemplate(big, td, cv2.TM_CCORR_NORMED))[1] for td in tds])), bool(fi)))
        if per_flip:
            sc, flip = max(per_flip)
            out.append((sc, key, flip))
    return sorted(out, reverse=True)


class MapLocalizer:
    def __init__(self, key, flip=None):
        self.key = key
        m = maps()[key]
        self.grid = [list(r) for r in m['grid']]
        self.h, self.w = len(self.grid), len(self.grid[0])
        self.goals = m.get('goals') or {}
        self.cam = None              # map tiles of the screen-centre ground point (in the orientation of the view)
        self.flip = flip             # True: view = grid rotated by 180 degrees (a hint from identify(); votes decide)
        self.score = 0.0
        self.flip_votes = []
        self.misses = 0              # frames in a row without a match (map wrong / camera jumped)
        self._codes = np.array([[ord(ch) for ch in row] for row in self.grid], np.int32)

    def update(self, walls):
        """walls: terrain['walls'] of the current frame. Returns dict(cam, flip, score) or None if not localized."""
        td = topdown(walls)
        if td.sum() < 30:
            return None
        x0, _x1, y0, _y1 = VIEW
        pad = int(18 * PPT)
        best = None
        flips = (False, True) if self.flip is None or len(self.flip_votes) < 15 else (self.flip,)
        masks = _masks(self.key)
        for flip in flips:
            r = cv2.matchTemplate(masks[1 if flip else 0], td, cv2.TM_CCORR_NORMED)
            if self.cam is not None and self.flip == flip:      # temporal prior: stay near the last position (camera moves slowly)
                yy, xx = np.mgrid[0:r.shape[0], 0:r.shape[1]]
                px = (self.cam[0] + x0) * PPT + pad
                py = (self.cam[1] + y0) * PPT + pad
                r = r - .15 * np.clip(np.hypot(xx - px, yy - py) / (4 * PPT), 0, 1)
            _, mv, _, ml = cv2.minMaxLoc(r)
            if best is None or mv > best[0]:
                best = (mv, flip, ml)
        mv, flip, ml = best
        if mv < MIN_SCORE:
            self.misses += 1
            return None
        self.misses = 0
        cam = ((ml[0] - pad) / PPT - x0, (ml[1] - pad) / PPT - y0)
        if self.cam is not None and self.flip == flip:
            cam = (.6 * cam[0] + .4 * self.cam[0], .6 * cam[1] + .4 * self.cam[1])
        self.flip_votes = (self.flip_votes + [flip])[-30:]
        self.flip = max(set(self.flip_votes), key=self.flip_votes.count)
        self.cam, self.score = cam, float(mv)
        return dict(cam=cam, flip=self.flip, score=self.score)

    @property
    def stable(self):
        """Orientation settled and the last match good: safe to trust grid walls / drop detections inside walls."""
        return self.cam is not None and len(self.flip_votes) >= 10 and self.misses == 0 and self.score >= .5

    # ---- conversions (map coordinates in the VIEW orientation: our goal at the bottom) ----
    def to_map(self, x, y):
        gx, gy = camera.ground(x, y)
        return self.cam[0] + gx, self.cam[1] + gy

    def to_screen(self, mx, my):
        return camera.screen(mx - self.cam[0], my - self.cam[1])

    def tile(self, mx, my):
        """Tile code at view-oriented map coordinates (handles the 180-degree view)."""
        c, r = int(mx), int(my)
        if not (0 <= c < self.w and 0 <= r < self.h):
            return 'J'
        if self.flip:
            c, r = self.w - 1 - c, self.h - 1 - r
        return self.grid[r][c]

    def _goal(self, view_top):
        """Goal mouth in VIEW coordinates: (x_left, x_right, y) – the view's top goal is the enemy's. When the view is the grid rotated by
        180 degrees (we are the grid's top team), the grid's bottom goal is the one drawn at the top."""
        side = ('top' if view_top else 'bottom') if not self.flip else ('bottom' if view_top else 'top')
        g = self.goals.get(side) or {}
        cols = g.get('mouth_open_cols') or [self.w // 2]
        lo, hi = float(min(cols)), float(max(cols) + 1)
        y = float(g.get('mouth_row', 3 if side == 'top' else self.h - 4)) + .5
        if self.flip:
            lo, hi, y = self.w - hi, self.w - lo, self.h - y
        return lo, hi, y

    def enemy_goal(self):
        """Centre of the enemy goal mouth (view orientation: enemy goal at the top) in map tiles."""
        lo, hi, y = self._goal(True)
        return (lo + hi) / 2.0, y

    def own_goal(self):
        lo, hi, y = self._goal(False)
        return (lo + hi) / 2.0, y

    def goal_mouth(self, own=False):
        """((x_left, y), (x_right, y)) of the goal mouth opening in view-oriented map tiles."""
        lo, hi, y = self._goal(not own)
        return (lo, y), (hi, y)

    def _view_codes(self, margin=1):
        """Tile codes of the visible window in view orientation: (codes[r, c] as ord, c0, r0); outside the grid = 'J'."""
        x0, x1, y0, y1 = VIEW
        c0, c1 = int(np.floor(self.cam[0] + x0)) - margin, int(np.floor(self.cam[0] + x1)) + margin
        r0, r1 = int(np.floor(self.cam[1] + y0)) - margin, int(np.floor(self.cam[1] + y1)) + margin
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        if self.flip:
            gc, gr = self.w - 1 - cc, self.h - 1 - rr
        else:
            gc, gr = cc, rr
        inside = (gc >= 0) & (gc < self.w) & (gr >= 0) & (gr < self.h)
        codes = np.full(cc.shape, ord('J'), np.int32)
        codes[inside] = self._codes[gr[inside], gc[inside]]
        return codes, c0, r0

    def wall_polys(self, codes=BLOCKING, margin=1):
        """Blocking tiles (incl. invisible ones) that are on screen, as polygons in screen fractions (for steering/A*).
        Neighbouring tiles of a row are merged into one quad (fewer polygons to rasterize)."""
        if self.cam is None:
            return []
        grid, c0, r0 = self._view_codes(margin)
        want = np.isin(grid, [ord(ch) for ch in codes])
        out = []
        for i in range(want.shape[0]):
            row = want[i]
            j = 0
            n = len(row)
            while j < n:
                if not row[j]:
                    j += 1
                    continue
                k = j
                while k + 1 < n and row[k + 1]:
                    k += 1
                c, r = c0 + j, r0 + i
                pts = [self.to_screen(c, r), self.to_screen(c + k - j + 1, r), self.to_screen(c + k - j + 1, r + 1), self.to_screen(c, r + 1)]
                if max(p[1] for p in pts) >= -.05 and min(p[1] for p in pts) <= 1.05 and max(p[0] for p in pts) >= -.05 and min(p[0] for p in pts) <= 1.05:
                    out.append(pts)
                j = k + 1
        return out

    def inside_wall(self, x, y, codes=VISIBLE, slack=.35):
        """True if the ground point under screen position x, y (fractions) and all points slack tiles around it are wall tiles."""
        mx, my = self.to_map(x, y)
        return all(self.tile(mx + dx, my + dy) in codes for dx in (-slack, 0, slack) for dy in (-slack, 0, slack))

    def ray_free(self, mx, my, ux, uy, max_len, codes=BLOCKING, step=.2, radius=0.0):
        """How far (tiles) a straight path from map point mx, my in direction (ux, uy) stays out of blocking tiles – the whole map, also
        off screen. radius > 0 checks two parallel rays as well (the ball is 0.8 tiles wide)."""
        offs = (0.0,) if radius <= 0 else (-radius, 0.0, radius)
        s_ = step
        while s_ <= max_len:
            for o in offs:
                if self.tile(mx + ux * s_ - uy * o, my + uy * s_ + ux * o) in codes:
                    return max(0.0, s_ - step)
            s_ += step
        return max_len

    def _blocks(self, i, j, codes=BALL_BLOCK):
        return self.tile(i + .5, j + .5) in codes

    def circle_hits(self, x, y, r, codes=BALL_BLOCK):
        """Does a circle (view map tiles) overlap a blocking tile? (same test as the simulator's collision)"""
        for j in range(int(np.floor(y - r)), int(np.floor(y + r)) + 1):
            for i in range(int(np.floor(x - r)), int(np.floor(x + r)) + 1):
                if self._blocks(i, j, codes):
                    cx = x if i <= x <= i + 1 else (i if x < i else i + 1)
                    cy = y if j <= y <= j + 1 else (j if y < j else j + 1)
                    if (x - cx) ** 2 + (y - cy) ** 2 < r * r - 1e-9:
                        return True
        return False

    def in_goal(self, x, y, own=False):
        """Is a ball centre at view map point x, y inside the enemy goal (own=False: the view's top goal) or our goal?"""
        view_top = not own
        side = ('top' if view_top else 'bottom') if not self.flip else ('bottom' if view_top else 'top')
        g = self.goals.get(side)
        if not g:
            return False
        c0, c1 = g.get('pocket_cols') or (0, -1)
        gx, gy = (self.w - x, self.h - y) if self.flip else (x, y)
        if not (c0 <= gx < c1 + 1):
            return False
        mr = g.get('mouth_row', 0)
        return gy < mr + 1 - GOAL_LINE_INSET if side == 'top' else gy > mr + GOAL_LINE_INSET

    def kick_path(self, mx, my, ux, uy, length=KICK_TILES, step=.25, radius=BALL_R):
        """Where does a kicked ball go? Rolls `length` tiles from map point mx, my in direction (ux, uy), bouncing off walls (the game's
        ball has Bouncing=true; axis-wise reflection like the simulator). -> dict(goal, own_goal, end=(x, y), bounces, pts=[every ~1 tile])."""
        x, y, vx, vy = mx, my, ux, uy
        bounces, travelled, pts = 0, 0.0, [(mx, my)]
        n = int(length / step)
        for k in range(n):
            nx = x + vx * step
            if self.circle_hits(nx, y, radius):
                vx, nx = -vx, x
                bounces += 1
            ny = y + vy * step
            if self.circle_hits(nx, ny, radius):
                vy, ny = -vy, y
                bounces += 1
            x, y = nx, ny
            travelled += step
            if k % 4 == 3:
                pts.append((x, y))
            if self.in_goal(x, y):
                return dict(goal=True, own_goal=False, end=(x, y), bounces=bounces, pts=pts + [(x, y)], dist=travelled)
            if self.in_goal(x, y, own=True):
                return dict(goal=False, own_goal=True, end=(x, y), bounces=bounces, pts=pts + [(x, y)], dist=travelled)
            if bounces > 4:
                break
        return dict(goal=False, own_goal=False, end=(x, y), bounces=bounces, pts=pts + [(x, y)], dist=travelled)

    def bush_mask(self, shape, scale=4):
        """Bush tiles ('F') rasterized like scene.find_bushes (uint8 0/255, frame size / scale) – the grid knows every bush, also ones the
        colour rule misses (other themes, shadows)."""
        mh, mw = shape
        m = np.zeros((mh, mw), np.uint8)
        for poly in self.wall_polys(codes=BUSH, margin=0):
            cv2.fillPoly(m, [np.array([[x * mw, y * mh] for x, y in poly], np.int32)], 255)
        return m

    def bush_tiles_screen(self):
        """Centres of bush tiles on screen (fractions) – to learn this map's bush colour and to know where enemies can hide."""
        out = []
        if self.cam is None:
            return out
        x0, x1, y0, y1 = VIEW
        for r in range(max(0, int(self.cam[1] + y0)), min(self.h, int(self.cam[1] + y1) + 1)):
            for c in range(max(0, int(self.cam[0] + x0)), min(self.w, int(self.cam[0] + x1) + 1)):
                if self.tile(c + .5, r + .5) in BUSH:
                    sx, sy = self.to_screen(c + .5, r + .5)
                    if 0 <= sx < 1 and 0 <= sy < 1:
                        out.append((sx, sy))
        return out
