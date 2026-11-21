"""Wahrnehmung in einem Schritt je Bild (Phase 1): Eigenbewegung, Figuren, Gelände, Büsche, Ball, Leben, Sicherheit – alles aus
DEMSELBEN Bild und mit DEMSELBEN Zeitstempel (Aufnahmezeit des Bildes).

Vorher liefen Figuren und Gelände/Ball in zwei Fäden auf verschiedenen Bildern und wurden ohne Zeitstempel zusammengesetzt; der
Tracker nahm die Uhrzeit der Auswertung statt der Aufnahme. Die HSV-Umrechnung lief mehrfach je Bild. Jetzt:

    p = Perception()
    res = p.process(bild_bgr, t_aufnahme)       # dict wie früher app.tracks (+ terrain, safety, cam, t, ms)

Wird von viewer.py (live) und tools/bench.py (offline auf logs/burst) gleich benutzt."""
import collections
import concurrent.futures
import time

import cv2

import ball as ball_mod
import gamedata
import maploc
import motion
import scene
import tracker

ID_COLLECT = (6, 18, 30, 42)       # battle frames whose walls go into the map identification (camera at different places)
ID_RETRY_EVERY = 150               # ambiguous -> collect again
ID_MIN, ID_MARGIN = .42, .07       # accept: best score and lead over the second map (bench: right map .44-.72, runner-up <= .50)
HINT_MIN = .42                     # map name from the lobby: accept if its walls match at least this well
ME_HINT_CONF = .6                  # vision model sure it sees our brawler -> 'in a match' hint for the bot's menu escapes
LOST_FRAMES = 120                  # localizer without a match this long -> map probably wrong, identify again


class Perception:
    def __init__(self, screen_clf=None, detector=None):
        """screen_clf: screens.ScreenClassifier (optional) – hebt einen falschen Kampf-Treffer auf, wenn 6 Bilder in Folge eindeutig
        ein Menü zeigen (wie bisher viewer.classify_screen)."""
        self.screen_clf = screen_clf
        self.detector = detector                       # detector.Detector (YOLO26 on the Neural Engine) or None = classic only
        self.screen_votes = collections.deque(maxlen=6)
        self.tracker = tracker.WorldTracker()
        self.motion = motion.MotionEstimator()
        self.terrain_mem = scene.TerrainMemory()
        self.ball = ball_mod.BallTracker()
        self.hp_hist = collections.deque(maxlen=5)
        self.hp_t = -1e9
        self.safety_v = None
        self.terrain = None
        self.bushes = None
        self.last = None
        self.ms = collections.deque(maxlen=60)
        self._prev_tracks = None
        self.hsv = None
        self.loc = None                                # maploc.MapLocalizer of the current battle (None = map unknown)
        self.map_hint = None                           # map key from the lobby (set_map) – checked against the walls before use
        self._bframes = 0                              # battle frames since the start
        self._id_walls = []
        self._id_job = None
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='mapid')
        self.mode = None
        self.me_hint_t = None
        self.map_keys = maploc.keys_for_mode('Brawl Ball')     # default: the bot plays Brawl Ball (set_mode changes it; None = all maps)

    def set_mode(self, mode):
        """Game mode (bot config, e.g. 'Brawl Ball', 'Juwelenjagd'): the map identification only compares that mode's maps."""
        self.mode = mode or None
        self.map_keys = maploc.keys_for_mode(mode) if mode else None

    def set_map(self, name):
        """Map name read in the lobby (German / English, OCR text ok) or a map key. Returns the key or None."""
        key = name if name in maploc.maps() else maploc.find_map(name, getattr(self, 'mode', None))
        self.map_hint = key
        return key

    def reset(self):
        self.tracker.reset()
        self._battle_reset()

    def _battle_reset(self):
        self.motion.reset()
        self.terrain_mem.reset()
        self.ball.reset(keep_look=False)               # neuer Kampf: Ballaussehen neu lernen (andere Karte)
        self.hp_hist.clear()
        self.safety_v = None
        self.terrain = None
        self.bushes = None
        self._prev_tracks = None
        self.loc = None
        self._bframes = 0
        self._id_walls = []
        self._id_job = None
        self._hint_tried = False

    def process(self, img, t):
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        was_battle = self.tracker.battle
        dx, dy, _resp = self.motion.update(img)                       # Hintergrundverschiebung seit dem vorigen Bild
        cam = tuple(self.motion.total)
        bushes = scene.find_bushes(img, hsv) if was_battle else None
        if bushes is not None and self.loc is not None and self.loc.stable:
            bushes = bushes | self.loc.bush_mask(bushes.shape)              # grid bushes (previous frame's map position, camera moves slowly)
        model = None
        if self.detector is not None:
            try:
                model = self.detector.figures(img)
            except Exception as exc:                   # model trouble must never stop the bot: classic path
                print('detector:', exc, flush=True)
        det = hybrid_detect(img, hsv, model) if model is not None else None
        if model is not None and model.get('me') and float(model['me'].get('conf') or 0) >= ME_HINT_CONF:
            self.me_hint_t = t                                          # a match is running (bot: never tap menus / 'back' now)
        res = self.tracker.update(img, t, hsv=hsv, cam=cam, bushes=bushes, det=det)
        res['screen'] = screen_gate(self.screen_clf, self.screen_votes, img, res, self.tracker, was_battle)
        menu = scene.menu_screen(img, hsv) if res['battle'] else None
        if menu:                                                        # SPIELEN-Knopf (Hauptmenü) oder WEITER-Knopf (Ergebnis): kein Kampf
            self.tracker.reset()
            res.update(battle=False, me=None, mates=[], enemies=[], screen=menu)
        if not res['battle']:
            if was_battle or self.terrain is not None:
                self._battle_reset()
            res.update(ball=None, terrain=None, safety=None, hp=None, dist=None, cam=cam, t=t)
            self._done(res, t0)
            return res
        self.bushes = bushes
        self.terrain = self.terrain_mem.update(img, hsv, shift=(dx, dy), occ=scene.occlusion_boxes(res))
        self.terrain = dict(self.terrain, bushes=bushes)
        self._localize(res)
        flipper = self.terrain.get('map') == 'flipper'
        cands = scene.ball_candidates(img, hsv, flipper=True if flipper else None)
        if model is not None:
            cands = merge_ball(cands, model['balls'], w, h)
        res['ball'] = self.ball.update(cands, t, w, h, cam, figs=res)
        res['down'] = self._down(t)
        res['dist'] = scene.distances(res, w, h)
        res['hp'] = self._hp(hsv, res['me'], w, h, t)
        if res['me']:
            sf = scene.safety(res['dist']['mates'], res['dist']['enemies'], res['hp'])
            self.safety_v = sf if self.safety_v is None else .6 * self.safety_v + .4 * sf
        else:
            self.safety_v = None
        self.hsv = hsv
        res.update(terrain=self.terrain, safety=self.safety_v, cam=cam, t=t)
        self._done(res, t0)
        return res

    def _down(self, now):
        """How many enemies / teammates are taken down right now (seen vanishing with an empty bar less than the respawn time ago)."""
        rs = gamedata.respawn_s(self.mode or 'Brawl Ball')
        out = dict(enemies=0, mates=0, respawn_s=rs)
        if not rs:
            rs = 1e9                                                         # no respawn in this mode: down for the rest of the round
        for kind, t_seen, _id in getattr(self.tracker, 'deaths', []):
            if 0 <= now - t_seen < rs:
                out[kind] += 1
        out['enemies'], out['mates'] = min(out['enemies'], 3), min(out['mates'], 2)
        return out

    # ---- map: which map, where on it (data/game/brawl_ball.json via maploc) ----
    def _localize(self, res):
        walls = self.terrain.get('walls') or []
        self._bframes += 1
        if self.loc is None:
            self._identify(walls)
        res['map'] = None
        loc = self.loc
        if loc is None:
            return
        if loc.update(walls) is None and loc.misses > LOST_FRAMES:
            print(f'maploc: lost {loc.key} – identifying again', flush=True)
            self.loc, self._id_walls, self._id_job = None, [], None
            self.map_hint = None
            return
        if loc.cam is None:
            return
        m = maploc.maps().get(loc.key) or {}
        info = dict(key=loc.key, name=(m.get('names_de') or m.get('names_en') or [loc.key])[0], score=round(loc.score, 3),
                    flip=loc.flip, cam=loc.cam, stable=loc.stable)
        res['map'] = info
        res['goal_enemy'] = loc.to_screen(*loc.enemy_goal())                 # screen fractions (may be off screen)
        res['goal_own'] = loc.to_screen(*loc.own_goal())
        if res.get('me'):
            mx, my = res['me_map'] = loc.to_map(res['me']['x'], res['me']['y'])
            eg, og = loc.enemy_goal(), loc.own_goal()
            res['goal_vec'] = (eg[0] - mx, eg[1] - my)                      # tiles, ground axes (x right, y down) like camera.tile_vec
            res['own_goal_vec'] = (og[0] - mx, og[1] - my)
        if not loc.stable:
            return
        grid = loc.wall_polys()
        self.terrain = dict(self.terrain, walls=list(walls) + grid, grid_walls=grid)
        res['loc'] = loc                                                     # planner: kick paths / goal shots on the real grid
        for kind in ('mates', 'enemies'):                                    # a figure standing inside a wall is a misdetection
            keep = []
            for f in res.get(kind) or []:
                if not f.get('stale') and loc.inside_wall(f['x'], f['y']):
                    continue
                keep.append(f)
            res[kind] = keep

    def _identify(self, walls):
        """Collect walls of a few frames, then match all maps in a background thread (about 2 s, must not stall the bot)."""
        if self._id_job is not None:
            if not self._id_job.done():
                return
            try:
                ranked = self._id_job.result()
            except Exception as exc:
                print('maploc identify:', exc, flush=True)
                ranked = []
            self._id_job = None
            self._id_walls = []
            pick = None
            hint = [r for r in ranked if r[1] == self.map_hint] if self.map_hint else []
            if hint and hint[0][0] >= HINT_MIN:
                pick = hint[0]
            elif len(ranked) >= 2 and ranked[0][0] >= ID_MIN and ranked[0][0] - ranked[1][0] >= ID_MARGIN:
                pick = ranked[0]
            elif len(ranked) == 1 and ranked[0][0] >= ID_MIN:
                pick = ranked[0]
            if pick:
                self.loc = maploc.MapLocalizer(pick[1], flip=pick[2])
                print(f'maploc: map {pick[1]} score {pick[0]:.2f}' + (f' (next {ranked[1][1]} {ranked[1][0]:.2f})' if len(ranked) > 1 else ''), flush=True)
            else:
                print('maploc: map not sure ' + ', '.join(f'{k} {s:.2f}' for s, k, _f in ranked[:3]), flush=True)
            return
        k = self._bframes
        if k in ID_COLLECT or (k > ID_COLLECT[-1] and (k - ID_COLLECT[-1]) % ID_RETRY_EVERY in (0, 12, 24, 36)):
            if walls:
                self._id_walls.append(list(walls))
        if self.map_hint and len(self._id_walls) == 2 and not getattr(self, '_hint_tried', False):   # lobby told us the map: check it (few ms)
            self._hint_tried = True
            ranked = maploc.identify(self._id_walls, keys=[self.map_hint])
            if ranked and ranked[0][0] >= HINT_MIN:
                self.loc = maploc.MapLocalizer(self.map_hint, flip=ranked[0][2])
                self._id_walls = []
                print(f'maploc: map {self.map_hint} (lobby) score {ranked[0][0]:.2f}', flush=True)
                return
            print(f'maploc: lobby map {self.map_hint} not confirmed yet ({ranked[0][0] if ranked else 0:.2f}) – searching all maps', flush=True)
        if len(self._id_walls) >= len(ID_COLLECT):
            self._id_job = self._pool.submit(maploc.identify, self._id_walls, self.map_keys)

    def _done(self, res, t0):
        ms = (time.perf_counter() - t0) * 1000
        self.ms.append(ms)
        res['ms'] = ms
        self.last = res

    def _hp(self, hsv, me, w, h, now):
        """Leben des Spielers 0..1: Median über 5 Bilder, kurze Lücken überbrücken (wie früher viewer.read_hp)."""
        raw = scene.me_hp(hsv, me, w, h) if me else None
        if raw is not None:
            self.hp_hist.append(raw)
            self.hp_t = now
        elif not me:
            self.hp_hist.clear()
        if self.hp_hist and now - self.hp_t < 1.0:
            return float(sorted(self.hp_hist)[len(self.hp_hist) // 2])
        return None


NOT_MENU = ('battle', 'unknown', 'loading', 'black', None)          # 'match_intro' (VS cards, 'Match beginnt in 3') is NOT a battle: veto


def screen_gate(clf, votes, img, res, tk, was_battle=True):
    """Bildschirm-Klassifikator abstimmen lassen; zeigen alle letzten Bilder ein Menü, war der Kampf-Treffer ein Zufall -> Tracker zurücksetzen.
    Rückgabe: Klasse des aktuellen Bildes (oder None ohne Klassifikator)."""
    if clf is None:
        return None
    key = clf.classify(img)[0]
    votes.append(key)
    v = list(votes)
    if res['battle'] and not was_battle and key not in NOT_MENU:     # Kampf darf nicht auf einem sicher erkannten Menü beginnen (Hauptmenü-Animation, live gesehen)
        tk.reset()
        res.update(battle=False, me=None, mates=[], enemies=[])
        return key
    if res['battle'] and len(v) == votes.maxlen and not any(k in ('battle', 'unknown') for k in v):
        tk.reset()
        res.update(battle=False, me=None, mates=[], enemies=[])
    return key


STRONG_CLASSIC_Q = .85             # number + name above the bar: fakes almost never have both (bench: model alone found 76 % of players)


def hybrid_detect(img, hsv, model, match=.035):
    """Model boxes (where things are) + classic bar evidence (HP fill, number/name above the bar, ammo for the battle start).
    Every model figure that has a classic health bar nearby takes that bar's measurements; figures the colour rules missed
    (occluded bar, effects, odd palettes) still come through with the model's confidence. Classic-only detections are dropped:
    the model was trained on them, so if it does not see them they were usually false positives."""
    classic = tracker.detect(img, hsv)
    out = dict(me=None, mates=[], enemies=[], green_frac=classic['green_frac'])
    if classic['me'] is not None:
        out['me'] = classic['me']                      # name + ammo bar: precise, needed for the battle start
        if model.get('me') and abs(model['me']['x'] - classic['me']['x']) > .06:
            out['me'] = dict(model['me'], ammo=classic['me'].get('ammo', 0))
    elif model.get('me') and model['me']['conf'] >= .6:
        out['me'] = dict(model['me'], ammo=0.0)       # name hidden (bush, effects): model still sees us; ammo 0 = no new battle start
    for kind in ('mates', 'enemies'):
        for f in model[kind]:
            near = [c for c in classic[kind] if abs(c['bar_x'] - f['bar_x']) < match and abs(c['bar_y'] - f['bar_y']) < match * 1.5]
            if near:
                c = min(near, key=lambda c: abs(c['bar_x'] - f['bar_x']) + abs(c['bar_y'] - f['bar_y']))
                g = dict(c)
                g['q'] = max(c.get('q', .6), f['conf'])
                g['model_conf'] = f['conf']
            else:
                g = dict(f, hp=None, q=f['conf'], num=f['conf'] >= .5, name=f['conf'] >= .5)
            if f.get('spawn'):
                g['name'] = False                      # the model says spawned object: no name line
            out[kind].append(g)
        for c in classic[kind]:                        # classic figure the model missed: keep it only with the full evidence
            if any(abs(c['bar_x'] - g['bar_x']) < match and abs(c['bar_y'] - g['bar_y']) < match * 1.5 for g in out[kind]):
                continue
            if c.get('num') and c.get('name') and c.get('q', 0) >= STRONG_CLASSIC_Q:
                out[kind].append(dict(c, model_conf=0.0))
    return out


def merge_ball(cands, model_balls, w, h, match_px=25.0):
    """Model ball boxes join the candidate list; a model ball on top of a classic candidate boosts it (keeps the arcs flag)."""
    out = list(cands)
    for b in model_balls:
        hit = [c for c in out if abs(c['x'] - b['x']) * w < match_px and abs(c['y'] - b['y']) * h < match_px]
        if hit:
            for c in hit:
                c['score'] = c['score'] + .5 * b['conf']
        else:
            out.append(dict(b, score=.8 + b['conf'], arcs=None, look=None))     # arcs unknown (the classic arc finder did not see it)
    return out
