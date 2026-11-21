"""Phase 1: Weltkoordinaten-Tracker, optimale Zuordnung, Belege (Zahl/Name), beschworene Objekte, Bedienelemente, Ball-Verfolgung, Büsche."""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests import helpers  # noqa: F401  (setzt den Suchpfad auf src/)
import ball
import perception
import scene
import tracker

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / 'tests' / 'fixtures'
W, H = 1448, 664


def fig(x, y, num=True, name=True, q=1.0, hp=1.0):
    return dict(x=x, y=y, rx=.03, ry=.04, bar_x=x, bar_y=y - .1, num=num, name=name, q=q, hp=hp)


class TrackerHarness:
    """WorldTracker._assoc direkt füttern (ohne Bilder)."""

    def __init__(self):
        self.tk = tracker.WorldTracker()
        self.tk.hsv = np.zeros((H, W, 3), np.uint8)
        self.tk.bushes = None
        self.tk._spawns = {'mates': [], 'enemies': []}

    def step(self, kind, dets, t, cam=(0.0, 0.0), cap=3):
        self.tk.cam = cam
        return self.tk._assoc(kind, dets, t, W, H, cap)


class Assign(unittest.TestCase):
    def test_optimal_beats_greedy(self):
        # Messung 0 liegt knapp näher an Spur 0, aber nur Messung 0 passt zu Spur 1 -> optimal: 0->1, 1->0
        cost = [[1.0, 2.0], [1.5, 99.0]]
        gate = [[True, True], [True, False]]
        self.assertEqual(tracker.assign(cost, gate), {0: 1, 1: 0})

    def test_gate_respected(self):
        self.assertEqual(tracker.assign([[5.0]], [[False]]), {})

    def test_empty(self):
        self.assertEqual(tracker.assign([], []), {})


class WorldTracking(unittest.TestCase):
    def test_camera_motion_is_not_figure_motion(self):
        """Gegner steht in der Welt still, die Kamera fährt nach rechts -> auf dem Bild wandert er nach links; Geschwindigkeit ≈ 0."""
        th = TrackerHarness()
        out = []
        for i in range(12):
            cam = (-6.0 * i, 0.0)                         # Hintergrund wandert nach links
            x = (.5 * W + cam[0]) / W
            out = th.step('enemies', [fig(x, .5)], i * .033, cam)
        self.assertEqual(len(out), 1)
        self.assertLess(abs(out[0]['vx'] * W), 25.0)      # Bildpunkte/s: steht

    def test_moving_figure_velocity(self):
        th = TrackerHarness()
        out = []
        for i in range(15):
            out = th.step('enemies', [fig(.3 + .005 * i, .5)], i * .033)
        self.assertGreater(out[0]['vx'], .1)              # ~0,15 Bildbreiten/s

    def test_needs_hp_number(self):
        th = TrackerHarness()
        out = []
        for i in range(10):
            out = th.step('enemies', [fig(.4, .5, num=False, name=False, q=.3)], i * .033)
        self.assertEqual(out, [])

    def test_mate_without_name_is_spawn(self):
        th = TrackerHarness()
        out = []
        for i in range(8):
            out = th.step('mates', [fig(.4, .5, name=False, q=.65)], i * .033, cap=2)
        self.assertEqual(out, [])
        self.assertEqual(len(th.tk._spawns['mates']), 1)

    def test_enemy_spawn_stays_target_but_flagged(self):
        th = TrackerHarness()
        out = []
        for i in range(8):
            out = th.step('enemies', [fig(.4, .5, name=False, q=.65)], i * .033)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]['spawn'])

    def test_screen_locked_track_dropped(self):
        """Bedienelement: bleibt an derselben Bildstelle, während die Kamera wandert."""
        th = TrackerHarness()
        out = []
        for i in range(40):
            out = th.step('enemies', [fig(.8, .85, name=False, q=.65)], i * .033, cam=(-8.0 * i, 0.0))
        self.assertEqual(out, [])
        self.assertGreaterEqual(th.tk.dropped['hud'], 1)

    def test_mate_running_alongside_is_kept(self):
        """Mitspieler läuft genau neben mir her: gleiche Bildstelle bei wandernder Kamera, aber mit Namen -> bleibt."""
        th = TrackerHarness()
        out = []
        for i in range(40):
            out = th.step('mates', [fig(.55, .5)], i * .033, cam=(-8.0 * i, 0.0), cap=2)
        self.assertEqual(len(out), 1)

    def test_lost_in_bush_remembered_longer(self):
        th = TrackerHarness()
        bush = np.zeros((166, 362), np.uint8)
        bush[70:100, 130:160] = 255                       # Busch um (0,4 | 0,5)
        for i in range(10):
            th.step('enemies', [fig(.4, .5)], i * .033)
        th.tk.bushes = bush
        out = th.step('enemies', [], 3.0)                 # 2,7 s nicht gesehen: ohne Busch längst vergessen
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]['stale'] and out[0]['in_bush'])


class Evidence(unittest.TestCase):
    def test_labels_have_hp_number(self):
        """Echtes Kampfbild: die Gegner/Mitspieler mit Balken haben eine Lebenszahl darüber."""
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        res = tracker.detect(img)
        figs = res['enemies'] + res['mates']
        self.assertTrue(figs)
        self.assertTrue(all(f['num'] for f in figs))
        self.assertTrue(any(f['name'] for f in figs))
        for f in figs:
            self.assertTrue(0.0 <= f['hp'] <= 1.0)


class BallTracking(unittest.TestCase):
    def c(self, x, y, score=1.0):
        return dict(x=x, y=y, r=.012, score=score, kind='classic')

    def test_single_far_outlier_ignored(self):
        bt = ball.BallTracker()
        for i in range(5):
            b = bt.update([self.c(.5, .5)], i * .033, W, H)
        b = bt.update([self.c(.9, .2, 1.2)], .2, W, H)    # ein Fehlgriff weit weg
        self.assertAlmostEqual(b['x'], .5, places=2)
        b = bt.update([self.c(.5, .5)], .233, W, H)
        self.assertEqual(b['state'], 'seen')

    def test_persistent_far_candidate_switches(self):
        bt = ball.BallTracker()
        for i in range(5):
            bt.update([self.c(.5, .5)], i * .033, W, H)
        b = None
        for i in range(5):
            b = bt.update([self.c(.9, .2, 1.2)], .2 + i * .033, W, H)
        self.assertAlmostEqual(b['x'], .9, places=2)

    def test_new_ball_needs_two_frames(self):
        bt = ball.BallTracker()
        self.assertIsNone(bt.update([self.c(.5, .5)], 0.0, W, H))
        self.assertIsNotNone(bt.update([self.c(.5, .5)], .033, W, H))

    def test_ball_follows_holder(self):
        bt = ball.BallTracker()
        me = dict(x=.5, y=.5)
        for i in range(4):
            bt.update([self.c(.51, .5)], i * .033, W, H, figs=dict(me=me))
        b = None
        for i in range(10):                               # Ball verdeckt, Spieler läuft nach rechts
            me = dict(x=.5 + .01 * i, y=.5)
            b = bt.update([], .2 + i * .05, W, H, figs=dict(me=me))
        self.assertEqual(b['state'], 'held')
        self.assertEqual(b['owner'], 'me')
        self.assertAlmostEqual(b['x'], me['x'] + .01, places=2)

    def test_lost_ball_expires(self):
        bt = ball.BallTracker()
        for i in range(4):
            bt.update([self.c(.5, .5)], i * .033, W, H)
        self.assertIsNone(bt.update([], 2.0, W, H))

    def test_chat_button_is_not_a_ball(self):
        self.assertTrue(scene._on_button(.887 * W, .455 * H, W, H))


class Bushes(unittest.TestCase):
    def test_flipper_bushes_found(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        m = scene.find_bushes(img)
        self.assertGreater((m > 0).mean(), .02)
        self.assertTrue(scene.in_mask(m, 980 / W, 330 / H))     # großer Busch rechts der Mitte
        self.assertFalse(scene.in_mask(m, 455 / W, 340 / H))    # eigener Spieler auf freiem Boden

    def test_palettes_loaded(self):
        self.assertTrue(scene.BUSH_HSV)
        d = json.loads(scene.PALETTES.read_text())
        self.assertIn('bush', d)


class PerceptionPipeline(unittest.TestCase):
    def test_battle_frames_give_full_state(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        p = perception.Perception()
        res = None
        for i in range(4):
            res = p.process(img, i * .033)
        self.assertTrue(res['battle'])
        self.assertIsNotNone(res['me'])
        self.assertIn('vx', res['me'])
        self.assertIsNotNone(res['terrain'])
        self.assertIn('bushes', res['terrain'])
        self.assertIn('spawns', res)
        self.assertEqual(res['t'], 3 * .033)


if __name__ == '__main__':
    unittest.main()


class BallFreeOrHeld(unittest.TestCase):
    """Freier Ball = weiße Bögen; gehaltener Ball = keine Bögen (Hinweis aus dem Spiel)."""

    def c(self, x, y, arcs, score=1.6):
        return dict(x=x, y=y, r=.012, score=score, kind='pink', arcs=arcs)

    def test_arcs_found_on_real_frames(self):
        for name, pos in (('flipper_ball_clear', (.609, .8)), ('track_normal', (.403, .459))):
            img = cv2.imread(str(FIX / f'{name}.jpg'))
            cs = [c for c in scene.ball_candidates(img, flipper=True) if c['arcs']]
            self.assertTrue(any(abs(c['x'] - pos[0]) < .01 and abs(c['y'] - pos[1]) < .015 for c in cs), name)

    def test_scoreboard_zero_is_not_an_arc(self):
        """Geschlossene Ringe (Ziffer 0) sind keine Bögen."""
        img = np.zeros((664, 1448, 3), np.uint8)
        cv2.ellipse(img, (700, 300), (14, 22), 0, 0, 360, (255, 255, 255), 6)
        self.assertEqual(scene.arc_candidates(img), [])

    def test_free_then_picked_up_by_me(self):
        bt = ball.BallTracker()
        me = dict(x=.5, y=.5)
        b = None
        for i in range(3):
            b = bt.update([self.c(.52, .5, 2)], i * .033, W, H, figs=dict(me=me))
        self.assertTrue(b['free'])
        self.assertIsNone(b['owner'])
        b = bt.update([self.c(.51, .5, 0)], .1, W, H, figs=dict(me=me))       # Bögen weg, Ball an mir
        self.assertEqual((b['state'], b['owner'], b['free']), ('held', 'me', False))

    def test_no_arc_body_far_from_everyone_cannot_start_ball(self):
        bt = ball.BallTracker()
        b = None
        for i in range(5):
            b = bt.update([self.c(.2, .2, 0, score=1.0)], i * .033, W, H, figs=dict(me=dict(x=.5, y=.5)))
        self.assertIsNone(b)


class StrategyUsesBallOwner(unittest.TestCase):
    def test_free_ball_next_to_me_is_not_carried(self):
        import strategy
        me = dict(x=.5, y=.5, rx=.02, ry=.03)
        tr = dict(me=me, mates=[], enemies=[], ball=dict(x=.52, y=.5, r=.012, free=True, owner=None), hp=1.0)
        d = strategy.Strategy().decide(tr, None, dict(brawler='Bull'), 1.0, 80.0)
        self.assertFalse(d['carry'])
        tr['ball'] = dict(x=.52, y=.5, r=.012, free=False, owner='me')
        d = strategy.Strategy().decide(tr, None, dict(brawler='Bull'), 1.0, 80.0)
        self.assertTrue(d['carry'])


class ResultTitleOcr(unittest.TestCase):
    def test_ocr_typos_in_result_title(self):
        import navigator
        T = navigator.Navigator.END_TITLES
        for t in ('SIEG!', 'STEG!', 'NIEDERIAGE', 'Platz 2'):
            self.assertTrue(navigator._end_title(t, T), t)
        for t in ('STATS', 'SPIELEN', 'WEITER'):
            self.assertFalse(navigator._end_title(t, T), t)


class LiveFixes(unittest.TestCase):
    """Fixes from live play on Nov 19 (menus taken for battles, spawn shields, tanks not engaging)."""

    def test_lobby_and_result_are_menus(self):
        self.assertEqual(scene.menu_screen(cv2.imread(str(FIX / 'lobby_play.jpg'))), 'lobby')
        self.assertEqual(scene.menu_screen(cv2.imread(str(FIX / 'result_weiter.jpg'))), 'result')
        for name in ('flipper_battle', 'track_normal', 'track_bushes_bottom'):
            self.assertIsNone(scene.menu_screen(cv2.imread(str(FIX / f'{name}.jpg'))), name)

    def test_perception_never_battles_on_menus(self):
        for name in ('lobby_play', 'result_weiter'):
            p = perception.Perception()
            img = cv2.imread(str(FIX / f'{name}.jpg'))
            res = None
            for i in range(5):
                res = p.process(img, i * .04)
            self.assertFalse(res['battle'], name)

    def test_spawn_shield(self):
        img = cv2.imread(str(FIX / 'track_bushes_bottom.jpg'))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        e = [f for f in tracker.detect(img)['enemies'] if abs(f['x'] - .55) < .03]
        self.assertTrue(e and tracker.spawn_shield(hsv, e[0], W, H))          # freshly respawned enemy in its white bubble
        img2 = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
        self.assertFalse(any(tracker.spawn_shield(hsv2, f, W, H) for f in tracker.detect(img2)['enemies']))

    def test_shielded_enemy_is_not_a_target(self):
        import planner
        me = dict(x=.5, y=.5, rx=.03, ry=.04)
        enemy = dict(x=.56, y=.5, rx=.03, ry=.04, hp=.3, id=7, shield=True)
        tr = dict(me=me, mates=[], enemies=[enemy], ball=None, hp=1.0)
        d = planner.Planner().decide(tr, None, dict(brawler='Pierce'), 1.0)
        self.assertIsNone(d['shoot'])
        enemy['shield'] = False
        d = planner.Planner().decide(tr, None, dict(brawler='Pierce'), 1.0)
        self.assertIsNotNone(d['shoot'])

    def test_tank_engages_instead_of_drifting(self):
        import planner, strategy
        me = dict(x=.5, y=.5, rx=.03, ry=.04)
        enemy = dict(x=.5 + 5 * strategy.TW, y=.5, rx=.03, ry=.04, hp=1.0, id=3)    # 5 tiles to the right, out of Trunk's 3.3-tile range
        d = planner.Planner().decide(dict(me=me, mates=[], enemies=[enemy], ball=None, hp=1.0), None, dict(brawler='Trunk'), 1.0)
        self.assertTrue(d['why'].startswith('fight'))
        self.assertGreater(d['move'][0], 0)                                       # walks towards the enemy


class PierceAmmoBar(unittest.TestCase):
    """Real Pierce battle frame: his ammo segments are yellow-gold, which the old orange-only rule hardly counted (battle start flickered)."""

    def test_yellow_ammo_bar_counts_for_battle_start(self):
        img = cv2.imread(str(FIX / 'pierce_battle.jpg'))
        det = tracker.detect(img)
        self.assertIsNotNone(det['me'])
        self.assertGreaterEqual(det['me']['ammo'], 3 * tracker.AMMO_MIN)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        self.assertIsNotNone(scene.me_hp(hsv, det['me'], img.shape[1], img.shape[0]))
        tk = tracker.Tracker() if hasattr(tracker, 'Tracker') else tracker.WorldTracker()
        for t in range(3):
            res = tk.update(img, float(t) * .1)
        self.assertTrue(res['battle'])
