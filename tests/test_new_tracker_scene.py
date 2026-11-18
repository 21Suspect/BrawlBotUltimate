import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from tests.helpers import ROOT  # noqa: F401
import scene
import tracker

FIX = Path(__file__).resolve().parent / 'fixtures'


def fig(x, y, rx=.026, ry=.03):
    return dict(x=x, y=y, rx=rx, ry=ry, bar_x=x, bar_y=y - .08)


class EnemyMemory(unittest.TestCase):
    """Gegner, die aus dem Blick geraten, werden bis zu 2 s mit hochgerechneter Position gemerkt (stale)."""

    def make(self):
        t = tracker.Tracker()
        t.hsv = np.zeros((664, 1448, 3), np.uint8)
        return t

    def feed(self, t, dets, now):
        return t._assoc('enemies', dets, now, 1448, 664, 3)

    def test_lost_enemy_is_remembered_and_extrapolated(self):
        t = self.make()
        out = []
        for i in range(8):                                   # läuft nach rechts: 0.05 Bildbreiten/s
            out = self.feed(t, [fig(.4 + .01 * i, .4)], i * .2)
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0].get('stale'))
        out = self.feed(t, [], 1.4 + .6)                     # 0.6 s nach dem letzten Treffer (> HOLD_S)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]['stale'])
        self.assertGreater(out[0]['x'], .47)                 # weiter nach rechts gelaufen als zuletzt gesehen

    def test_forgotten_after_memory_time(self):
        t = self.make()
        for i in range(6):
            self.feed(t, [fig(.4, .4)], i * .2)
        self.assertEqual(self.feed(t, [], 1.0 + tracker.MEMORY_S + .2), [])

    def test_recovers_same_track_after_gap(self):
        t = self.make()
        for i in range(6):
            self.feed(t, [fig(.4 + .01 * i, .4)], i * .2)
        self.feed(t, [], 1.5)
        out = self.feed(t, [fig(.50, .4)], 1.7)
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0].get('stale'))
        self.assertEqual(len(t.tracks['enemies']), 1)

    def test_mates_are_not_extrapolated(self):
        t = self.make()
        for i in range(6):
            t._assoc('mates', [fig(.4, .4)], i * .2, 1448, 664, 2)
        self.assertEqual(t._assoc('mates', [], 1.0 + tracker.HOLD_S + .3, 1448, 664, 2), [])

    def test_prediction_is_capped(self):
        t = self.make()
        for i in range(6):
            self.feed(t, [fig(.2 + .02 * i, .4)], i * .1)
        out = self.feed(t, [], .5 + 1.9)
        self.assertLessEqual(out[0]['x'], .3 + tracker.MAX_V * tracker.PREDICT_S + .01)


class RingOnly(unittest.TestCase):
    """Ring-Figuren sind abgeschaltet (USE_RING_ONLY): in Messungen mehr Büsche/Blockkanten als echte Figuren."""

    def test_disabled_by_default(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        d = tracker.detect(img)
        self.assertFalse(tracker.USE_RING_ONLY)
        self.assertFalse(any(m.get('ring_only') for m in d['mates'] + d['enemies']))

    def test_mate_with_empty_bar_found_by_ring_when_enabled(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        with mock.patch.object(tracker, 'USE_RING_ONLY', True):
            d = tracker.detect(img)
        ring = [m for m in d['mates'] if m.get('ring_only')]
        self.assertTrue(any(abs(m['x'] * 1448 - 587) < 25 and abs(m['y'] * 664 - 258) < 25 for m in ring), d['mates'])

    def test_ring_only_needs_more_confirmations(self):
        t = tracker.Tracker()
        t.hsv = np.zeros((664, 1448, 3), np.uint8)
        f = dict(fig(.4, .5), ring_only=True)
        outs = [t._assoc('mates', [dict(f)], i * .1, 1448, 664, 2) for i in range(tracker.RING_HITS)]
        self.assertEqual([len(o) for o in outs[:-1]], [0] * (tracker.RING_HITS - 1))
        self.assertEqual(len(outs[-1]), 1)

    def test_no_ring_figures_in_top_band(self):
        img = np.zeros((664, 1448, 3), np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        self.assertEqual(tracker._ring_candidates(hsv, 'enemies', 1448, 664), [])


class RealFrames(unittest.TestCase):
    """Echte Spielbilder, auf denen das Tracking früher Figuren erfand (Bildfolgen aus der App, logs/burst)."""

    def detect(self, name):
        img = cv2.imread(str(FIX / name))
        return tracker.detect(img), img.shape

    def test_hud_portrait_frame_is_not_a_teammate(self):
        d, (h, w, _) = self.detect('track_hud_portrait.jpg')       # blauer Rahmen des Gegner-Porträts oben rechts hielt als Balken her
        self.assertTrue(all(m['x'] < .85 or m['bar_y'] > .25 for m in d['mates']), d['mates'])
        self.assertLessEqual(len(d['mates']), 2)
        self.assertEqual(len(d['enemies']), 0)

    def test_bushes_and_leave_button_at_bottom_are_not_teammates(self):
        d, (h, w, _) = self.detect('track_bushes_bottom.jpg')      # Büsche unten (blaugrün) + weißer 'Verl.'-Knopf
        self.assertEqual(len(d['mates']), 1)
        m = d['mates'][0]
        self.assertAlmostEqual(m['x'] * w, 688, delta=25)           # 'Bot 4 7400'
        self.assertLess(m['bar_y'] * h, .92 * h)
        self.assertEqual(len(d['enemies']), 1)                      # Gegner oben ('6600')

    def test_normal_frame_finds_real_figures(self):
        d, (h, w, _) = self.detect('track_normal.jpg')
        self.assertIsNotNone(d['me'])
        self.assertEqual(len(d['mates']), 1)
        self.assertGreaterEqual(len(d['enemies']), 1)

    def test_new_track_not_shown_for_a_single_frame(self):
        img = cv2.imread(str(FIX / 'track_normal.jpg'))
        t = tracker.Tracker()
        t.battle, t.streak = True, 2                               # Kampf läuft schon (Munition im Bild reicht sonst nicht zum Start)
        r1 = t.update(img, 0.0)                                    # erste Sichtung
        self.assertEqual((len(r1['mates']), len(r1['enemies'])), (0, 0))
        t.update(img, .05)
        r3 = t.update(img, .10)                                    # dritte Sichtung: jetzt bestätigt
        self.assertEqual(len(r3['mates']), 1)
        self.assertGreaterEqual(len(r3['enemies']), 1)

    def test_no_ghosts_while_dead(self):
        good = cv2.imread(str(FIX / 'track_normal.jpg'))
        dead = cv2.imread(str(FIX / 'track_dead.jpg'))
        t = tracker.Tracker()
        t.battle, t.streak = True, 2
        for i in range(6):
            t.update(good, i * .05)
        self.assertEqual(len(t.update(good, .3)['mates']), 1)
        res = None
        for i in range(8):                                         # Respawn-Anzeige, Figur nicht zu sehen
            res = t.update(dead, .5 + i * .2)
        self.assertIsNone(res['me'])
        self.assertEqual((res['mates'], res['enemies']), ([], []))

    def test_hud_exclusion_zone(self):
        d, _ = self.detect('track_hud_portrait.jpg')
        for m in d['mates'] + d['enemies']:
            self.assertFalse(m['bar_y'] < .25 and (m['bar_x'] < .20 or m['bar_x'] > .80))


class TerrainMem(unittest.TestCase):
    def test_map_kind_sticks_and_dark_frames_reuse_last_terrain(self):
        good = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        dead = cv2.imread(str(FIX / 'flipper_ball_clear.jpg'))        # violett abgedunkelt (tot, 'Zurück in')
        mem = scene.TerrainMemory()
        for _ in range(3):
            t = mem.update(good)
        self.assertEqual(t['map'], 'flipper')
        self.assertEqual(mem.kind, 'flipper')
        walls = len(t['walls'])
        t2 = mem.update(dead)
        self.assertEqual(t2['map'], 'flipper')
        self.assertEqual(t2['drums'], [])
        self.assertEqual(len(t2['walls']), walls)                     # letztes gutes Gelände
        mem.reset()
        self.assertIsNone(mem.kind)

    def test_walls_hidden_by_name_tag_are_filled_from_previous_frame(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        covered = img.copy()
        cv2.rectangle(covered, (360, 410), (470, 445), (255, 255, 255), -1)        # Namens-/Lebensblock über einem Mauerblock
        occ = [(360 / 1448, 400 / 664, 470 / 1448, 450 / 664)]

        def cover(terrain):
            m = scene.raster_polys(terrain['walls'], 1448, 664)
            return float((m[420:440, 380:450] > 0).mean())
        mem = scene.TerrainMemory()
        mem.update(img)
        filled = mem.update(covered, occ=occ)
        self.assertGreater(cover(filled), .8)
        plain = scene.TerrainMemory()
        plain.update(img)
        self.assertLess(cover(plain.update(covered)), .2)                   # ohne Bereichsangabe fehlt der Block

    def test_fill_follows_camera_shift(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        M = np.float32([[1, 0, 20], [0, 1, 0]])
        moved = cv2.warpAffine(img, M, (1448, 664), borderMode=cv2.BORDER_REPLICATE)
        cv2.rectangle(moved, (380, 410), (490, 445), (255, 255, 255), -1)          # Block (395,434) liegt jetzt um 20 px weiter rechts
        mem = scene.TerrainMemory()
        mem.update(img)
        t = mem.update(moved, shift=(20.0, 0.0), occ=[(380 / 1448, 400 / 664, 490 / 1448, 450 / 664)])
        m = scene.raster_polys(t['walls'], 1448, 664)
        self.assertGreater(float((m[420:440, 400:470] > 0).mean()), .7)

    def test_no_fill_on_dark_frames_or_without_previous(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
        mem = scene.TerrainMemory()
        t = mem.update(img, occ=[(.2, .5, .4, .7)])                       # erstes Bild: nichts zu ergänzen
        self.assertEqual(len(t['walls']), len(scene.find_terrain(img)['walls']))
        dark = (img * .1).astype(np.uint8)
        t2 = mem.update(dark, occ=[(.2, .5, .4, .7)])
        self.assertIsInstance(t2['walls'], list)

    def test_occlusion_boxes(self):
        tr = dict(me=dict(bar_x=.5, bar_y=.4), mates=[dict(bar_x=.2, bar_y=.6)], enemies=[dict(bar_x=.8, bar_y=.3)])
        boxes = scene.occlusion_boxes(tr)
        self.assertEqual(len(boxes), 3)
        for b in boxes:
            self.assertLess(b[0], b[2])
            self.assertLess(b[1], b[3])
        self.assertEqual(scene.occlusion_boxes(None), [])

    def test_standard_map_not_flagged_flipper(self):
        img = np.full((664, 1448, 3), (70, 140, 60), np.uint8)
        mem = scene.TerrainMemory()
        for _ in range(5):
            t = mem.update(img)
        self.assertEqual(t['map'], 'standard')
        self.assertIsNone(mem.kind)


if __name__ == '__main__':
    unittest.main()
