import unittest
from pathlib import Path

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
    def test_mate_with_empty_bar_found_by_ring(self):
        img = cv2.imread(str(FIX / 'flipper_battle.jpg'))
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

    def test_standard_map_not_flagged_flipper(self):
        img = np.full((664, 1448, 3), (70, 140, 60), np.uint8)
        mem = scene.TerrainMemory()
        for _ in range(5):
            t = mem.update(img)
        self.assertEqual(t['map'], 'standard')
        self.assertIsNone(mem.kind)


if __name__ == '__main__':
    unittest.main()
